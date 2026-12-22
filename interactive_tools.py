"""Connect agent tool calls to tracking, segmentation and pointing.

The registered tools own state transitions and user-facing messages. The
tools.interactive package handles the underlying video and model operations.
"""

import json
import logging
import os
import re
import threading
import traceback
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Dict, List, Literal, Optional, Tuple

import numpy as np
from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException, tool
from langchain_core.tools.base import InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from core import state_store
from core.agent_context import model_decision_autonomy_allowed
from core.cancellation import ExecutionCancelled, raise_if_cancelled
from core.experiment_data import match_video_reference
from core.file_store import atomic_save_array
from core.mask_store import describe_array_file
from core.message_utils import (
    POINTING_TOOL_DETAILS_PREFIX as POINTING_TOOL_DETAILS_PREFIX,
)
from core.state_utils import (
    clear_pending_action,
    ensure_pending_actions,
    get_pending_action,
    set_pending_action,
)
from core.tracking_progress import (
    tracking_diagnostic,
)
from core.tracking_schema import (
    TrackingObjectSpec,
    split_into_training_groups,
    tracking_result_is_incomplete,
    validate_tracking_objects,
)
from core.tracking_schema import (
    sparse_tracking_group_layout as _sparse_tracking_group_layout,
)
from tools.interactive.action_segmentation import action_segmentation
from tools.interactive.anchor_preparation import (
    SparseAnchorBatch,
    prepare_sparse_tracking,
    prepared_anchor_result,
    run_anchor_groups,
)
from tools.interactive.experiment_file_reader import read_experiment_file
from tools.interactive.experiment_selection import (
    _allocate_experiment_anchor_counts,
    _experiment_video_paths,
    _format_experiment_count_request,
    _normalize_experiment_object_counts,
    _object_counts_from_scene,
    _resolve_experiment_video_selection,
    _tracking_objects_for_video_count,
    _tracking_schema_supports_count_slicing,
    normalize_tracking_scope,
)
from tools.interactive.experiment_selection import (
    _allocate_experiment_refinement_counts as _allocate_experiment_refinement_counts,
)
from tools.interactive.grounding_tool import GroundingTracking
from tools.interactive.list_features_tool import list_available_features
from tools.interactive.manual_examples import (
    _expand_paintpoint_entries_for_manual_examples as _expand_paintpoint_entries_for_manual_examples,
)
from tools.interactive.manual_examples import (
    _maybe_build_paintpoint_manual_example_request,
    _paintpoint_manual_examples_from_review,
)
from tools.interactive.manual_examples import (
    _paintpoint_manual_examples_for_object_crops as _paintpoint_manual_examples_for_object_crops,
)
from tools.interactive.model_decisions import (
    _MODEL_LIBRARY_FINE_TUNE_ACTIONS,
    _MODEL_LIBRARY_MODEL_ACTIONS,
    _NO_COMPATIBLE_MODEL_MESSAGE,
    _NO_COMPATIBLE_MODEL_TRAINING_FRESH_MESSAGE,
    _TRACKING_MODEL_DECISION_PREFIX,
    _approved_pending_tracking_model_id,
    _clean_explicit_tracking_model_id,
    _get_last_user_message,
    _infer_tracking_scope_from_user_text,
    _model_preview_display_label_map,
    _model_preview_frame_indices,
    _no_compatible_model_decision_message,
    _pending_model_action_authorized,
    _pending_tracking_model_preview_allows,
    _pending_tracking_model_preview_ids,
    _pending_tracking_model_request,
    _preview_model_id_matches,
    _record_approved_tracking_model_selection,
    _resolve_tracking_model_reuse_request,
    _set_tracking_model_reuse_decision,
    _stamp_tracking_model_decision_gate,
    _tracking_model_reuse_response_line,
    _tracking_objects_from_saved_model,
    _tracking_request_fingerprint,
)
from tools.interactive.model_decisions import (
    CONFIRMATION_PATTERN as CONFIRMATION_PATTERN,
)
from tools.interactive.model_decisions import (
    _describe_tracking_request_change as _describe_tracking_request_change,
)
from tools.interactive.model_decisions import (
    _normalize_tracking_model_reuse_action as _normalize_tracking_model_reuse_action,
)
from tools.interactive.model_reuse import (
    _apply_finetune_warm_start_to_phase,
    _backfill_tracking_model_card_from_results,
    _load_requested_tracking_model_card,
    _model_card_has_detector_checkpoint,
    _register_tracking_model_card,
    _remember_successful_tracking_model_reuse,
    _set_tracking_fine_tune_context,
)
from tools.interactive.paradigm_identification import paradigm_identification
from tools.interactive.pointing_presentation import (
    _format_batch_coordinate_table as _format_batch_coordinate_table,
)
from tools.interactive.pointing_results import (
    batch_pointing_command,
    multi_video_pointing_command,
    single_pointing_command,
)
from tools.interactive.pointing_tool import (
    PointingTool,
)
from tools.interactive.research_context import google_scholar_search
from tools.interactive.saved_anchors import (
    GROUNDED_ANCHORS_SUFFIX as GROUNDED_ANCHORS_SUFFIX,
)
from tools.interactive.saved_anchors import (
    _anchor_array_from_saved_json,
    _anchor_request_fingerprint,
    _every_n_from_anchor_count,
    _find_saved_anchor_json,
    _object_boxes_from_saved_masks,
    _saved_anchor_masks_path,
    _video_props_for_saved_anchors,
)
from tools.interactive.saved_anchors import (
    _persist_grounded_anchors as _persist_grounded_anchors,
)
from tools.interactive.saved_anchors import (
    _save_sparse_object_masks_sidecar as _save_sparse_object_masks_sidecar,
)
from tools.interactive.saved_anchors import (
    _slice_sparse_object_masks_file as _slice_sparse_object_masks_file,
)
from tools.interactive.search_experiment import video_search
from tools.interactive.segmentation_results import (
    _create_mask_metadata,
    _ensure_segmentation_state,
    _localize_segmentation_artifacts,
    _record_segmentation_derived_artifacts,
)
from tools.interactive.shared_tracking import (
    _active_iterative_refinement_stage as _active_iterative_refinement_stage,
)
from tools.interactive.shared_tracking import (
    _advance_iterative_refinement_state as _advance_iterative_refinement_state,
)
from tools.interactive.shared_tracking import (
    _build_anchor_group_jobs,
    _experiment_shared_review_request,
    _run_prepared_experiment_shared_tracking,
)
from tools.interactive.shared_tracking import (
    _continue_experiment_shared_from_reviewed_anchors as _continue_experiment_shared_from_reviewed_anchors,
)
from tools.interactive.shared_tracking import (
    _continue_experiment_shared_refinement_from_reviewed_anchors as _continue_experiment_shared_refinement_from_reviewed_anchors,
)
from tools.interactive.shared_tracking import (
    _request_or_apply_experiment_shared_refinement as _request_or_apply_experiment_shared_refinement,
)
from tools.interactive.sparse_grounding import (
    _collect_anchor_crops,
    _ground_instance_crops,
    _paintpoint_sparse_clip_infos,
    _seeded_sparse_clip_infos,
    _segment_anchor_clips,
)
from tools.interactive.sparse_grounding import (
    _roi_object_from_mask as _roi_object_from_mask,
)
from tools.interactive.tracking_model_library import (
    find_compatible_model_cards,
    format_model_candidates,
    lease_model_card,
)
from tools.interactive.tracking_state import (
    _accept_latest_tracking_result,
    _advance_video_queue,
    _completed_tracking_result_for_request,
    _emit_tracking_ui_event,
    _ensure_tracking_state,
    _iterative_refinement_config,
    _remember_tracking_result,
    _set_latest_tracking_summary,
    _tracking_completed_video_payload,
    _tracking_completion_response_line,
    _tracking_coordinate_file,
    _tracking_result_for_video,
    _tracking_result_status,
    tracker_options,
)
from tools.interactive.video_segment_tool import VideoSegmenter
from tools.interactive.video_selection import VIDEO_EXTENSIONS as VIDEO_EXTENSIONS
from tools.interactive.video_selection import (
    _discover_videos,
    _get_long_term_memory_dir,
    _get_preferred_video_path,
    _remember_video_path,
    _resolve_video_reference,
    uploaded_video_path,
    write_derived_clip,
)
from tools.interactive.visual_inspect import visual_inspect_tool

logger = logging.getLogger(__name__)

SEGMENTATION_LOCK = threading.Lock()
_split_into_training_groups = split_into_training_groups


def _continue_tracking_from_paintpoint_manual_examples(
    analysis_data: dict,
    review_request: dict,
) -> dict:
    examples = _paintpoint_manual_examples_from_review(review_request)
    if not examples:
        return {"error": "No usable PaintPoint manual example dots were saved."}
    analysis_data = dict(analysis_data)
    analysis_data["paintpoint_manual_examples"] = examples
    analysis_data["paintpoint_manual_examples_ready"] = True
    ensure_pending_actions(analysis_data)
    clear_pending_action(analysis_data, "anchor_review")
    original = dict(review_request.get("original_tracking_request") or {})
    if not original:
        return {"error": "PaintPoint manual example resume is missing the original tracking request."}
    state = {"analysis_data": analysis_data}
    message, artifacts = track_behavior_features.func(state=state, **original)
    final_analysis_data = state.get("analysis_data", analysis_data)
    final_analysis_data.pop("paintpoint_manual_examples", None)
    final_analysis_data["paintpoint_manual_example_summary"] = [
        {
            "video_path": item.get("video_path"),
            "frame_index": int(item.get("frame_index", -1)),
            "labels": sorted((item.get("points") or {}).keys()),
        }
        for item in examples
    ]
    return {
        "message": message,
        "artifacts": artifacts,
        "analysis_data": final_analysis_data,
    }


def _video_segmenter_from_analysis(analysis_data: dict | None) -> VideoSegmenter:
    data = analysis_data or {}
    return VideoSegmenter(
        grounding_backend=data.get("grounding_backend", "gemini"),
        use_superresolution_for_grounding=data.get("use_superresolution_for_grounding", False),
        grounding_superresolution_scale=data.get("grounding_superresolution_scale", 4),
    )


def _run_sparse_segmented_grounding(
    tracker: GroundingTracking,
    analysis_data: dict,
    video_path: str,
    tracking_objects: list[dict],
    every_n: int,
    target_anchor_count: int | None = None,
    review_anchors_before_tracking: bool = False,
    prepare_only: bool = False,
    reuse_saved_anchors: bool = True,
) -> dict:
    """Reuse or prepare sparse anchors, then request review or start dense tracking."""
    # Manual placement bypasses the models and presents blank anchors for review.
    manual_backend = str(getattr(tracker, "grounding_backend", "")).strip().lower() == "manual"
    if manual_backend:
        review_anchors_before_tracking = True

    # Validate schema: every entry needs name, phrase, non-empty keypoints
    if not tracking_objects:
        return {"error": "No tracking objects provided."}
    seen_names: set[str] = set()
    for i, obj in enumerate(tracking_objects):
        name = str(obj.get("name", "")).strip()
        phrase = str(obj.get("phrase", "")).strip()
        keypoints = obj.get("keypoints") or []
        if not name:
            return {"error": f"tracking_objects[{i}] is missing 'name'."}
        if name in seen_names:
            return {
                "error": f"tracking_objects has duplicate name '{name}'. Each instance needs a unique name."
            }
        seen_names.add(name)
        if not phrase:
            return {"error": f"tracking_objects[{i}] ('{name}') is missing 'phrase'."}
        if not keypoints:
            return {
                "error": (
                    f"tracking_objects[{i}] ('{name}') has no keypoints. Ask which target points to track, "
                    "or ask only for the count when using PaintPoint/manual-example generic points."
                )
            }

    iterative_refinement = _iterative_refinement_config(analysis_data)
    request_fingerprint = _anchor_request_fingerprint(tracker, tracking_objects, target_anchor_count, every_n)
    persist_grounded_anchors = not manual_backend and not review_anchors_before_tracking
    saved_anchor_result = (
        _run_sparse_tracking_from_saved_anchors(
            tracker=tracker,
            analysis_data=analysis_data,
            video_path=video_path,
            tracking_objects=tracking_objects,
            every_n=every_n,
            iterative_refinement=iterative_refinement,
            prepare_only=prepare_only,
            request_fingerprint=request_fingerprint,
        )
        if reuse_saved_anchors
        else None
    )
    if saved_anchor_result is not None:
        return saved_anchor_result
    sampled_frames, sampled_idxs, fps, total_frames = tracker.extract_frames(
        video_path,
        every_n=every_n,
        target_count=target_anchor_count,
    )
    if not sampled_frames:
        return {"error": "No frames could be extracted from the video."}
    segmentation_frames = list(sampled_frames)
    segmentation_idxs = [int(v) for v in sampled_idxs]

    # Group instances by phrase (preserves input order within each group)
    phrase_to_objs: dict[str, list[dict]] = {}
    for obj in tracking_objects:
        phrase_to_objs.setdefault(obj["phrase"], []).append(obj)

    use_native_paintpoint = str(getattr(tracker, "grounding_backend", "")).strip().lower() == "paintpoint"
    paintpoint_use_direct_bbox = bool(
        getattr(
            tracker,
            "paintpoint_use_direct_bbox_localization",
            analysis_data.get("paintpoint_use_direct_bbox_localization", True),
        )
    )
    segmenter = (
        None if use_native_paintpoint or manual_backend else _video_segmenter_from_analysis(analysis_data)
    )
    video_stem = os.path.splitext(os.path.basename(video_path))[0]
    paintpoint_stage_root = os.path.join(
        _get_long_term_memory_dir(analysis_data), "paintpoint_stages", video_stem
    )

    tracking_diagnostic(
        f"[sparse seg] {len(tracking_objects)} instance(s) across {len(phrase_to_objs)} unique phrase(s)"
    )
    _emit_tracking_ui_event(
        "initial_grounding",
        grounding_stage="locating_targets",
        current=0,
        total=len(segmentation_frames),
        anchor_count=len(segmentation_frames),
        skippable=False,
    )
    clip_infos: list[dict] = []
    partial_seed_frames = 0
    partial_seed_missing_points = 0

    if use_native_paintpoint:
        clip_infos, partial_seed_frames, partial_seed_missing_points = _paintpoint_sparse_clip_infos(
            tracker,
            segmentation_frames,
            segmentation_idxs,
            phrase_to_objs,
            roi_render_mode="raw_bbox",
            stage_output_root=paintpoint_stage_root,
            use_direct_bbox=paintpoint_use_direct_bbox,
        )
    elif not manual_backend:
        clip_infos, partial_seed_frames, partial_seed_missing_points = _seeded_sparse_clip_infos(
            segmenter, video_path, segmentation_frames, segmentation_idxs, phrase_to_objs
        )

    if not clip_infos and not manual_backend:
        if use_native_paintpoint:
            return {"error": "PaintPoint object segmentation produced no usable anchor frames."}
        return {"error": "Seed grounding produced no usable anchor frames."}
    if partial_seed_frames:
        tracking_diagnostic(
            "[sparse seg] Kept partial anchor frame(s): "
            f"{partial_seed_frames} frame/phrase case(s), "
            f"missing approximately {partial_seed_missing_points} expected seed point(s)."
        )

    debug_dir = os.path.join(_get_long_term_memory_dir(analysis_data), "sparse_seg_debug", video_stem)
    os.makedirs(debug_dir, exist_ok=True)

    clip_data = _segment_anchor_clips(
        clip_infos,
        segmenter,
        analysis_data.get("roi_video_render_mode", "masked_white"),
        use_native_paintpoint=use_native_paintpoint,
    )
    if not clip_data and not manual_backend:
        return {"error": "Sparse segmentation produced no usable anchor frames."}
    clip_data.sort(key=lambda c: c["raw_frame_idx"])
    first_frame = clip_data[0]["anchor_frame"] if clip_data else sampled_frames[0]
    scene_h, scene_w = first_frame.shape[:2]
    objects_by_name = _collect_anchor_crops(
        tracker, clip_data, phrase_to_objs, (scene_h, scene_w), fps, debug_dir
    )
    if not objects_by_name and not manual_backend:
        return {"error": "Sparse segmentation produced no usable object crops."}
    tracking_diagnostic(f"[sparse seg] Debug images saved to: {debug_dir}")

    per_object_anchors = _ground_instance_crops(
        tracker,
        tracking_objects,
        objects_by_name,
        dict(zip(segmentation_idxs, segmentation_frames)),
        total_frames,
        paintpoint_stage_root,
        manual_backend=manual_backend,
        use_native_paintpoint=use_native_paintpoint,
    )

    if not per_object_anchors:
        return {"error": "Keypoint grounding produced no anchors for any instance."}

    batch = SparseAnchorBatch(
        tracker=tracker,
        analysis_data=analysis_data,
        video_path=video_path,
        every_n=every_n,
        fps=fps,
        total_frames=total_frames,
        sampled_indices=segmentation_idxs,
        frame_shape=(scene_h, scene_w),
        iterative_refinement=iterative_refinement,
    )
    return prepare_sparse_tracking(
        batch,
        tracking_objects,
        per_object_anchors,
        save_fingerprint=request_fingerprint if persist_grounded_anchors else None,
        review=review_anchors_before_tracking,
        prepare_only=prepare_only,
    )


def _run_structured_tracking(
    tracker: GroundingTracking,
    analysis_data: dict,
    video_path: str,
    tracking_objects: list[dict] | None,
    every_n: int,
    target_anchor_count: int | None = None,
    review_anchors_before_tracking: bool = False,
    prepare_only: bool = False,
    reuse_saved_anchors: bool = True,
) -> dict:
    """Orchestrate tracking using the structured tracking_objects model.

    Segments 8-frame mini-clips around each anchor frame, links instance
    identity across anchors, grounds keypoints on ROI crops, maps anchors
    back to raw coordinates, and trains the per-instance pose model on raw
    frames.
    """
    return _run_sparse_segmented_grounding(
        tracker=tracker,
        analysis_data=analysis_data,
        video_path=video_path,
        tracking_objects=tracking_objects or [],
        every_n=every_n,
        target_anchor_count=target_anchor_count,
        review_anchors_before_tracking=review_anchors_before_tracking,
        prepare_only=prepare_only,
        reuse_saved_anchors=reuse_saved_anchors,
    )


def _run_experiment_shared_tracking(
    *,
    tracker: GroundingTracking,
    analysis_data: dict,
    video_paths: list[str],
    tracking_objects: list[dict],
    per_video_object_counts: dict[str, int],
    target_anchor_count: int,
    review_anchors_before_tracking: bool,
    reuse_saved_anchors: bool = True,
) -> dict:
    if len(video_paths) < 2:
        return {"error": "Experiment-shared tracking needs at least two videos."}

    # Manual backend: always open the (empty) anchor review for hand placement.
    if str(getattr(tracker, "grounding_backend", "")).strip().lower() == "manual":
        review_anchors_before_tracking = True

    try:
        counts = _allocate_experiment_anchor_counts(video_paths, target_anchor_count)
    except ValueError as exc:
        return {"error": str(exc)}
    video_names = [os.path.basename(path) for path in video_paths]
    _emit_tracking_ui_event(
        "initial_grounding",
        mode="experiment_shared",
        video_count=len(video_paths),
        videos=video_names,
        anchor_budget=int(target_anchor_count),
        current_video=None,
        skippable=False,
    )
    prepared_by_video: list[dict] = []
    anchor_summary: dict[str, dict] = {}
    anchor_analysis_data = dict(analysis_data)
    anchor_analysis_data["iterative_refinement_enabled"] = False
    for video_path in video_paths:
        raise_if_cancelled()
        budget = int(counts.get(video_path, 1))
        every_n = _every_n_from_anchor_count(video_path, budget)
        video_count = int(per_video_object_counts.get(str(video_path), len(tracking_objects)))
        video_tracking_objects = _tracking_objects_for_video_count(tracking_objects, video_count)
        _emit_tracking_ui_event(
            "initial_grounding",
            mode="experiment_shared",
            video=os.path.basename(video_path),
            current_video=os.path.basename(video_path),
            video_index=len(prepared_by_video) + 1,
            video_count=len(video_paths),
            anchor_budget=budget,
            object_count=video_count,
            skippable=False,
        )
        tracking_diagnostic(
            f"[experiment shared] anchor budget: {os.path.basename(video_path)} "
            f"gets up to {budget} temporally distributed, diverse anchor frame(s), objects={video_count}"
        )
        prepared = _run_structured_tracking(
            tracker=tracker,
            analysis_data=anchor_analysis_data,
            video_path=video_path,
            tracking_objects=video_tracking_objects,
            every_n=every_n,
            target_anchor_count=budget,
            review_anchors_before_tracking=False,
            prepare_only=True,
            reuse_saved_anchors=reuse_saved_anchors,
        )
        if prepared.get("error"):
            return {"error": f"{os.path.basename(video_path)}: {prepared['error']}"}
        if not prepared.get("prepared_anchor_only"):
            return {"error": f"{os.path.basename(video_path)}: failed to prepare shared-model anchors."}
        prepared_by_video.append(prepared)
        anchor_summary[os.path.basename(video_path)] = {
            "budget": budget,
            "every_n": every_n,
            "object_count": video_count,
            "sampled_frame_indices": [int(v) for v in prepared.get("sampled_frame_indices", [])],
        }

    if review_anchors_before_tracking:
        return _experiment_shared_review_request(
            tracker,
            prepared_by_video,
            target_anchor_count,
            anchor_summary,
            tracking_objects,
        )

    return _run_prepared_experiment_shared_tracking(
        tracker=tracker,
        analysis_data=analysis_data,
        prepared_by_video=prepared_by_video,
        target_anchor_count=target_anchor_count,
        anchor_summary=anchor_summary,
    )


def _run_sparse_tracking_from_saved_anchors(
    tracker: GroundingTracking,
    analysis_data: dict,
    video_path: str,
    tracking_objects: list[dict],
    every_n: int,
    iterative_refinement: dict | None,
    prepare_only: bool = False,
    request_fingerprint: str | None = None,
) -> dict | None:
    expected_label_order, per_object_label_ranges, group_label_ranges, _ = _sparse_tracking_group_layout(
        tracking_objects
    )
    found = _find_saved_anchor_json(analysis_data, video_path, expected_label_order, request_fingerprint)
    if found is None:
        return None

    json_path, payload = found
    try:
        total_frames, _, _, fps = _video_props_for_saved_anchors(video_path)
        anchor_coords, sampled_idxs = _anchor_array_from_saved_json(
            payload,
            total_frames,
            expected_label_order,
        )
    except Exception as exc:
        return {"error": f"Saved anchors found but could not be loaded from '{json_path}': {exc}"}
    if not sampled_idxs:
        return {"error": f"Saved anchors found but no valid anchor points were available in '{json_path}'."}

    tracking_diagnostic(
        f"[saved anchors] Reusing {len(sampled_idxs)} saved anchor frame(s) from {json_path}; "
        "skipping initial grounding/super-resolution/anchor review."
    )

    output_ctx = tracker._resolve_video_output_context(
        video_path,
        [(lbl, lbl) for lbl in expected_label_order],
    )
    anchor_coords_path = os.path.join(
        output_ctx["video_dir"],
        f"{output_ctx['artifact_prefix']}_sparse_anchors.npy",
    )
    atomic_save_array(anchor_coords_path, anchor_coords.astype(np.float32))

    n_instances = len(tracking_objects)
    masks_path = _saved_anchor_masks_path(payload, json_path)
    object_boxes_array = _object_boxes_from_saved_masks(
        masks_path,
        total_frames=total_frames,
        n_instances=n_instances,
    )
    object_boxes_path = None
    if object_boxes_array is not None:
        object_boxes_path = os.path.join(
            output_ctx["video_dir"],
            f"{output_ctx['artifact_prefix']}_object_boxes.npy",
        )
        atomic_save_array(object_boxes_path, object_boxes_array.astype(np.float32))

    color_map = payload.get("color_map") or tracker.get_label_color_map(expected_label_order)
    merged_phase = {
        "video_path": video_path,
        "feature_tuples": [(lbl, lbl) for lbl in expected_label_order],
        "prompt": "",
        "every_n": every_n,
        "fps": fps,
        "total_frames": total_frames,
        "sampled_frame_indices": [int(v) for v in sampled_idxs],
        "tracking_mode": "saved_sparse_anchors",
        "grounding_backend": "saved_anchors",
        "label_order": expected_label_order,
        "all_labels": sorted(set(expected_label_order)),
        "color_map": color_map,
        "anchor_coords": anchor_coords,
        "anchor_coords_path": anchor_coords_path,
        "tracking_backend": "behaveagent_pose",
        "use_superresolution_for_grounding": False,
        "grounding_superresolution_scale": getattr(tracker, "grounding_superresolution_scale", 4),
        "saved_anchors_json_path": json_path,
        "training_groups": group_label_ranges,
        "per_object_label_ranges": per_object_label_ranges,
        **output_ctx,
    }
    if object_boxes_array is not None:
        merged_phase["object_boxes_array"] = object_boxes_array
        merged_phase["object_boxes_path"] = object_boxes_path
    if masks_path:
        merged_phase["object_masks_path"] = masks_path
    if iterative_refinement:
        merged_phase["iterative_refinement_state"] = dict(iterative_refinement)
        merged_phase["behaveagent_detector_only"] = True
    _apply_finetune_warm_start_to_phase(merged_phase, analysis_data)
    if len(group_label_ranges) == 1:
        only_group = group_label_ranges[0]
        merged_phase["permutation_invariant"] = bool(only_group.get("permutation_invariant", False))
        merged_phase["n_instances"] = int(only_group.get("n_instances", 1))
        merged_phase["instance_size"] = int(only_group.get("instance_size", 1))

    single_group = group_label_ranges[0] if group_label_ranges else {}
    group_jobs = _build_anchor_group_jobs(
        tracker,
        merged_phase,
        label_order=expected_label_order,
        anchor_coords=anchor_coords,
        anchor_path=anchor_coords_path,
        training_groups=group_label_ranges,
        object_boxes=object_boxes_array,
        masks_path=masks_path,
        single_mode_label="saved-anchors",
        single_instance_names=list(
            single_group.get("instance_names")
            or [str(obj.get("name", "")).strip() for obj in tracking_objects]
        ),
        fine_tune_analysis_data=analysis_data,
        validate_object_box_range=False,
    )
    if prepare_only:
        return prepared_anchor_result(merged_phase, group_jobs)
    return run_anchor_groups(tracker, video_path, group_jobs, saved=True)


def _preview_tracking_model_candidates(
    *,
    tracker: GroundingTracking,
    analysis_data: dict,
    tracking_objects: list[dict],
    candidates: list[dict],
    video_path: str,
    scope: str,
    tracking_request: dict | None = None,
) -> tuple[str, list[str]] | None:
    from tools.interactive.behaveagent_pose.unordered_slots import saved_landmark_warning

    if not candidates or not video_path:
        return None
    try:
        expected_label_order, _a, _b, _c = _sparse_tracking_group_layout(tracking_objects)
    except Exception:
        expected_label_order = []
    if not expected_label_order:
        return None
    frame_indices = _model_preview_frame_indices(
        video_path, max_frames=int(analysis_data.get("model_preview_frames", 4) or 4)
    )
    preview_available = bool(hasattr(tracker.dense_tracker, "preview_model_card"))
    preview_errors: list[str] = []
    if not frame_indices:
        preview_errors.append("Could not select preview frames for this video.")
    if not preview_available:
        preview_errors.append("The active dense tracker cannot render saved-model previews.")
    video_stem = os.path.splitext(os.path.basename(video_path))[0]
    safe_video = re.sub(r"[^a-zA-Z0-9_.-]+", "_", video_stem).strip("_") or "video"
    preview_root = os.path.join(
        _get_long_term_memory_dir(analysis_data),
        "model_previews",
        safe_video,
        datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    os.makedirs(preview_root, exist_ok=True)
    artifacts: list[str] = []
    records: list[dict] = []
    errors: list[str] = []
    for idx, candidate in enumerate(candidates, start=1):
        card_id = str(candidate.get("id") or "").strip()
        safe_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", card_id)[:80] or f"model_{idx}"
        result = {}
        preview_path = ""
        with lease_model_card(card_id, analysis_data) as full_card:
            if not full_card:
                errors.append(f"`{card_id or 'unknown'}` could not be loaded.")
                continue
            if not full_card.get("enabled", True):
                errors.append(f"`{card_id}` was disabled before its preview started.")
                continue
            if preview_available and frame_indices:
                result = tracker.dense_tracker.preview_model_card(
                    video_path=video_path,
                    model_card=full_card,
                    label_order=expected_label_order,
                    output_dir=preview_root,
                    artifact_prefix=f"{idx:02d}_{safe_id}",
                    frame_indices=frame_indices,
                    max_frames=len(frame_indices),
                    display_label_map=_model_preview_display_label_map(tracking_objects),
                )
                if not result.get("success"):
                    errors.append(f"`{card_id}` preview failed: {result.get('message', 'unknown error')}")
                else:
                    preview_path = str(result.get("preview_path") or "")
                    if preview_path and os.path.exists(preview_path):
                        artifacts.append(preview_path)
        records.append(
            {
                "id": card_id,
                "title": full_card.get("title"),
                "match_score": candidate.get("match_score"),
                "match_reasons": candidate.get("match_reasons", []),
                "preview_path": preview_path,
                "frame_indices": result.get("frame_indices", frame_indices),
                "preview_encoding": result.get("preview_encoding") or {},
                "landmark_warning": result.get("landmark_warning") or saved_landmark_warning(full_card),
            }
        )
    if not records:
        return None
    pending_preview = {
        "scope": str(scope or "single_video"),
        "video_path": os.path.abspath(os.path.expanduser(video_path)),
        "label_order": expected_label_order,
        "tracking_objects": tracking_objects,
        "tracking_request": dict(tracking_request or {}),
        "request_fingerprint": _tracking_request_fingerprint(
            video_path=video_path,
            tracking_objects=tracking_objects,
            scope=scope,
            tracking_request=tracking_request,
        ),
        "candidates": records,
        "created_at": datetime.now().isoformat(),
    }
    set_pending_action(analysis_data, "tracking_model_preview", pending_preview)
    state_store.memory(analysis_data)["tracking_model_previews"] = records
    decision_payload = {
        "type": "tracking_model_decision",
        "scope": str(scope or "single_video"),
        "video_name": os.path.basename(video_path),
        "target_video_names": [
            os.path.basename(str(path))
            for path in ((tracking_request or {}).get("selected_video_paths") or [video_path])
        ],
        "frame_indices": frame_indices,
        "candidates": records,
        "actions": ["use", "fine_tune", "train_fresh", "other"],
    }
    lines = [
        "I found compatible saved tracking model(s), so I made preview sheets before running full inference.",
        "",
        f"- Preview video: `{os.path.basename(video_path)}`",
        f"- Preview frames: {', '.join(str(v) for v in frame_indices)}",
        "- Preview encoding: each keypoint has a distinct bright color and compact "
        "K-number; the non-overlapping legend maps every K-number to its full "
        "keypoint name. Neutral gray boxes are detector extents, not keypoints.",
        f"- Preview scope: independent identity-free detections on {len(frame_indices)} representative frame(s). "
        "Repeated-instance marker order is frame-local and carries no animal/object identity.",
        "- QA this sheet only for expected instance coverage and anatomical keypoint placement. "
        "Do not assess identity swaps or any temporal tracking behavior until full-video inference.",
        "",
    ]
    for idx, record in enumerate(records, start=1):
        reasons = "; ".join(record.get("match_reasons") or [])
        lines.extend(
            [
                f"{idx}. `{record.get('id')}`",
                f"   - Match score: {record.get('match_score', 0)}{f' ({reasons})' if reasons else ''}",
                f"   - Preview: `{record.get('preview_path')}`",
            ]
        )
        if record.get("landmark_warning"):
            lines.append(f"   - **Warning** {record['landmark_warning']}")
    if errors:
        lines.extend(["", "Preview issues:"])
        lines.extend(f"- {err}" for err in [*preview_errors, *errors])
    elif preview_errors:
        lines.extend(["", "Preview issues:"])
        lines.extend(f"- {err}" for err in preview_errors)
    lines.extend(
        [
            "",
            "Reply with which model to use or fine-tune, ask me to train fresh, or ask for more information.",
            f"{_TRACKING_MODEL_DECISION_PREFIX} {json.dumps(decision_payload, sort_keys=True)}",
        ]
    )
    return "\n".join(lines), artifacts


def _maybe_prompt_for_tracking_model_reuse(
    *,
    state: dict,
    analysis_data: dict,
    tracking_objects: list[dict],
    reuse_action: str,
    model_id: str | None = None,
    tracker: GroundingTracking | None = None,
    preview_video_path: str | None = None,
    preview_scope: str = "single_video",
    force_preview: bool = False,
    candidate_filter_id: str | None = None,
    tracking_request: dict | None = None,
) -> tuple[str, list[str]] | None:
    if reuse_action in {"disabled", "train_fresh"}:
        clear_pending_action(analysis_data, "tracking_model_reuse")
        clear_pending_action(analysis_data, "tracking_model_preview")
        if reuse_action == "train_fresh":
            _set_tracking_model_reuse_decision(
                analysis_data,
                action="train_fresh",
                reason="user_requested_train_fresh",
                message="Fresh tracking model training was requested, so saved model suggestions were skipped.",
            )
        else:
            context = state_store.memory(analysis_data)
            if isinstance(context, dict):
                context.pop("tracking_model_reuse_decision", None)
        return None
    enabled = bool(analysis_data.get("tracking_model_reuse_enabled", True))
    settings = analysis_data.get("_settings")
    if settings is not None and hasattr(settings, "get"):
        enabled = bool(settings.get("models/auto_suggest", enabled))
    if not enabled and reuse_action == "suggest" and not force_preview:
        return None

    _backfill_tracking_model_card_from_results(
        analysis_data=analysis_data,
        tracking_objects=tracking_objects,
    )
    candidates = find_compatible_model_cards(
        tracking_objects,
        analysis_data,
        max_results=int(analysis_data.get("tracking_model_reuse_max_candidates", 3) or 3),
    )
    candidate_filter_id = _clean_explicit_tracking_model_id(
        candidate_filter_id
    ) or _clean_explicit_tracking_model_id(model_id)
    if candidate_filter_id:
        candidates = [
            card for card in candidates if _preview_model_id_matches(card.get("id"), candidate_filter_id)
        ]
    if not candidates:
        clear_pending_action(analysis_data, "tracking_model_reuse")
        if reuse_action == "suggest":
            clear_pending_action(analysis_data, "tracking_model_preview")
            if not model_decision_autonomy_allowed(analysis_data, state.get("messages", [])):
                set_pending_action(
                    analysis_data,
                    "tracking_training_required",
                    {
                        "reason": "no_compatible_saved_model",
                        "requested_action": reuse_action,
                        "tracking_objects": tracking_objects,
                        "tracking_request": dict(tracking_request or {}),
                        "message": _NO_COMPATIBLE_MODEL_MESSAGE,
                    },
                )
                _stamp_tracking_model_decision_gate(
                    analysis_data,
                    state,
                    "tracking_training_required",
                )
                state["analysis_data"] = analysis_data
                return (
                    _no_compatible_model_decision_message(
                        video_path=preview_video_path,
                        scope=preview_scope,
                    ),
                    [],
                )
            _set_tracking_model_reuse_decision(
                analysis_data,
                action="train_fresh",
                reason="no_compatible_saved_model",
                message=_NO_COMPATIBLE_MODEL_TRAINING_FRESH_MESSAGE,
            )
        if reuse_action in _MODEL_LIBRARY_MODEL_ACTIONS:
            set_pending_action(
                analysis_data,
                "tracking_training_required",
                {
                    "reason": "no_compatible_saved_model",
                    "requested_action": reuse_action,
                    "tracking_objects": tracking_objects,
                    "tracking_request": dict(tracking_request or {}),
                },
            )
            return (
                _no_compatible_model_decision_message(
                    video_path=preview_video_path,
                    scope=preview_scope,
                ),
                [],
            )
        return None

    _set_tracking_model_reuse_decision(
        analysis_data,
        action="preview",
        reason="compatible_saved_model_found",
        message="Compatible saved tracking model candidates were found and previewed before training.",
        candidates=candidates,
    )
    set_pending_action(
        analysis_data,
        "tracking_model_reuse",
        {
            "candidates": [
                {
                    "id": card.get("id"),
                    "title": card.get("title"),
                    "match_score": card.get("match_score"),
                    "match_reasons": card.get("match_reasons", []),
                }
                for card in candidates
            ],
            "tracking_objects": tracking_objects,
            "tracking_request": dict(tracking_request or {}),
        },
    )
    _stamp_tracking_model_decision_gate(analysis_data, state, "tracking_model_reuse")
    state["analysis_data"] = analysis_data

    if tracker is not None and preview_video_path:
        preview = _preview_tracking_model_candidates(
            tracker=tracker,
            analysis_data=analysis_data,
            tracking_objects=tracking_objects,
            candidates=candidates,
            video_path=preview_video_path,
            scope=preview_scope,
            tracking_request=tracking_request,
        )
        state["analysis_data"] = analysis_data
        if preview is not None:
            _stamp_tracking_model_decision_gate(
                analysis_data,
                state,
                "tracking_model_reuse",
                "tracking_model_preview",
            )
            state["analysis_data"] = analysis_data
            return preview

    if reuse_action in _MODEL_LIBRARY_MODEL_ACTIONS and not force_preview:
        return None

    return (format_model_candidates(candidates), [])


def _run_tracking_from_model_card(
    *,
    tracker: GroundingTracking,
    analysis_data: dict,
    video_path: str,
    tracking_objects: list[dict],
    model_card: dict,
    tracking_mode: str = "model_library_behaveagent_pose",
) -> dict:
    if not hasattr(tracker.dense_tracker, "track_from_model_card"):
        return {"error": "The active dense tracking backend cannot load saved BehaveAgent model cards."}
    expected_label_order, _per_object_ranges, _group_ranges, _ = _sparse_tracking_group_layout(
        tracking_objects
    )
    if not expected_label_order:
        return {"error": "Could not derive label order for saved-model inference."}
    try:
        total_frames, _scene_w, _scene_h, fps = _video_props_for_saved_anchors(video_path)
    except Exception as exc:
        return {"error": f"Could not read video properties for saved-model inference: {exc}"}
    if not np.isfinite(float(fps)) or float(fps) <= 0.0:
        fps = 30.0

    output_ctx = tracker._resolve_video_output_context(
        video_path,
        [(label, label) for label in expected_label_order],
    )
    anchor_coords = np.full((int(total_frames), len(expected_label_order) * 2), np.nan, dtype=np.float32)
    anchor_coords_path = os.path.join(
        output_ctx["video_dir"],
        f"{output_ctx['artifact_prefix']}_model_library_anchors.npy",
    )
    atomic_save_array(anchor_coords_path, anchor_coords)

    _emit_tracking_ui_event(
        "inference",
        mode="model_library",
        video=os.path.basename(video_path),
        current=0,
        total=int(total_frames),
        model_id=model_card.get("id"),
        skippable=True,
    )
    dense_result = tracker.dense_tracker.track_from_model_card(
        video_path=video_path,
        model_card=model_card,
        label_order=expected_label_order,
        output_dir=output_ctx["video_dir"],
        artifact_prefix=output_ctx["artifact_prefix"],
        fps=fps,
    )
    dense_tracking = {
        **(dense_result.diagnostics or {}),
        "selected_backend": tracker.dense_tracking_backend,
    }
    if dense_result.success:
        raw_coords = dense_result.coordinates.astype(np.float32)
    elif dense_tracking.get("skipped_by_user"):
        return {
            "skipped": True,
            "video_path": video_path,
            "label_order": expected_label_order,
            "message": dense_tracking.get("message", "Tracking inference skipped by user."),
            "dense_tracking": dense_tracking,
        }
    else:
        return {
            "error": dense_tracking.get("message", "Saved-model inference failed."),
            "dense_tracking": dense_tracking,
        }

    raw_coords_path = os.path.join(
        output_ctx["video_dir"],
        f"{output_ctx['artifact_prefix']}_raw.npy",
    )
    atomic_save_array(raw_coords_path, raw_coords)
    prepared_data = {
        "video_path": video_path,
        "feature_tuples": [(label, label) for label in expected_label_order],
        "prompt": "",
        "every_n": 1,
        "fps": fps,
        "total_frames": int(total_frames),
        "sampled_frame_indices": [],
        "tracking_mode": tracking_mode,
        "grounding_backend": "model_library",
        "label_order": expected_label_order,
        "all_labels": sorted(set(expected_label_order)),
        "color_map": tracker.get_label_color_map(expected_label_order),
        "anchor_coords": anchor_coords,
        "anchor_coords_path": anchor_coords_path,
        "tracking_backend": "behaveagent_pose",
        "use_superresolution_for_grounding": False,
        "grounding_superresolution_scale": getattr(tracker, "grounding_superresolution_scale", 4),
        "raw_coords": raw_coords,
        "dense_tracking": dense_tracking,
        "raw_coords_path": raw_coords_path,
        "interpolated_mask": getattr(dense_result, "interpolated_mask", None),
        "model_library_card": {
            "id": model_card.get("id"),
            "bundle_dir": model_card.get("bundle_dir"),
            "card_path": model_card.get("card_path"),
        },
        **output_ctx,
    }
    result = tracker.finalize_prepared_tracking(prepared_data, output_path=None)
    result["model_library_card"] = prepared_data["model_library_card"]
    return result


def _run_model_card_over_videos(
    *,
    tracker: GroundingTracking,
    analysis_data: dict,
    video_paths: list[str],
    tracking_objects: list[dict],
    per_video_object_counts: dict[str, int] | None = None,
    model_card: dict,
    tracking_mode: str = "model_library_behaveagent_pose",
) -> dict:
    results_by_video: dict[str, dict] = {}
    output_videos: list[str] = []
    for video_path in video_paths:
        raise_if_cancelled()
        video_name = os.path.basename(video_path)
        video_count = int((per_video_object_counts or {}).get(str(video_path), len(tracking_objects)))
        video_tracking_objects = _tracking_objects_for_video_count(tracking_objects, video_count)
        tracking_diagnostic(f"[model library] running saved model {model_card.get('id')} on {video_name}")
        result = _run_tracking_from_model_card(
            tracker=tracker,
            analysis_data=analysis_data,
            video_path=video_path,
            tracking_objects=video_tracking_objects,
            model_card=model_card,
            tracking_mode=tracking_mode,
        )
        if result.get("error"):
            _remember_tracking_result(
                analysis_data=analysis_data,
                videos_map=(analysis_data.get("video_metadata") or {}).get("videos") or {},
                tracking_state=_ensure_tracking_state(analysis_data),
                video_name=video_name,
                result={**result, "video_name": video_name, "video_path": video_path},
            )
            return {
                "error": f"{video_name}: {result['error']}",
                "failed_video": video_name,
                "results_by_video": results_by_video,
            }
        results_by_video[video_name] = result
        # Checkpoint each video before the next one can fail or be cancelled.
        _remember_tracking_result(
            analysis_data=analysis_data,
            videos_map=(analysis_data.get("video_metadata") or {}).get("videos") or {},
            tracking_state=_ensure_tracking_state(analysis_data),
            video_name=video_name,
            result=result,
        )
        raise_if_cancelled()
        out_video = result.get("output_video")
        if out_video and os.path.exists(out_video):
            output_videos.append(out_video)
        _emit_tracking_ui_event(
            "completed_video",
            mode="model_library",
            model_id=model_card.get("id"),
            skippable=False,
            **_tracking_completed_video_payload(result),
        )
    _emit_tracking_ui_event(
        "done",
        mode="model_library",
        video_count=len(video_paths),
        model_id=model_card.get("id"),
        skippable=False,
    )
    return {
        "experiment_shared": len(video_paths) > 1,
        "tracking_mode": tracking_mode,
        "model_library_reuse": True,
        "model_library_card": {
            "id": model_card.get("id"),
            "bundle_dir": model_card.get("bundle_dir"),
            "card_path": model_card.get("card_path"),
        },
        "video_count": int(len(video_paths)),
        "results_by_video": results_by_video,
        "output_videos": output_videos,
        "labels": next(iter(results_by_video.values())).get("labels", []) if results_by_video else [],
    }


@dataclass(frozen=True)
class _TrackingRun:
    """Coordinate a single tracking request against its live session and video queue."""

    state: dict
    tracker: GroundingTracking
    videos: dict
    queue: dict
    objects: list[dict]
    anchor_budget: int
    review_anchors: bool
    requested_video_path: str | None
    selected_model_id: str | None
    reuse_action: str
    force_retrack: bool

    @property
    def analysis_data(self) -> dict:
        return self.state["analysis_data"]

    @property
    def reuse_completed(self) -> bool:
        return not self.force_retrack and self.reuse_action not in {
            *_MODEL_LIBRARY_FINE_TUNE_ACTIONS,
            "train_fresh",
        }

    def choose_model(
        self, video_path: str, objects: list[dict], request: dict
    ) -> tuple[dict | None, tuple[str, list[str]] | None]:
        """Return an inference card or a prompt. Training proceeds only if both are absent."""
        scope = request["tracking_scope"]
        model_id = self.selected_model_id

        def preview(*, force: bool = False):
            return _maybe_prompt_for_tracking_model_reuse(
                state=self.state,
                analysis_data=self.analysis_data,
                tracking_objects=objects,
                reuse_action=self.reuse_action,
                model_id=model_id,
                tracker=self.tracker,
                preview_video_path=video_path,
                preview_scope=scope,
                force_preview=force,
                tracking_request=request,
            )

        if (
            self.reuse_action in _MODEL_LIBRARY_MODEL_ACTIONS
            and model_id is None
            and not _pending_tracking_model_preview_allows(
                self.analysis_data,
                reuse_action=self.reuse_action,
                model_id=model_id,
                video_path=video_path,
                tracking_objects=objects,
                scope=scope,
                tracking_request=request,
            )
        ):
            preview_ids = _pending_tracking_model_preview_ids(
                self.analysis_data,
                video_path=video_path,
                tracking_objects=objects,
                scope=scope,
                tracking_request=request,
            )
            if preview_ids:
                return None, (
                    "I previewed multiple compatible saved models. "
                    "Choose one `model_id` before I use one of them.",
                    [],
                )
            prompt = preview(force=True)
            if prompt is not None:
                return None, prompt

        card, error = _load_requested_tracking_model_card(
            analysis_data=self.analysis_data,
            tracking_objects=objects,
            reuse_action=self.reuse_action,
            model_id=model_id,
            video_path=video_path,
            scope=scope,
            tracking_request=request,
        )
        if error:
            _stamp_tracking_model_decision_gate(self.analysis_data, self.state, "tracking_training_required")
            raise ToolException(error)
        if not card:
            return None, preview()

        fine_tune = self.reuse_action in _MODEL_LIBRARY_FINE_TUNE_ACTIONS
        if fine_tune and not _model_card_has_detector_checkpoint(card):
            raise ToolException(f"Saved model `{card.get('id')}` has no detector checkpoint to fine-tune.")
        error = _record_approved_tracking_model_selection(
            analysis_data=self.analysis_data,
            state=self.state,
            reuse_action=self.reuse_action,
            model_id=str(card.get("id") or ""),
            video_path=video_path,
            tracking_objects=objects,
            scope=scope,
            tracking_request=request,
        )
        if error:
            raise ToolException(error)
        if fine_tune:
            _set_tracking_fine_tune_context(self.analysis_data, card)
            tracking_diagnostic(f"[model library] fine-tuning from saved model {card.get('id')}")
            return None, None
        return card, None

    def await_review(
        self,
        request: dict,
        paths: list[str],
        *,
        status_message: str = "PaintPoint manual examples are waiting for review.",
        reply: str | None = None,
    ) -> tuple[str, list[str]]:
        """Block the selected videos without marking them as processed."""
        set_pending_action(self.analysis_data, "anchor_review", request)
        for path in paths:
            name = os.path.basename(path)
            self.queue["tracking_status"][name] = "awaiting_anchor_review"
            self.queue["tracking_results"][name] = {"message": request.get("message", status_message)}
            if name in self.videos:
                self.videos[name].update({"processed": False, "tracking_status": "awaiting_anchor_review"})
        return request.get("message", reply or status_message), []

    def completed_videos(
        self, paths: list[str], counts: dict[str, int], model_id: str | None
    ) -> tuple[dict[str, dict], list[str]]:
        """Partition a batch so retries leave completed videos untouched."""
        if self.force_retrack:
            return {}, list(paths)
        completed = {}
        pending = []
        for path in paths:
            objects = _tracking_objects_for_video_count(self.objects, counts[str(path)])
            result = _completed_tracking_result_for_request(
                self.analysis_data,
                video_path=path,
                tracking_objects=objects,
                model_id=model_id,
            )
            if result is None:
                pending.append(path)
            else:
                completed[os.path.basename(path)] = result
        return completed, pending

    def shared(
        self,
        discovered_experiment_video_paths: list[str],
        target_video_paths: list[str] | None,
        all_videos: bool,
        per_video_object_counts: dict[str, int] | None,
    ) -> tuple[str, list[str]]:
        """Resolve the selected experiment, reuse completed work, then train or apply a shared model."""
        experiment_video_paths, selection_error = _resolve_experiment_video_selection(
            discovered_experiment_video_paths,
            target_video_paths,
            all_videos=bool(all_videos),
            analysis_data=self.analysis_data,
        )
        if selection_error:
            raise ToolException(selection_error)
        experiment_video_paths = experiment_video_paths or []
        if len(experiment_video_paths) < 2:
            raise ToolException(
                "Experiment-shared tracking needs at least two explicitly selected videos. "
                "Use `single_video` for one target."
            )
        count_flexible_ok, count_flexible_error = _tracking_schema_supports_count_slicing(self.objects)
        if per_video_object_counts and not count_flexible_ok:
            raise ToolException(
                "Per-video object counts need one identical-object schema across videos. "
                f"{count_flexible_error}"
            )
        if count_flexible_ok:
            analysis_context = state_store.read_memory(self.analysis_data)
            saved_counts = per_video_object_counts or (
                analysis_context.get("per_video_object_counts")
                or _object_counts_from_scene(
                    experiment_video_paths,
                    analysis_context,
                    max_count=len(self.objects),
                )
                if len(self.objects) > 1
                else None
            )
            object_count_map, count_error = _normalize_experiment_object_counts(
                experiment_video_paths,
                saved_counts,
                max_count=len(self.objects),
            )
            if count_error:
                raise ToolException(count_error)
            if object_count_map is None:
                return (
                    _format_experiment_count_request(
                        experiment_video_paths,
                        max_count=len(self.objects),
                        target_anchor_count=self.anchor_budget,
                    ),
                    [],
                )
        else:
            object_count_map = {str(path): int(len(self.objects)) for path in experiment_video_paths}
        state_store.memory(self.analysis_data)["per_video_object_counts"] = {
            os.path.basename(path): int(object_count_map[str(path)]) for path in experiment_video_paths
        }
        tracking_model_request = {
            "tracking_objects": self.objects,
            "video_path": None,
            "tracking_scope": "experiment_shared",
            "target_video_paths": ([] if all_videos else list(experiment_video_paths)),
            "selected_video_paths": list(experiment_video_paths),
            "all_videos": bool(all_videos),
            "per_video_object_counts": dict(object_count_map),
        }
        preview_video_path = experiment_video_paths[0]
        preview_tracking_objects = _tracking_objects_for_video_count(
            self.objects, object_count_map[str(preview_video_path)]
        )
        if self.reuse_completed:
            reusable_results, _ = self.completed_videos(
                experiment_video_paths, object_count_map, self.selected_model_id
            )
            if len(reusable_results) == len(experiment_video_paths):
                for vname, video_result in reusable_results.items():
                    _remember_tracking_result(
                        analysis_data=self.analysis_data,
                        videos_map=self.videos,
                        tracking_state=self.queue,
                        video_name=vname,
                        result=video_result,
                    )
                reused_summary = {
                    "experiment_shared": True,
                    "tracking_mode": "reused_completed_outputs",
                    "results_by_video": reusable_results,
                    "output_videos": [],
                }
                _set_latest_tracking_summary(self.analysis_data, reused_summary)
                self.queue["next_video"], self.queue["next_video_path"] = _advance_video_queue(
                    self.videos, self.queue["tracking_status"], "processed"
                )
                return (
                    f"Reused completed tracking for {len(reusable_results)} video(s); "
                    "no inference or training was run.",
                    [],
                )

        requested_model_card, prompt = self.choose_model(
            preview_video_path, preview_tracking_objects, tracking_model_request
        )
        if prompt is not None:
            return prompt
        if requested_model_card:
            return self.apply_shared_model(experiment_video_paths, object_count_map, requested_model_card)

        example_request = _maybe_build_paintpoint_manual_example_request(
            analysis_data=self.analysis_data,
            tracker=self.tracker,
            video_path=preview_video_path,
            tracking_objects=preview_tracking_objects,
            original_tracking_request={
                "tracking_objects": self.objects,
                "video_path": self.requested_video_path,
                "tracking_scope": "experiment_shared",
                "target_video_paths": (
                    [] if all_videos else [os.path.basename(path) for path in experiment_video_paths]
                ),
                "selected_video_paths": list(experiment_video_paths),
                "all_videos": bool(all_videos),
                "per_video_object_counts": object_count_map,
                "model_reuse_action": "train_fresh",
                "model_id": None,
                "force_retrack": self.force_retrack,
            },
        )
        if example_request is not None:
            return self.await_review(example_request, experiment_video_paths)
        result = _run_experiment_shared_tracking(
            tracker=self.tracker,
            analysis_data=self.analysis_data,
            video_paths=experiment_video_paths,
            tracking_objects=self.objects,
            per_video_object_counts=object_count_map,
            target_anchor_count=self.anchor_budget,
            review_anchors_before_tracking=self.review_anchors,
            reuse_saved_anchors=not self.force_retrack,
        )
        if not result.get("error") and not result.get("skipped"):
            clear_pending_action(self.analysis_data, "anchor_review")
        if result.get("anchor_review_required"):
            return self.await_review(
                result,
                experiment_video_paths,
                status_message="Experiment-shared anchor review required.",
                reply="Experiment-shared anchor review is ready. Please review the anchors in the popup before training starts.",
            )
        return self.finish_shared(result, experiment_video_paths, object_count_map)

    def apply_shared_model(
        self, experiment_video_paths: list[str], object_count_map: dict[str, int], requested_model_card: dict
    ) -> tuple[str, list[str]]:
        reusable_results, video_paths_to_run = self.completed_videos(
            experiment_video_paths, object_count_map, str(requested_model_card.get("id") or "")
        )
        result = _run_model_card_over_videos(
            tracker=self.tracker,
            analysis_data=self.analysis_data,
            video_paths=video_paths_to_run,
            tracking_objects=self.objects,
            per_video_object_counts=object_count_map,
            model_card=requested_model_card,
            tracking_mode="model_library_experiment_shared",
        )
        results_by_video = {
            **reusable_results,
            **result.get("results_by_video", {}),
        }
        result["results_by_video"] = results_by_video
        result["video_count"] = len(results_by_video)
        result["experiment_shared"] = len(results_by_video) > 1
        if not result.get("error") and any(not item.get("skipped") for item in results_by_video.values()):
            clear_pending_action(self.analysis_data, "anchor_review")
        _set_latest_tracking_summary(self.analysis_data, result)
        if not result.get("error"):
            _remember_successful_tracking_model_reuse(self.analysis_data, requested_model_card)
        for vname, video_result in results_by_video.items():
            if video_result.get("skipped"):
                self.queue["tracking_status"][vname] = "skipped"
                self.queue["tracking_results"][vname] = video_result
                if vname in self.videos:
                    self.videos[vname].update({"processed": False, "tracking_status": "skipped"})
                continue
            _remember_tracking_result(
                analysis_data=self.analysis_data,
                videos_map=self.videos,
                tracking_state=self.queue,
                video_name=vname,
                result=video_result,
            )
        self.queue["next_video"], self.queue["next_video_path"] = _advance_video_queue(
            self.videos, self.queue["tracking_status"], "processed"
        )
        if result.get("error"):
            raise ToolException(f"Saved-model tracking failed: {result['error']}")
        artifacts = [path for path in result.get("output_videos", []) if path and os.path.exists(path)]
        return (
            f"Saved-model tracking complete for {len(results_by_video)} video(s).\n\n"
            f"- **Model**: `{requested_model_card.get('id')}`\n"
            f"- **Mode**: model-only inference, no new grounding/training\n"
            f"- **Reused completed outputs**: {len(reusable_results)}\n"
            f"- **New inference outputs**: {len(result.get('results_by_video', {})) - len(reusable_results)}\n"
            f"- **Videos tracked**: {', '.join(name for name, item in results_by_video.items() if not item.get('skipped')) or 'none'}",
            artifacts,
        )

    def finish_shared(
        self, result: dict, experiment_video_paths: list[str], object_count_map: dict[str, int]
    ) -> tuple[str, list[str]]:
        if result.get("error"):
            _set_latest_tracking_summary(self.analysis_data, result)
            for path in experiment_video_paths:
                vname = os.path.basename(path)
                video_result = (result.get("results_by_video") or {}).get(vname)
                if not isinstance(video_result, dict):
                    # Preserve successful checkpoints if a later stage failed.
                    if self.queue["tracking_status"].get(vname) == "completed":
                        continue
                    video_result = {"error": result["error"], "video_path": path}
                _remember_tracking_result(
                    analysis_data=self.analysis_data,
                    videos_map=self.videos,
                    tracking_state=self.queue,
                    video_name=vname,
                    result=video_result,
                )
            raise ToolException(f"Experiment-shared tracking failed: {result['error']}")

        results_by_video = result.get("results_by_video", {})
        model_card = _register_tracking_model_card(
            result,
            self.objects,
            self.analysis_data,
            scope="experiment_shared",
        )
        if model_card:
            result["model_library_card"] = {
                "id": model_card.get("id"),
                "bundle_dir": model_card.get("bundle_dir"),
            }
        _set_latest_tracking_summary(self.analysis_data, result)
        for vname, video_result in results_by_video.items():
            if not video_result.get("skipped") and vname not in self.queue["processed_videos"]:
                self.queue["processed_videos"].append(vname)
            video_status = _tracking_result_status(video_result)
            self.queue["tracking_status"][vname] = video_status
            self.queue["tracking_results"][vname] = video_result
            _accept_latest_tracking_result(self.analysis_data, video_result)
            if vname in self.videos:
                self.videos[vname].update(
                    {
                        "processed": not bool(video_result.get("skipped")),
                        "tracking_status": video_status,
                    }
                )
        self.queue["next_video"], self.queue["next_video_path"] = _advance_video_queue(
            self.videos, self.queue["tracking_status"], "processed"
        )
        artifacts = [path for path in result.get("output_videos", []) if path and os.path.exists(path)]
        fine_tune_line = ""
        fine_tuned_from = result.get("fine_tune_from_model_id") or self.analysis_data.get(
            "_tracking_fine_tune_from_model_id"
        )
        if fine_tuned_from:
            fine_tune_line = f"- **Fine-tuned from**: `{fine_tuned_from}`\n"
        model_reuse_line = _tracking_model_reuse_response_line(self.analysis_data)
        incomplete = tracking_result_is_incomplete(result)
        completion_heading = (
            f"Experiment-shared tracking finished with incomplete results "
            f"for {len(results_by_video)} video(s).\n\n"
            if incomplete
            else f"Experiment-shared tracking complete for {len(results_by_video)} video(s).\n\n"
        )
        return (
            completion_heading
            + f"- **Shared anchor budget**: {self.anchor_budget} total frame(s) across the selected videos\n"
            f"- **Object counts**: "
            f"{', '.join(f'{os.path.basename(path)}={object_count_map[str(path)]}' for path in experiment_video_paths)}\n"
            f"- **Mode**: one shared BehaveAgent model, separate per-video linker/output\n"
            f"{_tracking_completion_response_line(result)}"
            f"{model_reuse_line}"
            f"{fine_tune_line}"
            f"- **Videos tracked**: {', '.join(name for name, item in results_by_video.items() if not item.get('skipped')) or 'none'}\n"
            f"- **Videos skipped**: {', '.join(name for name, item in results_by_video.items() if item.get('skipped')) or 'none'}",
            artifacts,
        )

    def single(self, per_video_object_counts: dict[str, int] | None) -> tuple[str, list[str]]:
        """Use an explicitly selected video or the experiment's active video."""
        video_path = (
            _get_preferred_video_path(self.analysis_data)
            if self.requested_video_path is None
            else _resolve_video_reference(self.analysis_data, self.requested_video_path)
        )
        if not video_path:
            raise ToolException("Please upload a video first.")
        _remember_video_path(self.analysis_data, video_path, tracking_target=True)
        video_name = os.path.basename(video_path)
        tracking_model_request = {
            "tracking_objects": self.objects,
            "video_path": video_path,
            "tracking_scope": "single_video",
            "target_video_paths": [],
            "selected_video_paths": [video_path],
            "all_videos": False,
            "per_video_object_counts": None,
        }
        if self.reuse_completed:
            reusable = _completed_tracking_result_for_request(
                self.analysis_data,
                video_path=video_path,
                tracking_objects=self.objects,
                model_id=self.selected_model_id,
            )
            if reusable is not None:
                _remember_tracking_result(
                    analysis_data=self.analysis_data,
                    videos_map=self.videos,
                    tracking_state=self.queue,
                    video_name=video_name,
                    result=reusable,
                )
                _set_latest_tracking_summary(self.analysis_data, reusable)
                nxt_name, nxt_path = _advance_video_queue(
                    self.videos, self.queue["tracking_status"], "processed"
                )
                self.queue["next_video"] = nxt_name
                self.queue["next_video_path"] = nxt_path
                return (
                    f"Reused completed tracking for `{video_name}`; no inference or training was run.",
                    [],
                )

        requested_model_card, prompt = self.choose_model(video_path, self.objects, tracking_model_request)
        if prompt is not None:
            return prompt
        if requested_model_card:
            return self.apply_single_model(video_path, requested_model_card)

        every_n = _every_n_from_anchor_count(video_path, self.anchor_budget)
        tracking_diagnostic(
            f"[tracking] temporal coverage and visual diversity: target_anchor_count={self.anchor_budget} "
            f"for {video_name}"
        )
        example_request = _maybe_build_paintpoint_manual_example_request(
            analysis_data=self.analysis_data,
            tracker=self.tracker,
            video_path=video_path,
            tracking_objects=self.objects,
            original_tracking_request={
                "tracking_objects": self.objects,
                "video_path": self.requested_video_path or video_path,
                "tracking_scope": "single_video",
                "per_video_object_counts": per_video_object_counts,
                "model_reuse_action": "train_fresh",
                "model_id": None,
                "force_retrack": self.force_retrack,
            },
        )
        if example_request is not None:
            return self.await_review(example_request, [video_path])
        _emit_tracking_ui_event(
            "initial_grounding",
            mode="single_video",
            video=video_name,
            current_video=video_name,
            video_count=1,
            anchor_budget=int(self.anchor_budget),
            refinement_enabled=bool(self.analysis_data.get("iterative_refinement_enabled", False)),
            refinement_rounds=int(self.analysis_data.get("iterative_refinement_rounds", 0) or 0),
            skippable=False,
        )
        result = _run_structured_tracking(
            tracker=self.tracker,
            analysis_data=self.analysis_data,
            video_path=video_path,
            tracking_objects=self.objects,
            every_n=every_n,
            target_anchor_count=self.anchor_budget,
            review_anchors_before_tracking=self.review_anchors,
            reuse_saved_anchors=not self.force_retrack,
        )
        return self.finish_single(video_path, result)

    def apply_single_model(self, video_path: str, requested_model_card: dict) -> tuple[str, list[str]]:
        video_name = os.path.basename(video_path)
        result = _run_tracking_from_model_card(
            tracker=self.tracker,
            analysis_data=self.analysis_data,
            video_path=video_path,
            tracking_objects=self.objects,
            model_card=requested_model_card,
            tracking_mode="model_library_behaveagent_pose",
        )
        if result.get("skipped"):
            self.queue["tracking_status"][video_name] = "skipped"
            self.queue["tracking_results"][video_name] = result
            if video_name in self.videos:
                self.videos[video_name].update({"processed": False, "tracking_status": "skipped"})
            return (f"Tracking inference skipped for `{video_name}`.", [])
        if result.get("error"):
            _set_latest_tracking_summary(self.analysis_data, result)
            self.queue["tracking_status"][video_name] = "error"
            self.queue["tracking_results"][video_name] = result
            if video_name in self.videos:
                self.videos[video_name].update({"processed": False, "tracking_status": "error"})
            raise ToolException(f"Saved-model tracking failed for `{video_name}`: {result['error']}")

        clear_pending_action(self.analysis_data, "anchor_review")
        _set_latest_tracking_summary(self.analysis_data, result)
        _remember_successful_tracking_model_reuse(self.analysis_data, requested_model_card)
        if video_name not in self.queue["processed_videos"]:
            self.queue["processed_videos"].append(video_name)
        self.queue["tracking_status"][video_name] = "completed"
        self.queue["tracking_results"][video_name] = result
        _accept_latest_tracking_result(self.analysis_data, result)
        nxt_name, nxt_path = _advance_video_queue(self.videos, self.queue["tracking_status"], "processed")
        self.queue["next_video"] = nxt_name
        self.queue["next_video_path"] = nxt_path
        if video_name in self.videos:
            self.videos[video_name].update({"processed": True, "tracking_status": "completed"})
        n_features = len(result.get("labels") or [])
        return (
            f"Saved-model tracking complete for `{video_name}`.\n\n"
            f"- **Model**: `{requested_model_card.get('id')}`\n"
            f"- **Features tracked**: {n_features}\n"
            f"- **Mode**: model-only inference, no new grounding/training",
            [result["output_video"]] if result.get("output_video") else [],
        )

    def finish_single(self, video_path: str, result: dict) -> tuple[str, list[str]]:
        video_name = os.path.basename(video_path)
        if result.get("skipped"):
            self.queue["tracking_status"][video_name] = "skipped"
            self.queue["tracking_results"][video_name] = result
            if video_name in self.videos:
                self.videos[video_name].update({"processed": False, "tracking_status": "skipped"})
            return (f"Tracking inference skipped for `{video_name}`.", [])
        if result.get("error"):
            _set_latest_tracking_summary(self.analysis_data, result)

            self.queue["tracking_status"][video_name] = "error"
            self.queue["tracking_results"][video_name] = result
            if video_name in self.videos:
                self.videos[video_name].update({"processed": False, "tracking_status": "error"})
            raise ToolException(f"Tracking failed for `{video_name}`: {result['error']}")

        clear_pending_action(self.analysis_data, "anchor_review")
        if result.get("anchor_review_required"):
            return self.await_review(
                result, [video_path], status_message="Sparse anchors collected and waiting for manual review."
            )

        model_card = _register_tracking_model_card(
            result,
            self.objects,
            self.analysis_data,
            scope="single_video",
        )
        if model_card:
            result["model_library_card"] = {
                "id": model_card.get("id"),
                "bundle_dir": model_card.get("bundle_dir"),
            }

        _set_latest_tracking_summary(self.analysis_data, result)

        video_name = os.path.basename(video_path)
        if video_name not in self.queue["processed_videos"]:
            self.queue["processed_videos"].append(video_name)
        tracking_status = _tracking_result_status(result)
        self.queue["tracking_status"][video_name] = tracking_status
        self.queue["tracking_results"][video_name] = result
        _accept_latest_tracking_result(self.analysis_data, result)

        nxt_name, nxt_path = _advance_video_queue(self.videos, self.queue["tracking_status"], "processed")
        self.queue["next_video"] = nxt_name
        self.queue["next_video_path"] = nxt_path

        if video_name in self.videos:
            self.videos[video_name].update({"processed": True, "tracking_status": tracking_status})

        n_features = len(result.get("labels", []))
        tracking_mode = result.get("tracking_mode", "standard_point_tracking")
        tracking_mode_line = (
            "- **Mode**: ROI-guided object tracking via NeuroSAM masks\n"
            if tracking_mode == "roi_object_tracking"
            else ""
        )
        metrics_line = (
            "- **Metrics**: speed, acceleration, distances, displacement, centroids, bounding box"
            f"{', angular velocity' if n_features >= 3 else ''}\n"
        )
        fine_tune_line = ""
        fine_tuned_from = result.get("fine_tune_from_model_id") or self.analysis_data.get(
            "_tracking_fine_tune_from_model_id"
        )
        if fine_tuned_from:
            fine_tune_line = f"- **Fine-tuned from**: `{fine_tuned_from}`\n"
        rendered_overlay = result.get("output_video")
        if rendered_overlay:
            overlay_line = f"- **Rendered overlay video**: `{rendered_overlay}`\n"
        else:
            overlay_source = result.get("overlay_source") or {}
            overlay_coord = overlay_source.get("path") or _tracking_coordinate_file(result)
            overlay_line = (
                "- **Tracking overlay**: available in the GUI from saved coordinates"
                f"{f' (`{overlay_coord}`)' if overlay_coord else ''}\n"
            )
        incomplete = tracking_result_is_incomplete(result)
        completion_heading = (
            f"Tracking finished with incomplete multi-object results for `{video_name}`.\n\n"
            if incomplete
            else f"Tracking complete for `{video_name}`.\n\n"
        )
        response = (
            completion_heading + f"- **Resolved video**: `{video_path}`\n"
            f"{tracking_mode_line}"
            f"{_tracking_completion_response_line(result)}"
            f"{_tracking_model_reuse_response_line(self.analysis_data)}"
            f"{fine_tune_line}"
            f"- **Features tracked**: {n_features} across {result.get('total_frames', 0)} frames\n"
            f"{overlay_line}"
            f"{metrics_line}"
            f"- **Metadata**: `{result.get('metadata_path')}`\n"
        )
        if nxt_name:
            response += f"\nNext unprocessed video: `{nxt_name}`"
        else:
            response += "\nAll videos tracked."

        artifacts = []
        out_video = result.get("output_video")
        if out_video and os.path.exists(out_video):
            artifacts.append(out_video)
        return (response, artifacts)


@tool("tracking_and_pose_estimation", response_format="content_and_artifact")
def track_behavior_features(
    state: Annotated[Dict, InjectedState],
    tracking_objects: Optional[List[TrackingObjectSpec]] = None,
    video_path: Optional[str] = None,
    tracking_scope: Optional[str] = None,
    target_video_paths: Optional[List[str]] = None,
    all_videos: bool = False,
    per_video_object_counts: Optional[Dict[str, int]] = None,
    model_reuse_action: Optional[str] = None,
    model_id: Optional[str] = None,
    force_retrack: bool = False,
) -> tuple[str, list[str]]:
    """Track keypoints for physical instances in video.

    For a new request, pass `tracking_objects`: one dict per instance with
    `name`, stable visual `phrase`, and non-empty `keypoints`
    (`{"name": "<slug>", "description": "Point to the <thing>"}`). When
    multiple landmarks are visually interchangeable and lack reliable semantic
    identity, give them neutral slot names and the same `unordered_group` string,
    for example `ear_a` and `ear_b` with `unordered_group="ears"`. Each declared
    group needs at least two distinct keypoints; its members are grounded jointly
    as distinct structures and trained with permutation-invariant assignment. For
    PaintPoint/manual-example generic points, use stable names/descriptions such
    as `point1`, `point2`, ...; the manual dots define their visual meaning.
    To continue a saved-model preview/approval, pass only the approved
    `model_reuse_action` and `model_id`; the exact previewed objects and video
    selection are restored from the pending request.

    Rules: two animals/objects means two entries, not count=2; ask if keypoints
    are missing for normal text-guided tracking. For PaintPoint/manual-example
    runs where the user wants generic points, use stable names like `point1`,
    `point2`, ... and let the reviewed dots define them. Use `single_video` or
    `experiment_shared`; for shared tracking with multiple identical targets,
    pass `per_video_object_counts`.
    Identical-looking instances of ANY kind (animals, objects, vehicles, ...)
    MUST share ONE short visual `phrase` (e.g. both `the mouse`, both `the red
    block`) across their entries — never give them distinct or positional phrases
    (`one of the two mice`, `the other object`), which make grounding seed both
    on the same instance so the masks won't separate. Use distinct phrases only
    when instances genuinely look different.

    Use `video_path` only when targeting a specific video. For
    `experiment_shared`, pass the exact `target_video_paths`; use
    `all_videos=True` only when the user explicitly requested every video in
    the experiment. `per_video_object_counts` never selects videos. For saved models,
    default to `suggest` so compatible saved models are checked before fresh
    training. In normal chat, wait for a later user message before using
    `use_previewed`, `use_existing`, `fine_tune_previewed`,
    `fine_tune_existing`, or `train_fresh`. The agent may choose autonomously
    only for an explicit automatic-analysis request or active Discovery Mode.
    Saved-model previews are independent, identity-free frame predictions. If
    visually inspecting one, use `qa_tracking_model_preview` and judge only
    per-frame instance coverage and semantic keypoint placement. Temporal
    identity and identity swaps are assessable only after full-video inference.

    Saves coordinate/metadata artifacts for loaders and viewer overlays.
    Matching completed outputs are reused by default. Set `force_retrack=True`
    only when the user explicitly requests replacement/recomputation. It also
    permits replacing a pending anchor review and bypasses saved-anchor reuse.
    """
    try:
        # ToolNode copies its call envelope; keep the canonical analysis dict
        # so checkpoints also survive an error ToolMessage or cancellation.
        analysis_data = state.setdefault("analysis_data", {})
        ensure_pending_actions(analysis_data)
        pending_review = get_pending_action(analysis_data, "anchor_review")
        if (
            isinstance(pending_review, dict)
            and bool(pending_review.get("anchor_review_required"))
            and not force_retrack
        ):
            set_pending_action(analysis_data, "anchor_review", pending_review)
            state["analysis_data"] = analysis_data
            return (
                pending_review.get(
                    "message",
                    "Anchor review is waiting for manual confirmation before tracking can continue.",
                )
                + "\n\nNo new grounding or training ran.",
                [],
            )
        if not force_retrack:
            clear_pending_action(analysis_data, "anchor_review")
        requested_video_path = video_path
        reuse_action, selected_model_id, model_reuse_error = _resolve_tracking_model_reuse_request(
            model_reuse_action=model_reuse_action,
            model_id=model_id,
        )
        if model_reuse_error:
            raise ToolException(model_reuse_error)
        if selected_model_id is None and reuse_action in _MODEL_LIBRARY_MODEL_ACTIONS:
            selected_model_id = _approved_pending_tracking_model_id(
                analysis_data,
                reuse_action,
                state.get("messages", []) if isinstance(state, dict) else [],
            )
        if reuse_action != "suggest" and not _pending_model_action_authorized(
            analysis_data=analysis_data,
            state=state,
            reuse_action=reuse_action,
            model_id=selected_model_id,
        ):
            return (
                "I am still waiting for your saved-model decision. Choose a model, request fine-tuning, "
                "or explicitly confirm `train fresh` before grounding or training begins.",
                [],
            )

        pending_tracking_request = _pending_tracking_model_request(
            analysis_data,
            reuse_action=reuse_action,
            model_id=selected_model_id,
        )
        pending_scope = str((pending_tracking_request or {}).get("tracking_scope") or "").strip().lower()
        provided_scope = normalize_tracking_scope(tracking_scope)
        if (
            pending_tracking_request
            and not target_video_paths
            and not all_videos
            and not video_path
            and (not provided_scope or provided_scope == pending_scope)
        ):
            tracking_objects = pending_tracking_request.get("tracking_objects") or tracking_objects
            tracking_scope = pending_tracking_request.get("tracking_scope") or tracking_scope
            target_video_paths = pending_tracking_request.get("target_video_paths") or None
            all_videos = bool(pending_tracking_request.get("all_videos", False))
            per_video_object_counts = (
                pending_tracking_request.get("per_video_object_counts") or per_video_object_counts
            )
            if tracking_scope == "single_video" and not video_path:
                video_path = pending_tracking_request.get("video_path") or video_path
                requested_video_path = video_path

        if not tracking_objects and selected_model_id:
            tracking_objects = _tracking_objects_from_saved_model(analysis_data, selected_model_id)
        tracking_objects = validate_tracking_objects(tracking_objects)
        videos_map = _discover_videos(analysis_data)
        ts = _ensure_tracking_state(analysis_data)
        clear_pending_action(analysis_data, "tracking_training_required")
        for vname in videos_map:
            ts["tracking_status"].setdefault(vname, "pending")
        analysis_data.setdefault("long_term_memory_dir", _get_long_term_memory_dir(analysis_data))
        tracker = GroundingTracking(**tracker_options(analysis_data))
        tracking_diagnostic(f"[tracking] tracking_objects={tracking_objects}")
        state_store.memory(analysis_data)["tracking_objects"] = tracking_objects
        target_anchor_count = int(analysis_data.get("target_anchor_count", 80))
        review_anchors_before_tracking = bool(analysis_data.get("review_anchors_before_tracking", False))

        scope = normalize_tracking_scope(tracking_scope or analysis_data.get("tracking_scope"))
        if scope and scope not in {"experiment_shared", "single_video"}:
            raise ToolException(
                "`tracking_scope` must be `single_video` or `experiment_shared` when provided."
            )
        if not scope:
            scope = _infer_tracking_scope_from_user_text(_get_last_user_message(state)) or ""

        discovered_experiment_video_paths = _experiment_video_paths(analysis_data, videos_map)
        if not scope and (target_video_paths or all_videos):
            scope = "experiment_shared"
        if not scope and requested_video_path is None and len(discovered_experiment_video_paths) > 1:
            names = ", ".join(os.path.basename(path) for path in discovered_experiment_video_paths[:8])
            more = (
                ""
                if len(discovered_experiment_video_paths) <= 8
                else f", +{len(discovered_experiment_video_paths) - 8} more"
            )
            return (
                "This experiment contains multiple videos. Should I train a model only for the current video, "
                "or train one shared model for an explicit set of videos?\n\n"
                f"- Videos found: {len(discovered_experiment_video_paths)} ({names}{more})\n"
                f"- Current anchor budget: {target_anchor_count} total frame(s)\n\n"
                "Reply with `single video`, or `experiment shared model` plus the exact video names "
                "(or explicitly `all videos`).",
                [],
            )
        if not scope:
            scope = "single_video"

        run = _TrackingRun(
            state=state,
            tracker=tracker,
            videos=videos_map,
            queue=ts,
            objects=tracking_objects,
            anchor_budget=target_anchor_count,
            review_anchors=review_anchors_before_tracking,
            requested_video_path=requested_video_path,
            selected_model_id=selected_model_id,
            reuse_action=reuse_action,
            force_retrack=force_retrack,
        )
        if scope == "experiment_shared":
            return run.shared(
                discovered_experiment_video_paths, target_video_paths, all_videos, per_video_object_counts
            )
        if target_video_paths or all_videos:
            raise ToolException(
                "`target_video_paths` and `all_videos` are only valid with `tracking_scope='experiment_shared'`."
            )
        return run.single(per_video_object_counts)

    except (ToolException, ExecutionCancelled):
        raise
    except Exception as e:
        logger.exception("Tracking and pose estimation failed.")
        raise ToolException(f"Tracking and pose estimation failed: {e}") from e


# Return tool errors without discarding the tracking checkpoint.
track_behavior_features.handle_tool_error = True


@tool
def process_video_upload(
    state: Annotated[Dict, InjectedState],
    video_data: str = None,
) -> str:
    """Process an uploaded video file and extract its metadata (resolution, FPS, duration).

    Args:
        video_data: Path to video file or base64-encoded video data.
    """
    try:
        if not video_data:
            import re

            for msg in reversed(state.get("messages", [])):
                content = getattr(msg, "content", "")
                if isinstance(content, str):
                    matches = re.findall(
                        r"(?:path|video|file):\s*([^\s]+\.(?:mp4|avi|mov))", content, re.IGNORECASE
                    )
                    if matches:
                        video_data = matches[0]
                        break
        if not video_data:
            raise ToolException("No video path provided.")

        analysis_data = state.get("analysis_data", {})
        import cv2

        from core.video_io import video_capture

        with uploaded_video_path(analysis_data, video_data) as video_path:
            with video_capture(video_path) as cap:
                if not cap.isOpened():
                    raise ToolException(f"Failed to open video: {video_path}")
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                duration = frame_count / fps if fps > 0 else 0

            video_name = os.path.basename(video_path)
            if not isinstance(analysis_data.get("video_metadata"), dict):
                analysis_data["video_metadata"] = {}
            video_metadata = analysis_data["video_metadata"]
            if not isinstance(video_metadata.get("videos"), dict):
                video_metadata["videos"] = {}
            video_metadata.setdefault("timestamp", datetime.now().isoformat())
            video_metadata.setdefault("videos_folder", os.path.dirname(video_path))
            video_metadata["videos"][video_name] = {
                "filename": video_name,
                "path": video_path,
                "width": width,
                "height": height,
                "fps": fps,
                "frame_count": frame_count,
                "duration": duration,
                "processed": False,
                "tracking_status": "pending",
            }
            video_metadata["total_videos"] = len(video_metadata["videos"])
            _remember_video_path(analysis_data, video_path)

            ts = _ensure_tracking_state(analysis_data)
            ts["tracking_status"].setdefault(video_name, "pending")
            state["analysis_data"] = analysis_data

        return (
            f"Video loaded: **{video_name}**\n\n"
            f"- Resolution: {width}x{height}\n"
            f"- FPS: {fps:.2f}\n"
            f"- Duration: {duration:.2f}s ({frame_count} frames)\n\n"
            f"Ready for analysis."
        )
    except Exception as e:
        return f"Error processing video: {e}\n\n```\n{traceback.format_exc()}\n```"


@tool(response_format="content_and_artifact")
def focus_or_trim_video_segment(
    state: Annotated[Dict, InjectedState],
    first_n_frames: Optional[int] = None,
    last_n_frames: Optional[int] = None,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    x: Optional[int] = None,
    y: Optional[int] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    purpose: str = "focused analysis before downstream processing",
) -> Tuple[str, List[str]]:
    """Create a derived video clip by trimming and/or cropping the active video.

    The derived clip becomes the active video for all downstream tools.

    Pass exactly ONE trim mode:
      - first_n_frames: keep the first N frames ("use first 500 frames")
      - last_n_frames: keep the last N frames ("focus on last 40000 frames", "drop the first part")
      - start_frame + end_frame: keep frame range [start_frame, end_frame)
      - start_sec + end_sec: keep time range [start_sec, end_sec) seconds

    Optional crop: x, y, width, height. Crop alone (no trim) is also valid.
    """
    analysis_data = state.get("analysis_data", {})
    source_video = _get_preferred_video_path(analysis_data)
    if not source_video or not os.path.exists(source_video):
        return ("Error: No active video available.", [])

    trim_mode_count = sum(
        [
            first_n_frames is not None,
            last_n_frames is not None,
            (start_frame is not None or end_frame is not None),
            (start_sec is not None or end_sec is not None),
        ]
    )
    crop_fields = (x, y, width, height)
    crop_specified = None not in crop_fields
    if not crop_specified and any(value is not None for value in crop_fields):
        return ("Error: Provide all four crop parameters (x, y, width, height).", [])
    if trim_mode_count == 0 and not crop_specified:
        return (
            "Error: Provide one of: first_n_frames, last_n_frames, start_frame+end_frame, "
            "start_sec+end_sec, or crop parameters (x, y, width, height).",
            [],
        )
    if trim_mode_count > 1:
        return (
            "Error: Pass exactly ONE trim mode (first_n_frames, last_n_frames, start_frame+end_frame, "
            "or start_sec+end_sec).",
            [],
        )

    try:
        from pathlib import Path

        source_path = Path(source_video).expanduser().resolve()
        experiment_root = Path(analysis_data.get("experiment_root") or os.getcwd()).resolve()
        resolved, written = write_derived_clip(
            source_path,
            experiment_root / "videos",
            crop=crop_fields if crop_specified else None,
            first_n_frames=first_n_frames,
            last_n_frames=last_n_frames,
            start_frame=start_frame,
            end_frame=end_frame,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        analysis_data["source_video_path"] = str(source_path)
        _remember_video_path(analysis_data, resolved)
        state["analysis_data"] = analysis_data

        return (
            f"Created derived clip: `{resolved}`\n"
            f"- Frames written: {written}\n"
            f"- Active video updated for downstream analysis.",
            [resolved],
        )
    except Exception as e:
        return (f"Error: {e}", [])


@tool("NEUROSAM")
def segment_tracked_objects(
    state: Annotated[Dict, InjectedState],
    user_description: Optional[str] = None,
    video_path: Optional[str] = None,
    rerun: bool = False,
) -> str:
    """Segment an object in the video using NeuroSAM, guided by tracking points or a text description.

    Produces per-frame binary masks as `.h5d`, plus lightweight area/centroid/bbox arrays.
    Tracking data is used automatically if available; otherwise provide user_description
    (e.g., 'the mouse body', 'the black object') for de-novo VLM-guided seeding.

    If no user_description is given and no tracking data exists, the tool will ask for one.
    Pass `video_path` explicitly when segmenting a specific video in a multi-video experiment.
    Set `rerun=True` only when the user explicitly asks to redo segmentation for a completed video.
    """
    if not SEGMENTATION_LOCK.acquire(blocking=False):
        return "Segmentation already running. Wait for it to finish."

    try:
        analysis_data = state.get("analysis_data", {}).copy()
        videos_map = _discover_videos(analysis_data)
        seg_state = _ensure_segmentation_state(analysis_data)

        requested_video_path = video_path
        if requested_video_path:
            video_path = _resolve_video_reference(analysis_data, requested_video_path)
        else:
            video_path = _get_preferred_video_path(analysis_data)
        if not video_path:
            video_path = seg_state.get("next_video_path")

        if video_path:
            current_name = os.path.basename(video_path)
            if seg_state.get("segmentation_status", {}).get(current_name) == "completed" and not rerun:
                nxt, nxt_path = _advance_video_queue(
                    videos_map, seg_state.get("segmentation_status", {}), "segmented"
                )
                state["analysis_data"] = analysis_data
                next_hint = f" Next unsegmented video: `{nxt}`." if nxt and nxt_path else ""
                return f"`{current_name}` is already segmented.{next_hint} Pass an explicit `video_path` to segment a different video or ask to rerun this one."
        if not video_path:
            nxt, nxt_path = _advance_video_queue(
                videos_map, seg_state.get("segmentation_status", {}), "segmented"
            )
            if nxt_path:
                video_path = nxt_path
            else:
                state["analysis_data"] = analysis_data
                return "All videos are already segmented."
        if not video_path:
            raise ToolException("No video found. Please upload a video first.")

        if not user_description:
            return "What object should be segmented? (e.g., 'the mouse body', 'the black object')"

        # Use tracking points as seeds if available
        per_frame_points = None
        tracking_results = _tracking_result_for_video(analysis_data, video_path) or {}
        npy_path = _tracking_coordinate_file(tracking_results)
        if npy_path and os.path.exists(npy_path):
            coords = np.load(npy_path)
            if coords.ndim == 2 and coords.shape[1] >= 2:
                per_frame_points = coords[:, :2]

        segmenter = _video_segmenter_from_analysis(analysis_data)
        masks_base_dir = os.path.join(_get_long_term_memory_dir(analysis_data), "masks")
        mask_output_dir = os.path.join(masks_base_dir, os.path.splitext(os.path.basename(video_path))[0])

        seg_output = segmenter.segment_video(
            video_path,
            per_frame_points=per_frame_points,
            user_description=user_description,
            mask_output_dir=mask_output_dir,
            roi_render_mode=analysis_data.get("roi_video_render_mode", "masked_white"),
        )
        seg_output = _localize_segmentation_artifacts(seg_output, analysis_data, video_path)
        video_name = os.path.basename(video_path)
        seg_output.setdefault("video_name", video_name)
        seg_output.setdefault("video_path", video_path)
        seg_output.setdefault("representation", "dense_temporal_mask_track")
        seg_output.setdefault("created_by", "NEUROSAM")
        seg_state["segmentation_results"][video_name] = seg_output
        # Keep the historical latest-result view for older GUI sessions.  The
        # per-video map above is authoritative and prevents earlier mask tracks
        # from disappearing when another video is segmented.
        state_store.memory(analysis_data)["segmentation_results"] = seg_output
        _record_segmentation_derived_artifacts(
            analysis_data,
            source_video_path=video_path,
            seg_output=seg_output,
        )

        seg_state["current_video"] = video_name
        seg_state["segmentation_status"][video_name] = "completed" if seg_output.get("success") else "failed"
        if video_name not in seg_state.get("processed_videos", []):
            seg_state["processed_videos"].append(video_name)
        if video_name in videos_map:
            videos_map[video_name]["segmented"] = bool(seg_output.get("success"))

        nxt, nxt_path = _advance_video_queue(videos_map, seg_state["segmentation_status"], "segmented")
        seg_state["next_video"] = nxt
        seg_state["next_video_path"] = nxt_path

        if seg_output.get("success"):
            _create_mask_metadata(seg_output, video_path, masks_base_dir=masks_base_dir)

        state["analysis_data"] = analysis_data

        mask_info = ""
        if seg_output.get("success") and seg_output.get("mask_data"):
            mask_info = (
                f"\n**Mask data**: areas, centroids, bboxes, full masks\n"
                f"**Location**: `{seg_output.get('state_memory', {}).get('mask_data_path', 'unknown')}`"
            )
        roi_info = ""
        roi_data = seg_output.get("roi_data") or {}
        roi_videos = roi_data.get("videos") if isinstance(roi_data, dict) else None
        if isinstance(roi_videos, dict) and roi_videos:
            roi_info = (
                f"\n**ROI videos**: {len(roi_videos)} object-specific masked videos generated\n"
                f"**ROI transforms**: `{roi_data.get('transforms', 'unknown')}`"
            )

        checklist = "\n".join(
            f"{'[x]' if seg_state['segmentation_status'].get(v) == 'completed' else '[ ]'} {v}"
            for v in sorted(videos_map.keys())
        )

        return (
            f"Segmentation complete for `{video_name}`.\n\n"
            f"- Frames processed: {seg_output.get('frames_processed', 'N/A')}\n"
            f"{mask_info}"
            f"{roi_info}\n\n"
            f"**Queue**:\n{checklist}"
        )
    except Exception as e:
        return f"Segmentation failed: {e}"
    finally:
        try:
            SEGMENTATION_LOCK.release()
        except Exception:
            pass


@tool
def pointing_tool(
    state: Annotated[Dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    image_path: Optional[str] = None,
    targets: Optional[List[str | Dict[str, str]]] = None,
    segmentation_target: Optional[str | Dict[str, str]] = None,
    segmentation_targets: Optional[List[str | Dict[str, str]]] = None,
    frame_index: int = 0,
    frame_indices: Optional[List[int]] = None,
    video_paths: Optional[List[str]] = None,
    qa_mode: Literal["auto", "points", "masks", "both"] = "auto",
    video_path: Optional[str] = None,
) -> Command:
    """Locate named points (and optionally segment regions) on a static image or extracted video frame.

    One image or video: `image_path` (`video_path` is accepted as an alias). Many videos: `video_paths`.

    Use this to estimate/localize/return the x/y PIXEL coordinates of named targets:
    anatomical keypoints (nose, ears, body center, tail base, paws), chamber corners,
    arena boundaries, plot landmarks, scale markers — on one frame or a small set of
    specific/sampled frames (a named frame, or up to ~20 frames).

    - Pass named parts as `targets=[...]`. Prefer
      `{"name": "stable_id", "description": "literal visible phrase"}` when the
      scientific role/ID differs from how the target looks. Legacy strings remain valid.
      This is the ONLY tool that returns coordinates;
      do not hand coordinate requests to `visual_inspect_tool`, which only describes frames.
    - Do NOT use for dense per-frame tracking across a whole video — for keypoint
      trajectories over all frames use `tracking_and_pose_estimation`.
    - For video, always pass the original/source raw video path and the raw frame; never
      point or segment from rendered tracking/segmentation/overlay videos or QA overlay
      images unless the user explicitly asks to analyze that artifact.
    - Same targets on several frames: pass `frame_indices=[...]` in ONE call (batch mode
      saves full coordinates to an artifact and returns a compact summary). Batch mode does
      NOT segment — run multi-frame pointing first, then segmentation separately.
    - Same static landmarks/masks across MANY videos of one identical setup: pass
      `video_paths=[...]` in ONE call instead of per-video calls (mutually exclusive with
      `image_path`; `frame_index` selects the same representative frame in every video).
      Videos are grounded concurrently, results are stored per video exactly as separate
      calls would store them, partial failures keep the successful videos, and manual
      review (when enabled) opens a single editor that pages between videos.
    - Segmenting more than one object/region: pass `segmentation_targets=[...]`, using
      the same `{name, description}` form to keep durable IDs separate from visual phrases.
      PaintPoint returns a linked full-target mask and point for each target through its
      hybrid pipeline. SeedVL and Molmo use their own grounded points to seed NeuroSAM,
      with other targets used as exclusions when available. Targets must be literal
      visible descriptions, not experimental roles such as `familiar` or `novel`. If a
      stable role label is required, include that same literal label in `targets`.
    - QA is output-aware: point-only calls inspect the clean point overlay; segmentation
      calls inspect only clean masks, even if matching `targets` were also provided for
      grounding. Set `qa_mode="both"` only when the user explicitly needs both coordinates
      and masks validated as outputs.
    - After it returns, call `visual_inspect_tool` exactly as directed by the returned
      typed QA plan, or warn the user if visual inspection is disabled.

    The grounding backend follows the current GUI setting (SEED-VL, Molmo, or PaintPoint).
    """
    try:
        qa_mode = str(qa_mode or "auto").strip().lower().replace("-", "_")
        if qa_mode not in {"auto", "points", "masks", "both"}:
            raise ToolException("qa_mode must be one of: auto, points, masks, both.")
        analysis_data = state.get("analysis_data", {}).copy()
        pending_pointing_review = get_pending_action(analysis_data, "pointing_review")
        if isinstance(pending_pointing_review, dict) and bool(
            pending_pointing_review.get("pointing_review_required")
        ):
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=pending_pointing_review.get(
                                "message",
                                "Pointing results are waiting for manual review before "
                                "new pointing runs can start.",
                            ),
                            tool_call_id=tool_call_id,
                            name="pointing_tool",
                        )
                    ]
                }
            )
        if video_path and not image_path and video_paths is None:
            image_path = video_path
        if video_paths is not None:
            if not isinstance(video_paths, list) or not [
                path for path in video_paths if str(path or "").strip()
            ]:
                raise ToolException("video_paths must be a non-empty list of video paths.")
            if image_path:
                raise ToolException(
                    "Pass either `image_path` (one image/video) or `video_paths` (many videos), not both."
                )
            if frame_indices is not None:
                raise ToolException(
                    "`frame_indices` batches several frames of ONE video; with "
                    "`video_paths` pass a single `frame_index` used for every video."
                )
        elif not str(image_path or "").strip():
            raise ToolException("Provide `image_path` (one image/video) or `video_paths` (many videos).")
        backend = analysis_data.get("grounding_backend", "gemini")
        pointing = PointingTool(
            grounding_backend=backend,
            use_superresolution_for_grounding=analysis_data.get("use_superresolution_for_grounding", False),
            grounding_superresolution_scale=analysis_data.get("grounding_superresolution_scale", 4),
        )
        if video_paths is not None:
            outcome = pointing.run_videos(
                analysis_data=analysis_data,
                video_paths=video_paths,
                targets=targets,
                segmentation_target=segmentation_target,
                segmentation_targets=segmentation_targets,
                frame_index=frame_index,
            )
            return multi_video_pointing_command(
                state=state,
                tool_call_id=tool_call_id,
                analysis_data=analysis_data,
                outcome=outcome,
                backend=backend,
                video_paths=video_paths,
                targets=targets,
                segmentation_target=segmentation_target,
                segmentation_targets=segmentation_targets,
                frame_index=frame_index,
                qa_mode=qa_mode,
            )
        result = pointing.run(
            analysis_data=analysis_data,
            image_path=image_path,
            targets=targets,
            segmentation_target=segmentation_target,
            segmentation_targets=segmentation_targets,
            frame_index=frame_index,
            frame_indices=frame_indices,
        )
        if result.get("batch"):
            return batch_pointing_command(
                state=state,
                tool_call_id=tool_call_id,
                analysis_data=analysis_data,
                result=result,
                backend=backend,
                image_path=image_path,
                targets=targets,
                qa_mode=qa_mode,
            )
        return single_pointing_command(
            state=state,
            tool_call_id=tool_call_id,
            analysis_data=analysis_data,
            result=result,
            backend=backend,
            image_path=image_path,
            targets=targets,
            qa_mode=qa_mode,
            frame_index=frame_index,
            segmentation_target=segmentation_target,
            segmentation_targets=segmentation_targets,
        )
    except Exception as e:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"Pointing failed: {e}",
                        tool_call_id=tool_call_id,
                        name="pointing_tool",
                        status="error",
                    )
                ]
            }
        )


@tool
def browse_mask_data(
    state: Annotated[Dict, InjectedState],
    video_name: Optional[str] = None,
) -> str:
    """Browse available segmentation mask data in long_term_memory/masks/.

    Without arguments, lists all videos with mask data. With video_name, shows
    detailed file info and shapes. Use this to discover what mask data exists.
    """
    try:
        masks_dir = os.path.join(_get_long_term_memory_dir(state.get("analysis_data", {})), "masks")
        if not os.path.exists(masks_dir):
            return "No mask data found. Run segmentation first."

        video_dirs = [d for d in os.listdir(masks_dir) if os.path.isdir(os.path.join(masks_dir, d))]
        if not video_dirs:
            return "No mask directories found. Run segmentation first."

        if video_name:
            if video_name not in video_dirs:
                try:
                    video_name = match_video_reference(video_name, video_dirs)
                except (FileNotFoundError, ValueError) as exc:
                    return f"Video '{video_name}' not found ({exc}). Available: {', '.join(video_dirs)}"
            vdir = os.path.join(masks_dir, video_name)
            mask_files = [
                f
                for f in os.listdir(vdir)
                if f.endswith(".h5d")
                or f
                in {
                    "segmentation_areas.npy",
                    "segmentation_centroids.npy",
                    "segmentation_bboxes.npy",
                }
            ]
            file_info = []
            for f in sorted(mask_files):
                fp = os.path.join(vdir, f)
                size_mb = os.path.getsize(fp) / (1024 * 1024)
                try:
                    desc = describe_array_file(fp)
                    if "shape" in desc:
                        shape = str(tuple(desc["shape"]))
                    elif "datasets" in desc:
                        shape = ", ".join(
                            f"{name}: {tuple(info.get('shape', []))} {info.get('dtype', '')}"
                            for name, info in desc["datasets"].items()
                        )
                    elif "files" in desc:
                        shape = ", ".join(
                            f"{name}: {tuple(info.get('shape', []))} {info.get('dtype', '')}"
                            for name, info in desc["files"].items()
                        )
                    else:
                        shape = "?"
                except Exception:
                    shape = "?"
                file_info.append(f"- **{f}**: {shape} ({size_mb:.1f} MB)")
            return (
                f"# Mask Data: {video_name}\n\n"
                f"Directory: `{os.path.join(masks_dir, video_name)}`\n\n" + "\n".join(file_info)
            )
        else:
            items = []
            for vd in video_dirs:
                files = os.listdir(os.path.join(masks_dir, vd))
                h5d_count = len([f for f in files if f.endswith(".h5d")])
                aux_count = len(
                    [
                        f
                        for f in files
                        if f
                        in {"segmentation_areas.npy", "segmentation_centroids.npy", "segmentation_bboxes.npy"}
                    ]
                )
                items.append(f"- **{vd}**: {h5d_count} H5D mask file(s), {aux_count} auxiliary array file(s)")
            return "# Available Mask Data\n\n" + "\n".join(items)

    except Exception as e:
        return f"Error browsing masks: {e}\n\n```\n{traceback.format_exc()}\n```"


interactive_tools = [
    video_search,
    focus_or_trim_video_segment,
    track_behavior_features,
    segment_tracked_objects,
    pointing_tool,
    process_video_upload,
    action_segmentation,
    paradigm_identification,
    list_available_features,
    browse_mask_data,
    google_scholar_search,
    read_experiment_file,
    visual_inspect_tool,
]
