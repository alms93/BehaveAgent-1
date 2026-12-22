"""Coordinate shared tracking models and refinement across reviewed videos."""

import os

import numpy as np

from core import state_store
from core.file_store import atomic_save_array
from core.tracking_progress import tracking_diagnostic
from tools.interactive.experiment_selection import (
    _allocate_experiment_refinement_counts,
)
from tools.interactive.grounding_tool import GroundingTracking
from tools.interactive.model_reuse import (
    _apply_finetune_warm_start_to_phase,
    _select_group_warm_starts,
)
from tools.interactive.saved_anchors import (
    _build_anchor_review_request,
    _group_anchor_phase,
    _slice_sparse_object_masks_file,
)
from tools.interactive.tracking_state import (
    _emit_tracking_ui_event,
    _iterative_refinement_config,
    _tracking_completed_video_payload,
)


def _load_phase_training_payload(phase: dict) -> dict:
    anchor_path = phase.get("anchor_coords_path")
    if not anchor_path or not os.path.exists(anchor_path):
        raise FileNotFoundError(f"Anchor coordinates not found: {anchor_path}")
    payload = {
        "video_path": phase["video_path"],
        "anchor_coords_array": np.load(anchor_path).astype(np.float32),
        "label_order": list(phase.get("label_order") or []),
        "n_instances": int(phase.get("n_instances", 1) or 1),
        "instance_size": int(phase.get("instance_size", 1) or 1),
        "hard_frame_indices": list(
            (phase.get("iterative_refinement_state") or {}).get("selected_frame_history", [])
        ),
    }
    if phase.get("object_boxes_array") is not None:
        payload["object_boxes_array"] = np.asarray(phase.get("object_boxes_array"), dtype=np.float32)
    elif phase.get("object_boxes_path") and os.path.exists(phase.get("object_boxes_path")):
        payload["object_boxes_array"] = np.load(phase.get("object_boxes_path")).astype(np.float32)
    return payload


def _reviewed_anchor_phase_from_entry(tracker: GroundingTracking, entry: dict) -> dict:
    bundle = tracker._load_anchor_review_bundle(entry.get("review_bundle_path"))
    reviewed_path = entry.get("reviewed_anchor_path") or bundle.get("anchor_coords_path")
    if not reviewed_path or not os.path.exists(reviewed_path):
        raise RuntimeError(f"Reviewed anchors not found: {reviewed_path}")
    reviewed = np.load(reviewed_path).astype(np.float32)
    out_path = os.path.join(
        bundle["video_dir"],
        f"{bundle['artifact_prefix']}_reviewed_sparse_anchors.npy",
    )
    atomic_save_array(out_path, reviewed)
    phase = dict(bundle)
    phase["anchor_coords"] = reviewed
    phase["anchor_coords_path"] = out_path
    phase.pop("review_bundle_path", None)
    phase.pop("needs_anchor_review", None)
    return phase


def _build_anchor_group_jobs(
    tracker: GroundingTracking,
    phase: dict,
    *,
    label_order: list[str],
    anchor_coords: np.ndarray,
    anchor_path: str,
    training_groups: list[dict],
    object_boxes: np.ndarray | None = None,
    masks_path: str | None = None,
    single_mode_label: str | None = None,
    single_instance_names: list[str] | None = None,
    fine_tune_analysis_data: dict | None = None,
    validate_object_box_range: bool = True,
) -> list[dict]:
    if len(training_groups) <= 1:
        group = training_groups[0] if training_groups else {}
        group_phase = dict(phase)
        if group:
            group_phase["permutation_invariant"] = bool(group.get("permutation_invariant", False))
            group_phase["n_instances"] = int(group.get("n_instances", 1))
            group_phase["instance_size"] = int(group.get("instance_size", 1))
            group_phase["unordered_keypoint_groups"] = list(
                group.get(
                    "unordered_keypoint_groups",
                    group_phase.get("unordered_keypoint_groups", []),
                )
                or []
            )
        if fine_tune_analysis_data is not None:
            _apply_finetune_warm_start_to_phase(group_phase, fine_tune_analysis_data, group_index=0)
        else:
            _select_group_warm_starts(group_phase, 0)
        return [
            {
                "index": 0,
                "mode_label": single_mode_label
                or (
                    "permutation-invariant"
                    if bool(group_phase.get("permutation_invariant", False))
                    else "fixed-channel"
                ),
                "instance_names": (
                    list(single_instance_names)
                    if single_instance_names is not None
                    else list(group.get("instance_names") or [])
                ),
                "label_count": len(label_order),
                "anchor_path": anchor_path,
                "phase": group_phase,
            }
        ]

    jobs: list[dict] = []
    for group_idx, group in enumerate(training_groups):
        col_start = int(group.get("col_start", 0))
        col_end = int(group.get("col_end", 0))
        box_start = int(group.get("box_start", 0))
        box_end = int(group.get("box_end", 0))
        group_labels = list(group.get("labels") or label_order[col_start // 2 : col_end // 2])
        group_coords = anchor_coords[:, col_start:col_end].astype(np.float32)
        group_output_ctx = tracker._resolve_video_output_context(
            phase["video_path"],
            [(lbl, lbl) for lbl in group_labels],
        )
        group_anchor_path = os.path.join(
            group_output_ctx["video_dir"],
            f"{group_output_ctx['artifact_prefix']}_sparse_anchors.npy",
        )
        atomic_save_array(group_anchor_path, group_coords)
        group_phase = _group_anchor_phase(
            phase,
            group,
            group_idx,
            output_context=group_output_ctx,
            labels=group_labels,
            anchors=group_coords,
            anchor_path=group_anchor_path,
        )
        box_range_valid = (
            0 <= box_start < box_end <= object_boxes.shape[1] if object_boxes is not None else False
        )
        if object_boxes is not None and (box_range_valid or not validate_object_box_range):
            group_boxes = object_boxes[:, box_start:box_end, :].astype(np.float32)
            group_boxes_path = os.path.join(
                group_output_ctx["video_dir"],
                f"{group_output_ctx['artifact_prefix']}_object_boxes.npy",
            )
            atomic_save_array(group_boxes_path, group_boxes)
            group_phase["object_boxes_array"] = group_boxes
            group_phase["object_boxes_path"] = group_boxes_path
        if masks_path:
            group_masks_path = _slice_sparse_object_masks_file(
                masks_path,
                os.path.join(
                    group_output_ctx["video_dir"], f"{group_output_ctx['artifact_prefix']}_object_masks.h5d"
                ),
                box_start,
                box_end,
            )
            if group_masks_path:
                group_phase["object_masks_path"] = group_masks_path
        if fine_tune_analysis_data is not None:
            _apply_finetune_warm_start_to_phase(group_phase, fine_tune_analysis_data, group_index=group_idx)
        jobs.append(
            {
                "index": group_idx,
                "mode_label": "permutation-invariant"
                if bool(group.get("permutation_invariant", False))
                else "fixed-channel",
                "instance_names": list(group.get("instance_names") or []),
                "label_count": len(group_labels),
                "anchor_path": group_anchor_path,
                "phase": group_phase,
            }
        )
    return jobs


def _group_jobs_from_anchor_phase(tracker: GroundingTracking, phase: dict) -> list[dict]:
    label_order = list(phase.get("label_order") or [])
    anchor_path = phase.get("anchor_coords_path")
    if not anchor_path or not os.path.exists(anchor_path):
        raise RuntimeError(f"Anchor coordinates not found: {anchor_path}")
    anchor_coords = np.load(anchor_path).astype(np.float32)
    training_groups = list(phase.get("training_groups") or [])
    object_boxes = None
    if phase.get("object_boxes_path") and os.path.exists(phase.get("object_boxes_path")):
        try:
            object_boxes = np.load(phase.get("object_boxes_path")).astype(np.float32)
        except Exception:
            object_boxes = None
    return _build_anchor_group_jobs(
        tracker,
        phase,
        label_order=label_order,
        anchor_coords=anchor_coords,
        anchor_path=anchor_path,
        training_groups=training_groups,
        object_boxes=object_boxes,
        masks_path=phase.get("object_masks_path"),
    )


def _phase_refinement_state(prepared_by_video: list[dict], fallback: dict | None) -> dict | None:
    for prepared in prepared_by_video:
        for job in prepared.get("group_jobs") or []:
            phase = job.get("phase") or {}
            state = phase.get("iterative_refinement_state")
            if isinstance(state, dict) and state:
                return dict(state)
    return dict(fallback) if fallback else None


def _run_experiment_shared_model_pass(
    *,
    tracker: GroundingTracking,
    prepared_by_video: list[dict],
    refinement_state: dict | None,
    detector_only: bool,
) -> tuple[list[dict], set[str], list[dict], str | None]:
    if not prepared_by_video:
        return [], set(), [], "No prepared videos were available for experiment-shared tracking."
    video_paths = [item["video_path"] for item in prepared_by_video]
    group_count = len(prepared_by_video[0].get("group_jobs", []))
    if group_count <= 0:
        return [], set(), [], "No training groups were prepared for experiment-shared tracking."
    if any(len(item.get("group_jobs", [])) != group_count for item in prepared_by_video):
        return [], set(), [], "Prepared videos produced inconsistent training group counts."

    prepared_groups_by_video: list[list[dict]] = [[] for _ in prepared_by_video]
    shared_training_diag: list[dict] = []
    skipped_videos: set[str] = set()
    for group_idx in range(group_count):
        group_phases = [dict(prepared["group_jobs"][group_idx]["phase"]) for prepared in prepared_by_video]
        training_source_idx = max(
            range(len(group_phases)),
            key=lambda idx: len(group_phases[idx].get("label_order") or []),
        )
        if refinement_state:
            for phase in group_phases:
                phase["iterative_refinement_state"] = dict(
                    phase.get("iterative_refinement_state") or refinement_state
                )
                phase["behaveagent_detector_only"] = bool(detector_only)
        else:
            for phase in group_phases:
                phase.pop("iterative_refinement_state", None)
                phase["behaveagent_detector_only"] = bool(detector_only)
        shared_training_sets = [_load_phase_training_payload(phase) for phase in group_phases]
        run_order = [training_source_idx] + [
            idx for idx in range(len(group_phases)) if idx != training_source_idx
        ]
        for video_idx in run_order:
            phase = group_phases[video_idx]
            job = prepared_by_video[video_idx]["group_jobs"][group_idx]
            video_name = os.path.basename(phase["video_path"])
            if video_name in skipped_videos:
                continue
            _emit_tracking_ui_event(
                "training" if detector_only else "inference",
                mode="experiment_shared",
                video=video_name,
                current_video=video_name,
                video_index=video_idx + 1,
                video_count=len(video_paths),
                group_index=group_idx + 1,
                group_count=group_count,
                detector_only=bool(detector_only),
                skippable=False,
            )
            tracking_diagnostic(
                f"[experiment shared] group {group_idx + 1}/{group_count} "
                f"{job.get('instance_names', [])}: "
                f"{'train shared model' if video_idx == training_source_idx else 'reuse shared model'} "
                f"for {os.path.basename(phase['video_path'])}"
            )
            prepared_item = tracker._continue_prepared_tracking(
                phase,
                reviewed_anchor_path=job.get("anchor_path"),
                shared_training_sets=shared_training_sets if video_idx == training_source_idx else None,
                reuse_trained_model=bool(video_idx != training_source_idx),
            )
            if prepared_item.get("skipped"):
                skipped_videos.add(video_name)
                _emit_tracking_ui_event(
                    "skipped",
                    mode="experiment_shared",
                    video=video_name,
                    current_video=video_name,
                    video_index=video_idx + 1,
                    video_count=len(video_paths),
                    skippable=False,
                )
                continue
            if prepared_item.get("error"):
                return (
                    [],
                    skipped_videos,
                    shared_training_diag,
                    (
                        f"{os.path.basename(phase['video_path'])} group {group_idx + 1}: "
                        f"{prepared_item['error']}"
                    ),
                )
            prepared_groups_by_video[video_idx].append(prepared_item)
        shared_training_diag.append(
            {
                "group_index": int(group_idx),
                "videos": [os.path.basename(p["video_path"]) for p in group_phases],
                "training_video": os.path.basename(group_phases[training_source_idx]["video_path"]),
                "labels": list(group_phases[training_source_idx].get("label_order", [])),
            }
        )

    merged_by_video: list[dict] = []
    for prepared, prepared_groups in zip(prepared_by_video, prepared_groups_by_video):
        video_path = prepared["video_path"]
        video_name = os.path.basename(video_path)
        if video_name in skipped_videos:
            continue
        if not prepared_groups:
            skipped_videos.add(video_name)
            continue
        if len(prepared_groups) == 1:
            merged_prepared = prepared_groups[0]
        else:
            merged_prepared = tracker._merge_prepared_tracking_groups(video_path, prepared_groups)
            if merged_prepared.get("error"):
                return (
                    [],
                    skipped_videos,
                    shared_training_diag,
                    f"{os.path.basename(video_path)}: {merged_prepared['error']}",
                )
        anchor_phase = prepared.get("anchor_phase") or {}
        if anchor_phase.get("training_groups"):
            merged_prepared["training_groups"] = anchor_phase["training_groups"]
            for key in ("object_boxes_path", "object_masks_path", "per_object_label_ranges"):
                if anchor_phase.get(key):
                    merged_prepared[key] = anchor_phase[key]
        if anchor_phase.get("tracking_objects"):
            merged_prepared["tracking_objects"] = anchor_phase.get("tracking_objects")
        if refinement_state:
            merged_prepared["iterative_refinement_state"] = dict(
                merged_prepared.get("iterative_refinement_state") or refinement_state
            )
            merged_prepared["behaveagent_detector_only"] = bool(detector_only)
        merged_by_video.append(merged_prepared)
    return merged_by_video, skipped_videos, shared_training_diag, None


def _experiment_shared_review_request(
    tracker: GroundingTracking,
    prepared_by_video: list[dict],
    target_anchor_count: int,
    anchor_summary: dict,
    tracking_objects: list[dict],
) -> dict:
    entries: list[dict] = []
    for prepared in prepared_by_video:
        phase = dict(prepared["anchor_phase"])
        phase["review_stage"] = "experiment_shared_initial"
        phase_tracking_objects = list(phase.get("tracking_objects") or tracking_objects)
        phase["tracking_objects"] = phase_tracking_objects
        phase["review_bundle_path"] = tracker._write_anchor_review_bundle(phase)
        video_path = phase["video_path"]
        entries.append(
            {
                "display_name": os.path.basename(video_path),
                "review_bundle_path": phase.get("review_bundle_path"),
                "video_path": video_path,
                "label_order": list(phase.get("label_order", [])),
                "sampled_frame_indices": [int(v) for v in phase.get("sampled_frame_indices", [])],
                "anchor_coords_path": phase.get("anchor_coords_path"),
                "object_boxes_path": phase.get("object_boxes_path"),
                "object_masks_path": phase.get("object_masks_path"),
                "n_instances": int(phase.get("n_instances", 1) or 1),
                "instance_size": int(phase.get("instance_size", 0) or 0),
                "color_map": phase.get("color_map", {}),
                "training_groups": phase.get("training_groups", []),
                "tracking_objects": phase_tracking_objects,
            }
        )
    request = _build_anchor_review_request(
        mode="experiment_shared",
        entries=entries,
        raw_video_path=entries[0].get("video_path") if entries else None,
        tracking_objects=tracking_objects,
    )
    request["message"] = (
        f"Experiment-shared tracking is ready for initial anchor review "
        f"({len(entries)} video(s), {int(target_anchor_count)} total anchor frame budget)."
    )
    request["target_anchor_count"] = int(target_anchor_count)
    request["anchor_summary"] = anchor_summary
    return request


def _tracking_objects_from_prepared_or_analysis(
    prepared_by_video: list[dict], analysis_data: dict
) -> list[dict]:
    for prepared in prepared_by_video:
        phase = prepared.get("anchor_phase") or {}
        tracking_objects = phase.get("tracking_objects")
        if isinstance(tracking_objects, list) and tracking_objects:
            return tracking_objects
    tracking_objects = state_store.cget(analysis_data, "tracking_objects")
    if isinstance(tracking_objects, list) and tracking_objects:
        return tracking_objects
    return []


# Single-video and experiment-wide tracking share the same round transitions.
_normalize_iterative_refinement_state = GroundingTracking._normalize_iterative_refinement_state


_active_iterative_refinement_stage = GroundingTracking._active_iterative_refinement_stage


_advance_iterative_refinement_state = GroundingTracking._advance_iterative_refinement_state


_iterative_refinement_detector_only_for_state = (
    GroundingTracking._iterative_refinement_detector_only_for_state
)


def _advance_refinement_phase_without_new_anchors(
    phase: dict, round_index: int, stage: str = "detector"
) -> dict:
    advanced = dict(phase)
    state = _advance_iterative_refinement_state(
        advanced.get("iterative_refinement_state") or {},
        stage,
        int(round_index),
    )
    advanced["iterative_refinement_state"] = state
    advanced["behaveagent_detector_only"] = _iterative_refinement_detector_only_for_state(state)
    advanced.pop("review_stage", None)
    advanced.pop("review_bundle_path", None)
    return advanced


def _prepared_from_anchor_phase(tracker: GroundingTracking, phase: dict) -> dict:
    return {
        "prepared_anchor_only": True,
        "video_path": phase["video_path"],
        "anchor_phase": phase,
        "group_jobs": _group_jobs_from_anchor_phase(tracker, phase),
        "sampled_frame_indices": [int(v) for v in phase.get("sampled_frame_indices", [])],
    }


def _write_experiment_shared_base_phase_bundle(
    tracker: GroundingTracking,
    prepared_data: dict,
    state: dict,
    round_index: int,
    stage: str,
) -> dict:
    phase = dict(prepared_data)
    phase["review_stage"] = "experiment_shared_refinement_base"
    phase["iterative_refinement_state"] = {
        **dict(state),
        "pending_round": int(round_index),
        "pending_stage": stage,
        "selection_stage": stage,
    }
    phase["anchor_coords"] = None
    phase["review_bundle_path"] = tracker._write_anchor_review_bundle(phase)
    return {
        "display_name": os.path.basename(phase.get("video_path", "video")),
        "video_path": phase.get("video_path"),
        "review_bundle_path": phase["review_bundle_path"],
    }


def _request_or_apply_experiment_shared_refinement(
    *,
    tracker: GroundingTracking,
    analysis_data: dict,
    prepared_by_video: list[dict],
    merged_prepared_by_video: list[dict],
    target_anchor_count: int,
    anchor_summary: dict,
    refinement_state: dict,
) -> dict | None:
    refinement_state = _normalize_iterative_refinement_state(refinement_state)
    max_rounds = max(0, min(3, int(refinement_state.get("max_rounds", 0) or 0)))
    stage = _active_iterative_refinement_stage(refinement_state)
    if max_rounds <= 0 or stage == "complete":
        return None

    round_index = int(refinement_state.get(f"completed_{stage}_rounds", 0) or 0) + 1
    total_budget = max(1, int(refinement_state.get("frames_per_round", 20) or 20))
    active = [item for item in merged_prepared_by_video if item.get("video_path")]
    counts = _allocate_experiment_refinement_counts([item["video_path"] for item in active], total_budget)
    tracking_objects = _tracking_objects_from_prepared_or_analysis(prepared_by_video, analysis_data)

    review_entries: list[dict] = []
    base_phase_bundles: list[dict] = []
    auto_prepared_by_video: list[dict] = []
    allocation: dict[str, int] = {}
    selected_any = False

    for prepared in active:
        video_path = prepared["video_path"]
        video_name = os.path.basename(video_path)
        budget = int(counts.get(video_path, 0))
        allocation[video_name] = budget
        video_state = _normalize_iterative_refinement_state(
            prepared.get("iterative_refinement_state") or refinement_state
        )
        video_state["max_rounds"] = max_rounds
        video_state["frames_per_round"] = total_budget
        video_state["review"] = bool(refinement_state.get("review", True))
        video_state["selection_stage"] = stage
        _emit_tracking_ui_event(
            "refinement",
            refinement_stage=stage,
            mode="experiment_shared",
            video=video_name,
            round=int(round_index),
            rounds=int(max_rounds),
            frame_budget=int(budget),
            global_frame_budget=int(total_budget),
            skippable=False,
        )

        prepared_for_selection = dict(prepared)
        prepared_for_selection["iterative_refinement_state"] = video_state
        frame_indices = (
            tracker._select_iterative_refinement_frames(prepared_for_selection, budget) if budget > 0 else []
        )
        if not frame_indices:
            phase = _advance_refinement_phase_without_new_anchors(prepared, round_index, stage)
            if not bool(video_state.get("review", True)):
                auto_prepared_by_video.append(_prepared_from_anchor_phase(tracker, phase))
            continue

        selected_any = True
        debug_info = tracker._write_iterative_refinement_debug_report(
            prepared_for_selection,
            frame_indices,
            round_index,
        )
        refine_anchor_path = tracker._ground_iterative_refinement_anchors(
            prepared_for_selection,
            frame_indices,
            round_index,
        )
        if not refine_anchor_path:
            phase = _advance_refinement_phase_without_new_anchors(prepared, round_index, stage)
            if not bool(video_state.get("review", True)):
                auto_prepared_by_video.append(_prepared_from_anchor_phase(tracker, phase))
            continue

        next_state = dict(video_state)
        next_state["pending_round"] = int(round_index)
        next_state["pending_stage"] = stage
        next_state["selection_stage"] = stage
        if debug_info:
            reports = dict(next_state.get("last_debug_reports") or {})
            reports[video_name] = debug_info
            next_state["last_debug_reports"] = reports
            next_state["last_debug_report"] = debug_info
        next_state["selected_frame_history"] = sorted(
            set(int(v) for v in next_state.get("selected_frame_history", []))
            | set(int(v) for v in frame_indices)
        )
        summary = anchor_summary.setdefault(video_name, {})
        summary.setdefault("refinement_rounds", []).append(
            {
                "round": int(round_index),
                "budget": int(budget),
                "selected_frame_indices": [int(v) for v in frame_indices],
            }
        )

        bundle_request = tracker._iterative_refinement_request(
            prepared_for_selection,
            refine_anchor_path,
            frame_indices,
            next_state,
        )
        entry = dict((bundle_request.get("entries") or [{}])[0])
        entry["display_name"] = f"{video_name} refinement round {round_index}"
        entry["tracking_objects"] = tracking_objects
        if bool(next_state.get("review", True)):
            review_entries.append(entry)
        else:
            bundle = tracker._load_anchor_review_bundle(entry["review_bundle_path"])
            phase, _ = tracker._merge_iterative_refinement_anchors(bundle, refine_anchor_path)
            auto_prepared_by_video.append(_prepared_from_anchor_phase(tracker, phase))

    if not selected_any:
        tracking_diagnostic(
            "[experiment shared] iterative refinement found no "
            f"{stage} hard frames across videos; advancing refinement stage"
        )
        final_prepared = []
        for prepared in active:
            phase = dict(prepared)
            phase = _advance_refinement_phase_without_new_anchors(phase, round_index, stage)
            final_prepared.append(_prepared_from_anchor_phase(tracker, phase))
        return _run_prepared_experiment_shared_tracking(
            tracker=tracker,
            analysis_data=analysis_data,
            prepared_by_video=final_prepared,
            target_anchor_count=target_anchor_count,
            anchor_summary=anchor_summary,
        )

    if review_entries:
        for prepared in active:
            base_phase_bundles.append(
                _write_experiment_shared_base_phase_bundle(
                    tracker,
                    prepared,
                    dict(prepared.get("iterative_refinement_state") or refinement_state),
                    round_index,
                    stage,
                )
            )
        request = _build_anchor_review_request(
            mode="experiment_shared_refinement",
            entries=review_entries,
            raw_video_path=review_entries[0].get("video_path") if review_entries else None,
            tracking_objects=tracking_objects,
        )
        request["message"] = (
            f"Experiment-shared refinement round {round_index} is ready for review "
            f"({sum(len(entry.get('sampled_frame_indices', [])) for entry in review_entries)} "
            f"hard frame(s) across {len(review_entries)} video(s); "
            f"{int(total_budget)} total frame budget)."
        )
        request["target_anchor_count"] = int(target_anchor_count)
        request["anchor_summary"] = anchor_summary
        request["refinement_round"] = int(round_index)
        request["refinement_frame_budget"] = int(total_budget)
        request["refinement_frame_allocation"] = allocation
        request["base_phase_bundles"] = base_phase_bundles
        return request

    return _run_prepared_experiment_shared_tracking(
        tracker=tracker,
        analysis_data=analysis_data,
        prepared_by_video=auto_prepared_by_video,
        target_anchor_count=target_anchor_count,
        anchor_summary=anchor_summary,
    )


def _run_prepared_experiment_shared_tracking(
    *,
    tracker: GroundingTracking,
    analysis_data: dict,
    prepared_by_video: list[dict],
    target_anchor_count: int,
    anchor_summary: dict,
) -> dict:
    if not prepared_by_video:
        return {"error": "No prepared videos were available for experiment-shared tracking."}
    video_paths = [item["video_path"] for item in prepared_by_video]
    group_count = len(prepared_by_video[0].get("group_jobs", []))
    if group_count <= 0:
        return {"error": "No training groups were prepared for experiment-shared tracking."}
    if any(len(item.get("group_jobs", [])) != group_count for item in prepared_by_video):
        return {"error": "Prepared videos produced inconsistent training group counts."}

    configured_refinement = _iterative_refinement_config(analysis_data)
    refinement_state = _normalize_iterative_refinement_state(
        _phase_refinement_state(prepared_by_video, configured_refinement)
    )
    max_rounds = max(0, min(3, int((refinement_state or {}).get("max_rounds", 0) or 0)))
    active_stage = _active_iterative_refinement_stage(refinement_state)
    refinement_active = (
        bool((refinement_state or {}).get("enabled", False)) and active_stage != "complete" and max_rounds > 0
    )
    detector_only = active_stage == "detector"
    if refinement_active:
        refinement_state["selection_stage"] = active_stage
    merged_by_video, skipped_videos, shared_training_diag, error = _run_experiment_shared_model_pass(
        tracker=tracker,
        prepared_by_video=prepared_by_video,
        refinement_state=refinement_state,
        detector_only=detector_only,
    )
    if error:
        return {"error": error}

    if refinement_active:
        refinement_result = _request_or_apply_experiment_shared_refinement(
            tracker=tracker,
            analysis_data=analysis_data,
            prepared_by_video=prepared_by_video,
            merged_prepared_by_video=merged_by_video,
            target_anchor_count=target_anchor_count,
            anchor_summary=anchor_summary,
            refinement_state=refinement_state or {},
        )
        if refinement_result is not None:
            return refinement_result

    results_by_video: dict[str, dict] = {}
    output_videos: list[str] = []
    merged_by_name = {os.path.basename(item.get("video_path", "")): item for item in merged_by_video}
    for prepared in prepared_by_video:
        video_path = prepared["video_path"]
        video_name = os.path.basename(video_path)
        if video_name in skipped_videos:
            results_by_video[video_name] = {
                "skipped": True,
                "video_path": video_path,
                "message": "Tracking inference skipped by user.",
            }
            continue
        merged_prepared = merged_by_name.get(video_name)
        if not merged_prepared:
            results_by_video[video_name] = {
                "skipped": True,
                "video_path": video_path,
                "message": "Tracking inference skipped before any group finished.",
            }
            continue
        merged_prepared["tracking_mode"] = "experiment_shared_behaveagent_pose"
        merged_prepared["experiment_shared_model"] = {
            "enabled": True,
            "video_count": int(len(video_paths)),
            "target_anchor_count": int(target_anchor_count),
            "anchor_summary": anchor_summary,
            "training_groups": shared_training_diag,
        }
        result = tracker.finalize_prepared_tracking(merged_prepared, output_path=None)
        if result.get("error"):
            return {"error": f"{os.path.basename(video_path)}: {result['error']}"}
        result["experiment_shared_model"] = merged_prepared["experiment_shared_model"]
        results_by_video[video_name] = result
        _emit_tracking_ui_event(
            "completed_video",
            mode="experiment_shared",
            current_video=video_name,
            skippable=False,
            **_tracking_completed_video_payload(result),
        )
        out_video = result.get("output_video")
        if out_video and os.path.exists(out_video):
            output_videos.append(out_video)

    _emit_tracking_ui_event(
        "done",
        mode="experiment_shared",
        video_count=len(video_paths),
        skipped=sorted(skipped_videos),
        skippable=False,
    )
    fine_tuned_from = next(
        (
            item.get("fine_tune_from_model_id")
            for item in results_by_video.values()
            if isinstance(item, dict) and item.get("fine_tune_from_model_id")
        ),
        None,
    )
    return {
        "experiment_shared": True,
        "tracking_mode": "experiment_shared_behaveagent_pose",
        "fine_tune_from_model_id": fine_tuned_from,
        "video_count": int(len(video_paths)),
        "results_by_video": results_by_video,
        "anchor_summary": anchor_summary,
        "output_videos": output_videos,
        "labels": next(iter(results_by_video.values())).get("labels", []) if results_by_video else [],
    }


def _continue_experiment_shared_from_reviewed_anchors(
    tracker: GroundingTracking,
    analysis_data: dict,
    review_request: dict,
) -> dict:
    prepared_by_video: list[dict] = []
    anchor_summary = dict(review_request.get("anchor_summary") or {})
    for entry in review_request.get("entries") or []:
        phase = _reviewed_anchor_phase_from_entry(tracker, entry)
        group_jobs = _group_jobs_from_anchor_phase(tracker, phase)
        prepared_by_video.append(
            {
                "prepared_anchor_only": True,
                "video_path": phase["video_path"],
                "anchor_phase": phase,
                "group_jobs": group_jobs,
                "sampled_frame_indices": [int(v) for v in phase.get("sampled_frame_indices", [])],
            }
        )
        anchor_summary.setdefault(
            os.path.basename(phase["video_path"]),
            {
                "budget": len(phase.get("sampled_frame_indices", [])),
                "sampled_frame_indices": [int(v) for v in phase.get("sampled_frame_indices", [])],
            },
        )
    return _run_prepared_experiment_shared_tracking(
        tracker=tracker,
        analysis_data=analysis_data,
        prepared_by_video=prepared_by_video,
        target_anchor_count=int(
            review_request.get("target_anchor_count", len(prepared_by_video)) or len(prepared_by_video)
        ),
        anchor_summary=anchor_summary,
    )


def _continue_experiment_shared_refinement_from_reviewed_anchors(
    tracker: GroundingTracking,
    analysis_data: dict,
    review_request: dict,
) -> dict:
    phase_by_video: dict[str, dict] = {}
    round_index = int(review_request.get("refinement_round", 1) or 1)

    for base_entry in review_request.get("base_phase_bundles") or []:
        bundle_path = base_entry.get("review_bundle_path")
        if not bundle_path or not os.path.exists(bundle_path):
            continue
        bundle = tracker._load_anchor_review_bundle(bundle_path)
        state = _normalize_iterative_refinement_state(bundle.get("iterative_refinement_state") or {})
        stage = str(state.get("pending_stage") or state.get("selection_stage") or "detector").strip().lower()
        if stage not in {"detector", "keypoint"}:
            stage = "detector"
        phase = _advance_refinement_phase_without_new_anchors(bundle, round_index, stage)
        phase_by_video[os.path.basename(phase["video_path"])] = phase

    anchor_summary = dict(review_request.get("anchor_summary") or {})
    for entry in review_request.get("entries") or []:
        bundle = tracker._load_anchor_review_bundle(entry.get("review_bundle_path"))
        reviewed_path = entry.get("reviewed_anchor_path") or entry.get("anchor_coords_path")
        phase, completed = tracker._merge_iterative_refinement_anchors(bundle, reviewed_path)
        state = dict(phase.get("iterative_refinement_state") or {})
        state.pop("pending_round", None)
        state.pop("pending_stage", None)
        phase["iterative_refinement_state"] = state
        phase["behaveagent_detector_only"] = _iterative_refinement_detector_only_for_state(state)
        video_name = os.path.basename(phase["video_path"])
        phase_by_video[video_name] = phase
        summary = anchor_summary.setdefault(video_name, {})
        if not summary.get("refinement_rounds"):
            summary["refinement_rounds"] = [
                {
                    "round": int(completed),
                    "budget": int(len(entry.get("sampled_frame_indices") or [])),
                    "selected_frame_indices": [int(v) for v in entry.get("sampled_frame_indices") or []],
                }
            ]

    prepared_by_video = [
        _prepared_from_anchor_phase(tracker, phase)
        for _, phase in sorted(phase_by_video.items(), key=lambda item: item[0])
    ]
    if not prepared_by_video:
        return {"error": "Experiment-shared refinement resume did not contain any reviewed video phases."}

    return _run_prepared_experiment_shared_tracking(
        tracker=tracker,
        analysis_data=analysis_data,
        prepared_by_video=prepared_by_video,
        target_anchor_count=int(
            review_request.get("target_anchor_count", len(prepared_by_video)) or len(prepared_by_video)
        ),
        anchor_summary=anchor_summary,
    )
