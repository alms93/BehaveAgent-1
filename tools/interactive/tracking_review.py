"""UI-neutral continuation of tracking after sparse-anchor review.

Anchor review can be initiated by more than one frontend.  The expensive work
that follows approval therefore belongs to the tracking layer rather than a Qt
worker.  This module owns that continuation and reports its result without
importing or emitting any GUI types.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping

import numpy as np

from core import state_store
from core.file_store import atomic_save_array
from core.state_utils import (
    clear_pending_action,
    compact_analysis_data_inplace,
    compact_tracking_result_for_state,
    ensure_pending_actions,
    get_pending_action,
    set_pending_action,
)
from core.tracking_schema import (
    attach_tracking_group_completion,
    build_tracking_group_completion,
    tracking_result_is_incomplete,
)
from tools.interactive.tracking_state import _tracking_context_summary, tracker_options

ResumeDisposition = Literal["completed", "review_required"]


@dataclass(frozen=True)
class AnchorReviewResumeEvent:
    """Structured progress emitted while a reviewed tracking run resumes."""

    stage: str
    message: str
    current: int | None = None
    total: int | None = None
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AnchorReviewResumeResult:
    """Frontend-independent result of an anchor-review continuation."""

    analysis_data: dict
    disposition: ResumeDisposition
    status_message: str
    mode: str
    tool_details: str | None = None
    assistant_message: str | None = None
    tracking_result: dict | None = None
    video_name: str | None = None

    @property
    def review_required(self) -> bool:
        return self.disposition == "review_required"


@dataclass(frozen=True)
class AnchorReviewResumeDependencies:
    """Late-bound tracking dependencies.

    Keeping these dependencies explicit makes the orchestration testable
    without constructing GPU models while production callers use the defaults.
    """

    tracker_factory: Callable[..., Any]
    continue_experiment_shared: Callable[[Any, dict, dict], dict]
    continue_experiment_shared_refinement: Callable[[Any, dict, dict], dict]
    continue_paintpoint_manual_examples: Callable[[dict, dict], dict]
    advance_video_queue: Callable[[dict, dict, str], tuple[str | None, str | None]]
    ensure_tracking_state: Callable[[dict], dict]
    slice_sparse_object_masks_file: Callable[[str | None, str, int, int], str | None]
    register_tracking_model_card: Callable[..., dict | None]


def default_anchor_review_resume_dependencies() -> AnchorReviewResumeDependencies:
    """Load tracking dependencies only when a continuation is requested."""

    from interactive_tools import _continue_tracking_from_paintpoint_manual_examples
    from tools.interactive.grounding_tool import GroundingTracking
    from tools.interactive.model_reuse import _register_tracking_model_card
    from tools.interactive.saved_anchors import _slice_sparse_object_masks_file
    from tools.interactive.shared_tracking import (
        _continue_experiment_shared_from_reviewed_anchors,
        _continue_experiment_shared_refinement_from_reviewed_anchors,
    )
    from tools.interactive.tracking_state import _advance_video_queue, _ensure_tracking_state

    return AnchorReviewResumeDependencies(
        tracker_factory=GroundingTracking,
        continue_experiment_shared=_continue_experiment_shared_from_reviewed_anchors,
        continue_experiment_shared_refinement=(_continue_experiment_shared_refinement_from_reviewed_anchors),
        continue_paintpoint_manual_examples=(_continue_tracking_from_paintpoint_manual_examples),
        advance_video_queue=_advance_video_queue,
        ensure_tracking_state=_ensure_tracking_state,
        slice_sparse_object_masks_file=_slice_sparse_object_masks_file,
        register_tracking_model_card=_register_tracking_model_card,
    )


def _emit(
    callback: Callable[[AnchorReviewResumeEvent], None] | None,
    stage: str,
    message: str,
    *,
    current: int | None = None,
    total: int | None = None,
    **details: Any,
) -> None:
    if callback is None:
        return
    callback(
        AnchorReviewResumeEvent(
            stage=stage,
            message=message,
            current=current,
            total=total,
            details=details,
        )
    )


def build_anchor_review_completion_message(
    result: dict,
    video_name: str | None = None,
) -> str:
    """Build the assistant reply for a continuation that bypassed the LLM."""

    incomplete = tracking_result_is_incomplete(result)
    try:
        labels: list = []
        videos = [video_name] if video_name else []
        if isinstance(result, dict):
            labels = list(result.get("label_order") or result.get("labels") or [])
            if not videos:
                by_video = result.get("results_by_video")
                if isinstance(by_video, dict):
                    videos = list(by_video.keys())
        if incomplete:
            parts = ["⚠️ Tracking finished with incomplete multi-object results."]
            completion_warnings: list[str] = []
            completion = result.get("group_completion") or {}
            warning = str(completion.get("warning") or "").strip()
            if warning:
                completion_warnings.append(warning)
            for nested_video_name, nested_result in (result.get("results_by_video") or {}).items():
                nested_completion = (
                    nested_result.get("group_completion") if isinstance(nested_result, dict) else None
                )
                nested_warning = (
                    str(nested_completion.get("warning") or "").strip()
                    if isinstance(nested_completion, dict)
                    else ""
                )
                if nested_warning:
                    completion_warnings.append(f"{nested_video_name}: {nested_warning}")
            parts.extend(dict.fromkeys(completion_warnings))
        else:
            parts = ["✅ Tracking complete — training and inference finished from your reviewed anchors."]
        if videos:
            parts.append(f"Video(s): {', '.join(str(video) for video in videos)}.")
        if labels:
            shown = ", ".join(str(label) for label in labels[:8])
            if len(labels) > 8:
                shown += f", +{len(labels) - 8} more"
            parts.append(f"Tracked keypoints: {shown}.")
        parts.append("Coordinates and overlays are saved — ask me to plot or analyze them.")
        return " ".join(parts)
    except Exception:
        if incomplete:
            return (
                "⚠️ Tracking finished with incomplete multi-object results. "
                "The available coordinates were saved, but one or more expected "
                "objects or keypoint groups are missing."
            )
        return (
            "✅ Tracking complete — training and inference finished from your "
            "reviewed anchors. Coordinates are saved."
        )


def _tracking_objects_for_registration(
    analysis_data: dict,
    review_request: dict,
    entries: list,
    *,
    result: dict | None = None,
    bundle: dict | None = None,
) -> list:
    sources = [
        analysis_data.get("analysis_context", {}).get("tracking_objects"),
        review_request.get("tracking_objects"),
    ]
    for entry in entries:
        if isinstance(entry, dict):
            sources.append(entry.get("tracking_objects"))
    if isinstance(result, dict):
        sources.append(result.get("tracking_objects"))
    if isinstance(bundle, dict):
        sources.append(bundle.get("tracking_objects"))
    for candidate in sources:
        if isinstance(candidate, list) and candidate:
            return candidate
    return []


def _register_model(
    *,
    result: dict,
    bundle: dict | None,
    analysis_data: dict,
    review_request: dict,
    entries: list,
    scope: str,
    dependencies: AnchorReviewResumeDependencies,
) -> None:
    if tracking_result_is_incomplete(result):
        return
    tracking_objects = _tracking_objects_for_registration(
        analysis_data,
        review_request,
        entries,
        result=result,
        bundle=bundle,
    )
    model_card = dependencies.register_tracking_model_card(
        result,
        tracking_objects,
        analysis_data,
        scope=scope,
    )
    if model_card:
        result["model_library_card"] = {
            "id": model_card.get("id"),
            "bundle_dir": model_card.get("bundle_dir"),
        }


def _review_required_result(
    *,
    analysis_data: dict,
    mode: str,
    status_message: str,
    tracking_result: dict | None,
    event_callback: Callable[[AnchorReviewResumeEvent], None] | None,
) -> AnchorReviewResumeResult:
    compact_analysis_data_inplace(analysis_data)
    _emit(
        event_callback,
        "review_required",
        status_message,
        mode=mode,
    )
    return AnchorReviewResumeResult(
        analysis_data=analysis_data,
        disposition="review_required",
        status_message=status_message,
        mode=mode,
        tracking_result=tracking_result,
    )


def _finish_single_video(
    *,
    result: dict,
    bundle: dict | None,
    analysis_data: dict,
    review_request: dict,
    entries: list,
    raw_video_path: str | None,
    mode: str,
    dependencies: AnchorReviewResumeDependencies,
    event_callback: Callable[[AnchorReviewResumeEvent], None] | None,
) -> AnchorReviewResumeResult:
    _register_model(
        result=result,
        bundle=bundle,
        analysis_data=analysis_data,
        review_request=review_request,
        entries=entries,
        scope="single_video",
        dependencies=dependencies,
    )
    compact_result = compact_tracking_result_for_state(result)
    state_store.memory(analysis_data)["tracking_results"] = _tracking_context_summary(compact_result)
    tracking_state = dependencies.ensure_tracking_state(analysis_data)
    videos_map = analysis_data.get("video_metadata", {}).get("videos", {})
    video_name = os.path.basename(raw_video_path or entries[0].get("video_path") or "video")
    incomplete = tracking_result_is_incomplete(compact_result)
    tracking_status = "incomplete" if incomplete else "completed"
    if video_name not in tracking_state["processed_videos"]:
        tracking_state["processed_videos"].append(video_name)
    tracking_state["tracking_status"][video_name] = tracking_status
    tracking_state["tracking_results"][video_name] = compact_result
    if video_name in videos_map:
        videos_map[video_name].update({"processed": True, "tracking_status": tracking_status})
        videos_map[video_name].pop("tracking_results", None)
    next_name, next_path = dependencies.advance_video_queue(
        videos_map,
        tracking_state["tracking_status"],
        "processed",
    )
    tracking_state["next_video"] = next_name
    tracking_state["next_video_path"] = next_path
    compact_analysis_data_inplace(analysis_data)
    message = build_anchor_review_completion_message(compact_result, video_name)
    _emit(
        event_callback,
        "incomplete" if incomplete else "completed",
        (
            "Tracking resumed with incomplete multi-object results."
            if incomplete
            else "Tracking resumed from reviewed anchors."
        ),
        mode=mode,
        video_name=video_name,
    )
    return AnchorReviewResumeResult(
        analysis_data=analysis_data,
        disposition="completed",
        status_message=(
            "⚠️ Analysis finished with incomplete tracking" if incomplete else "✅ Analysis complete"
        ),
        mode=mode,
        tool_details=(
            "Tracking resumed with incomplete multi-object results."
            if incomplete
            else "Tracking resumed from reviewed anchors."
        ),
        assistant_message=message,
        tracking_result=compact_result,
        video_name=video_name,
    )


def _finish_experiment_shared(
    *,
    result: dict,
    analysis_data: dict,
    review_request: dict,
    entries: list,
    mode: str,
    dependencies: AnchorReviewResumeDependencies,
    event_callback: Callable[[AnchorReviewResumeEvent], None] | None,
) -> AnchorReviewResumeResult:
    _register_model(
        result=result,
        bundle=None,
        analysis_data=analysis_data,
        review_request=review_request,
        entries=entries,
        scope="experiment_shared",
        dependencies=dependencies,
    )
    compact_result = compact_tracking_result_for_state(result)
    state_store.memory(analysis_data)["tracking_results"] = _tracking_context_summary(compact_result)
    tracking_state = dependencies.ensure_tracking_state(analysis_data)
    videos_map = analysis_data.get("video_metadata", {}).get("videos", {})
    for video_name, video_result in (compact_result.get("results_by_video") or {}).items():
        if not video_result.get("skipped") and video_name not in tracking_state["processed_videos"]:
            tracking_state["processed_videos"].append(video_name)
        video_incomplete = tracking_result_is_incomplete(video_result)
        tracking_state["tracking_status"][video_name] = (
            "skipped" if video_result.get("skipped") else ("incomplete" if video_incomplete else "completed")
        )
        tracking_state["tracking_results"][video_name] = video_result
        if video_name in videos_map:
            videos_map[video_name].update(
                {
                    "processed": not bool(video_result.get("skipped")),
                    "tracking_status": (
                        "skipped"
                        if video_result.get("skipped")
                        else ("incomplete" if video_incomplete else "completed")
                    ),
                }
            )
            videos_map[video_name].pop("tracking_results", None)
    next_name, next_path = dependencies.advance_video_queue(
        videos_map,
        tracking_state["tracking_status"],
        "processed",
    )
    tracking_state["next_video"] = next_name
    tracking_state["next_video_path"] = next_path
    compact_analysis_data_inplace(analysis_data)
    message = build_anchor_review_completion_message(compact_result)
    incomplete = tracking_result_is_incomplete(compact_result)
    _emit(
        event_callback,
        "incomplete" if incomplete else "completed",
        (
            "Experiment-shared tracking resumed with incomplete results."
            if incomplete
            else "Experiment-shared tracking resumed from reviewed anchors."
        ),
        mode=mode,
    )
    return AnchorReviewResumeResult(
        analysis_data=analysis_data,
        disposition="completed",
        status_message=(
            "⚠️ Analysis finished with incomplete tracking" if incomplete else "✅ Analysis complete"
        ),
        mode=mode,
        tool_details=(
            "Experiment-shared tracking resumed with incomplete results."
            if incomplete
            else "Experiment-shared tracking resumed from reviewed anchors."
        ),
        assistant_message=message,
        tracking_result=compact_result,
    )


def _run_sparse_multi_object(
    *,
    tracker: Any,
    entry: dict,
    bundle: dict,
    raw_video_path: str | None,
    dependencies: AnchorReviewResumeDependencies,
    event_callback: Callable[[AnchorReviewResumeEvent], None] | None,
) -> tuple[dict, dict]:
    """Continue the hybrid per-training-group sparse tracking path."""

    reviewed_anchor_path = entry.get("reviewed_anchor_path")
    from tools.interactive.saved_anchors import _group_anchor_phase

    training_groups = entry.get("training_groups") or bundle.get("training_groups") or []

    if not training_groups:
        message = (
            "[sparse multi-obj resume] No training_groups metadata; training one "
            f"shared model on {bundle.get('label_order')}"
        )
        _emit(event_callback, "legacy_single_group", message)
        prepared = tracker._continue_prepared_tracking(
            bundle,
            reviewed_anchor_path=reviewed_anchor_path,
        )
        if prepared.get("error"):
            raise RuntimeError(prepared["error"])
        iterative_result = tracker.continue_or_request_iterative_refinement(
            prepared,
            output_path=None,
        )
        result = (
            iterative_result
            if iterative_result is not None
            else tracker.finalize_prepared_tracking(prepared, output_path=None)
        )
        if result.get("error"):
            raise RuntimeError(result["error"])
        return result, bundle

    if reviewed_anchor_path and os.path.exists(reviewed_anchor_path):
        merged_reviewed = np.load(reviewed_anchor_path).astype(np.float32)
    else:
        merged_reviewed = np.load(bundle["anchor_coords_path"]).astype(np.float32)
    object_boxes_path = entry.get("object_boxes_path") or bundle.get("object_boxes_path")
    object_masks_path = entry.get("object_masks_path") or bundle.get("object_masks_path")

    merged_object_boxes = None
    if object_boxes_path and os.path.exists(object_boxes_path):
        try:
            merged_object_boxes = np.load(object_boxes_path).astype(np.float32)
        except Exception as exc:
            _emit(
                event_callback,
                "sidecar_ignored",
                (f"[sparse multi-obj resume] Ignoring object box sidecar '{object_boxes_path}': {exc}"),
                path=object_boxes_path,
                sidecar="object_boxes",
            )
            merged_object_boxes = None

    group_jobs: list[dict] = []
    for group_index, group_info in enumerate(training_groups):
        group_labels = group_info["labels"]
        column_start = group_info["col_start"]
        column_end = group_info["col_end"]
        instance_names = group_info.get("instance_names", [])
        group_anchors = merged_reviewed[:, column_start:column_end].copy()

        output_context = tracker._resolve_video_output_context(
            raw_video_path,
            [(label, label) for label in group_labels],
        )
        group_anchor_path = os.path.join(
            output_context["video_dir"],
            f"{output_context['artifact_prefix']}_sparse_anchors.npy",
        )
        atomic_save_array(group_anchor_path, group_anchors)
        group_object_boxes = None
        group_object_masks_path = None
        if merged_object_boxes is not None:
            try:
                box_start = int(group_info.get("box_start", 0))
                box_end = int(group_info.get("box_end", 0))
                if 0 <= box_start < box_end <= merged_object_boxes.shape[1]:
                    group_object_boxes = merged_object_boxes[:, box_start:box_end, :].astype(np.float32)
            except Exception:
                group_object_boxes = None
        if object_masks_path:
            try:
                box_start = int(group_info.get("box_start", 0))
                box_end = int(group_info.get("box_end", 0))
                if box_start < box_end:
                    group_object_masks_path = dependencies.slice_sparse_object_masks_file(
                        object_masks_path,
                        os.path.join(
                            output_context["video_dir"],
                            (f"{output_context['artifact_prefix']}_object_masks.h5d"),
                        ),
                        box_start,
                        box_end,
                    )
            except Exception as exc:
                _emit(
                    event_callback,
                    "sidecar_ignored",
                    (f"[sparse multi-obj resume] Ignoring object mask sidecar '{object_masks_path}': {exc}"),
                    path=object_masks_path,
                    sidecar="object_masks",
                )
                group_object_masks_path = None

        group_bundle = _group_anchor_phase(
            bundle,
            group_info,
            group_index,
            output_context=output_context,
            labels=group_labels,
            anchors=group_anchors,
            anchor_path=group_anchor_path,
        )
        group_bundle["color_map"] = tracker.get_label_color_map(group_labels)
        if group_object_boxes is not None:
            group_object_boxes_path = os.path.join(
                output_context["video_dir"],
                f"{output_context['artifact_prefix']}_object_boxes.npy",
            )
            atomic_save_array(group_object_boxes_path, group_object_boxes)
            group_bundle["object_boxes_array"] = group_object_boxes
            group_bundle["object_boxes_path"] = group_object_boxes_path
        if group_object_masks_path:
            group_bundle["object_masks_path"] = group_object_masks_path
        mode_label = "permutation-invariant" if group_bundle["permutation_invariant"] else "fixed-channel"
        group_jobs.append(
            {
                "index": group_index,
                "mode_label": mode_label,
                "names": instance_names,
                "labels": group_labels,
                "anchor_path": group_anchor_path,
                "bundle": group_bundle,
            }
        )

    prepared_groups: list[dict] = []
    failed_group_messages: dict[int, str] = {}
    successful_group_indexes: list[int] = []
    for job in group_jobs:
        group_bundle = dict(job["bundle"])
        message = (
            f"[sparse multi-obj resume] Group {int(job['index']) + 1}/"
            f"{len(group_jobs)} ({job['mode_label']}): {job['names']} on "
            f"{len(job['labels'])} channel(s)"
        )
        _emit(
            event_callback,
            "training_group",
            message,
            current=int(job["index"]) + 1,
            total=len(group_jobs),
            labels=list(job["labels"]),
            instance_names=list(job["names"]),
            training_mode=job["mode_label"],
        )
        prepared = tracker._continue_prepared_tracking(
            group_bundle,
            reviewed_anchor_path=job["anchor_path"],
        )
        if prepared.get("error"):
            failed_group_messages[int(job["index"])] = str(prepared["error"])
            _emit(
                event_callback,
                "training_group_failed",
                (f"[sparse multi-obj resume] Group {int(job['index']) + 1} failed: {prepared['error']}"),
                current=int(job["index"]) + 1,
                total=len(group_jobs),
                error=prepared["error"],
            )
            continue
        prepared_groups.append(prepared)
        successful_group_indexes.append(int(job["index"]))

    group_completion = build_tracking_group_completion(
        group_jobs,
        successful_group_indexes,
        failed_group_messages,
    )
    if not prepared_groups:
        raise RuntimeError("All per-group training attempts failed after anchor review.")
    if len(prepared_groups) == 1:
        prepared_result = prepared_groups[0]
    else:
        prepared_result = tracker._merge_prepared_tracking_groups(
            raw_video_path,
            prepared_groups,
        )
        if prepared_result.get("error"):
            raise RuntimeError(prepared_result["error"])
    attach_tracking_group_completion(prepared_result, group_completion)
    iterative_result = tracker.continue_or_request_iterative_refinement(
        prepared_result,
        output_path=None,
    )
    result = (
        iterative_result
        if iterative_result is not None
        else tracker.finalize_prepared_tracking(
            prepared_result,
            output_path=None,
        )
    )
    if not result.get("group_completion"):
        attach_tracking_group_completion(result, group_completion)
    if result.get("error"):
        raise RuntimeError(result["error"])
    return result, bundle


def resume_tracking_from_anchor_review(
    analysis_data: dict,
    review_request: dict,
    *,
    event_callback: Callable[[AnchorReviewResumeEvent], None] | None = None,
    dependencies: AnchorReviewResumeDependencies | None = None,
) -> AnchorReviewResumeResult:
    """Continue tracking from an approved anchor-review request.

    The returned state is already compacted and ready for a frontend to persist
    or publish.  Tracking/backend errors intentionally propagate to the caller
    so each frontend can use its normal error-reporting policy.
    """

    dependencies = dependencies or default_anchor_review_resume_dependencies()
    resumed_analysis_data = dict(analysis_data or {})
    ensure_pending_actions(resumed_analysis_data)
    request = dict(review_request or {})
    clear_pending_action(resumed_analysis_data, "anchor_review")
    tracker = dependencies.tracker_factory(**tracker_options(resumed_analysis_data))

    entries = list(request.get("entries") or [])
    mode = str(request.get("mode") or "single_video_tracking")
    raw_video_path = request.get("raw_video_path")
    if not entries:
        raise RuntimeError("Anchor review resume payload is missing entries.")

    _emit(
        event_callback,
        "starting",
        "Resuming tracking from reviewed anchors.",
        mode=mode,
        entry_count=len(entries),
    )

    if mode == "paintpoint_manual_examples":
        result = dependencies.continue_paintpoint_manual_examples(
            resumed_analysis_data,
            request,
        )
        if result.get("error"):
            raise RuntimeError(result["error"])
        resumed_analysis_data = result.get("analysis_data") or resumed_analysis_data
        pending_review = get_pending_action(
            resumed_analysis_data,
            "anchor_review",
        )
        if isinstance(pending_review, dict) and pending_review.get("anchor_review_required"):
            return _review_required_result(
                analysis_data=resumed_analysis_data,
                mode=mode,
                status_message="📝 Anchor review required",
                tracking_result=result,
                event_callback=event_callback,
            )
        compact_analysis_data_inplace(resumed_analysis_data)
        message = result.get(
            "message",
            "Tracking resumed with PaintPoint manual examples.",
        )
        _emit(
            event_callback,
            "completed",
            "Tracking resumed with PaintPoint manual examples.",
            mode=mode,
        )
        return AnchorReviewResumeResult(
            analysis_data=resumed_analysis_data,
            disposition="completed",
            status_message="✅ Analysis complete",
            mode=mode,
            tool_details=("Tracking resumed with PaintPoint manual examples."),
            assistant_message=message,
            tracking_result=result,
        )

    if mode in {"experiment_shared", "experiment_shared_refinement"}:
        if mode == "experiment_shared_refinement":
            result = dependencies.continue_experiment_shared_refinement(
                tracker,
                resumed_analysis_data,
                request,
            )
        else:
            result = dependencies.continue_experiment_shared(
                tracker,
                resumed_analysis_data,
                request,
            )
        if result.get("error"):
            raise RuntimeError(result["error"])
        if result.get("anchor_review_required"):
            set_pending_action(
                resumed_analysis_data,
                "anchor_review",
                result,
            )
            return _review_required_result(
                analysis_data=resumed_analysis_data,
                mode=mode,
                status_message=("📝 Experiment-shared refinement review required"),
                tracking_result=result,
                event_callback=event_callback,
            )
        return _finish_experiment_shared(
            result=result,
            analysis_data=resumed_analysis_data,
            review_request=request,
            entries=entries,
            mode=mode,
            dependencies=dependencies,
            event_callback=event_callback,
        )

    bundle: dict | None = None
    if mode == "sparse_multi_object":
        entry = entries[0]
        bundle = tracker._load_anchor_review_bundle(entry.get("review_bundle_path"))
        review_stage = str(bundle.get("review_stage") or "")
        if review_stage == "behaveagent_iterative_refinement":
            result = tracker.continue_tracking_from_review_bundle(
                entry.get("review_bundle_path"),
                reviewed_anchor_path=entry.get("reviewed_anchor_path"),
            )
            if result.get("error"):
                raise RuntimeError(result["error"])
            if result.get("anchor_review_required"):
                set_pending_action(
                    resumed_analysis_data,
                    "anchor_review",
                    result,
                )
                return _review_required_result(
                    analysis_data=resumed_analysis_data,
                    mode=mode,
                    status_message=("📝 Iterative refinement anchor review required"),
                    tracking_result=result,
                    event_callback=event_callback,
                )
            return _finish_single_video(
                result=result,
                bundle=bundle,
                analysis_data=resumed_analysis_data,
                review_request=request,
                entries=entries,
                raw_video_path=raw_video_path,
                mode=mode,
                dependencies=dependencies,
                event_callback=event_callback,
            )
        if review_stage:
            raise RuntimeError(
                f"Unsupported anchor review stage '{review_stage}'. "
                "Please rerun tracking from fresh sparse anchors."
            )
        result, bundle = _run_sparse_multi_object(
            tracker=tracker,
            entry=entry,
            bundle=bundle,
            raw_video_path=raw_video_path,
            dependencies=dependencies,
            event_callback=event_callback,
        )
    else:
        entry = entries[0]
        result = tracker.continue_tracking_from_review_bundle(
            entry.get("review_bundle_path"),
            reviewed_anchor_path=entry.get("reviewed_anchor_path"),
        )
        if result.get("error"):
            raise RuntimeError(result["error"])

    if result.get("anchor_review_required"):
        set_pending_action(
            resumed_analysis_data,
            "anchor_review",
            result,
        )
        return _review_required_result(
            analysis_data=resumed_analysis_data,
            mode=mode,
            status_message="📝 Active-learning anchor review required",
            tracking_result=result,
            event_callback=event_callback,
        )

    return _finish_single_video(
        result=result,
        bundle=bundle,
        analysis_data=resumed_analysis_data,
        review_request=request,
        entries=entries,
        raw_video_path=raw_video_path,
        mode=mode,
        dependencies=dependencies,
        event_callback=event_callback,
    )
