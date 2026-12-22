"""Shared helpers for BehaveAgent runtime state.

The agent stores cross-tool workflow state in ``analysis_data``.  These helpers
keep nested state updates predictable and make user-blocked workflows explicit.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from core import state_store
from core.context_budget import MAX_REPL_RECORDS as MAX_PYTHON_REPL_STATE_RECORDS
from core.paradigm_state import compact_paradigm_context_inplace
from core.tracking_schema import canonical_tracking_summary

# Keys replaced wholesale by the reducer instead of deep-merged.  A deep merge
# cannot express deletion — a key absent from the update survives from the base —
# so any registry whose entries must be *removable* has to be listed here.
REPLACE_WHOLE_KEYS = frozenset({"pending_actions"})

# These gates are resolved by an ordinary follow-up conversation turn. They
# remain durable in the shared session, but they are not review-queue jobs.
CONVERSATIONAL_PENDING_ACTION_TYPES = frozenset(
    {
        "tracking_model_preview",
        "tracking_model_reuse",
        "tracking_training_required",
    }
)


CORE_TRACKING_METRIC_KEYS = {
    "speed_px_per_sec",
    "speed_px_per_frame",
    "acceleration",
    "inter_feature_distances",
    "displacement_from_origin",
    "angular_velocity",
    "centroids",
    "distance_from_centroid",
    "bounding_box_metrics",
}


def _compact_diagnostic_value(value: Any, *, max_list_items: int = 24) -> Any:
    if isinstance(value, list):
        if len(value) <= max_list_items:
            return value
        keep = max(1, max_list_items // 2)
        return {
            "compacted_list": True,
            "count": len(value),
            "first": value[:keep],
            "last": value[-keep:],
        }
    if isinstance(value, dict):
        return {
            str(key): _compact_diagnostic_value(child, max_list_items=max_list_items)
            for key, child in value.items()
        }
    return value


def _compact_dense_tracking_for_state(dense_tracking: dict) -> dict:
    """Keep only agent-relevant tracking diagnostics in live state."""
    summary: dict[str, Any] = {}
    for key in (
        "method",
        "selected_backend",
        "tracking_mode",
        "reused_model",
        "model_id",
        "fine_tuned_from_model_id",
        "skipped_by_user",
        "message",
        "error",
        "training_groups",
        "inference_videos",
    ):
        if key in dense_tracking:
            summary[key] = dense_tracking.get(key)

    for key in ("model_path", "crop_pose_model_path", "summary_path", "debug_path"):
        if dense_tracking.get(key):
            summary[key] = dense_tracking.get(key)

    if (
        dense_tracking.get("confidence_path") is not None
        or dense_tracking.get("interpolated_mask_path") is not None
    ):
        for key in ("confidence_path", "interpolated_mask_path", "source_label_order", "output_label_order"):
            if key in dense_tracking:
                summary[key] = dense_tracking[key]

    groups = dense_tracking.get("group_diagnostics")
    if isinstance(groups, list):
        compact_groups = []
        orders = dense_tracking.get("group_label_orders")
        keep_orders = isinstance(orders, list) and len(orders) == len(groups)
        compact_orders = []
        for index, group in enumerate(groups):
            if not isinstance(group, dict):
                continue
            compact_group = {
                key: group.get(key)
                for key in (
                    "method",
                    "selected_backend",
                    "tracking_mode",
                    "reused_model",
                    "model_id",
                    "fine_tuned_from_model_id",
                    "skipped_by_user",
                    "message",
                    "error",
                    "training_groups",
                )
                if key in group
            }
            for key in ("model_path", "crop_pose_model_path", "summary_path", "debug_path"):
                if group.get(key):
                    compact_group[key] = group.get(key)
            if compact_group:
                compact_groups.append(compact_group)
                if keep_orders:
                    compact_orders.append(orders[index])
        if compact_groups:
            if compact_orders:
                summary["group_label_orders"] = compact_orders
            summary["group_diagnostics"] = compact_groups
            summary["group_diagnostics_compacted"] = True
            summary["group_diagnostics_count"] = len(groups)

    return summary


def deep_merge_dicts(base: Mapping[str, Any] | None, update: Mapping[str, Any] | None) -> dict:
    """Return ``base`` deeply merged with ``update``.

    Nested dictionaries merge recursively.  Lists, scalars, arrays, and objects
    are replaced as whole values, which matches how the tools treat artifacts.

    This is the LangGraph reducer for ``analysis_data``, so it cannot express
    deletion: a key present in ``base`` but absent from ``update`` survives.
    Popping a key therefore only sticks when the caller mutates the same dict it
    received from the state (nested dicts shared through a shallow ``.copy()``
    also qualify).  To make removals from a whole registry survive, add its key
    to :data:`REPLACE_WHOLE_KEYS`.
    """
    merged = dict(base or {})
    deep_merge_inplace(merged, update or {})
    return merged


def deep_merge_inplace(target: dict, update: Mapping[str, Any] | None) -> dict:
    """Deep-merge ``update`` into ``target`` and return ``target``."""
    if not isinstance(target, dict):
        raise TypeError("deep_merge_inplace target must be a dict")
    if not isinstance(update, Mapping):
        return target
    for key, value in update.items():
        if key in REPLACE_WHOLE_KEYS and isinstance(value, Mapping):
            target[key] = dict(value)
            continue
        current = target.get(key)
        if isinstance(current, dict) and isinstance(value, Mapping):
            deep_merge_inplace(current, value)
        else:
            target[key] = value
    return target


def ensure_pending_actions(analysis_data: dict | None) -> dict:
    if not isinstance(analysis_data, dict):
        return {}
    pending = analysis_data.setdefault("pending_actions", {})
    if not isinstance(pending, dict):
        pending = {}
        analysis_data["pending_actions"] = pending
    return pending


def get_pending_actions(analysis_data: dict | None) -> dict:
    """Return the canonical pending workflow-action map."""
    if not isinstance(analysis_data, dict):
        return {}
    return ensure_pending_actions(analysis_data)


def pending_action_requires_review(action_type: str) -> bool:
    """Return whether a pending action belongs in the durable review queue."""
    return str(action_type) not in CONVERSATIONAL_PENDING_ACTION_TYPES


def set_pending_action(
    analysis_data: dict,
    action_type: str,
    payload: dict | None,
) -> None:
    """Set or clear a pending workflow action in canonical state."""
    pending = ensure_pending_actions(analysis_data)
    if payload is None:
        pending.pop(action_type, None)
        return
    payload = dict(payload)
    payload.setdefault("pending_action_type", action_type)
    pending[action_type] = payload


def get_pending_action(analysis_data: dict | None, action_type: str) -> dict | None:
    if not isinstance(analysis_data, dict):
        return None
    pending = get_pending_actions(analysis_data)
    payload = pending.get(action_type)
    if isinstance(payload, dict) and payload:
        return payload
    return None


def clear_pending_action(analysis_data: dict, action_type: str) -> None:
    set_pending_action(analysis_data, action_type, None)


def _clear_stale_anchor_review_if_completed(analysis_data: dict) -> None:
    pending = analysis_data.get("pending_actions")
    if not isinstance(pending, dict):
        return
    review = pending.get("anchor_review")
    if not isinstance(review, dict) or not review.get("anchor_review_required"):
        return

    tracking_state = analysis_data.get("tracking_state") or {}
    status_map = tracking_state.get("tracking_status") or {}
    if not isinstance(status_map, dict) or not status_map:
        return

    candidate_names: set[str] = set()
    for path_key in ("raw_video_path", "video_path"):
        path = review.get(path_key)
        if path:
            candidate_names.add(os.path.basename(str(path)))
    for entry in review.get("entries") or []:
        if not isinstance(entry, dict):
            continue
        path = entry.get("video_path") or entry.get("raw_video_path")
        if path:
            candidate_names.add(os.path.basename(str(path)))

    terminal_tracking_statuses = {"completed", "incomplete"}
    if candidate_names:
        if any(status_map.get(name) in terminal_tracking_statuses for name in candidate_names):
            pending.pop("anchor_review", None)
        return

    if any(value in terminal_tracking_statuses for value in status_map.values()) and not any(
        value == "awaiting_anchor_review" for value in status_map.values()
    ):
        pending.pop("anchor_review", None)


def compact_pointing_point_for_state(
    item: Any,
    *,
    metadata_path: Any = None,
    media_path: Any = None,
    frame_index: Any = None,
) -> dict | None:
    if not isinstance(item, dict):
        return None
    label = str(item.get("label") or "").strip()
    if not label:
        return None
    x_px = item.get("x_px")
    y_px = item.get("y_px")
    xy_px = item.get("xy_px") or item.get("xy")
    if xy_px is None and x_px is not None and y_px is not None:
        xy_px = [x_px, y_px]
    compact = {
        "label": label,
        "description": item.get("description"),
        "xy_px": xy_px,
        "xy": xy_px,
        "x_px": x_px,
        "y_px": y_px,
        "x_norm_999": item.get("x_norm_999"),
        "y_norm_999": item.get("y_norm_999"),
        "missing": bool(item.get("missing")),
        "source": item.get("source"),
        "requested_target": item.get("requested_target"),
        "returned_label": item.get("returned_label"),
        "label_match": item.get("label_match"),
        "matched_requested_label": item.get("matched_requested_label"),
        "qa_status": item.get("qa_status"),
        "usable": item.get("usable"),
        "active": item.get("active"),
        "superseded_by": item.get("superseded_by"),
        "superseded_by_metadata_path": item.get("superseded_by_metadata_path"),
        "superseded_reason": item.get("superseded_reason"),
        "superseded_at": item.get("superseded_at"),
        "metadata_path": item.get("metadata_path") or metadata_path,
        "media_path": item.get("media_path") or media_path,
        "frame_index": item.get("frame_index", frame_index),
    }
    return {key: value for key, value in compact.items() if value is not None}


def compact_pointing_mask_for_state(
    item: Any,
    *,
    metadata_path: Any = None,
    media_path: Any = None,
    frame_index: Any = None,
) -> dict | None:
    if not isinstance(item, dict):
        return None
    label = str(item.get("label") or item.get("target") or "").strip()
    if not label:
        return None
    compact = {
        "target": item.get("target"),
        "label": item.get("label") or label,
        "area_px": item.get("area_px"),
        "bbox_xyxy": item.get("bbox_xyxy"),
        "centroid_px": item.get("centroid_px"),
        "mask_h5d": item.get("mask_h5d") or item.get("segmentation_mask_h5d"),
        "mask_png": item.get("mask_png") or item.get("segmentation_mask_png"),
        "overlay": item.get("overlay") or item.get("segmentation_overlay"),
        "quality_warning": item.get("quality_warning"),
        "qa_status": item.get("qa_status"),
        "usable": item.get("usable"),
        "metadata_path": item.get("metadata_path") or metadata_path,
        "media_path": item.get("media_path") or media_path,
        "frame_index": item.get("frame_index", frame_index),
    }
    return {key: value for key, value in compact.items() if value is not None}


def pointing_mask_is_usable(item: Any) -> bool:
    """Return whether a mask may be consumed downstream.

    Analysis-critical grounding is fail-closed: new and legacy records are
    unavailable until a PASS/PARTIAL review explicitly promotes them.
    """
    return isinstance(item, dict) and item.get("usable") is True


def pointing_point_is_usable(item: Any) -> bool:
    """Return whether a grounded point passed the visual-QA gate."""
    return isinstance(item, dict) and item.get("usable") is True


def _normalize_pointing_state(context: dict) -> None:
    """Keep only canonical point/mask registries in live state."""
    if not isinstance(context, dict):
        return

    pointing_results = context.get("pointing_results")
    if not isinstance(pointing_results, dict):
        pointing_results = {}

    points = context.get("pointing_points")
    if not isinstance(points, dict):
        points = {}
        context["pointing_points"] = points
    for label, item in list(points.items()):
        compact = compact_pointing_point_for_state(item)
        if compact:
            points[str(label)] = compact

    has_superseded_points_key = "pointing_points_superseded" in context
    superseded_points = context.get("pointing_points_superseded")
    if not isinstance(superseded_points, dict):
        superseded_points = {}
    for label, item in list(superseded_points.items()):
        compact = compact_pointing_point_for_state(item)
        if compact:
            superseded_points[str(label)] = compact
    if superseded_points or has_superseded_points_key:
        context["pointing_points_superseded"] = superseded_points

    masks = context.get("pointing_masks")
    if not isinstance(masks, dict):
        masks = {}
        context["pointing_masks"] = masks
    for label, item in list(masks.items()):
        compact = compact_pointing_mask_for_state(item)
        if compact:
            masks[str(label)] = compact

    manifest = {
        "metadata_path": pointing_results.get("metadata_path")
        or pointing_results.get("latest_metadata_path"),
        "latest_metadata_path": pointing_results.get("latest_metadata_path")
        or pointing_results.get("metadata_path"),
        "latest_media_path": pointing_results.get("latest_media_path"),
        "latest_frame_index": pointing_results.get("latest_frame_index"),
        "point_count": len(points),
        "mask_count": len(masks),
        "superseded_point_count": len(superseded_points),
        "history_stored_in_metadata_files": True,
    }
    context["pointing_results"] = {key: value for key, value in manifest.items() if value is not None}


def compact_tracking_result_for_state(result: Any, *, max_metric_files: int = 80) -> Any:
    """Return a state-sized tracking result without duplicating huge metric maps."""
    if not isinstance(result, dict):
        return result
    compact = dict(result)

    metrics = compact.get("metric_paths")
    if isinstance(metrics, dict) and len(metrics) > max_metric_files:
        kept = {
            key: value
            for key, value in metrics.items()
            if key in CORE_TRACKING_METRIC_KEYS or str(key).endswith("_skipped")
        }
        compact["metric_paths"] = kept
        compact["metric_path_count"] = len(metrics)
        compact["metric_paths_compacted"] = True
        if compact.get("metadata_path"):
            compact["metric_paths_manifest"] = compact.get("metadata_path")

    dense_tracking = compact.get("dense_tracking")
    if isinstance(dense_tracking, dict):
        compact["dense_tracking"] = _compact_dense_tracking_for_state(dense_tracking)

    by_video = compact.get("results_by_video")
    if isinstance(by_video, dict):
        compact["results_by_video"] = {
            str(name): compact_tracking_result_for_state(video_result, max_metric_files=max_metric_files)
            for name, video_result in by_video.items()
        }
    return compact


def tracking_context_summary_for_state(result: Any) -> Any:
    """Return an analysis_context-sized tracking pointer, not canonical storage."""
    if not isinstance(result, dict):
        return result
    by_video = result.get("results_by_video")
    if isinstance(by_video, dict):
        return {
            "scope": "experiment_shared",
            "video_count": len(by_video),
            "videos": {
                str(name): canonical_tracking_summary(item)
                for name, item in by_video.items()
                if isinstance(item, dict)
            },
            "output_videos": result.get("output_videos"),
            "model_library_card": result.get("model_library_card"),
            "tracking_mode": result.get("tracking_mode"),
        }
    if result.get("coordinate_paths") or result.get("metric_paths") or result.get("dense_tracking"):
        return {
            "scope": "single_video",
            "latest": canonical_tracking_summary(result),
        }
    return result


def _sync_video_inventory_statuses(analysis_data: dict) -> None:
    """Refresh the persisted inventory mirror from canonical tracking state."""
    inventory = analysis_data.get("video_inventory")
    inventory_videos = inventory.get("videos") if isinstance(inventory, dict) else None
    if not isinstance(inventory_videos, dict):
        return

    metadata = analysis_data.get("video_metadata")
    metadata_videos = metadata.get("videos") if isinstance(metadata, dict) else {}
    if not isinstance(metadata_videos, dict):
        metadata_videos = {}

    tracking_state = analysis_data.get("tracking_state")
    status_map = tracking_state.get("tracking_status") if isinstance(tracking_state, dict) else {}
    processed_videos = tracking_state.get("processed_videos") if isinstance(tracking_state, dict) else []
    if not isinstance(status_map, dict):
        status_map = {}
    processed_names = (
        {str(name) for name in processed_videos} if isinstance(processed_videos, list) else set()
    )

    completed_statuses = {"completed", "incomplete"}
    unprocessed_statuses = {
        "pending",
        "skipped",
        "error",
        "awaiting_anchor_review",
    }
    for video_name, inventory_info in inventory_videos.items():
        if not isinstance(inventory_info, dict):
            continue
        metadata_info = metadata_videos.get(video_name)
        if not isinstance(metadata_info, dict):
            metadata_info = {}
        status = (
            status_map.get(video_name)
            or metadata_info.get("tracking_status")
            or inventory_info.get("tracking_status")
        )
        if status:
            status = str(status)
            inventory_info["tracking_status"] = status

        processed = bool(metadata_info.get("processed", False))
        processed = processed or str(video_name) in processed_names
        if status in completed_statuses:
            processed = True
        elif status in unprocessed_statuses:
            processed = False
        inventory_info["processed"] = processed


def compact_analysis_data_inplace(analysis_data: dict | None) -> dict:
    """Remove duplicated bulky state while preserving canonical tracking access."""
    if not isinstance(analysis_data, dict):
        return {}

    context = state_store.read_memory(analysis_data)
    if isinstance(context, dict) and isinstance(context.get("tracking_results"), dict):
        context["tracking_results"] = tracking_context_summary_for_state(context["tracking_results"])
    if isinstance(context, dict):
        context.pop("artifacts", None)
        context.pop("tracking_model_candidates", None)
        compact_paradigm_context_inplace(context)
        published = context.get("python_repl_results")
        if isinstance(published, list):
            latest_by_id: dict[str, object] = {}
            for item in published:
                if isinstance(item, dict) and item.get("id"):
                    latest_by_id[str(item["id"])] = item
            deduped = [
                item
                for item in published
                if not (
                    isinstance(item, dict)
                    and item.get("id")
                    and latest_by_id.get(str(item["id"])) is not item
                )
            ]
            if len(deduped) != len(published):
                context["python_repl_results"] = deduped
        for key in ("python_repl_logs", "python_repl_results", "python_repl_executions"):
            records = context.get(key)
            if isinstance(records, list):
                del records[:-MAX_PYTHON_REPL_STATE_RECORDS]
        _normalize_pointing_state(context)

    tracking_state = analysis_data.get("tracking_state")
    if isinstance(tracking_state, dict):
        tracking_results = tracking_state.get("tracking_results")
        if isinstance(tracking_results, dict):
            tracking_state["tracking_results"] = {
                str(name): compact_tracking_result_for_state(result)
                for name, result in tracking_results.items()
            }
    _clear_stale_anchor_review_if_completed(analysis_data)
    _sync_video_inventory_statuses(analysis_data)

    videos = (analysis_data.get("video_metadata") or {}).get("videos")
    if isinstance(videos, dict):
        for info in videos.values():
            if isinstance(info, dict):
                info.pop("tracking_results", None)

    return analysis_data
