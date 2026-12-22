"""Locate, validate and persist sparse anchor coordinates and mask sidecars."""

import hashlib
import json
import os
from datetime import datetime

import cv2
import numpy as np

from core.file_store import atomic_write_json
from core.mask_geometry import mask_bbox_xyxy as _mask_bbox_xyxy
from core.mask_store import load_sparse_mask_sidecar, save_sparse_mask_sidecar
from core.tracking_progress import tracking_diagnostic
from core.tracking_schema import (
    sparse_tracking_group_layout as _sparse_tracking_group_layout,
)
from core.video_io import video_capture
from tools.interactive.video_selection import _experiment_root_from_analysis


def _every_n_from_anchor_count(video_path: str, target_count: int) -> int:
    """Compute the frame sampling interval from a target anchor count."""
    with video_capture(video_path) as cap:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        return 1
    return max(1, total // max(1, int(target_count or 1)))


def _saved_anchor_json_search_roots(analysis_data: dict, video_path: str) -> list[str]:
    roots: list[str] = []
    for candidate in (
        _experiment_root_from_analysis(analysis_data),
        os.path.dirname(os.path.abspath(os.path.expanduser(video_path))) if video_path else None,
    ):
        if candidate and os.path.isdir(candidate) and candidate not in roots:
            roots.append(candidate)
    return roots


def _saved_anchor_video_matches(payload: dict, video_path: str) -> bool:
    saved_path = payload.get("video_path")
    if not saved_path:
        return False
    current_abs = os.path.abspath(os.path.expanduser(str(video_path)))
    saved_abs = os.path.abspath(os.path.expanduser(str(saved_path)))
    return (
        os.path.exists(current_abs)
        and os.path.exists(saved_abs)
        and os.path.realpath(current_abs) == os.path.realpath(saved_abs)
    )


def _find_saved_anchor_json(
    analysis_data: dict,
    video_path: str,
    expected_label_order: list[str],
    request_fingerprint: str | None = None,
) -> tuple[str, dict] | None:
    if str(os.environ.get("TRACKING_REUSE_SAVED_ANCHORS", "1")).strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        return None
    if bool(analysis_data.get("force_reground_anchors", False)):
        return None
    expected = list(expected_label_order)
    best: tuple[int, float, str, dict] | None = None
    video_stem = os.path.splitext(os.path.basename(video_path))[0].lower()
    for root in _saved_anchor_json_search_roots(analysis_data, video_path):
        for dirpath, _, filenames in os.walk(root):
            for filename in filenames:
                lower = filename.lower()
                if not lower.endswith("_anchors.json") and lower != "anchors.json":
                    continue
                path = os.path.join(dirpath, filename)
                # Experiment folders can contain other tools' similarly named files.
                try:
                    with open(path, "r", encoding="utf-8") as handle:
                        payload = json.load(handle)
                    if not isinstance(payload, dict) or int(payload.get("version", 0) or 0) != 1:
                        continue
                except (OSError, TypeError, ValueError, OverflowError, RecursionError):
                    continue
                if not isinstance(payload.get("label_order"), list):
                    continue
                labels = [str(v) for v in payload["label_order"]]
                if labels != expected:
                    continue
                saved_fingerprint = payload.get("request_fingerprint")
                if saved_fingerprint and request_fingerprint and saved_fingerprint != request_fingerprint:
                    continue
                if not isinstance(payload.get("anchors"), dict) or not payload["anchors"]:
                    continue
                if not _saved_anchor_video_matches(payload, video_path):
                    continue
                name_priority = 1 if os.path.splitext(lower)[0].startswith(video_stem) else 0
                try:
                    mtime = float(os.path.getmtime(path))
                except OSError:
                    mtime = 0.0
                if best is None or (name_priority, mtime) > best[:2]:
                    best = (name_priority, mtime, path, payload)
    if best is None:
        return None
    return best[2], best[3]


GROUNDED_ANCHORS_SUFFIX = "_grounded_anchors.json"


def _anchor_request_fingerprint(tracker, tracking_objects: list[dict], target_anchor_count, every_n) -> str:
    """Identity of a grounding request: saved anchors are reused only for the same request."""
    pointer = getattr(tracker, "gemini_pointer", None)
    payload = {
        "backend": str(getattr(tracker, "grounding_backend", "") or ""),
        "pointing_model": str(
            getattr(pointer, "model", "") or os.environ.get("GEMINI_POINTING_MODEL", "") or ""
        ),
        "image_model": str(os.environ.get("GEMINI_IMAGE_MODEL", "") or ""),
        "objects": tracking_objects or [],
        "target_anchor_count": int(target_anchor_count or 0),
        "every_n": int(every_n or 0),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _persist_grounded_anchors(
    video_path: str,
    output_context: dict,
    label_order: list[str],
    anchor_coords,
    object_masks_path: str | None,
    tracking_objects: list[dict],
    request_fingerprint: str | None,
) -> str | None:
    """Save freshly grounded anchors in the saved-anchor format; never raises."""
    try:
        expected = list(_sparse_tracking_group_layout(tracking_objects)[0])
        if [str(v) for v in label_order] != [str(v) for v in expected]:
            return None
        coords = np.asarray(anchor_coords, dtype=np.float32)
        n_labels = len(expected)
        anchors: dict[str, list] = {}
        for frame_idx in range(coords.shape[0]):
            row = coords[frame_idx]
            points = []
            for label_idx in range(n_labels):
                x, y = float(row[label_idx * 2]), float(row[label_idx * 2 + 1])
                points.append([x, y] if np.isfinite(x) and np.isfinite(y) else None)
            if any(point is not None for point in points):
                anchors[str(frame_idx)] = points
        if not anchors:
            return None
        payload = {
            "version": 1,
            "source": "behaveagent_grounding",
            "video_path": os.path.abspath(os.path.expanduser(str(video_path))),
            "label_order": expected,
            "anchors": anchors,
            "request_fingerprint": request_fingerprint,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        if object_masks_path:
            payload["object_masks_path"] = str(object_masks_path)
        path = os.path.join(
            output_context["video_dir"], f"{output_context['artifact_prefix']}{GROUNDED_ANCHORS_SUFFIX}"
        )
        atomic_write_json(path, payload, indent=None, newline=False)
        tracking_diagnostic(f"[saved anchors] grounded anchors saved for reuse: {path}")
        return path
    except Exception as exc:  # noqa: BLE001 - saving for reuse must never break tracking
        tracking_diagnostic(f"[saved anchors] could not save grounded anchors: {type(exc).__name__}: {exc}")
        return None


def _video_props_for_saved_anchors(video_path: str) -> tuple[int, int, int, float]:
    with video_capture(video_path) as cap:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if total_frames <= 0:
        raise ValueError(f"Could not read frame count for saved-anchor video: {video_path}")
    return total_frames, width, height, fps


def _anchor_array_from_saved_json(
    payload: dict, total_frames: int, label_order: list[str]
) -> tuple[np.ndarray, list[int]]:
    saved_labels = [str(v) for v in payload.get("label_order") or []]
    if saved_labels != list(label_order):
        raise ValueError("Saved anchor labels do not match the current tracking request.")
    n_labels = len(saved_labels)
    anchor_coords = np.full((int(total_frames), n_labels * 2), np.nan, dtype=np.float32)
    sampled: list[int] = []
    anchors = payload.get("anchors") or {}
    for frame_str, points in anchors.items():
        frame_idx = int(frame_str)
        if frame_idx < 0 or frame_idx >= int(total_frames):
            continue
        if not isinstance(points, list) or len(points) != n_labels:
            raise ValueError(
                f"Saved anchor frame {frame_idx} has {len(points) if isinstance(points, list) else 'invalid'} point(s), expected {n_labels}."
            )
        any_valid = False
        for label_idx, xy in enumerate(points):
            if xy is None:
                continue
            if not isinstance(xy, (list, tuple)) or len(xy) != 2:
                continue
            x = float(xy[0])
            y = float(xy[1])
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            anchor_coords[frame_idx, label_idx * 2] = x
            anchor_coords[frame_idx, label_idx * 2 + 1] = y
            any_valid = True
        if any_valid:
            sampled.append(frame_idx)
    return anchor_coords, sorted(set(sampled))


def _saved_anchor_masks_path(payload: dict, json_path: str) -> str | None:
    raw = payload.get("object_masks_path")
    if not raw:
        return None
    path = os.path.abspath(os.path.expanduser(str(raw)))
    if not os.path.isfile(path):
        rel = os.path.abspath(os.path.join(os.path.dirname(json_path), str(raw)))
        path = rel if os.path.isfile(rel) else path
    return path if os.path.isfile(path) else None


def _object_boxes_from_saved_masks(
    masks_path: str | None,
    *,
    total_frames: int,
    n_instances: int,
) -> np.ndarray | None:
    if not masks_path or not os.path.isfile(masks_path) or int(n_instances) <= 0:
        return None
    try:
        data = load_sparse_mask_sidecar(masks_path)
        frame_indices = np.asarray(data["frame_indices"], dtype=np.int64)
        masks = np.asarray(data["masks"])
        valid = np.asarray(data["valid"]).astype(bool)
        if masks.ndim != 4 or masks.shape[1] < int(n_instances):
            return None
        boxes = np.full((int(total_frames), int(n_instances), 4), np.nan, dtype=np.float32)
        for local_idx, frame_idx_raw in enumerate(frame_indices):
            frame_idx = int(frame_idx_raw)
            if frame_idx < 0 or frame_idx >= int(total_frames):
                continue
            if local_idx >= masks.shape[0]:
                continue
            for obj_idx in range(int(n_instances)):
                if (
                    local_idx < valid.shape[0]
                    and obj_idx < valid.shape[1]
                    and not bool(valid[local_idx, obj_idx])
                ):
                    continue
                bbox = _mask_bbox_xyxy(masks[local_idx, obj_idx])
                if bbox is not None:
                    boxes[frame_idx, obj_idx] = np.asarray(bbox, dtype=np.float32)
        return boxes if np.isfinite(boxes).any() else None
    except Exception as exc:
        tracking_diagnostic(f"[saved anchors] ignoring mask sidecar '{masks_path}': {exc}")
        return None


def _group_anchor_phase(
    parent: dict,
    group: dict,
    index: int,
    *,
    output_context: dict,
    labels: list[str],
    anchors: np.ndarray,
    anchor_path: str,
) -> dict:
    """Keep labels, reviewed coordinates and both warm starts in the same group."""
    from tools.interactive.model_reuse import _select_group_warm_starts

    size = len(labels)
    if anchors.ndim != 2 or anchors.shape[1] != size * 2 or not size:
        raise ValueError("Training group labels and anchor coordinates do not match.")
    phase = {
        **parent,
        **output_context,
        "label_order": labels,
        "all_labels": sorted(set(labels)),
        "feature_tuples": [(name, name) for name in labels],
        "anchor_coords": anchors,
        "anchor_coords_path": anchor_path,
    }
    count = int(group.get("n_instances") or len(group.get("instance_names") or []) or 1)
    if count < 1 or size % count:
        count = 1
    phase["n_instances"] = count
    phase["instance_size"] = size // count
    phase["permutation_invariant"] = count > 1 and bool(group.get("permutation_invariant"))
    inherited = parent.get("unordered_keypoint_groups") if labels == parent.get("label_order") else None
    phase["unordered_keypoint_groups"] = list(group.get("unordered_keypoint_groups", inherited) or [])
    phase["instance_names"] = list(group.get("instance_names") or [])
    for key in ("training_groups", "per_object_label_ranges", "object_boxes_array", "reviewed_anchor_path"):
        phase.pop(key, None)
    # Never associate the merged sidecar with only a subset of its columns.
    for key in ("object_boxes_path", "object_masks_path"):
        phase.pop(key, None)
        if group.get(key):
            phase[key] = group[key]
    _select_group_warm_starts(phase, index)
    return phase


def _retain_refinement_groups(merged: dict, parts: list[dict]) -> None:
    """Keep the column ranges and checkpoint associations for the next training pass."""
    groups = []
    offset = 0
    box = 0
    for part in parts:
        labels = list(part["label_order"])
        count = max(1, int(part.get("n_instances") or 1))
        end = offset + 2 * len(labels)
        groups.append(
            {
                "labels": labels,
                "instance_names": list(part.get("instance_names") or []),
                "n_instances": count,
                "instance_size": len(labels) // count,
                "permutation_invariant": bool(part.get("permutation_invariant")),
                "unordered_keypoint_groups": list(part.get("unordered_keypoint_groups") or []),
                "col_start": offset,
                "col_end": end,
                "box_start": box,
                "box_end": box + count,
                "object_boxes_path": part.get("object_boxes_path"),
                "object_masks_path": part.get("object_masks_path"),
            }
        )
        offset = end
        box += count

    merged["training_groups"] = groups
    merged["n_instances"] = box
    merged["instance_size"] = 0
    merged["permutation_invariant"] = False
    merged["unordered_keypoint_groups"] = []
    merged["sampled_frame_indices"] = sorted(
        {int(frame) for part in parts for frame in part.get("sampled_frame_indices") or []}
    )
    for key in ("instance_names", "object_boxes_path", "object_boxes_array", "object_masks_path"):
        merged.pop(key, None)
    for key in ("behaveagent_warm_start_model_path", "behaveagent_crop_warm_start_model_path"):
        merged.pop(key, None)
        merged[key + "s_by_group"] = [part.get(key) or "" for part in parts]


def _build_anchor_review_request(
    mode: str,
    entries: list[dict],
    raw_video_path: str | None = None,
    tracking_objects: list[dict] | None = None,
) -> dict:
    request = {
        "anchor_review_required": True,
        "mode": mode,
        "raw_video_path": raw_video_path,
        "entries": entries,
    }
    if tracking_objects:
        request["tracking_objects"] = tracking_objects
    return request


def _save_sparse_object_masks_sidecar(
    output_path: str,
    object_masks_by_frame: list[dict[int, np.ndarray]],
    *,
    total_frames: int,
    frame_shape: tuple[int, int],
) -> str | None:
    h, w = int(frame_shape[0]), int(frame_shape[1])
    if h <= 0 or w <= 0 or not object_masks_by_frame:
        return None
    frame_indices = sorted(
        {
            int(frame_idx)
            for mask_map in object_masks_by_frame
            for frame_idx, mask in (mask_map or {}).items()
            if 0 <= int(frame_idx) < int(total_frames)
            and np.asarray(mask).ndim == 2
            and np.any(np.asarray(mask) > 0)
        }
    )
    if not frame_indices:
        return None
    index_by_frame = {frame_idx: idx for idx, frame_idx in enumerate(frame_indices)}
    masks = np.zeros((len(frame_indices), len(object_masks_by_frame), h, w), dtype=np.uint8)
    valid = np.zeros((len(frame_indices), len(object_masks_by_frame)), dtype=np.uint8)
    for obj_idx, mask_map in enumerate(object_masks_by_frame):
        for frame_idx_raw, mask in (mask_map or {}).items():
            frame_idx = int(frame_idx_raw)
            sparse_idx = index_by_frame.get(frame_idx)
            if sparse_idx is None:
                continue
            mask_arr = (np.asarray(mask) > 0).astype(np.uint8)
            if mask_arr.ndim != 2 or not np.any(mask_arr):
                continue
            if mask_arr.shape != (h, w):
                mask_arr = cv2.resize(mask_arr, (w, h), interpolation=cv2.INTER_NEAREST)
            if not np.any(mask_arr):
                continue
            masks[sparse_idx, obj_idx] = mask_arr
            valid[sparse_idx, obj_idx] = 1
    if not np.any(valid):
        return None
    return save_sparse_mask_sidecar(
        output_path,
        frame_indices=np.asarray(frame_indices, dtype=np.int64),
        masks=masks,
        valid=valid,
        total_frames=int(total_frames),
        height=h,
        width=w,
    )


def _slice_sparse_object_masks_file(
    source_path: str | None,
    output_path: str,
    object_start: int,
    object_end: int,
) -> str | None:
    if not source_path or not os.path.exists(source_path):
        return None
    try:
        start = max(0, int(object_start))
        data = load_sparse_mask_sidecar(source_path)
        full_count = int(np.asarray(data["masks"]).shape[1])
        end = min(int(object_end), full_count)
        if end <= start:
            return None
        data = load_sparse_mask_sidecar(source_path, object_slice=slice(start, end))
        sliced_masks = np.asarray(data["masks"], dtype=np.uint8)
        sliced_valid = np.asarray(data["valid"], dtype=np.uint8)
        if not np.any(sliced_valid):
            return None
        return save_sparse_mask_sidecar(
            output_path,
            frame_indices=np.asarray(data["frame_indices"], dtype=np.int64),
            masks=sliced_masks,
            valid=sliced_valid,
            total_frames=np.asarray(data["total_frames"], dtype=np.int64),
            height=np.asarray(data["height"], dtype=np.int64),
            width=np.asarray(data["width"], dtype=np.int64),
        )
    except Exception as exc:
        tracking_diagnostic(f"[sparse seg] Ignoring object mask sidecar '{source_path}': {exc}")
        return None
