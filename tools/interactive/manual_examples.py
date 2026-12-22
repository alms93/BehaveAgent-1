"""Prepare and interpret user-reviewed PaintPoint reference examples."""

import math
import os

import cv2
import numpy as np

from core.file_store import atomic_save_array
from core.video_io import video_capture
from tools.interactive.grounding_tool import (
    GroundingTracking,
    normalize_feature_name,
)
from tools.interactive.saved_anchors import _build_anchor_review_request
from tools.interactive.video_selection import _get_long_term_memory_dir


def _paintpoint_manual_example_label_order(tracking_objects: list[dict]) -> list[str]:
    labels: list[str] = []
    multi = len(tracking_objects or []) > 1
    for obj in tracking_objects or []:
        obj_name = normalize_feature_name(obj.get("name") or "object")
        for kp in obj.get("keypoints") or []:
            kp_name = normalize_feature_name(kp.get("name") or "keypoint")
            labels.append(f"{obj_name}_{kp_name}" if multi else kp_name)
    return labels


def _paintpoint_example_frame_indices(video_path: str, count: int) -> tuple[list[int], int]:
    with video_capture(video_path) as cap:
        if not cap.isOpened():
            return [], 0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        return [], 0
    count = max(1, min(5, int(count or 1), total))
    if count == 1:
        return [max(0, total // 2)], total
    vals = np.linspace(0, max(total - 1, 0), num=count + 2)[1:-1]
    return sorted({int(round(v)) for v in vals})[:count], total


def _maybe_build_paintpoint_manual_example_request(
    *,
    analysis_data: dict,
    tracker: GroundingTracking,
    video_path: str,
    tracking_objects: list[dict],
    original_tracking_request: dict,
) -> dict | None:
    if str(getattr(tracker, "grounding_backend", "")).strip().lower() != "paintpoint":
        return None
    if not bool(getattr(tracker, "paintpoint_use_manual_examples", False)):
        return None
    if analysis_data.get("paintpoint_manual_examples"):
        return None
    label_order = _paintpoint_manual_example_label_order(tracking_objects)
    if not label_order:
        return None
    frame_indices, total_frames = _paintpoint_example_frame_indices(
        video_path,
        int(getattr(tracker, "paintpoint_manual_example_count", 1) or 1),
    )
    if not frame_indices or total_frames <= 0:
        return None
    root = os.path.join(_get_long_term_memory_dir(analysis_data), "paintpoint_manual_examples")
    os.makedirs(root, exist_ok=True)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    anchor_coords = np.full((int(total_frames), len(label_order) * 2), np.nan, dtype=np.float32)
    anchor_coords_path = os.path.join(root, f"{stem}_manual_examples.npy")
    atomic_save_array(anchor_coords_path, anchor_coords)
    color_map = tracker.get_label_color_map(label_order)
    request = _build_anchor_review_request(
        mode="paintpoint_manual_examples",
        entries=[
            {
                "display_name": f"{os.path.basename(video_path)} PaintPoint examples",
                "video_path": video_path,
                "label_order": label_order,
                "sampled_frame_indices": [int(v) for v in frame_indices],
                "anchor_coords_path": anchor_coords_path,
                "color_map": color_map,
                "n_instances": 1,
                "instance_size": len(label_order),
                "tracking_objects": tracking_objects,
            }
        ],
        raw_video_path=video_path,
        tracking_objects=tracking_objects,
    )
    request["original_tracking_request"] = dict(original_tracking_request)
    request["message"] = (
        "PaintPoint manual example labeling is ready. Place the requested dots on "
        "the example frame(s); BA will use clean, dot-overlaid, and green-screen "
        "crop-matched examples to guide PaintPoint on the remaining anchor frames."
    )
    request["target_anchor_count"] = int(analysis_data.get("target_anchor_count", 40) or 40)
    return request


def _tracking_keypoint_aliases(tracking_objects: list[dict], label: str) -> list[str]:
    aliases = [normalize_feature_name(label)]
    normalized_label = normalize_feature_name(label)
    for obj in tracking_objects or []:
        obj_name = normalize_feature_name(obj.get("name") or "object")
        for kp in obj.get("keypoints") or []:
            kp_name = normalize_feature_name(kp.get("name") or "keypoint")
            if normalized_label == normalize_feature_name(f"{obj_name}_{kp_name}"):
                aliases.append(kp_name)
    return aliases


def _decode_video_frame_bgr(video_path: str, frame_idx: int) -> np.ndarray | None:
    with video_capture(video_path) as cap:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        return frame if ok else None


def _paintpoint_manual_examples_from_review(review_request: dict) -> list[dict]:
    examples: list[dict] = []
    tracking_objects = review_request.get("tracking_objects") or []
    for entry in review_request.get("entries") or []:
        video_path = entry.get("video_path") or review_request.get("raw_video_path")
        reviewed_path = entry.get("reviewed_anchor_path") or entry.get("anchor_coords_path")
        label_order = list(entry.get("label_order") or [])
        frame_indices = [int(v) for v in entry.get("sampled_frame_indices") or []]
        if not video_path or not reviewed_path or not os.path.exists(reviewed_path):
            continue
        coords = np.load(reviewed_path).astype(np.float32)
        for frame_idx in frame_indices:
            if frame_idx < 0 or frame_idx >= coords.shape[0]:
                continue
            frame = _decode_video_frame_bgr(video_path, frame_idx)
            if frame is None:
                continue
            row = coords[frame_idx].reshape(len(label_order), 2)
            points: dict[str, list[float]] = {}
            for label, point in zip(label_order, row):
                if not np.isfinite(point).all():
                    continue
                xy = [float(point[0]), float(point[1])]
                for alias in _tracking_keypoint_aliases(tracking_objects, label):
                    points.setdefault(alias, xy)
            if points:
                examples.append(
                    {
                        "image_bgr": frame,
                        "points": points,
                        "frame_index": int(frame_idx),
                        "video_path": str(video_path),
                    }
                )
    return examples


def _paintpoint_manual_examples_for_object_crops(
    examples: list[dict] | None,
    entries: list[dict] | None,
    *,
    point_labels: list[str] | None = None,
    object_name: str | None = None,
) -> list[dict]:
    """Convert full-frame manual examples into the same object crop space as PaintPoint anchors."""
    usable_entries = []
    for entry in entries or []:
        transform = entry.get("transform") or {}
        try:
            bounds = [
                int(transform["crop_x1"]),
                int(transform["crop_y1"]),
                int(transform["crop_x2"]),
                int(transform["crop_y2"]),
            ]
        except Exception:
            continue
        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            continue
        usable_entries.append((int(entry.get("raw_frame_idx", 0) or 0), bounds))
    if not usable_entries:
        return list(examples or [])

    normalized_labels = [normalize_feature_name(label) for label in (point_labels or [])]
    normalized_object = normalize_feature_name(object_name or "")
    cropped_examples: list[dict] = []
    for example in examples or []:
        frame = np.asarray(example.get("image_bgr"), dtype=np.uint8)
        points = example.get("points")
        if frame.ndim != 3 or frame.shape[2] != 3 or not isinstance(points, dict):
            cropped_examples.append(example)
            continue
        frame_idx = int(example.get("frame_index", 0) or 0)
        source_frame_idx, bounds = min(
            usable_entries,
            key=lambda item: abs(int(item[0]) - frame_idx),
        )
        normalized_points = {normalize_feature_name(key): value for key, value in points.items()}
        selected_points: dict[str, np.ndarray] = {}
        for label in normalized_labels:
            prefixed = normalize_feature_name(f"{normalized_object}_{label}") if normalized_object else ""
            value = normalized_points.get(prefixed) if prefixed else None
            if value is None:
                value = normalized_points.get(label)
            try:
                point = np.asarray(value, dtype=np.float32).reshape(-1)[:2]
            except Exception:
                continue
            if point.size == 2 and np.isfinite(point).all():
                selected_points[label] = point
        if not normalized_labels:
            for key, value in normalized_points.items():
                try:
                    point = np.asarray(value, dtype=np.float32).reshape(-1)[:2]
                except Exception:
                    continue
                if point.size == 2 and np.isfinite(point).all():
                    selected_points[key] = point

        x1, y1, x2, y2 = [float(value) for value in bounds]
        if selected_points:
            point_arr = np.stack(list(selected_points.values()), axis=0)
            bbox_side = max(1.0, x2 - x1, y2 - y1)
            context = bbox_side * 0.10
            x1 = min(x1, float(np.min(point_arr[:, 0])) - context)
            y1 = min(y1, float(np.min(point_arr[:, 1])) - context)
            x2 = max(x2, float(np.max(point_arr[:, 0])) + context)
            y2 = max(y2, float(np.max(point_arr[:, 1])) + context)
        h, w = frame.shape[:2]
        crop_x1 = max(0, min(max(int(w) - 1, 0), int(math.floor(x1))))
        crop_y1 = max(0, min(max(int(h) - 1, 0), int(math.floor(y1))))
        crop_x2 = max(crop_x1 + 1, min(int(w), int(math.ceil(x2))))
        crop_y2 = max(crop_y1 + 1, min(int(h), int(math.ceil(y2))))
        if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
            cropped_examples.append(example)
            continue
        crop = frame[crop_y1:crop_y2, crop_x1:crop_x2].copy()
        crop_h, crop_w = crop.shape[:2]
        crop_points: dict[str, list[float]] = {}
        for key, point in selected_points.items():
            x = float(point[0]) - float(crop_x1)
            y = float(point[1]) - float(crop_y1)
            if 0 <= x < float(crop_w) and 0 <= y < float(crop_h):
                crop_points[str(key)] = [x, y]
        if selected_points and len(crop_points) != len(selected_points):
            # A partial visual example gives the model a false definition. Do not
            # fall back to a differently scaled full frame.
            continue
        cropped = dict(example)
        cropped["image_bgr"] = crop
        cropped["points"] = crop_points
        cropped["source_crop_frame_index"] = int(source_frame_idx)
        cropped["source_crop_xyxy"] = [int(crop_x1), int(crop_y1), int(crop_x2), int(crop_y2)]
        cropped["coordinate_space"] = "object_crop"
        cropped_examples.append(cropped)
    return cropped_examples


def _paintpoint_manual_context_fraction(
    examples: list[dict] | None,
    entries: list[dict] | None,
    *,
    point_labels: list[str],
    object_name: str,
) -> float:
    """Return isotropic bbox context needed to contain every reviewed landmark."""
    usable_entries = [
        entry for entry in (entries or []) if entry.get("bbox") is not None and len(entry.get("bbox")) == 4
    ]
    if not usable_entries:
        return 0.10
    labels = [normalize_feature_name(label) for label in point_labels]
    normalized_object = normalize_feature_name(object_name)
    required = 0.10
    for example in examples or []:
        frame_idx = int(example.get("frame_index", 0) or 0)
        nearest = min(
            usable_entries,
            key=lambda entry: abs(int(entry.get("raw_frame_idx", 0) or 0) - frame_idx),
        )
        x1, y1, x2, y2 = [float(value) for value in nearest["bbox"]]
        side = max(1.0, x2 - x1, y2 - y1)
        normalized_points = {
            normalize_feature_name(key): value for key, value in (example.get("points") or {}).items()
        }
        for label in labels:
            prefixed = normalize_feature_name(f"{normalized_object}_{label}")
            value = normalized_points.get(prefixed)
            if value is None:
                value = normalized_points.get(label)
            try:
                point = np.asarray(value, dtype=np.float32).reshape(-1)[:2]
            except Exception:
                continue
            if point.size != 2 or not np.isfinite(point).all():
                continue
            outside = max(
                0.0,
                x1 - float(point[0]),
                float(point[0]) - x2,
                y1 - float(point[1]),
                float(point[1]) - y2,
            )
            required = max(required, outside / side + 0.10)
    return float(required)


def _expand_paintpoint_entries_for_manual_examples(
    examples: list[dict] | None,
    entries: list[dict] | None,
    frames_by_index: dict[int, np.ndarray],
    *,
    point_labels: list[str],
    object_name: str,
) -> list[dict]:
    """Expand every target ROI by the manual example's required object-relative context."""
    context_fraction = _paintpoint_manual_context_fraction(
        examples,
        entries,
        point_labels=point_labels,
        object_name=object_name,
    )
    expanded: list[dict] = []
    for entry in entries or []:
        bbox = entry.get("bbox")
        frame_idx = int(entry.get("raw_frame_idx", 0) or 0)
        frame = frames_by_index.get(frame_idx)
        if frame is None or bbox is None or len(bbox) != 4:
            expanded.append(entry)
            continue
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [float(value) for value in bbox]
        pad = max(1.0, x2 - x1, y2 - y1) * float(context_fraction)
        crop_x1 = max(0, int(math.floor(x1 - pad)))
        crop_y1 = max(0, int(math.floor(y1 - pad)))
        crop_x2 = min(int(w), int(math.ceil(x2 + pad)))
        crop_y2 = min(int(h), int(math.ceil(y2 + pad)))
        if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
            expanded.append(entry)
            continue
        next_entry = dict(entry)
        next_entry["crop"] = frame[crop_y1:crop_y2, crop_x1:crop_x2].copy()
        next_transform = dict(entry.get("transform") or {})
        next_transform.update(
            {
                "crop_x1": int(crop_x1),
                "crop_y1": int(crop_y1),
                "crop_x2": int(crop_x2),
                "crop_y2": int(crop_y2),
            }
        )
        next_entry["transform"] = next_transform
        next_entry["manual_context_fraction"] = float(context_fraction)
        expanded.append(next_entry)
    return expanded
