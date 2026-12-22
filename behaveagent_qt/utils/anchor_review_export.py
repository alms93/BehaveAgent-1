"""Export marked anchor-review frames and crops (used by AnchorReviewDialog)."""

from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np

from core.file_store import atomic_write_json
from core.media_review import write_review_image


def _draw_anchor_x(
    image_bgr: np.ndarray,
    point_xy: np.ndarray,
    color: tuple[int, int, int] = (0, 0, 255),
) -> np.ndarray:
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr
    marked = image_bgr.copy()
    x = int(round(float(point_xy[0])))
    y = int(round(float(point_xy[1])))
    cv2.drawMarker(
        marked,
        (x, y),
        color,
        markerType=cv2.MARKER_TILTED_CROSS,
        markerSize=18,
        thickness=2,
        line_type=cv2.LINE_AA,
    )
    return marked


def _extract_bgr_crop(frame_bgr: np.ndarray, point: np.ndarray, size: int) -> np.ndarray:
    crop = np.zeros((size, size, 3), dtype=np.uint8)
    if frame_bgr is None or frame_bgr.size == 0 or np.isnan(point).any():
        return crop
    h, w = frame_bgr.shape[:2]
    cx, cy = int(round(float(point[0]))), int(round(float(point[1])))
    half = size // 2
    src_x1 = max(0, cx - half)
    src_y1 = max(0, cy - half)
    src_x2 = min(w, cx + half + 1)
    src_y2 = min(h, cy + half + 1)
    dst_x1 = max(0, half - cx)
    dst_y1 = max(0, half - cy)
    patch = frame_bgr[src_y1:src_y2, src_x1:src_x2]
    ph, pw = patch.shape[:2]
    use_h = min(ph, size - dst_y1)
    use_w = min(pw, size - dst_x1)
    if use_h > 0 and use_w > 0:
        crop[dst_y1 : dst_y1 + use_h, dst_x1 : dst_x1 + use_w] = patch[:use_h, :use_w]
    return crop


def _safe_prefix(name: str) -> str:
    s = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(name)).strip("_")
    return s or "anchor_review"


def export_anchor_review_bundle(
    *,
    output_dir: str,
    artifact_prefix: str,
    frame_indices: list[int],
    frames_bgr: list[np.ndarray],
    anchor_coords_flat: np.ndarray,
    label_order: list[str],
    source_crop_size: int,
    model_crop_size: int | None = None,
) -> dict[str, Any]:
    """
    For each sampled frame slot and feature with a valid anchor, write a marked full frame
    and a square crop (optionally resized to model_crop_size).

    anchor_coords_flat: (num_video_frames, n_features * 2); indexing uses video frame indices
    from frame_indices.
    """
    n_feat = len(label_order)
    if anchor_coords_flat.ndim != 2 or anchor_coords_flat.shape[1] != n_feat * 2:
        raise ValueError(
            f"anchor_coords_flat expected shape (F, {n_feat * 2}), got {anchor_coords_flat.shape}"
        )
    if len(frame_indices) != len(frames_bgr):
        raise ValueError("frame_indices and frames_bgr must have the same length")

    src_sz = int(source_crop_size)
    if src_sz < 32:
        src_sz = 32
    if src_sz % 2 == 0:
        src_sz += 1

    m_sz = int(model_crop_size) if model_crop_size is not None else src_sz
    if m_sz < 32:
        m_sz = 32
    if m_sz % 2 == 0:
        m_sz += 1

    prefix = _safe_prefix(artifact_prefix)
    export_root = os.path.join(output_dir, f"{prefix}_anchor_review")
    raw_dir = os.path.join(export_root, "raw_frames")
    crop_dir = os.path.join(export_root, "localizer_crops")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(crop_dir, exist_ok=True)

    counts: dict[str, int] = {label: 0 for label in label_order}
    exported_raw_paths: list[str] = []
    exported_crop_paths: list[str] = []

    n_video = int(anchor_coords_flat.shape[0])
    for slot_i, video_fi in enumerate(int(x) for x in frame_indices):
        if video_fi < 0 or video_fi >= n_video:
            continue
        frame_bgr = frames_bgr[slot_i]
        row = anchor_coords_flat[video_fi].astype(np.float32)
        coords = row.reshape(n_feat, 2)
        for feat_idx, label in enumerate(label_order):
            point = coords[feat_idx]
            if np.isnan(point).any():
                continue
            safe_label = _safe_prefix(label) or f"feature_{feat_idx}"
            counts[label] = counts.get(label, 0) + 1

            raw_marked = _draw_anchor_x(frame_bgr, point)
            half = src_sz // 2
            h, w = frame_bgr.shape[:2]
            x1 = int(np.clip(round(float(point[0])) - half, 0, max(w - 1, 0)))
            y1 = int(np.clip(round(float(point[1])) - half, 0, max(h - 1, 0)))
            x2 = min(w, x1 + src_sz)
            y2 = min(h, y1 + src_sz)
            x1 = max(0, x2 - src_sz)
            y1 = max(0, y2 - src_sz)
            cv2.rectangle(raw_marked, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), (0, 255, 255), 1)
            cv2.putText(
                raw_marked,
                f"{label} video_frame {int(video_fi)}",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            raw_path = os.path.join(raw_dir, f"{safe_label}__vf_{int(video_fi):05d}.png")
            write_review_image(raw_path, raw_marked)
            exported_raw_paths.append(raw_path)

            raw_crop = _extract_bgr_crop(frame_bgr, point, src_sz)
            if m_sz != src_sz:
                crop_bgr = cv2.resize(raw_crop, (m_sz, m_sz), interpolation=cv2.INTER_LINEAR)
            else:
                crop_bgr = raw_crop
            center_xy = np.array([m_sz / 2.0, m_sz / 2.0], dtype=np.float32)
            crop_marked = _draw_anchor_x(crop_bgr, center_xy)
            cv2.putText(
                crop_marked,
                f"{label} vf {int(video_fi)}",
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            crop_path = os.path.join(crop_dir, f"{safe_label}__vf_{int(video_fi):05d}.png")
            write_review_image(crop_path, crop_marked)
            exported_crop_paths.append(crop_path)

    index_path = os.path.join(export_root, "index.json")
    export_info: dict[str, Any] = {
        "enabled": True,
        "export_root": export_root,
        "raw_frames_dir": raw_dir,
        "localizer_crops_dir": crop_dir,
        "source_crop_size": src_sz,
        "model_crop_size": m_sz,
        "raw_frame_count": len(exported_raw_paths),
        "localizer_crop_count": len(exported_crop_paths),
        "counts_by_feature": counts,
        "sample_raw_frame_paths": exported_raw_paths[: min(10, len(exported_raw_paths))],
        "sample_localizer_crop_paths": exported_crop_paths[: min(10, len(exported_crop_paths))],
    }
    atomic_write_json(index_path, export_info, newline=False)
    export_info["index_path"] = index_path
    return export_info
