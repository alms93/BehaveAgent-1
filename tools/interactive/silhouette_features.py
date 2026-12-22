"""Cached per-frame silhouette features for single-animal top-view videos.

Background subtraction against a median background, the largest foreground
blob (optionally inside the arena polygon, widened so rearing on the walls is
kept), and shape features per processed frame. Results are cached next to the
experiment so a study computes them once instead of re-reading every video in
ad hoc REPL loops. An animal that stays in one place for most of the
video becomes part of the median background; check ``valid`` and ``area_px``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from core.video_io import video_capture

FEATURE_VERSION = 1
COLUMNS = (
    "frame_index",
    "time_s",
    "valid",
    "area_px",
    "cx",
    "cy",
    "bbox_w",
    "bbox_h",
    "major_px",
    "minor_px",
    "elongation",
    "orientation_deg",
    "solidity",
    "perimeter_px",
    "circularity",
    "speed_px_per_s",
)


def _median_background(cap: cv2.VideoCapture, n_frames: int, samples: int) -> np.ndarray:
    idx = np.unique(np.linspace(0, max(n_frames - 1, 0), num=max(3, samples)).astype(int))
    frames = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if not frames:
        raise ValueError("Could not read frames for the background model.")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def _arena_mask(
    shape: tuple[int, int], polygon: Sequence[Sequence[float]] | None, widen: float
) -> np.ndarray | None:
    if polygon is None or len(polygon) < 3:
        return None
    pts = np.asarray(polygon, dtype=np.float32)
    centre = pts.mean(axis=0)
    pts = centre + (pts - centre) * (1.0 + widen)
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
    return mask


def _order_polygon(points: Iterable[Sequence[float]]) -> list[list[float]]:
    pts = np.asarray(list(points), dtype=float)
    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    return pts[np.argsort(angles)].tolist()


def _features(mask: np.ndarray) -> dict[str, float] | None:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    blob = (labels == biggest).astype(np.uint8)
    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = float(stats[biggest, cv2.CC_STAT_AREA])
    m = cv2.moments(blob, binaryImage=True)
    if m["m00"] <= 0:
        return None
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
    common = math.sqrt(max(0.0, ((mu20 - mu02) / 2) ** 2 + mu11**2))
    lam1, lam2 = (mu20 + mu02) / 2 + common, max((mu20 + mu02) / 2 - common, 1e-9)
    major, minor = 4 * math.sqrt(lam1), 4 * math.sqrt(lam2)
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    perimeter = float(cv2.arcLength(contour, True))
    return {
        "area_px": area,
        "cx": cx,
        "cy": cy,
        "bbox_w": float(stats[biggest, cv2.CC_STAT_WIDTH]),
        "bbox_h": float(stats[biggest, cv2.CC_STAT_HEIGHT]),
        "major_px": major,
        "minor_px": minor,
        "elongation": major / max(minor, 1e-9),
        "orientation_deg": math.degrees(0.5 * math.atan2(2 * mu11, mu20 - mu02)),
        "solidity": area / hull_area if hull_area > 0 else float("nan"),
        "perimeter_px": perimeter,
        "circularity": 4 * math.pi * area / (perimeter**2) if perimeter > 0 else float("nan"),
    }


def compute_video_silhouette_features(
    video_path: str,
    *,
    stride: int = 2,
    max_frames: int | None = None,
    arena_polygon: Sequence[Sequence[float]] | None = None,
    arena_widen: float = 0.08,
    threshold: float | None = None,
    min_area_px: int = 30,
    background_samples: int = 60,
    cache_dir: str | os.PathLike[str] | None = None,
    force: bool = False,
):
    """Return a pandas DataFrame with one row per processed frame (see ``COLUMNS``)."""
    import pandas as pd

    video_path = str(video_path)
    stride = max(1, int(stride))
    params = {
        "version": FEATURE_VERSION,
        "stride": stride,
        "max_frames": max_frames,
        "arena_polygon": [list(map(float, p)) for p in arena_polygon] if arena_polygon else None,
        "arena_widen": arena_widen,
        "threshold": threshold,
        "min_area_px": min_area_px,
        "background_samples": background_samples,
        "video": os.path.realpath(video_path),
        "mtime": os.path.getmtime(video_path),
    }
    digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]
    cache_path = None
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f"{Path(video_path).stem}_silhouette_s{stride}_{digest}.npz"
        if cache_path.exists() and not force:
            with np.load(cache_path, allow_pickle=False) as z:
                frame = pd.DataFrame({c: z[c] for c in COLUMNS})
                cached_threshold = float(z["threshold"]) if "threshold" in z.files else None
            frame["valid"] = frame["valid"].astype(bool)
            frame["frame_index"] = frame["frame_index"].astype(int)
            frame.attrs.update(cache_path=str(cache_path), threshold=cached_threshold, cached=True)
            return frame

    with video_capture(video_path) as cap:
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
        background = _median_background(cap, n_frames, background_samples)
        arena = _arena_mask(
            background.shape, _order_polygon(arena_polygon) if arena_polygon else None, arena_widen
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        def diff_of(frame_bgr: np.ndarray) -> np.ndarray:
            gray = cv2.GaussianBlur(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            d = cv2.absdiff(gray, background)
            return cv2.bitwise_and(d, arena) if arena is not None else d

        if threshold is None:
            sample_idx = np.unique(np.linspace(0, max(n_frames - 1, 0), num=40).astype(int))
            values = []
            for i in sample_idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, frame = cap.read()
                if ok:
                    values.append(diff_of(frame).ravel())
            pooled = np.concatenate(values) if values else np.zeros(1, np.uint8)
            otsu, _ = cv2.threshold(pooled.reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            threshold = float(min(max(otsu, 15.0), 80.0))

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        limit = n_frames if max_frames is None else min(n_frames, int(max_frames))
        rows: list[dict[str, float]] = []
        index = 0
        while index < limit:
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride == 0:
                mask = (diff_of(frame) > threshold).astype(np.uint8) * 255
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                feats = _features(mask)
                row = {c: float("nan") for c in COLUMNS}
                row.update(frame_index=float(index), time_s=index / fps, valid=0.0)
                if feats is not None and feats["area_px"] >= min_area_px:
                    row.update(feats)
                    row["valid"] = 1.0
                rows.append(row)
            index += 1
    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    step_s = stride / fps
    frame["speed_px_per_s"] = np.hypot(frame["cx"].diff(), frame["cy"].diff()) / step_s
    frame["valid"] = frame["valid"].astype(bool)
    frame["frame_index"] = frame["frame_index"].astype(int)
    frame.attrs.update(threshold=threshold, fps=fps)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(cache_path.stem + ".tmp.npz")
        np.savez_compressed(tmp, threshold=threshold, **{c: frame[c].to_numpy() for c in COLUMNS})
        os.replace(tmp, cache_path)
        frame.attrs["cache_path"] = str(cache_path)
    return frame


def compute_silhouette_features_many(
    jobs: list[dict[str, Any]],
    *,
    workers: int = 4,
):
    """Run ``compute_video_silhouette_features`` for several videos in parallel threads.

    Each job is the keyword arguments for one video; returns one DataFrame with a
    ``video`` column, in job order.
    """
    import pandas as pd

    def run(job: dict[str, Any]):
        frame = compute_video_silhouette_features(**job)
        frame.insert(0, "video", Path(job["video_path"]).name)
        return frame

    with ThreadPoolExecutor(max_workers=max(1, min(int(workers), len(jobs) or 1))) as pool:
        frames = list(pool.map(run, jobs))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["video", *COLUMNS])
