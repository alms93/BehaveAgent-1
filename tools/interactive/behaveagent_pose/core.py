"""Shared pose datasets, network definitions and geometry primitives."""

from __future__ import annotations

import math
import os
import random
import re
from dataclasses import dataclass

import cv2
import numpy as np

from core.runtime_settings import settings_bool

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
except Exception:  # pragma: no cover
    torch = None
    nn = None
    F = None
    DataLoader = None
    Dataset = object
    WeightedRandomSampler = None


_NNModuleBase = nn.Module if nn is not None else object


def _pose_flag(name: str, *, default: bool) -> bool:
    return settings_bool(os.environ.get(name), default=default)


def _detector_sigma_divisor() -> float:
    return max(1.0, float(os.environ.get("BEHAVEAGENT_POSE_DETECTOR_SIGMA_HEATMAP_DIVISOR", "64.0")))


def _crop_sigma_divisor() -> float:
    return max(1.0, float(os.environ.get("BEHAVEAGENT_POSE_CROP_SIGMA_HEATMAP_DIVISOR", "32.0")))


def _resize_frame(frame_rgb: np.ndarray, size: int) -> np.ndarray:
    resized = cv2.resize(frame_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    return (resized.astype(np.float32) / 255.0).astype(np.float32)


def _dataloader_worker_kwargs(num_workers: int) -> dict:
    """Extra DataLoader kwargs that only apply with worker processes. Training
    runs many short epochs over a small anchor set, so persistent_workers keeps
    the workers alive across epochs (avoids respawn-per-epoch) and prefetch_factor
    lets each worker stage batches ahead so the GPU never waits on augmentation."""
    if int(num_workers) <= 0:
        return {}
    kwargs = {"persistent_workers": True}
    try:
        prefetch = max(2, int(os.environ.get("BEHAVEAGENT_POSE_DATALOADER_PREFETCH", "4")))
        kwargs["prefetch_factor"] = prefetch
    except Exception:
        pass
    return kwargs


def _alpha_paste(base: np.ndarray, patch: np.ndarray, alpha: np.ndarray, x0: int, y0: int) -> np.ndarray:
    """Alpha-composite ``patch`` (HxWx3, [0,1]) into ``base`` (HxWx3, [0,1]) at
    top-left ``(x0, y0)`` using ``alpha`` (HxW, [0,1]); clipped to base bounds."""
    height, width = base.shape[:2]
    ph, pw = patch.shape[:2]
    bx0, by0 = max(0, int(x0)), max(0, int(y0))
    bx1, by1 = min(width, int(x0) + pw), min(height, int(y0) + ph)
    if bx1 <= bx0 or by1 <= by0:
        return base
    px0, py0 = bx0 - int(x0), by0 - int(y0)
    px1, py1 = px0 + (bx1 - bx0), py0 + (by1 - by0)
    a = alpha[py0:py1, px0:px1][..., None]
    base[by0:by1, bx0:bx1] = base[by0:by1, bx0:bx1] * (1.0 - a) + patch[py0:py1, px0:px1] * a
    return base


def _cue_center_xy(size: int, center_local: np.ndarray | None) -> tuple[float, float]:
    cx = cy = float(size) / 2.0
    if center_local is not None:
        arr = np.asarray(center_local, dtype=np.float32).reshape(-1)
        if arr.size >= 2 and np.isfinite(arr[:2]).all():
            cx, cy = float(arr[0]), float(arr[1])
    return cx, cy


def _make_cue_channel(size: int, center_local: np.ndarray | None, sigma: float) -> np.ndarray:
    """Gaussian instance cue at the target crop center/detection center."""
    cx, cy = _cue_center_xy(size, center_local)
    s = max(1.0, float(sigma))
    # A 2D isotropic Gaussian is separable: exp(-(dx^2+dy^2)/2s^2) =
    # exp(-dx^2/2s^2) * exp(-dy^2/2s^2). Two 1D exps + an outer product is exact
    # and ~size/2 times fewer exp() calls than evaluating the full grid.
    coords = np.arange(size, dtype=np.float32)
    gx = np.exp(-((coords - cx) ** 2) / (2.0 * s * s))
    gy = np.exp(-((coords - cy) ** 2) / (2.0 * s * s))
    return np.outer(gy, gx).astype(np.float32)


def _make_relative_cue_xy(size: int, center_local: np.ndarray | None) -> np.ndarray:
    """Two coordinate channels: normalized dx/dy from the instance cue center."""
    cx, cy = _cue_center_xy(size, center_local)
    coords = np.arange(size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    denom = max((float(size) - 1.0) * 0.5, 1.0)
    dx = np.clip((xx - cx) / denom, -1.0, 1.0)
    dy = np.clip((yy - cy) / denom, -1.0, 1.0)
    return np.stack([dx, dy], axis=2).astype(np.float32)


def _make_center_heatmap(
    heatmap_size: int,
    input_size: int,
    centers_xy: np.ndarray,
    valid: np.ndarray,
    sigma: float,
) -> np.ndarray:
    heatmap = np.zeros((1, heatmap_size, heatmap_size), dtype=np.float32)
    yy, xx = np.meshgrid(
        np.arange(heatmap_size, dtype=np.float32),
        np.arange(heatmap_size, dtype=np.float32),
        indexing="ij",
    )
    for center, ok in zip(centers_xy, valid):
        if not bool(ok) or np.isnan(center).any():
            continue
        cx = float(center[0]) * float(heatmap_size) / max(float(input_size), 1.0) - 0.5
        cy = float(center[1]) * float(heatmap_size) / max(float(input_size), 1.0) - 0.5
        if cx < 0 or cy < 0 or cx > heatmap_size - 1 or cy > heatmap_size - 1:
            continue
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))
        max_val = float(g.max())
        if max_val > 0:
            heatmap[0] = np.maximum(heatmap[0], (g / max_val).astype(np.float32))
    return heatmap


def _make_keypoint_heatmaps(
    heatmap_size: int,
    input_size: int,
    points_xy: np.ndarray,
    valid: np.ndarray,
    sigma: float,
) -> np.ndarray:
    heatmaps = np.zeros((points_xy.shape[0], heatmap_size, heatmap_size), dtype=np.float32)
    yy, xx = np.meshgrid(
        np.arange(heatmap_size, dtype=np.float32),
        np.arange(heatmap_size, dtype=np.float32),
        indexing="ij",
    )
    for idx, (pt, ok) in enumerate(zip(points_xy, valid)):
        if not bool(ok) or np.isnan(pt).any():
            continue
        cx = float(pt[0]) * float(heatmap_size) / max(float(input_size), 1.0) - 0.5
        cy = float(pt[1]) * float(heatmap_size) / max(float(input_size), 1.0) - 0.5
        if cx < 0 or cy < 0 or cx > heatmap_size - 1 or cy > heatmap_size - 1:
            continue
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))
        max_val = float(g.max())
        if max_val > 0:
            heatmaps[idx] = (g / max_val).astype(np.float32)
    return heatmaps


_UNORDERED_ALIAS_SUFFIXES = "abcdefghijklmnopqrstuvwxyz"
_UNORDERED_ALIAS_DROP_TOKENS = {
    "left",
    "right",
    "lhs",
    "rhs",
    "l",
    "r",
}


def _unordered_slot_suffix(slot_idx: int) -> str:
    slot_idx = int(slot_idx)
    if slot_idx < len(_UNORDERED_ALIAS_SUFFIXES):
        return _UNORDERED_ALIAS_SUFFIXES[slot_idx]
    first = _UNORDERED_ALIAS_SUFFIXES[(slot_idx // len(_UNORDERED_ALIAS_SUFFIXES)) - 1]
    second = _UNORDERED_ALIAS_SUFFIXES[slot_idx % len(_UNORDERED_ALIAS_SUFFIXES)]
    return first + second


def _label_tokens(label: str) -> list[str]:
    return [token for token in re.split(r"[_\W]+", str(label).strip().lower()) if token]


def _bilateral_label_base(first: str, second: str) -> str | None:
    """Require a single opposing side token and an otherwise identical landmark.

    Preserve object IDs and digit indices. For example, forelegL4 pairs with
    forelegR4, while forelegR3 and hindlegR4 denote different landmarks.
    """

    def tokens(name: str) -> list[str]:
        # Split mixed-case side markers before folding case in _label_tokens.
        name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name)
        return _label_tokens(re.sub(r"(?<=[LR])(?=\d)", "_", name))

    a, b = tokens(first), tokens(second)
    if len(a) != len(b) or len(a) < 2:
        return None
    differing = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(differing) != 1:
        return None
    index = differing[0]
    if {a[index], b[index]} not in ({"left", "right"}, {"l", "r"}, {"lhs", "rhs"}):
        return None
    return "_".join(a[:index] + a[index + 1 :])


def _compatible_pair(first: str, second: str, *, saved: bool = False) -> bool:
    """Require the same landmark and object, allowing anonymous channel suffixes."""
    if _bilateral_label_base(first, second):
        return True
    a, b = _label_tokens(first), _label_tokens(second)
    if len(a) < 2 or len(a) != len(b) or a[:-1] != b[:-1]:
        return False
    if {a[-1], b[-1]} == {"a", "b"}:
        return True
    # Previous releases used both "part_slot_1" and "part1". A bare
    # numerical suffix can also denote a fixed segment, so only accept the
    # latter convention for a pair already stored by the model.
    if len(a) >= 3 and a[-2] == "slot" and {a[-1], b[-1]} == {"1", "2"}:
        return True
    if not saved:
        return False
    if {a[-1], b[-1]} == {"1", "2"}:
        return True
    return len(a[-1]) > 1 and a[-1][:-1] == b[-1][:-1] and {a[-1][-1], b[-1][-1]} == {"1", "2"}


def _strip_unordered_identity_tokens(tokens: list[str]) -> list[str]:
    stripped = [token for token in tokens if token not in _UNORDERED_ALIAS_DROP_TOKENS]
    return stripped or list(tokens)


def _common_prefix_tokens(token_groups: list[list[str]]) -> list[str]:
    if not token_groups:
        return []
    prefix: list[str] = []
    for values in zip(*token_groups):
        if len(set(values)) != 1:
            break
        prefix.append(values[0])
    return prefix


def _unordered_alias_base(labels: list[str]) -> str:
    if len(labels) == 2 and (base := _bilateral_label_base(*labels)):
        return base
    token_groups = [_label_tokens(label) for label in labels]
    stripped = [_strip_unordered_identity_tokens(tokens) for tokens in token_groups]
    if stripped and all(tokens == stripped[0] for tokens in stripped):
        base_tokens = stripped[0]
    else:
        base_tokens = _common_prefix_tokens(stripped) or _common_prefix_tokens(token_groups)
    base = "_".join(token for token in base_tokens if token)
    return base or "unordered_point"


def _dedupe_label(label: str, used: set[str]) -> str:
    base = str(label)
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _nms_topk_centers(
    heatmap: np.ndarray,
    max_objects: int,
    min_distance_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = heatmap.shape
    work = heatmap.astype(np.float32, copy=True)
    centers = np.full((max_objects, 2), np.nan, dtype=np.float32)
    scores = np.zeros(max_objects, dtype=np.float32)
    radius = max(1, int(round(min_distance_px)))
    for idx in range(max_objects):
        flat = int(np.argmax(work))
        py = flat // w
        px = flat % w
        score = float(work[py, px])
        if not np.isfinite(score) or score <= 1e-6:
            break
        wy0 = max(0, py - 2)
        wy1 = min(h, py + 3)
        wx0 = max(0, px - 2)
        wx1 = min(w, px + 3)
        patch = np.maximum(work[wy0:wy1, wx0:wx1].astype(np.float64), 0.0)
        patch_sum = float(patch.sum())
        if patch_sum > 1e-9:
            ys = np.arange(wy0, wy1, dtype=np.float64)
            xs = np.arange(wx0, wx1, dtype=np.float64)
            cx = float((patch.sum(axis=0) * xs).sum() / patch_sum)
            cy = float((patch.sum(axis=1) * ys).sum() / patch_sum)
        else:
            cx, cy = float(px), float(py)
        centers[idx] = [cx, cy]
        scores[idx] = score
        y0 = max(0, py - radius)
        y1 = min(h, py + radius + 1)
        x0 = max(0, px - radius)
        x1 = min(w, px + radius + 1)
        yy, xx = np.meshgrid(np.arange(y0, y1), np.arange(x0, x1), indexing="ij")
        mask = (yy - py) ** 2 + (xx - px) ** 2 <= radius**2
        region = work[y0:y1, x0:x1]
        region[mask] = -1.0
        work[y0:y1, x0:x1] = region
    return centers, scores


def _fill_short_gaps(track: np.ndarray, max_gap: int) -> np.ndarray:
    if max_gap <= 0:
        return track
    filled = track.copy()
    valid = ~np.isnan(filled).any(axis=1)
    if int(valid.sum()) < 2:
        return filled
    valid_idx = np.where(valid)[0]
    for a, b in zip(valid_idx[:-1], valid_idx[1:]):
        gap = int(b - a - 1)
        if gap <= 0 or gap > max_gap:
            continue
        for f in range(a + 1, b):
            alpha = (f - a) / float(b - a)
            filled[f] = (1.0 - alpha) * filled[a] + alpha * filled[b]
    return filled


def _crop_from_points(
    points_xy: np.ndarray,
    valid: np.ndarray,
    frame_h: int,
    frame_w: int,
    min_side: float,
    pad_frac: float = 0.40,
    center_xy: np.ndarray | None = None,
) -> tuple[int, int, int, int] | None:
    pts = points_xy[valid]
    if pts.size == 0:
        return None
    center_arr = None if center_xy is None else np.asarray(center_xy, dtype=np.float32)
    if center_arr is not None and center_arr.shape == (2,) and not np.isnan(center_arr).any():
        cx = float(center_arr[0])
        cy = float(center_arr[1])
    else:
        cx = float(np.mean(pts[:, 0]))
        cy = float(np.mean(pts[:, 1]))
    span_x = float(np.max(pts[:, 0]) - np.min(pts[:, 0])) if pts.shape[0] > 1 else 0.0
    span_y = float(np.max(pts[:, 1]) - np.min(pts[:, 1])) if pts.shape[0] > 1 else 0.0
    side = max(float(min_side), span_x * (1.0 + 2.0 * pad_frac), span_y * (1.0 + 2.0 * pad_frac), 32.0)
    return _crop_from_center_size(np.array([cx, cy], dtype=np.float32), side, frame_h, frame_w)


def _crop_from_center_size(
    center_xy: np.ndarray,
    side: float,
    frame_h: int,
    frame_w: int,
) -> tuple[int, int, int, int]:
    side = max(16.0, float(side))
    half = side / 2.0
    cx, cy = float(center_xy[0]), float(center_xy[1])
    x1 = int(math.floor(cx - half))
    y1 = int(math.floor(cy - half))
    x2 = int(math.ceil(cx + half))
    y2 = int(math.ceil(cy + half))
    if x1 < 0:
        x2 -= x1
        x1 = 0
    if y1 < 0:
        y2 -= y1
        y1 = 0
    if x2 > frame_w:
        shift = x2 - frame_w
        x1 = max(0, x1 - shift)
        x2 = frame_w
    if y2 > frame_h:
        shift = y2 - frame_h
        y1 = max(0, y1 - shift)
        y2 = frame_h
    if x2 <= x1:
        x2 = min(frame_w, x1 + 1)
    if y2 <= y1:
        y2 = min(frame_h, y1 + 1)
    return int(x1), int(y1), int(x2), int(y2)


def _jitter_crop(
    crop: tuple[int, int, int, int],
    frame_h: int,
    frame_w: int,
    scale_range: float,
    translate_frac: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = crop
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = max(float(x2 - x1), float(y2 - y1), 1.0)
    side *= random.uniform(max(0.5, 1.0 - scale_range), 1.0 + scale_range)
    jitter = side * translate_frac
    cx += random.uniform(-jitter, jitter)
    cy += random.uniform(-jitter, jitter)
    return _crop_from_center_size(np.array([cx, cy], dtype=np.float32), side, frame_h, frame_w)


def _median_object_side(
    observations_by_frame: dict[int, list["_PoseObservation"]],
    frame_shape: tuple[int, int],
    side_multiplier: float = 1.75,
    min_side: float = 48.0,
) -> float:
    """Robust fixed crop side from anchor geometry.

    The crop-pose model now trains on a single square side per model.  Estimate
    that side from centered anchor extents rather than per-sample spans so GUI
    training matches inference geometry: the detector supplies a center and the
    pose model sees a fixed-size crop around that center.
    """
    sides: list[float] = []
    multiplier = max(1.0, float(side_multiplier))
    for obs in observations_by_frame.values():
        for item in obs:
            pts = np.asarray(item.keypoints, dtype=np.float32)
            valid = np.asarray(item.valid, dtype=bool).reshape(-1)
            if pts.ndim == 2 and pts.shape[1] == 2:
                valid_mask = np.zeros(pts.shape[0], dtype=bool)
                valid_mask[: min(valid.shape[0], pts.shape[0])] = valid[: min(valid.shape[0], pts.shape[0])]
                finite_pts = pts[valid_mask & np.isfinite(pts).all(axis=1)]
            else:
                finite_pts = np.empty((0, 2), dtype=np.float32)
            center = np.asarray(
                getattr(item, "center", np.array([np.nan, np.nan], dtype=np.float32)), dtype=np.float32
            ).reshape(-1)[:2]
            bbox = _clean_object_bbox(getattr(item, "object_bbox", None))
            candidates: list[float] = []
            if finite_pts.shape[0] >= 1:
                if center.shape != (2,) or not np.isfinite(center).all():
                    center = finite_pts.mean(axis=0).astype(np.float32)
                offsets = np.abs(finite_pts - center[None, :])
                candidates.append(2.0 * float(np.max(offsets)))
                if finite_pts.shape[0] >= 2:
                    span = finite_pts.max(axis=0) - finite_pts.min(axis=0)
                    candidates.append(float(np.max(span)))
            if bbox is not None:
                bx1, by1, bx2, by2 = [float(v) for v in bbox]
                if center.shape != (2,) or not np.isfinite(center).all():
                    center = np.array([(bx1 + bx2) * 0.5, (by1 + by2) * 0.5], dtype=np.float32)
                corners = np.asarray([[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]], dtype=np.float32)
                candidates.append(2.0 * float(np.max(np.abs(corners - center[None, :]))))
                candidates.append(max(float(bx2 - bx1), float(by2 - by1)))
            if candidates:
                sides.append(max(candidates) * multiplier)
    if sides:
        arr = np.asarray(sides, dtype=np.float32)
        side = float(np.percentile(arr, 95))
        return max(float(min_side), side)
    h, w = frame_shape
    return max(float(min_side), max(float(h), float(w)) / 6.0)


def _augment_detector_sample(
    frame_rgb: np.ndarray,
    points_xy: np.ndarray,
    valid: np.ndarray,
    params: dict,
):
    """Identity-agnostic augmentation for the BehaveAgent detector dataset.

    Geometric (affine: scale/rotate/translate) is applied jointly to image and
    keypoints. Photometric ops are image-only. Horizontal flip is intentionally
    NOT included: the VLM's keypoint-to-channel assignment is not stable, so
    flip-with-pair-swap would impose left/right semantics that don't hold.

    Returns aug_frame (uint8 RGB), aug_points (float32, original-frame coords),
    and aug_valid (bool, with out-of-frame keypoints zeroed out).
    """
    h, w = frame_rgb.shape[:2]
    aug_frame = frame_rgb
    aug_points = points_xy.astype(np.float32, copy=True)
    aug_valid = valid.astype(bool, copy=True)

    if params.get("affine_p", 0.9) > 0 and random.random() < params["affine_p"]:
        scale = random.uniform(1.0 - params["scale_range"], 1.0 + params["scale_range"])
        angle = random.uniform(-params["rotate_deg"], params["rotate_deg"])
        tx = random.uniform(-params["translate_frac"], params["translate_frac"]) * float(w)
        ty = random.uniform(-params["translate_frac"], params["translate_frac"]) * float(h)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        aug_frame = cv2.warpAffine(
            aug_frame,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        if aug_valid.any():
            mask = aug_valid
            pts_h = np.hstack([aug_points[mask], np.ones((int(mask.sum()), 1), dtype=np.float32)])
            transformed = (M.astype(np.float32) @ pts_h.T).T
            aug_points[mask] = transformed
            in_frame = (
                (aug_points[:, 0] >= 0)
                & (aug_points[:, 0] < w)
                & (aug_points[:, 1] >= 0)
                & (aug_points[:, 1] < h)
            )
            aug_valid = aug_valid & in_frame

    if params.get("color_p", 0.8) > 0 and random.random() < params["color_p"]:
        img = aug_frame.astype(np.float32)
        b_delta = random.uniform(-params["brightness"], params["brightness"]) * 255.0
        c_factor = 1.0 + random.uniform(-params["contrast"], params["contrast"])
        img = (img - 127.5) * c_factor + 127.5 + b_delta
        if params.get("saturation", 0.0) > 0 or params.get("hue", 0.0) > 0:
            img = np.clip(img, 0, 255).astype(np.uint8)
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
            if params.get("saturation", 0.0) > 0:
                s_factor = 1.0 + random.uniform(-params["saturation"], params["saturation"])
                hsv[..., 1] = np.clip(hsv[..., 1] * s_factor, 0, 255)
            if params.get("hue", 0.0) > 0:
                h_shift = random.uniform(-params["hue"], params["hue"]) * 180.0
                hsv[..., 0] = (hsv[..., 0] + h_shift) % 180.0
            img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
        aug_frame = np.clip(img, 0, 255).astype(np.uint8)

    if params.get("blur_p", 0.3) > 0 and random.random() < params["blur_p"]:
        if random.random() < 0.5:
            k = random.choice([3, 5, 7])
            kernel = np.zeros((k, k), dtype=np.float32)
            angle = random.uniform(0, 180)
            ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            for i in range(k):
                t = i - (k - 1) / 2.0
                xi = int(round(k / 2.0 + ca * t))
                yi = int(round(k / 2.0 + sa * t))
                if 0 <= xi < k and 0 <= yi < k:
                    kernel[yi, xi] = 1.0
            ksum = kernel.sum()
            if ksum > 0:
                kernel /= ksum
                aug_frame = cv2.filter2D(aug_frame, -1, kernel)
        else:
            sigma = random.uniform(0.5, 1.8)
            aug_frame = cv2.GaussianBlur(aug_frame, (5, 5), sigma)

    if params.get("noise_p", 0.3) > 0 and random.random() < params["noise_p"]:
        sigma = random.uniform(params.get("noise_min", 5.0), params.get("noise_max", 25.0))
        noise = np.random.randn(*aug_frame.shape).astype(np.float32) * sigma
        aug_frame = np.clip(aug_frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if params.get("jpeg_p", 0.2) > 0 and random.random() < params["jpeg_p"]:
        q = random.randint(int(params.get("jpeg_min_q", 50)), int(params.get("jpeg_max_q", 95)))
        bgr = cv2.cvtColor(aug_frame, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            decoded = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if decoded is not None:
                aug_frame = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

    if params.get("dropout_p", 0.3) > 0 and random.random() < params["dropout_p"]:
        n_holes = random.randint(1, int(params.get("dropout_max_holes", 3)))
        max_h = max(1, int(h * float(params.get("dropout_max_frac", 0.1))))
        max_w = max(1, int(w * float(params.get("dropout_max_frac", 0.1))))
        for _ in range(n_holes):
            hh = random.randint(max(1, max_h // 4), max_h)
            ww = random.randint(max(1, max_w // 4), max_w)
            yy = random.randint(0, max(0, h - hh))
            xx = random.randint(0, max(0, w - ww))
            aug_frame[yy : yy + hh, xx : xx + ww] = random.randint(0, 255)

    return aug_frame, aug_points, aug_valid


def _detector_aug_params() -> dict:
    return {
        "affine_p": float(os.environ.get("BEHAVEAGENT_POSE_AUG_AFFINE_P", "0.85")),
        "scale_range": float(os.environ.get("BEHAVEAGENT_POSE_AUG_SCALE", "0.20")),
        "rotate_deg": float(os.environ.get("BEHAVEAGENT_POSE_AUG_ROTATE_DEG", "20")),
        "translate_frac": float(os.environ.get("BEHAVEAGENT_POSE_AUG_TRANSLATE", "0.12")),
        "color_p": float(os.environ.get("BEHAVEAGENT_POSE_AUG_COLOR_P", "0.7")),
        "brightness": float(os.environ.get("BEHAVEAGENT_POSE_AUG_BRIGHTNESS", "0.15")),
        "contrast": float(os.environ.get("BEHAVEAGENT_POSE_AUG_CONTRAST", "0.24")),
        "saturation": float(os.environ.get("BEHAVEAGENT_POSE_AUG_SATURATION", "0.15")),
        "hue": float(os.environ.get("BEHAVEAGENT_POSE_AUG_HUE", "0.03")),
        "blur_p": float(os.environ.get("BEHAVEAGENT_POSE_AUG_BLUR_P", "0.20")),
        "noise_p": float(os.environ.get("BEHAVEAGENT_POSE_AUG_NOISE_P", "0.15")),
        "noise_min": float(os.environ.get("BEHAVEAGENT_POSE_AUG_NOISE_MIN", "3")),
        "noise_max": float(os.environ.get("BEHAVEAGENT_POSE_AUG_NOISE_MAX", "15")),
        "jpeg_p": float(os.environ.get("BEHAVEAGENT_POSE_AUG_JPEG_P", "0.0")),
        "jpeg_min_q": float(os.environ.get("BEHAVEAGENT_POSE_AUG_JPEG_MIN_Q", "60")),
        "jpeg_max_q": float(os.environ.get("BEHAVEAGENT_POSE_AUG_JPEG_MAX_Q", "95")),
        "dropout_p": float(os.environ.get("BEHAVEAGENT_POSE_AUG_DROPOUT_P", "0.0")),
        "dropout_max_holes": float(os.environ.get("BEHAVEAGENT_POSE_AUG_DROPOUT_HOLES", "2")),
        "dropout_max_frac": float(os.environ.get("BEHAVEAGENT_POSE_AUG_DROPOUT_FRAC", "0.08")),
    }


def _scale_detector_aug_params(params: dict, scale: float) -> dict:
    scale = max(0.0, min(1.0, float(scale)))
    if scale >= 0.999:
        return dict(params)
    out = dict(params)
    for key in (
        "affine_p",
        "scale_range",
        "rotate_deg",
        "translate_frac",
        "color_p",
        "brightness",
        "contrast",
        "saturation",
        "hue",
        "blur_p",
        "noise_p",
        "noise_min",
        "noise_max",
        "jpeg_p",
        "dropout_p",
        "dropout_max_frac",
    ):
        if key in out:
            out[key] = float(out[key]) * scale
    return out


def _greedy_assignment(cost: np.ndarray) -> list[tuple[int, int]]:
    """Match the cheapest unused pair first, breaking ties by row then column."""
    candidates = sorted(
        (float(cost[row, col]), row, col) for row in range(cost.shape[0]) for col in range(cost.shape[1])
    )
    pairs = []
    used_rows: set[int] = set()
    used_cols: set[int] = set()
    for _, row, col in candidates:
        if row in used_rows or col in used_cols:
            continue
        used_rows.add(row)
        used_cols.add(col)
        pairs.append((row, col))
    return pairs


def _hungarian_match_keypoints(
    pred_pts: "torch.Tensor",
    target_pts: "torch.Tensor",
    target_valid: "torch.Tensor",
    object_valid: "torch.Tensor",
) -> "torch.Tensor":
    """Per-(batch,object) Hungarian match between predicted keypoint slots and
    *valid* target keypoints, on Euclidean distance.

    Identity-agnostic: there is no fixed mapping between output channel index
    and a specific anatomical keypoint. Each forward pass we re-match.

    pred_pts:     [B, O, K, 2] predicted keypoint positions (any common frame).
    target_pts:   [B, O, K, 2] target keypoint positions (same frame).
    target_valid: [B, O, K]    1.0 for valid target, 0.0 for missing.
    object_valid: [B, O]       1.0 for valid object slot, 0.0 for padding.

    Returns perm: [B, O, K] long tensor. perm[b, o, k] is the target index
    assigned to predicted slot k, or -1 if that slot has no match (because
    fewer valid targets than slots, or object_valid=0).
    """
    try:
        from scipy.optimize import linear_sum_assignment
    except Exception:
        linear_sum_assignment = None

    pred_np = pred_pts.detach().float().cpu().numpy()
    tgt_np = target_pts.detach().float().cpu().numpy()
    val_np = target_valid.detach().float().cpu().numpy() > 0.5
    obj_np = object_valid.detach().float().cpu().numpy() > 0.5

    batch_size, object_count, keypoint_count, _ = pred_np.shape
    perm_np = np.full((batch_size, object_count, keypoint_count), -1, dtype=np.int64)
    for batch in range(batch_size):
        for obj in range(object_count):
            if not obj_np[batch, obj]:
                continue
            valid_idx = np.flatnonzero(val_np[batch, obj])
            if valid_idx.size == 0:
                continue
            predicted = pred_np[batch, obj]
            # Break exact distance ties by position, independent of the annotation columns.
            xy = tgt_np[batch, obj][valid_idx]
            valid_idx = valid_idx[np.lexsort((xy[:, 1], xy[:, 0]))]
            targets = tgt_np[batch, obj][valid_idx]
            cost = np.linalg.norm(predicted[:, None, :] - targets[None, :, :], axis=-1)
            if linear_sum_assignment is not None:
                rows, cols = linear_sum_assignment(cost)
                pairs = zip(rows, cols)
            else:
                pairs = _greedy_assignment(cost)
            for row, col in pairs:
                perm_np[batch, obj, row] = valid_idx[col]

    return torch.from_numpy(perm_np).to(pred_pts.device)


def _gather_perm(values: "torch.Tensor", perm: "torch.Tensor") -> "torch.Tensor":
    """Gather along the K dimension using per-(B,O) permutation indices.

    values: [B, O, K, ...]    (... arbitrary trailing dims)
    perm:   [B, O, K]         long, with -1 marking unmatched slots.

    Returns same-shape tensor where out[b, o, k] = values[b, o, perm[b, o, k]],
    with zeros at unmatched slots.
    """
    safe_perm = perm.clamp(min=0)
    expanded = safe_perm
    for _ in range(values.dim() - perm.dim()):
        expanded = expanded.unsqueeze(-1)
    expanded = expanded.expand(*safe_perm.shape, *values.shape[perm.dim() :])
    gathered = torch.gather(values, dim=2, index=expanded)
    matched_mask = perm >= 0
    while matched_mask.dim() < gathered.dim():
        matched_mask = matched_mask.unsqueeze(-1)
    return gathered.masked_fill(~matched_mask, 0)


def _behaveagent_focal_loss(
    logits: "torch.Tensor",
    target: "torch.Tensor",
    alpha: float = 2.0,
    beta: float = 4.0,
) -> "torch.Tensor":
    """Penalty-reduced focal loss for sparse object-center heatmaps.

    Sigmoid+MSE on sparse heatmaps suffers from vanishing gradients: when the
    prediction sits near zero, the gradient at peak pixels is ~2*sigma*(1-sigma)
    which collapses, leaving the head stuck. Focal loss uses log-likelihood,
    so gradients stay alive even at near-zero predictions.
    """
    # In reduced precision the upper clamp rounds to 1, so log(1 - pred)
    # can make a whole batch non-finite even when that term is masked.
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    pred = torch.sigmoid(logits).clamp(1e-7, 1.0 - 1e-7)
    pos_mask = target.eq(1.0).float()
    neg_mask = 1.0 - pos_mask
    neg_weights = torch.pow(1.0 - target, beta)
    pos_loss = torch.log(pred) * torch.pow(1.0 - pred, alpha) * pos_mask
    neg_loss = torch.log(1.0 - pred) * torch.pow(pred, alpha) * neg_weights * neg_mask
    num_pos = pos_mask.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


def _smooth_tracks(coords: np.ndarray, confidence: np.ndarray, window: int) -> tuple[np.ndarray, dict]:
    if window <= 1:
        return coords, {"enabled": False, "reason": "window<=1"}
    window = int(window)
    if window % 2 == 0:
        window += 1
    half = window // 2
    weights = np.arange(1, half + 2, dtype=np.float32)
    kernel = np.concatenate([weights, weights[-2::-1]])
    kernel = kernel / max(float(kernel.sum()), 1e-6)
    # Interpolated placeholders have zero confidence and cannot support a
    # neighboring observation. Never smooth across a break in the track.
    weights = np.clip(np.asarray(confidence, dtype=np.float32), 0.0, 1.0)
    observed = np.isfinite(coords).all(axis=2) & np.isfinite(weights) & (weights > 0)
    weights = np.where(observed, weights, 0)
    segments = np.cumsum(~observed, axis=0)
    numerator = np.zeros_like(coords, dtype=np.float32)
    denominator = np.zeros_like(weights)
    n = len(coords)
    values = np.where(observed[..., None], coords, 0)
    for offset, coefficient in zip(range(-half, half + 1), kernel):
        if abs(offset) >= n:
            continue
        dest = slice(max(0, -offset), n - max(0, offset))
        src = slice(max(0, offset), n - max(0, -offset))
        factor = coefficient * weights[src] * (segments[dest] == segments[src])
        numerator[dest] += factor[..., None] * values[src]
        denominator[dest] += factor
    use = observed & (denominator > 0) & (n >= window)
    out = coords.copy()
    out[use] = numerator[use] / denominator[use, None]
    return out, {
        "enabled": True,
        "window": window,
        "confidence_weighted": True,
        "channels_axes_smoothed": int(2 * use.any(axis=0).sum()),
    }


@dataclass
class _PoseObservation:
    keypoints: np.ndarray
    valid: np.ndarray
    center: np.ndarray
    center_keypoint_index: int | None = None
    object_bbox: np.ndarray | None = None
    keypoints_labeled: bool = True
    mask: np.ndarray | None = None


def _looks_like_center_keypoint(label: str) -> bool:
    tokens = _label_tokens(label)
    token_set = set(tokens)
    if {"centroid", "centre"} & token_set:
        return True
    if "center" not in token_set:
        return False
    if tokens and tokens[-1] == "center":
        return True
    return bool({"body", "torso", "object", "animal", "mass"} & token_set)


def _infer_center_keypoint_indices(label_order: list[str], groups: list[list[int]]) -> list[int | None]:
    out: list[int | None] = []
    for group in groups:
        candidates: list[tuple[int, int]] = []
        for local_idx, label_idx in enumerate(group):
            if label_idx < 0 or label_idx >= len(label_order):
                continue
            label = str(label_order[label_idx]).lower()
            if not _looks_like_center_keypoint(label):
                continue
            priority = 0
            if "body" in label or "centroid" in label or "centre" in label:
                priority = -1
            candidates.append((priority, local_idx))
        out.append(min(candidates)[1] if candidates else None)
    return out


def _observation_center(
    points: np.ndarray,
    valid: np.ndarray,
    center_keypoint_index: int | None = None,
) -> np.ndarray:
    valid_arr = valid.astype(bool, copy=False)
    if center_keypoint_index is not None:
        idx = int(center_keypoint_index)
        if 0 <= idx < points.shape[0] and bool(valid_arr[idx]) and not np.isnan(points[idx]).any():
            return points[idx].astype(np.float32)
    if np.any(valid_arr):
        return points[valid_arr].mean(axis=0).astype(np.float32)
    return np.array([np.nan, np.nan], dtype=np.float32)


def _clean_object_bbox(box) -> np.ndarray | None:
    if box is None:
        return None
    arr = np.asarray(box, dtype=np.float32).reshape(-1)
    if arr.size != 4 or not np.isfinite(arr).all():
        return None
    x1 = float(min(arr[0], arr[2]))
    y1 = float(min(arr[1], arr[3]))
    x2 = float(max(arr[0], arr[2]))
    y2 = float(max(arr[1], arr[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def _mask_bbox_xyxy(mask) -> np.ndarray | None:
    if mask is None:
        return None
    arr = np.asarray(mask) > 0
    if arr.ndim != 2 or not np.any(arr):
        return None
    ys, xs = np.where(arr)
    return np.array(
        [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
        dtype=np.float32,
    )


def _infer_instance_groups(
    label_order: list[str],
    n_instances: int,
    instance_size: int,
) -> list[list[int]]:
    total = len(label_order)
    if n_instances > 1 and instance_size > 0 and total == n_instances * instance_size:
        return [list(range(i * instance_size, (i + 1) * instance_size)) for i in range(n_instances)]
    return [list(range(total))]


def _anchor_observations(
    coords: np.ndarray,
    groups: list[list[int]],
    center_keypoint_indices: list[int | None] | None = None,
    object_boxes: np.ndarray | None = None,
    object_masks: dict | None = None,
) -> dict[int, list[_PoseObservation]]:
    observations: dict[int, list[_PoseObservation]] = {}
    use_boxes = (
        object_boxes is not None
        and object_boxes.ndim == 3
        and object_boxes.shape[0] == coords.shape[0]
        and object_boxes.shape[1] >= len(groups)
        and object_boxes.shape[2] == 4
    )
    for frame_idx in range(coords.shape[0]):
        frame_obs: list[_PoseObservation] = []
        for group_idx, group in enumerate(groups):
            pts = coords[frame_idx, group, :].astype(np.float32)
            valid = ~np.isnan(pts).any(axis=1)
            center_idx = (
                center_keypoint_indices[group_idx]
                if center_keypoint_indices is not None and group_idx < len(center_keypoint_indices)
                else None
            )
            bbox = _clean_object_bbox(object_boxes[frame_idx, group_idx]) if use_boxes else None
            if not np.any(valid) and bbox is None:
                continue
            center = (
                _observation_center(pts, valid, center_idx)
                if np.any(valid)
                else np.array([np.nan, np.nan], dtype=np.float32)
            )
            if np.isnan(center).any() and bbox is not None:
                center = np.array(
                    [(float(bbox[0]) + float(bbox[2])) * 0.5, (float(bbox[1]) + float(bbox[3])) * 0.5],
                    dtype=np.float32,
                )
            frame_obs.append(
                _PoseObservation(
                    pts,
                    valid.astype(bool),
                    center.astype(np.float32),
                    center_keypoint_index=center_idx,
                    object_bbox=bbox,
                    keypoints_labeled=bool(np.any(valid)),
                    mask=(object_masks.get((int(frame_idx), int(group_idx))) if object_masks else None),
                )
            )
        if frame_obs:
            observations[int(frame_idx)] = frame_obs
    return observations


class _BehaveAgentPoseDataset(Dataset):
    def __init__(
        self,
        frames_by_idx: dict[int, np.ndarray],
        observations_by_frame: dict[int, list[_PoseObservation]],
        frame_indices: list[int],
        input_size: int,
        heatmap_size: int,
        sigma: float,
        max_objects: int,
        num_keypoints: int,
        training: bool = True,
        augmentation_scale: float = 1.0,
    ):
        self.frames_by_idx = frames_by_idx
        self.observations_by_frame = observations_by_frame
        self.frame_indices = [int(v) for v in frame_indices]
        self.input_size = int(input_size)
        self.heatmap_size = int(heatmap_size)
        self.sigma = float(sigma)
        self.max_objects = int(max_objects)
        self.num_keypoints = int(num_keypoints)
        self.training = bool(training)
        self.augmentation_scale = max(0.0, min(1.0, float(augmentation_scale)))
        self.aug_params = (
            _scale_detector_aug_params(_detector_aug_params(), self.augmentation_scale)
            if self.training
            else {}
        )

    def __len__(self) -> int:
        return len(self.frame_indices)

    def __getitem__(self, idx: int) -> dict:
        frame_idx = self.frame_indices[idx]
        frame_rgb = self.frames_by_idx[frame_idx]
        obs = self.observations_by_frame.get(frame_idx, [])[: self.max_objects]

        frame_h, frame_w = frame_rgb.shape[:2]
        # Resize to the model input size ONCE, then run all augmentation at input
        # resolution. Augmenting the native-resolution frame and resizing after
        # wasted most of the pipeline's time (warp/noise/jpeg scale with native
        # area); the model only ever sees input_size.
        base_u8 = cv2.resize(frame_rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        sx0 = float(self.input_size) / max(float(frame_w), 1.0)
        sy0 = float(self.input_size) / max(float(frame_h), 1.0)

        augmented = False
        if self.training and obs and self.aug_params:
            augmented = True
            n_obj = len(obs)
            stacked_pts = np.stack([item.keypoints.astype(np.float32) for item in obs], axis=0)
            stacked_valid = np.stack([item.valid.astype(bool) for item in obs], axis=0)
            centers_extra = np.stack([item.center.astype(np.float32) for item in obs], axis=0)
            center_extra_valid = ~np.isnan(centers_extra).any(axis=1)
            bbox_extra = np.full((n_obj, 4, 2), np.nan, dtype=np.float32)
            bbox_valid = np.zeros((n_obj, 4), dtype=bool)
            for i, item in enumerate(obs):
                bbox = _clean_object_bbox(item.object_bbox)
                if bbox is None:
                    continue
                x1, y1, x2, y2 = [float(v) for v in bbox]
                bbox_extra[i] = np.asarray(
                    [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                    dtype=np.float32,
                )
                bbox_valid[i] = True
            pts_with_extra = np.concatenate(
                [stacked_pts, centers_extra[:, None, :], bbox_extra],
                axis=1,
            )
            valid_with_extra = np.concatenate(
                [stacked_valid, center_extra_valid[:, None], bbox_valid],
                axis=1,
            )
            flat_pts = pts_with_extra.reshape(-1, 2)
            flat_valid = valid_with_extra.reshape(-1)
            flat_pts[:, 0] *= sx0
            flat_pts[:, 1] *= sy0
            aug_frame, aug_flat_pts, aug_flat_valid = _augment_detector_sample(
                base_u8, flat_pts, flat_valid, self.aug_params
            )
            base_u8 = aug_frame
            aug_all = aug_flat_pts.reshape(n_obj, self.num_keypoints + 5, 2)
            aug_all_valid = aug_flat_valid.reshape(n_obj, self.num_keypoints + 5)
            aug_pts = aug_all[:, : self.num_keypoints]
            aug_valid_arr = aug_all_valid[:, : self.num_keypoints]
            aug_obs: list[_PoseObservation] = []
            bbox_start = self.num_keypoints + 1
            for i in range(n_obj):
                center = (
                    aug_all[i, self.num_keypoints].astype(np.float32)
                    if bool(aug_all_valid[i, self.num_keypoints])
                    else _observation_center(
                        aug_pts[i],
                        aug_valid_arr[i],
                        obs[i].center_keypoint_index,
                    )
                )
                aug_bbox = None
                corners = aug_all[i, bbox_start : bbox_start + 4]
                corner_valid = aug_all_valid[i, bbox_start : bbox_start + 4]
                finite_corners = corner_valid & (~np.isnan(corners).any(axis=1))
                if np.any(finite_corners):
                    vc = corners[finite_corners]
                    aug_bbox = np.array(
                        [
                            float(vc[:, 0].min()),
                            float(vc[:, 1].min()),
                            float(vc[:, 0].max()),
                            float(vc[:, 1].max()),
                        ],
                        dtype=np.float32,
                    )
                    aug_bbox = _clean_object_bbox(aug_bbox)
                aug_obs.append(
                    _PoseObservation(
                        aug_pts[i],
                        aug_valid_arr[i],
                        center.astype(np.float32),
                        center_keypoint_index=obs[i].center_keypoint_index,
                        object_bbox=aug_bbox,
                        keypoints_labeled=bool(obs[i].keypoints_labeled),
                    )
                )
            obs = aug_obs

        image = (base_u8.astype(np.float32) / 255.0).astype(np.float32)
        # Keypoints are already in input space when augmented; otherwise scale the
        # raw observations from native coords into input space here.
        sx = 1.0 if augmented else sx0
        sy = 1.0 if augmented else sy0

        centers = np.full((self.max_objects, 2), np.nan, dtype=np.float32)
        offsets = np.zeros((self.max_objects, self.num_keypoints, 2), dtype=np.float32)
        kp_valid = np.zeros((self.max_objects, self.num_keypoints), dtype=np.float32)
        kp_supervised = np.zeros((self.max_objects, self.num_keypoints), dtype=np.float32)
        object_valid = np.zeros(self.max_objects, dtype=np.float32)

        for obj_idx, item in enumerate(obs):
            valid = item.valid.astype(bool).copy()
            bbox = _clean_object_bbox(item.object_bbox)
            if not valid.any() and bbox is None:
                continue
            pts = item.keypoints.astype(np.float32).copy()
            scaled = pts.copy()
            scaled[valid, 0] *= sx
            scaled[valid, 1] *= sy
            center = item.center.astype(np.float32, copy=True)
            if np.isnan(center).any():
                center = _observation_center(pts, valid, item.center_keypoint_index)
            center[0] *= sx
            center[1] *= sy
            if np.isnan(center).any():
                continue
            centers[obj_idx] = center
            object_valid[obj_idx] = 1.0
            kp_valid[obj_idx] = valid.astype(np.float32)
            if bool(getattr(item, "keypoints_labeled", True)):
                kp_supervised[obj_idx] = 1.0
            if valid.any():
                offsets[obj_idx, valid] = scaled[valid] - center
        heatmap = _make_center_heatmap(
            self.heatmap_size,
            self.input_size,
            centers,
            object_valid > 0.5,
            self.sigma,
        )
        return {
            "image": torch.from_numpy(image.transpose(2, 0, 1)).float(),
            "center_heatmap": torch.from_numpy(heatmap).float(),
            "centers": torch.from_numpy(np.nan_to_num(centers, nan=0.0)).float(),
            "offsets": torch.from_numpy(offsets).float(),
            "kp_valid": torch.from_numpy(kp_valid).float(),
            "kp_supervised": torch.from_numpy(kp_supervised).float(),
            "object_valid": torch.from_numpy(object_valid).float(),
            "frame_hw": torch.tensor([frame_h, frame_w], dtype=torch.float32),
            "frame_idx": torch.tensor(frame_idx, dtype=torch.long),
        }


class _CropPoseDataset(Dataset):
    def __init__(
        self,
        frames_by_idx: dict[int, np.ndarray],
        observations_by_frame: dict[int, list[_PoseObservation]],
        frame_indices: list[int],
        input_size: int,
        heatmap_size: int,
        sigma: float,
        num_keypoints: int,
        min_crop_side: float,
        training: bool = True,
        cue_conditioned: bool = True,
    ):
        self.samples: list[dict] = []
        self.frames_by_idx = frames_by_idx
        self.input_size = int(input_size)
        self.heatmap_size = int(heatmap_size)
        self.sigma = float(sigma)
        self.num_keypoints = int(num_keypoints)
        self.training = bool(training)
        self.cue_conditioned = bool(cue_conditioned)
        self.cue_sigma = max(2.0, float(input_size) * 0.08)
        # Heavy crop augmentation is the production default: strong enough for
        # small-budget animal-pose training while keeping synthetic distractors off.
        self.distractor_prob = float(os.environ.get("BEHAVEAGENT_POSE_CROP_DISTRACTOR_PROB", "0.0"))
        self.scale_range = float(os.environ.get("BEHAVEAGENT_POSE_CROP_AUG_SCALE", "0.30"))
        self.translate_frac = float(os.environ.get("BEHAVEAGENT_POSE_CROP_AUG_TRANSLATE", "0.12"))
        self.crop_pad_frac = float(os.environ.get("BEHAVEAGENT_POSE_CROP_PAD_FRAC", "0.40"))
        self.brightness = float(os.environ.get("BEHAVEAGENT_POSE_CROP_AUG_BRIGHTNESS", "0.15"))
        self.contrast = float(os.environ.get("BEHAVEAGENT_POSE_CROP_AUG_CONTRAST", "0.24"))
        self.rotate_deg = float(os.environ.get("BEHAVEAGENT_POSE_CROP_AUG_ROTATE_DEG", "20.0"))
        self.blur_p = float(os.environ.get("BEHAVEAGENT_POSE_CROP_AUG_BLUR_P", "0.20"))
        self.small_jitter_px = int(os.environ.get("BEHAVEAGENT_POSE_CROP_AUG_SMALL_JITTER_PX", "12"))
        self.small_jitter_prob = float(os.environ.get("BEHAVEAGENT_POSE_CROP_AUG_SMALL_JITTER_PROB", "1.0"))
        for frame_idx in frame_indices:
            frame = frames_by_idx.get(int(frame_idx))
            if frame is None:
                continue
            frame_h, frame_w = frame.shape[:2]
            frame_obs = list(observations_by_frame.get(int(frame_idx), []))
            for obs in frame_obs:
                center = np.asarray(obs.center, dtype=np.float32).reshape(-1)[:2]
                if center.shape == (2,) and np.isfinite(center).all():
                    crop = _crop_from_center_size(center, float(min_crop_side), frame_h, frame_w)
                else:
                    crop = _crop_from_points(
                        obs.keypoints,
                        obs.valid,
                        frame_h,
                        frame_w,
                        min_crop_side,
                        pad_frac=self.crop_pad_frac,
                        center_xy=None,
                    )
                if crop is None:
                    continue
                self.samples.append(
                    {
                        "frame_idx": int(frame_idx),
                        "crop": crop,
                        "points": obs.keypoints.astype(np.float32),
                        "valid": obs.valid.astype(bool),
                        "center": (
                            np.asarray(obs.center, dtype=np.float32) if obs.center is not None else None
                        ),
                        "mask": (None if getattr(obs, "mask", None) is None else np.asarray(obs.mask)),
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def _composite_distractor(self, image: np.ndarray, local: np.ndarray, in_crop: np.ndarray):
        """Paste a second real animal (a donor crop from the dataset) beside the
        cued target. The donor carries no keypoints, so the model is penalised for
        posing it — forcing it to read the cue. Uses the donor's segmentation mask
        for a clean cutout when available, else a feathered ellipse over its box.
        Target keypoints the donor covers are dropped from supervision (occluded).
        Returns the modified (image, in_crop)."""
        if len(self.samples) < 2:
            return image, in_crop
        donor = self.samples[random.randrange(len(self.samples))]
        dframe = self.frames_by_idx.get(int(donor["frame_idx"]))
        if dframe is None:
            return image, in_crop
        dx1, dy1, dx2, dy2 = donor["crop"]
        patch = dframe[dy1:dy2, dx1:dx2]
        if patch.size == 0 or patch.shape[0] < 4 or patch.shape[1] < 4:
            return image, in_crop
        patch = patch.astype(np.float32) / 255.0
        dh, dw = patch.shape[:2]
        alpha = None
        dmask = donor.get("mask")
        if dmask is not None:
            dm = np.asarray(dmask, dtype=np.float32)
            if dm.ndim == 2:
                if dm.shape[:2] != dframe.shape[:2]:
                    dm = cv2.resize(dm, (dframe.shape[1], dframe.shape[0]), interpolation=cv2.INTER_NEAREST)
                dm = dm[dy1:dy2, dx1:dx2]
                if dm.shape[:2] == (dh, dw) and float(dm.max()) > 0.0:
                    alpha = np.clip(dm, 0.0, 1.0)
        if alpha is None:
            yy, xx = np.ogrid[:dh, :dw]
            ell = ((xx - dw / 2.0) / max(dw * 0.45, 1.0)) ** 2 + ((yy - dh / 2.0) / max(dh * 0.45, 1.0)) ** 2
            alpha = np.clip(1.15 - ell, 0.0, 1.0).astype(np.float32)
        alpha = cv2.GaussianBlur(alpha, (0, 0), max(1.0, min(dh, dw) * 0.06)).astype(np.float32)
        target_long = float(self.input_size) * random.uniform(0.55, 0.95)
        scale = target_long / max(float(max(dh, dw)), 1.0)
        nw, nh = max(4, int(dw * scale)), max(4, int(dh * scale))
        patch = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_LINEAR)
        alpha = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if random.random() < 0.5:
            patch = np.ascontiguousarray(patch[:, ::-1])
            alpha = np.ascontiguousarray(alpha[:, ::-1])
        src_mean = float(patch.mean())
        if src_mean > 1e-3:
            patch = np.clip(patch * (float(image.mean()) / src_mean), 0.0, 1.0).astype(np.float32)
        cx = cy = float(self.input_size) / 2.0
        ang = random.uniform(0.0, 2.0 * math.pi)
        dist = random.uniform(0.18, 0.42) * float(self.input_size)
        x0 = int(cx + math.cos(ang) * dist - nw / 2.0)
        y0 = int(cy + math.sin(ang) * dist - nh / 2.0)
        image = _alpha_paste(np.ascontiguousarray(image), patch, alpha, x0, y0)
        for k in range(self.num_keypoints):
            if not in_crop[k]:
                continue
            ax = int(round(float(local[k, 0]))) - x0
            ay = int(round(float(local[k, 1]))) - y0
            if 0 <= ay < nh and 0 <= ax < nw and float(alpha[ay, ax]) > 0.5:
                in_crop[k] = False
        return image, in_crop

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        frame = self.frames_by_idx[sample["frame_idx"]]
        x1, y1, x2, y2 = sample["crop"]
        if self.training:
            extra_px = max(0, int(self.small_jitter_px))
            if extra_px > 0 and random.random() < self.small_jitter_prob:
                dx = random.randint(-extra_px, extra_px)
                dy = random.randint(-extra_px, extra_px)
                fh, fw = frame.shape[:2]
                x1 = max(0, min(fw - 1, x1 + dx))
                x2 = max(x1 + 1, min(fw, x2 + dx))
                y1 = max(0, min(fh - 1, y1 + dy))
                y2 = max(y1 + 1, min(fh, y2 + dy))
            else:
                x1, y1, x2, y2 = _jitter_crop(
                    (x1, y1, x2, y2),
                    frame.shape[0],
                    frame.shape[1],
                    self.scale_range,
                    self.translate_frac,
                )
        crop = frame[y1:y2, x1:x2]
        crop_h, crop_w = crop.shape[:2]
        image = _resize_frame(crop, self.input_size)
        if self.training:
            contrast = 1.0 + random.uniform(-self.contrast, self.contrast)
            brightness = random.uniform(-self.brightness, self.brightness)
            image = np.clip(image * contrast + brightness, 0.0, 1.0).astype(np.float32)
        points = sample["points"].astype(np.float32).copy()
        valid = sample["valid"].astype(bool).copy()
        local = np.full((self.num_keypoints, 2), np.nan, dtype=np.float32)
        local[valid, 0] = (points[valid, 0] - float(x1)) * float(self.input_size) / max(float(crop_w), 1.0)
        local[valid, 1] = (points[valid, 1] - float(y1)) * float(self.input_size) / max(float(crop_h), 1.0)
        center_local = None
        if self.cue_conditioned:
            c = sample.get("center")
            if c is not None and np.all(np.isfinite(c)):
                center_local = np.array(
                    [
                        (float(c[0]) - float(x1)) * float(self.input_size) / max(float(crop_w), 1.0),
                        (float(c[1]) - float(y1)) * float(self.input_size) / max(float(crop_h), 1.0),
                    ],
                    dtype=np.float32,
                )
        if self.training and float(self.rotate_deg) > 0.0 and np.any(valid):
            angle = random.uniform(-float(self.rotate_deg), float(self.rotate_deg))
            center = (0.5 * float(self.input_size), 0.5 * float(self.input_size))
            mat = cv2.getRotationMatrix2D(center, angle, 1.0).astype(np.float32)
            image = cv2.warpAffine(
                image,
                mat,
                (self.input_size, self.input_size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            ).astype(np.float32)
            pts_h = np.concatenate(
                [local[valid], np.ones((int(np.sum(valid)), 1), dtype=np.float32)],
                axis=1,
            )
            local[valid] = pts_h @ mat.T
            if center_local is not None:
                ch = np.array([[center_local[0], center_local[1], 1.0]], dtype=np.float32)
                center_local = (ch @ mat.T)[0].astype(np.float32)
        if self.training and float(self.blur_p) > 0.0 and random.random() < float(self.blur_p):
            if random.random() < 0.5:
                k = random.choice([3, 5])
                kernel = np.zeros((k, k), dtype=np.float32)
                angle = random.uniform(0.0, 180.0)
                ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
                for i in range(k):
                    t = i - (k - 1) / 2.0
                    xi = int(round((k - 1) / 2.0 + ca * t))
                    yi = int(round((k - 1) / 2.0 + sa * t))
                    if 0 <= xi < k and 0 <= yi < k:
                        kernel[yi, xi] = 1.0
                ksum = float(kernel.sum())
                if ksum > 0:
                    image = cv2.filter2D(image, -1, kernel / ksum).astype(np.float32)
            else:
                sigma = random.uniform(0.4, 1.2)
                image = cv2.GaussianBlur(image, (3, 3), sigma).astype(np.float32)
        in_crop = (
            valid
            & (local[:, 0] >= 0)
            & (local[:, 1] >= 0)
            & (local[:, 0] < self.input_size)
            & (local[:, 1] < self.input_size)
        )
        if (
            self.training
            and self.cue_conditioned
            and self.distractor_prob > 0.0
            and random.random() < self.distractor_prob
        ):
            image, in_crop = self._composite_distractor(image, local, in_crop)
        heatmaps = _make_keypoint_heatmaps(self.heatmap_size, self.input_size, local, in_crop, self.sigma)
        if self.cue_conditioned:
            cue = _make_cue_channel(self.input_size, center_local, self.cue_sigma)
            rel_xy = _make_relative_cue_xy(self.input_size, center_local)
            image = np.concatenate([image, cue[:, :, None], rel_xy], axis=2)
        return {
            "image": torch.from_numpy(image.transpose(2, 0, 1)).float(),
            "target_heatmaps": torch.from_numpy(heatmaps).float(),
            "target_points": torch.from_numpy(np.nan_to_num(local, nan=0.0)).float(),
            "target_valid": torch.from_numpy(in_crop.astype(np.float32)).float(),
        }


class _FPNNeck(_NNModuleBase):
    """Top-down FPN that fuses multi-scale backbone features into a single
    high-resolution feature map at the *shallowest* (highest-resolution) tap.

    For ConvNeXt-tiny with truncate_after=5 we get stage1 (96 ch, /4),
    stage2 (192 ch, /8), stage3 (384 ch, /16). The FPN reduces each to
    `out_channels`, top-down upsamples + adds, then applies a 3x3 smoothing
    conv at the final (highest-res) level.
    """

    def __init__(self, in_channels_high_to_low: list[int], out_channels: int = 96):
        super().__init__()
        groups = min(32, out_channels)
        self.lateral_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c, out_channels, kernel_size=1),
                    nn.GroupNorm(groups, out_channels),
                )
                for c in in_channels_high_to_low
            ]
        )
        self.smooth = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, feats_high_to_low: list["torch.Tensor"]) -> "torch.Tensor":
        laterals = [lc(f) for lc, f in zip(self.lateral_convs, feats_high_to_low)]
        top = laterals[-1]
        for i in range(len(laterals) - 2, -1, -1):
            top = F.interpolate(top, size=laterals[i].shape[2:], mode="bilinear", align_corners=False)
            top = top + laterals[i]
        return self.smooth(top)


def _sorted_pyramid(features: dict[str, "torch.Tensor"]) -> list["torch.Tensor"]:
    """Return list of feature tensors ordered from highest spatial resolution
    (shallowest stage) to lowest (deepest stage)."""
    items = list(features.items())
    items.sort(key=lambda kv: -kv[1].shape[2])
    return [v for _, v in items]


class _BehaveAgentPoseModel(_NNModuleBase):
    def __init__(
        self,
        num_keypoints: int,
        input_size: int,
        heatmap_size: int,
        backbone_name: str = "efficientnet_v2_s",
    ):
        super().__init__()
        from tools.interactive.tracking_refinement import _CropEncoder

        truncate_raw = os.environ.get("BEHAVEAGENT_POSE_TRUNCATE", "5")
        try:
            truncate: int | str | None = int(truncate_raw)
        except ValueError:
            truncate = None if truncate_raw.lower() in {"none", "false", "off", ""} else truncate_raw

        self.input_size = int(input_size)
        self.heatmap_size = int(heatmap_size)
        self.num_keypoints = int(num_keypoints)
        self.encoder = _CropEncoder(
            output_dim=128,
            backbone_name=backbone_name,
            truncate_after=truncate,
        )
        with torch.no_grad():
            _, _, features = self.encoder.extract_backbone_pyramid(
                torch.zeros(1, 3, self.input_size, self.input_size)
            )
        feats_h_to_l = _sorted_pyramid(features)
        in_channels = [int(f.shape[1]) for f in feats_h_to_l]
        fpn_channels = 96
        self.fpn = _FPNNeck(in_channels, out_channels=fpn_channels)
        head_in = fpn_channels + 2
        self.head_proj = nn.Sequential(
            nn.Conv2d(head_in, fpn_channels, kernel_size=3, padding=1),
            nn.GroupNorm(min(32, fpn_channels), fpn_channels),
            nn.ReLU(inplace=True),
        )
        self.center_head = nn.Conv2d(fpn_channels, 1, kernel_size=1)
        self.offset_head = nn.Conv2d(fpn_channels, self.num_keypoints * 2, kernel_size=1)
        self.visibility_head = nn.Conv2d(fpn_channels, self.num_keypoints, kernel_size=1)
        nn.init.constant_(self.center_head.bias, -2.19)

    def load_detector_state(self, state: dict) -> None:
        """Allow obsolete tensors, but never run a detector with uninitialized weights."""
        missing = self.load_state_dict(_checkpoint_weights(state), strict=False).missing_keys
        if missing:
            raise ValueError(
                f"Saved detector checkpoint is missing {len(missing)} tensors including {missing[0]}."
            )

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, features = self.encoder.extract_backbone_pyramid(image)
        feats_h_to_l = _sorted_pyramid(features)
        feat = self.fpn(feats_h_to_l)
        if feat.shape[2] != self.heatmap_size or feat.shape[3] != self.heatmap_size:
            feat = F.interpolate(
                feat,
                size=(self.heatmap_size, self.heatmap_size),
                mode="bilinear",
                align_corners=False,
            )
        b, _, h, w = feat.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=feat.device, dtype=feat.dtype),
            torch.linspace(-1, 1, w, device=feat.device, dtype=feat.dtype),
            indexing="ij",
        )
        coord = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(b, -1, -1, -1)
        feat = self.head_proj(torch.cat([feat, coord], dim=1))
        return (
            self.center_head(feat),
            self.offset_head(feat),
            self.visibility_head(feat),
        )


class _CropPoseModel(_NNModuleBase):
    def __init__(
        self,
        num_keypoints: int,
        input_size: int,
        heatmap_size: int,
        backbone_name: str = "efficientnet_v2_s",
        cue_conditioned: bool = True,
        *,
        relative_cue: bool = True,
    ):
        super().__init__()
        from tools.interactive.tracking_refinement import _CropEncoder

        self.cue_conditioned = bool(cue_conditioned)
        truncate_raw = os.environ.get("BEHAVEAGENT_POSE_CROP_TRUNCATE", "5")
        try:
            truncate: int | str | None = int(truncate_raw)
        except ValueError:
            truncate = None if truncate_raw.lower() in {"none", "false", "off", ""} else truncate_raw
        self.num_keypoints = int(num_keypoints)
        self.input_size = int(input_size)
        self.heatmap_size = int(heatmap_size)
        self.encoder = _CropEncoder(
            output_dim=128,
            backbone_name=backbone_name,
            truncate_after=truncate,
        )
        with torch.no_grad():
            pooled, _, features = self.encoder.extract_backbone_pyramid(
                torch.zeros(1, 3, self.input_size, self.input_size)
            )
        feats_h_to_l = _sorted_pyramid(features)
        in_channels = [int(f.shape[1]) for f in feats_h_to_l]
        fpn_channels = 96
        self.fpn = _FPNNeck(in_channels, out_channels=fpn_channels)
        head_in = fpn_channels + 2
        self.decoder = nn.Sequential(
            nn.Conv2d(head_in, fpn_channels, kernel_size=3, padding=1),
            nn.GroupNorm(min(32, fpn_channels), fpn_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(fpn_channels, self.num_keypoints, kernel_size=1),
        )
        nn.init.constant_(self.decoder[-1].bias, -2.19)
        self.visibility_head = nn.Sequential(
            nn.Linear(int(pooled.shape[1]), 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.num_keypoints),
        )
        self.cue_adapter = None
        if self.cue_conditioned:
            # Early checkpoints use only the Gaussian cue. New models also use
            # horizontal and vertical offsets relative to the same center.
            channels = 6 if relative_cue else 4
            self.cue_adapter = nn.Conv2d(channels, 3, kernel_size=1)
            with torch.no_grad():
                weight = torch.zeros_like(self.cue_adapter.weight)
                for c in range(3):
                    weight[c, c, 0, 0] = 1.0
                self.cue_adapter.weight.copy_(weight)
                self.cue_adapter.bias.zero_()

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cue_conditioned and self.cue_adapter is not None:
            image = self.cue_adapter(image)
        pooled, _, features = self.encoder.extract_backbone_pyramid(image)
        feats_h_to_l = _sorted_pyramid(features)
        feat = self.fpn(feats_h_to_l)
        if feat.shape[2] != self.heatmap_size or feat.shape[3] != self.heatmap_size:
            feat = F.interpolate(
                feat,
                size=(self.heatmap_size, self.heatmap_size),
                mode="bilinear",
                align_corners=False,
            )
        b, _, h, w = feat.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=feat.device, dtype=feat.dtype),
            torch.linspace(-1, 1, w, device=feat.device, dtype=feat.dtype),
            indexing="ij",
        )
        coord = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(b, -1, -1, -1)
        return self.decoder(torch.cat([feat, coord], dim=1)), self.visibility_head(pooled)

    def logits_to_points_soft(
        self, logits: torch.Tensor, output_size: int, temperature: float = 0.08
    ) -> torch.Tensor:
        b, k, h, w = logits.shape
        probs = torch.softmax(logits.view(b, k, -1) / max(float(temperature), 1e-6), dim=-1).view(b, k, h, w)
        yy, xx = torch.meshgrid(
            torch.arange(h, device=logits.device, dtype=torch.float32),
            torch.arange(w, device=logits.device, dtype=torch.float32),
            indexing="ij",
        )
        px = (probs * xx.view(1, 1, h, w)).sum(dim=(2, 3))
        py = (probs * yy.view(1, 1, h, w)).sum(dim=(2, 3))
        scale_x = float(output_size) / max(float(w), 1.0)
        scale_y = float(output_size) / max(float(h), 1.0)
        return torch.stack([(px + 0.5) * scale_x, (py + 0.5) * scale_y], dim=-1)

    def logits_to_points_local(
        self, logits: torch.Tensor, output_size: int, half_window: int = 3
    ) -> torch.Tensor:
        b, k, h, w = logits.shape
        flat = logits.view(b, k, -1)
        argmax = flat.argmax(dim=-1)
        py = (argmax // w).long()
        px = (argmax % w).long()
        yy, xx = torch.meshgrid(
            torch.arange(h, device=logits.device, dtype=torch.float32),
            torch.arange(w, device=logits.device, dtype=torch.float32),
            indexing="ij",
        )
        yy = yy.view(1, 1, h, w)
        xx = xx.view(1, 1, h, w)
        mask = (torch.abs(yy - py.float().view(b, k, 1, 1)) <= float(half_window)) & (
            torch.abs(xx - px.float().view(b, k, 1, 1)) <= float(half_window)
        )
        neg_inf = torch.finfo(logits.dtype).min
        local_logits = torch.where(mask, logits, torch.full_like(logits, neg_inf))
        probs = torch.softmax(local_logits.view(b, k, -1), dim=-1).view(b, k, h, w)
        pred_x = (probs * xx).sum(dim=(2, 3))
        pred_y = (probs * yy).sum(dim=(2, 3))
        scale_x = float(output_size) / max(float(w), 1.0)
        scale_y = float(output_size) / max(float(h), 1.0)
        return torch.stack([(pred_x + 0.5) * scale_x, (pred_y + 0.5) * scale_y], dim=-1)


def _checkpoint_weights(state: dict) -> dict:
    """Accept a final model, a saved training epoch or a wrapped state dictionary."""
    if not isinstance(state, dict):
        raise ValueError("Expected a pose checkpoint containing a state dictionary.")
    for key in ("model_state_dict", "state_dict"):
        if isinstance(state.get(key), dict):
            return state[key]
    return state


def load_compatible_state_dict(model, checkpoint_path: str | None, device=None) -> dict:
    """Initialize ``model`` from a checkpoint, copying only tensors whose name and shape match.

    Used to warm-start a crop pose model from a saved model whose keypoint count may
    differ: the shared encoder transfers, mismatched heads keep their fresh weights.
    Returns a diagnostic dict and never raises for a missing or unreadable file.
    """
    diag = {"enabled": bool(checkpoint_path), "path": str(checkpoint_path or ""), "loaded": False}
    if not checkpoint_path:
        diag["reason"] = "not_requested"
        return diag
    if torch is None:
        diag["reason"] = "torch_unavailable"
        return diag
    if not os.path.exists(str(checkpoint_path)):
        diag["reason"] = "checkpoint_missing"
        return diag
    try:
        state = torch.load(str(checkpoint_path), map_location=device or "cpu")
        state = _checkpoint_weights(state)
        own = model.state_dict()
        compatible = {
            key: value
            for key, value in state.items()
            if key in own and hasattr(value, "shape") and tuple(value.shape) == tuple(own[key].shape)
        }
        model.load_state_dict(compatible, strict=False)
    except Exception as exc:
        diag.update({"reason": "load_failed", "error": str(exc)})
        return diag
    diag.update(
        {
            "loaded": bool(compatible),
            "reason": "loaded" if compatible else "no_compatible_tensors",
            "matched_tensors": int(len(compatible)),
            "model_tensors": int(len(own)),
            "skipped_tensors": int(len(state) - len(compatible)),
        }
    )
    return diag
