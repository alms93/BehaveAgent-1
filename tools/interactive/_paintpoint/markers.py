"""Locate colored markers and assign them to requested colors in Lab space."""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image


def _rgb_to_hsv_np(rgb: np.ndarray) -> np.ndarray:
    """rgb float [0,1] HxWx3 -> hsv float, h in [0,360), s/v in [0,255]."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(-1)
    mn = rgb.min(-1)
    diff = mx - mn
    mask = diff > 1e-6
    safe = np.where(diff == 0, 1, diff)
    r_is_max = mask & (mx == r)
    g_is_max = mask & ~r_is_max & (mx == g)
    b_is_max = mask & ~r_is_max & ~g_is_max & (mx == b)
    h = np.zeros_like(mx)
    h = np.where(r_is_max, (60 * ((g - b) / safe) + 360) % 360, h)
    h = np.where(g_is_max, 60 * ((b - r) / safe) + 120, h)
    h = np.where(b_is_max, 60 * ((r - g) / safe) + 240, h)
    s = np.where(mx == 0, 0, diff / np.where(mx == 0, 1, mx))
    v = mx
    return np.stack([h, s * 255.0, v * 255.0], -1)


class ColorBlob(NamedTuple):
    x: float
    y: float
    score: float
    hue: float
    saturation: float
    value: float
    rgb: tuple[float, float, float]
    area: int
    pixels_yx: tuple[np.ndarray, np.ndarray] | None = None


def detect_color_blobs(
    color_img: Image.Image,
    s_min: int = 70,
    v_min: int = 70,
    green_hue_tol: float = 35.0,
    min_area: int = 8,
) -> list[ColorBlob]:
    """Return saturated non-green blobs with geometry and full color identity.

    Pixels are kept when they are saturated, bright, and not within
    ``green_hue_tol`` of the green canvas hue (120°). Each blob's centroid is
    colorfulness-weighted (s*v) for sub-pixel precision. Weighted RGB/HSV
    statistics preserve brightness and saturation that image models may use to
    distinguish markers even when their rendered hues overlap.
    """
    rgb = np.asarray(color_img.convert("RGB")).astype(np.float32) / 255.0
    hsv = _rgb_to_hsv_np(rgb)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    not_green = np.abs(((h - 120.0 + 180.0) % 360.0) - 180.0) > green_hue_tol
    mask = (s >= s_min) & (v >= v_min) & not_green
    if not mask.any():
        return []
    weight = (s / 255.0) * (v / 255.0)
    hr = np.deg2rad(h)
    hx, hy = np.cos(hr), np.sin(hr)

    def _blob(region) -> ColorBlob | None:
        w = weight * region
        total = float(w.sum())
        if total <= 0.0:
            return None
        ys, xs = np.nonzero(region)
        wv = w[ys, xs]
        cx = float((xs * wv).sum() / total)
        cy = float((ys * wv).sum() / total)
        mhx = float((hx[ys, xs] * wv).sum() / total)
        mhy = float((hy[ys, xs] * wv).sum() / total)
        hue = float(np.rad2deg(np.arctan2(mhy, mhx)) % 360.0)
        saturation = float((s[ys, xs] * wv).sum() / total)
        value = float((v[ys, xs] * wv).sum() / total)
        mean_rgb = ((rgb[ys, xs] * wv[:, None]).sum(axis=0) / max(float(wv.sum()), 1e-6)) * 255.0
        return ColorBlob(
            cx,
            cy,
            total,
            hue,
            saturation,
            value,
            tuple(float(channel) for channel in mean_rgb),
            int(region.sum()),
            (ys, xs),
        )

    try:
        from scipy import ndimage

        labels, n = ndimage.label(mask)
        blobs: list[ColorBlob] = []
        for i in range(1, n + 1):
            m = labels == i
            if int(m.sum()) < min_area:
                continue
            b = _blob(m)
            if b is not None:
                blobs.append(b)
        return sorted(blobs, key=lambda b: b[2], reverse=True)
    except ImportError:
        b = _blob(mask)
        return [b] if b is not None else []


def _rgb_colors_to_lab(colors_rgb: list[tuple[int, int, int]] | np.ndarray) -> np.ndarray:
    colors = np.asarray(colors_rgb, dtype=np.float32).reshape(1, -1, 3) / 255.0
    return cv2.cvtColor(colors, cv2.COLOR_RGB2LAB).reshape(-1, 3)


def _match_feature_colors_to_blobs(
    feature_colors_rgb: list[tuple[int, int, int]],
    blobs: list[ColorBlob],
    max_delta_e: float = 55.0,
    area_tiebreak_weight: float = 50.0,
) -> list[ColorBlob | None]:
    """Globally assign rendered blobs to requested marker colors.

    PaintPoint is free to shift rendered hue, saturation, and brightness.  The
    decoder therefore compares the complete rendered color in perceptual Lab
    space instead of reducing identity to hue.  A small component-area term
    resolves near-color duplicate dots without overriding meaningful color
    differences.  Assignments with implausible color distance are rejected.
    """
    result: list[ColorBlob | None] = [None] * len(feature_colors_rgb)
    if not feature_colors_rgb or not blobs:
        return result

    from scipy.optimize import linear_sum_assignment

    feature_lab = _rgb_colors_to_lab(feature_colors_rgb)
    blob_lab = _rgb_colors_to_lab(np.asarray([blob.rgb for blob in blobs], dtype=np.float32))
    delta_e = np.linalg.norm(feature_lab[:, None, :] - blob_lab[None, :, :], axis=2)
    max_area = max(float(blob.area) for blob in blobs)
    area_penalty = np.asarray(
        [float(area_tiebreak_weight) * (1.0 - (float(blob.area) / max(max_area, 1.0))) for blob in blobs],
        dtype=np.float32,
    )
    assignment_cost = delta_e + area_penalty[None, :]
    feature_indices, blob_indices = linear_sum_assignment(assignment_cost)
    for feature_idx, blob_idx in zip(feature_indices.tolist(), blob_indices.tolist()):
        if float(delta_e[feature_idx, blob_idx]) <= float(max_delta_e):
            result[feature_idx] = blobs[blob_idx]
    return result
