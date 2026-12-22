"""Pure geometry helpers for binary segmentation masks.

Stateless numpy/cv2 utilities shared by the tracking/segmentation pipeline:
centroids, bounding boxes, HSV appearance histograms, IoU, and Hungarian-based
cross-frame identity linking.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def mask_centroid_xy(mask) -> tuple[float, float] | None:
    if mask is None:
        return None
    arr = np.asarray(mask) > 0
    if not arr.any():
        return None
    ys, xs = np.where(arr)
    return float(xs.mean()), float(ys.mean())


def mask_bbox_xyxy(mask) -> list[float] | None:
    if mask is None:
        return None
    arr = np.asarray(mask) > 0
    if not arr.any():
        return None
    ys, xs = np.where(arr)
    return [
        float(xs.min()),
        float(ys.min()),
        float(xs.max() + 1),
        float(ys.max() + 1),
    ]


def mask_hsv_histogram(frame_bgr: np.ndarray, mask) -> np.ndarray | None:
    if mask is None:
        return None
    arr = (np.asarray(mask) > 0).astype(np.uint8)
    if not arr.any():
        return None
    if arr.shape[:2] != frame_bgr.shape[:2]:
        arr = cv2.resize(arr, (frame_bgr.shape[1], frame_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], arr, [16, 16], [0, 180, 0, 256])
    hist = hist.flatten().astype(np.float32)
    s = float(hist.sum())
    if s > 0.0:
        hist /= s
    return hist


def mask_iou(mask_a, mask_b) -> float:
    if mask_a is None or mask_b is None:
        return 0.0
    a = np.asarray(mask_a) > 0
    b = np.asarray(mask_b) > 0
    if a.shape != b.shape:
        return 0.0
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def link_anchor_identities(
    anchor_records: list[dict],
    scene_w: int,
    scene_h: int,
    appearance_weight: float = 0.3,
    max_velocity_px_per_frame: float | None = None,
) -> list[list[int]]:
    """Assign stable global instance IDs to each mask across anchor frames.

    Walks anchor_records (sorted by raw_frame_idx) and Hungarian-matches each
    new anchor's masks to the running set of last-seen global IDs using a cost
    that combines spatial centroid distance and HSV histogram intersection.
    Unmatched new masks spawn fresh global IDs, so N is auto-derived.
    """
    from scipy.optimize import linear_sum_assignment

    if not anchor_records:
        return []

    diag = math.sqrt(scene_w * scene_w + scene_h * scene_h)
    spatial_weight = 1.0 - appearance_weight

    next_global_id = 0
    last_seen: dict[int, dict] = {}
    last_seen_frame: dict[int, int] = {}
    assignments: list[list[int]] = []

    for record in anchor_records:
        masks = record["masks"]
        raw_fidx = record["raw_frame_idx"]
        if not masks:
            assignments.append([])
            continue

        if not last_seen:
            ids_here = []
            for m in masks:
                gid = next_global_id
                next_global_id += 1
                last_seen[gid] = m
                last_seen_frame[gid] = raw_fidx
                ids_here.append(gid)
            assignments.append(ids_here)
            continue

        prior_ids = sorted(last_seen.keys())
        n_prior = len(prior_ids)
        n_new = len(masks)

        cost = np.zeros((n_prior, n_new), dtype=np.float32)
        for i, gid in enumerate(prior_ids):
            prev = last_seen[gid]
            for j, m in enumerate(masks):
                dx = prev["centroid"][0] - m["centroid"][0]
                dy = prev["centroid"][1] - m["centroid"][1]
                dist = math.sqrt(dx * dx + dy * dy)
                spatial = dist / max(diag, 1.0)
                if prev.get("hsv") is not None and m.get("hsv") is not None:
                    intersection = float(np.minimum(prev["hsv"], m["hsv"]).sum())
                    appearance = 1.0 - intersection
                else:
                    appearance = 0.5
                c = spatial_weight * spatial + appearance_weight * appearance
                if max_velocity_px_per_frame is not None:
                    gap = max(1, raw_fidx - last_seen_frame[gid])
                    if dist > max_velocity_px_per_frame * gap:
                        c += 10.0
                cost[i, j] = c

        row_ind, col_ind = linear_sum_assignment(cost)

        ids_here: list[int] = [-1] * n_new
        for i, j in zip(row_ind, col_ind):
            gid = prior_ids[i]
            ids_here[j] = gid
            last_seen[gid] = masks[j]
            last_seen_frame[gid] = raw_fidx

        for j in range(n_new):
            if ids_here[j] == -1:
                gid = next_global_id
                next_global_id += 1
                last_seen[gid] = masks[j]
                last_seen_frame[gid] = raw_fidx
                ids_here[j] = gid

        assignments.append(ids_here)

    return assignments
