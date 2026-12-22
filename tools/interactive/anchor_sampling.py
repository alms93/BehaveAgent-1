"""Bounded, temporally stratified visual diversity sampling for sparse anchors."""

import math

import cv2
import numpy as np
import torch

from core.cancellation import raise_if_cancelled
from core.video_io import video_capture


def select_anchor_candidates(thumbnails, indices, count, total_frames):
    """Keep time coverage while preferring appearances not already selected.

    Temporal-median subtraction suppresses stationary background. This is a
    visual heuristic, not a pose or visibility detector. Endpoints are retained;
    each interior time stratum contributes one frame where possible.
    """
    count = min(count, len(indices))
    if count == 0:
        return []
    if count == len(indices):
        return list(range(count))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pixels = torch.as_tensor(np.asarray(thumbnails), device=device, dtype=torch.float32).flatten(1) / 255
    pixels -= pixels.mean(dim=1, keepdim=True)
    background = pixels.median(dim=0).values
    # Spatial residuals retain where subjects moved; no per-frame normalization
    # that would amplify almost-static compression noise into a novel pose.
    features = pixels - background
    weights = features.abs().mean(dim=0).sqrt()
    features *= weights
    selected = [len(indices) // 2] if count == 1 else [0, len(indices) - 1]
    distances = torch.full((len(indices),), float("inf"), device=device)

    def update(index):
        distances.copy_(torch.minimum(distances, (features - features[index]).square().mean(dim=1)))
        distances[selected] = -1

    for index in selected:
        update(index)
    for bucket in range(1, count - 1):
        raise_if_cancelled()
        candidates = [
            i
            for i, frame in enumerate(indices)
            if bucket * total_frames / count <= frame < (bucket + 1) * total_frames / count
            and i not in selected
        ]
        if not candidates:
            continue
        # Prefer the stratum center for equal diversity, including static video.
        center = (bucket + 0.5) * total_frames / count
        candidates.sort(key=lambda i: (abs(indices[i] - center), indices[i]))
        best = candidates[int(distances[candidates].argmax().item())]
        selected.append(best)
        update(best)
    while len(selected) < count:
        best = int(distances.argmax().item())
        selected.append(best)
        update(best)
    return sorted(selected)


def extract_frames(video_path, every_n=5, target_count=None):
    """Screen up to 6x anchors (at most 3000 candidates), then decode winners.

    Only thumbnails are retained while screening. Dense candidates use a
    sequential grab pass; sparse candidates seek directly. Failed sequential
    reads retry at the requested index to accommodate unusual video streams.
    """
    with video_capture(video_path) as cap:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            return [], [], fps, total
        count = min(
            total,
            max(1, int(target_count))
            if target_count is not None
            else math.ceil(total / max(1, int(every_n or 1))),
        )
        pool_size = min(total, max(count, min(6 * count, 3000)))
        candidates = np.rint(np.linspace(0, total - 1, pool_size)).astype(int)
        thumbnails, decoded_indices = [], []
        sequential = pool_size >= total / 10 and hasattr(cap, "grab")
        cursor = 0
        for index in candidates:
            raise_if_cancelled()
            if sequential:
                while cursor < index:
                    if not cap.grab():
                        sequential = False
                        break
                    cursor += 1
            if not sequential:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            cursor = int(index) + 1
            if not ok or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = cap.read()
            if ok and frame is not None:
                small = cv2.resize(frame, (32, 24), interpolation=cv2.INTER_AREA)
                thumbnails.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
                decoded_indices.append(int(index))
        selected = select_anchor_candidates(thumbnails, decoded_indices, count, total)
        frames, indices = [], []
        for position in selected:
            raise_if_cancelled()
            index = decoded_indices[position]
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
                indices.append(index)
        return frames, indices, fps, total
