"""Validation metrics for BehaveAgent detector-to-pose predictions.

This module owns the production checkpoint-selection metrics.  It deliberately
accepts plain observations and prediction dictionaries so training, tests, and
future evaluation surfaces use the same metric implementation.
"""

from __future__ import annotations

import math

import numpy as np


def _finite_float(value, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if np.isfinite(result) else float(default)


def _observation_area(observation, points: np.ndarray, valid: np.ndarray) -> float:
    bbox = getattr(observation, "object_bbox", None)
    if bbox is not None:
        box = np.asarray(bbox, dtype=np.float32).reshape(-1)
        if box.size >= 4 and np.isfinite(box[:4]).all():
            width = max(0.0, float(box[2] - box[0]))
            height = max(0.0, float(box[3] - box[1]))
            if width > 0.0 and height > 0.0:
                return max(width * height, 1.0)

    usable = valid & np.isfinite(points).all(axis=1)
    if not np.any(usable):
        return 1.0
    visible = points[usable]
    span = np.ptp(visible, axis=0) if len(visible) > 1 else np.zeros(2, dtype=np.float32)
    # A skeleton can be nearly collinear, making its x/y bbox area arbitrarily
    # small.  A squared maximum span is a stable object-scale proxy when the
    # segmentation/detection box is unavailable.
    side = max(float(np.max(span)), 1.0)
    return side * side


def instance_oks(observation, predicted_points, *, sigma: float) -> float:
    """Compute OKS for one ground-truth/predicted instance pair."""
    gt = np.asarray(getattr(observation, "keypoints", []), dtype=np.float32)
    valid = np.asarray(getattr(observation, "valid", []), dtype=bool).reshape(-1)
    if gt.ndim != 2 or gt.shape[1:] != (2,) or valid.size != gt.shape[0]:
        return float("nan")
    valid = valid & np.isfinite(gt).all(axis=1)
    count = int(valid.sum())
    if count < 1:
        return float("nan")

    pred = np.asarray(predicted_points, dtype=np.float32)
    aligned = np.full_like(gt, np.nan, dtype=np.float32)
    if pred.ndim == 2 and pred.shape[1:] == (2,):
        aligned[: min(len(aligned), len(pred))] = pred[: min(len(aligned), len(pred))]

    predicted_valid = valid & np.isfinite(aligned).all(axis=1)
    similarities = np.zeros(count, dtype=np.float64)
    if np.any(predicted_valid):
        squared_distance = np.sum(
            (gt[predicted_valid] - aligned[predicted_valid]) ** 2,
            axis=1,
        )
        area = _observation_area(observation, gt, valid)
        denom = 2.0 * max(area, 1.0) * max(float(sigma), 1e-6) ** 2
        similarities[np.flatnonzero(predicted_valid[valid])] = np.exp(-squared_distance / denom)
    return float(np.mean(similarities))


def _voc_ap(
    confidences: list[float],
    matched_oks: list[float],
    ground_truth_count: int,
) -> tuple[float, float]:
    if ground_truth_count < 1:
        return float("nan"), float("nan")
    if not confidences:
        return 0.0, 0.0
    order = np.argsort(-np.asarray(confidences, dtype=np.float64))
    oks = np.asarray(matched_oks, dtype=np.float64)[order]
    oks_thresholds = np.linspace(0.50, 0.95, 10)
    recall_thresholds = np.linspace(0.0, 1.0, 101)
    average_precisions: list[float] = []
    average_recalls: list[float] = []
    for threshold in oks_thresholds:
        true_positive = np.cumsum(oks >= threshold)
        false_positive = np.cumsum(oks < threshold)
        recall = true_positive / float(ground_truth_count)
        precision = true_positive / np.maximum(true_positive + false_positive, 1)
        precision_envelope = precision.copy()
        for idx in range(len(precision_envelope) - 2, -1, -1):
            precision_envelope[idx] = max(
                precision_envelope[idx],
                precision_envelope[idx + 1],
            )
        interpolated = np.zeros(len(recall_thresholds), dtype=np.float64)
        for idx, recall_target in enumerate(recall_thresholds):
            match_idx = int(np.searchsorted(recall, recall_target, side="left"))
            if match_idx < len(precision_envelope):
                interpolated[idx] = precision_envelope[match_idx]
        average_precisions.append(float(np.mean(interpolated)))
        average_recalls.append(float(recall[-1]) if len(recall) else 0.0)
    return float(np.mean(average_precisions)), float(np.mean(average_recalls))


def score_pose_predictions(
    observations_by_frame: dict[int, list],
    predictions_by_frame: dict[int, list[dict]],
    frame_indices: list[int],
    *,
    oks_sigma: float = 0.025,
) -> dict:
    """Score full-frame detector-to-pose predictions on held-out anchors.

    Instances are identity-agnostic. Predictions are confidence ordered and
    greedily assigned to the highest-OKS unmatched ground-truth instance, which
    matches the SLEAP-style protocol already used by BehaveAgent benchmarks.
    Missing instances/keypoints remain in recall and PCK denominators.
    """
    confidences: list[float] = []
    detection_oks: list[float] = []
    matched_oks: list[float] = []
    matched_distances: list[float] = []
    ground_truth_instances = 0
    matched_instances = 0
    ground_truth_keypoints = 0
    predicted_keypoints = 0
    pck_hits = {5: 0, 10: 0}

    for frame_idx in frame_indices:
        observations = list(observations_by_frame.get(int(frame_idx), []) or [])
        predictions = sorted(
            list(predictions_by_frame.get(int(frame_idx), []) or []),
            key=lambda item: -_finite_float(item.get("score", 0.0)),
        )
        ground_truth_instances += len(observations)
        for observation in observations:
            points = np.asarray(getattr(observation, "keypoints", []), dtype=np.float32)
            valid = np.asarray(getattr(observation, "valid", []), dtype=bool).reshape(-1)
            if points.ndim == 2 and points.shape[1:] == (2,) and valid.size == len(points):
                ground_truth_keypoints += int((valid & np.isfinite(points).all(axis=1)).sum())

        used_observations: set[int] = set()
        for prediction in predictions:
            confidence = _finite_float(prediction.get("score", 0.0))
            predicted = np.asarray(prediction.get("keypoints", []), dtype=np.float32)
            best_idx = None
            best_oks = 0.0
            for observation_idx, observation in enumerate(observations):
                if observation_idx in used_observations:
                    continue
                oks = instance_oks(observation, predicted, sigma=oks_sigma)
                if np.isfinite(oks) and oks > best_oks:
                    best_oks = float(oks)
                    best_idx = int(observation_idx)
            confidences.append(confidence)
            detection_oks.append(best_oks if best_idx is not None else 0.0)
            if best_idx is None:
                continue

            used_observations.add(best_idx)
            matched_instances += 1
            matched_oks.append(best_oks)
            observation = observations[best_idx]
            gt = np.asarray(getattr(observation, "keypoints", []), dtype=np.float32)
            valid = np.asarray(getattr(observation, "valid", []), dtype=bool).reshape(-1)
            if gt.ndim != 2 or gt.shape[1:] != (2,) or valid.size != len(gt):
                continue
            aligned = np.full_like(gt, np.nan, dtype=np.float32)
            if predicted.ndim == 2 and predicted.shape[1:] == (2,):
                aligned[: min(len(aligned), len(predicted))] = predicted[: min(len(aligned), len(predicted))]
            evaluable = valid & np.isfinite(gt).all(axis=1) & np.isfinite(aligned).all(axis=1)
            if not np.any(evaluable):
                continue
            distances = np.linalg.norm(gt[evaluable] - aligned[evaluable], axis=1)
            matched_distances.extend(float(value) for value in distances)
            predicted_keypoints += int(len(distances))
            for threshold in pck_hits:
                pck_hits[threshold] += int(np.sum(distances <= float(threshold)))

    m_ap, m_ar = _voc_ap(confidences, detection_oks, ground_truth_instances)
    distances = np.asarray(matched_distances, dtype=np.float64)
    keypoint_recall = (
        float(predicted_keypoints) / float(ground_truth_keypoints)
        if ground_truth_keypoints > 0
        else float("nan")
    )
    instance_recall = (
        float(matched_instances) / float(ground_truth_instances)
        if ground_truth_instances > 0
        else float("nan")
    )
    overall = {
        "oks_voc": {"mAP": m_ap, "mAR": m_ar},
        "mOKS": float(np.mean(matched_oks)) if matched_oks else 0.0,
        "pck": {
            str(float(threshold)): (
                float(pck_hits[threshold]) / float(ground_truth_keypoints)
                if ground_truth_keypoints > 0
                else float("nan")
            )
            for threshold in sorted(pck_hits)
        },
        "keypoint_recall": keypoint_recall,
        "instance_recall": instance_recall,
        "mean_error_px": float(np.mean(distances)) if distances.size else float("nan"),
        "median_error_px": float(np.median(distances)) if distances.size else float("nan"),
        "p95_error_px": float(np.percentile(distances, 95)) if distances.size else float("nan"),
        "rmse_px": float(math.sqrt(np.mean(distances**2))) if distances.size else float("nan"),
    }
    return {
        "normal": {
            "overall": overall,
            "metadata": {
                "threshold": "normal",
                "oks_sigma": float(oks_sigma),
                "frames": int(len(frame_indices)),
                "ground_truth_instances": int(ground_truth_instances),
                "ground_truth_keypoints": int(ground_truth_keypoints),
            },
        }
    }


__all__ = ["instance_oks", "score_pose_predictions"]
