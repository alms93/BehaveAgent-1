"""Reusable coordinate filtering helpers for behavior tracking datasets.

The interactive agent should discover coordinate files through AnalysisSDK and
then use these helpers from the REPL. This keeps filtering flexible while
making the file outputs and metadata updates reproducible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import savgol_filter

from core.file_store import atomic_save_array, atomic_write_json
from core.tracking_schema import preferred_coordinate_path

DEFAULT_FILTERS = {
    "outlier": False,
    "median": True,
    "savgol": False,
    "kalman": False,
}

DEFAULT_PARAMETERS = {
    "outlier": {
        "threshold_mad": 8.0,
        "min_abs_step_px": 20.0,
    },
    "median": {
        "window_size": 5,
    },
    "savgol": {
        "window_size": 15,
        "poly_order": 3,
    },
    "kalman": {
        "process_noise": 1e-3,
        "measurement_noise": 1e-1,
    },
}


@dataclass
class CoordinateFilterResult:
    source_path: str | None
    source_video: str | None
    labels: list[str]
    fps: float | None
    raw_coords_3d: np.ndarray
    filtered_coords_3d: np.ndarray
    filters_applied: list[str]
    parameters: dict[str, Any]
    summary: dict[str, Any]
    dataset: dict[str, Any]

    @property
    def filtered_coords_flat(self) -> np.ndarray:
        return self.filtered_coords_3d.reshape(self.filtered_coords_3d.shape[0], -1)


def normalize_filter_config(filters: dict[str, Any] | None = None) -> dict[str, bool]:
    """Normalize filter names while accepting older aliases."""
    normalized = dict(DEFAULT_FILTERS)
    for name, enabled in (filters or {}).items():
        key = str(name or "").strip().lower()
        if key in {"smoothing", "savitzky_golay", "savitzky-golay"}:
            key = "savgol"
        elif key in {"outlier_removal", "remove_outliers", "vlm_validation"}:
            key = "outlier"
        if key in normalized:
            normalized[key] = bool(enabled)
    return normalized


def normalize_filter_parameters(parameters: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Merge user filter parameters with conservative defaults."""
    merged = {name: dict(values) for name, values in DEFAULT_PARAMETERS.items()}
    for name, values in (parameters or {}).items():
        key = str(name or "").strip().lower()
        if key in {"smoothing", "savitzky_golay", "savitzky-golay"}:
            key = "savgol"
        elif key in {"outlier_removal", "remove_outliers", "vlm_validation"}:
            key = "outlier"
        if key in merged and isinstance(values, dict):
            merged[key].update(values)
    return merged


def _as_coords_3d(coords: np.ndarray, labels: list[str] | None = None) -> np.ndarray:
    arr = np.asarray(coords, dtype=float)
    if arr.ndim == 3 and arr.shape[-1] == 2:
        return arr.copy()
    if arr.ndim == 2:
        if arr.shape[1] % 2 != 0:
            raise ValueError(f"Expected an even coordinate width, got shape {arr.shape}.")
        n_features = len(labels or []) or arr.shape[1] // 2
        expected = n_features * 2
        if arr.shape[1] != expected:
            raise ValueError(
                f"Coordinate array shape {arr.shape} does not match {n_features} labels "
                f"(expected {expected} columns)."
            )
        return arr.reshape(arr.shape[0], n_features, 2).copy()
    raise ValueError(f"Unsupported coordinate array shape: {arr.shape}.")


def _valid_pair_mask(coords_3d: np.ndarray) -> np.ndarray:
    finite = np.isfinite(coords_3d).all(axis=2)
    not_sentinel = (coords_3d[:, :, 0] != -1) & (coords_3d[:, :, 1] != -1)
    return finite & not_sentinel


def _continuous_true_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    start = None
    for idx, is_valid in enumerate(mask.tolist()):
        if is_valid and start is None:
            start = idx
        elif not is_valid and start is not None:
            segments.append((start, idx))
            start = None
    if start is not None:
        segments.append((start, len(mask)))
    return segments


def _odd_window(window_size: Any, length: int, *, min_window: int = 3) -> int | None:
    try:
        window = int(window_size)
    except Exception:
        window = min_window
    window = max(min_window, window)
    if window % 2 == 0:
        window += 1
    if length < min_window:
        return None
    if window > length:
        window = length if length % 2 == 1 else length - 1
    return window if window >= min_window else None


def _filter_feature_indices(
    labels: list[str],
    n_features: int,
    params: dict[str, Any],
) -> list[int]:
    """Resolve an optional exact label scope for one coordinate filter."""
    requested = params.get("include_labels")
    if requested in (None, []):
        return list(range(n_features))
    if not isinstance(requested, (list, tuple, set)):
        raise TypeError("include_labels must be a list of exact tracking labels.")
    by_label = {str(label): index for index, label in enumerate(labels)}
    unknown = [str(label) for label in requested if str(label) not in by_label]
    if unknown:
        raise ValueError(f"Unknown include_labels {unknown}; available labels={list(by_label)}")
    return [by_label[str(label)] for label in requested]


def _remove_step_outliers(
    coords_3d: np.ndarray,
    params: dict[str, Any],
    labels: list[str],
) -> tuple[np.ndarray, int]:
    filtered = coords_3d.copy()
    valid = _valid_pair_mask(filtered)
    total_removed = 0
    threshold_mad = float(params.get("threshold_mad", 8.0) or 8.0)
    min_abs_step_px = float(params.get("min_abs_step_px", 20.0) or 20.0)

    feature_indices = _filter_feature_indices(labels, filtered.shape[1], params)
    for feature_idx in feature_indices:
        xy = filtered[:, feature_idx, :]
        feature_valid = valid[:, feature_idx]
        steps = np.full(filtered.shape[0], np.nan, dtype=float)
        diffs = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        adjacent_valid = feature_valid[1:] & feature_valid[:-1]
        steps[1:] = np.where(adjacent_valid, diffs, np.nan)
        finite_steps = steps[np.isfinite(steps)]
        if finite_steps.size < 5:
            continue
        median = float(np.nanmedian(finite_steps))
        mad = float(np.nanmedian(np.abs(finite_steps - median)))
        robust_sigma = max(1.4826 * mad, 1e-6)
        threshold = max(min_abs_step_px, median + threshold_mad * robust_sigma)
        outlier_mask = steps > threshold
        total_removed += int(np.nansum(outlier_mask))
        filtered[outlier_mask, feature_idx, :] = np.nan
    return filtered, total_removed


def _median_filter(coords_3d: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    window_size = int(params.get("window_size", 5) or 5)
    if window_size < 3:
        return coords_3d.copy()
    if window_size % 2 == 0:
        window_size += 1
    half_window = window_size // 2
    filtered = coords_3d.copy()
    valid = _valid_pair_mask(coords_3d)

    for frame_idx in range(coords_3d.shape[0]):
        start = max(0, frame_idx - half_window)
        stop = min(coords_3d.shape[0], frame_idx + half_window + 1)
        for feature_idx in range(coords_3d.shape[1]):
            if not valid[frame_idx, feature_idx]:
                continue
            window_valid = valid[start:stop, feature_idx]
            if not np.any(window_valid):
                continue
            window_xy = coords_3d[start:stop, feature_idx, :][window_valid]
            filtered[frame_idx, feature_idx, :] = np.nanmedian(window_xy, axis=0)
    return filtered


def _savgol_filter(coords_3d: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    filtered = coords_3d.copy()
    valid = _valid_pair_mask(coords_3d)
    poly_order = int(params.get("poly_order", 3) or 3)

    for feature_idx in range(coords_3d.shape[1]):
        feature_valid = valid[:, feature_idx]
        for start, stop in _continuous_true_segments(feature_valid):
            segment_len = stop - start
            window = _odd_window(params.get("window_size", 15), segment_len, min_window=poly_order + 2)
            if window is None or window <= poly_order:
                continue
            for coord_idx in (0, 1):
                values = filtered[start:stop, feature_idx, coord_idx]
                filtered[start:stop, feature_idx, coord_idx] = savgol_filter(
                    values,
                    window_length=window,
                    polyorder=poly_order,
                    mode="interp",
                )
    return filtered


def _kalman_filter(coords_3d: np.ndarray, params: dict[str, Any], fps: float | None) -> np.ndarray:
    dt = 1.0 / float(fps) if fps and fps > 0 else 1.0
    process_noise = float(params.get("process_noise", 1e-3) or 1e-3)
    measurement_noise = float(params.get("measurement_noise", 1e-1) or 1e-1)
    filtered = coords_3d.copy()
    valid = _valid_pair_mask(coords_3d)

    f_matrix = np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    h_matrix = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=float)
    q_matrix = np.eye(4, dtype=float) * process_noise
    r_matrix = np.eye(2, dtype=float) * measurement_noise

    for feature_idx in range(coords_3d.shape[1]):
        valid_indices = np.flatnonzero(valid[:, feature_idx])
        if valid_indices.size == 0:
            continue
        first = int(valid_indices[0])
        state = np.array([coords_3d[first, feature_idx, 0], coords_3d[first, feature_idx, 1], 0.0, 0.0])
        covariance = np.eye(4, dtype=float)
        for frame_idx in range(first, coords_3d.shape[0]):
            state = f_matrix @ state
            covariance = f_matrix @ covariance @ f_matrix.T + q_matrix
            if valid[frame_idx, feature_idx]:
                measurement = coords_3d[frame_idx, feature_idx, :]
                residual = measurement - (h_matrix @ state)
                innovation = h_matrix @ covariance @ h_matrix.T + r_matrix
                gain = covariance @ h_matrix.T @ np.linalg.inv(innovation)
                state = state + gain @ residual
                covariance = (np.eye(4) - gain @ h_matrix) @ covariance
                filtered[frame_idx, feature_idx, :] = state[:2]
            else:
                filtered[frame_idx, feature_idx, :] = np.nan
    return filtered


def _quality_summary(raw: np.ndarray, filtered: np.ndarray, labels: list[str]) -> dict[str, Any]:
    raw_valid = _valid_pair_mask(raw)
    filtered_valid = _valid_pair_mask(filtered)
    changed = np.linalg.norm(filtered - raw, axis=2)
    changed[~(raw_valid & filtered_valid)] = np.nan
    per_label: dict[str, Any] = {}
    for idx, label in enumerate(labels):
        per_label[str(label)] = {
            "raw_valid_fraction": float(np.nanmean(raw_valid[:, idx])) if raw_valid.size else None,
            "filtered_valid_fraction": float(np.nanmean(filtered_valid[:, idx]))
            if filtered_valid.size
            else None,
            "median_abs_shift_px": float(np.nanmedian(changed[:, idx]))
            if np.isfinite(changed[:, idx]).any()
            else None,
            "p95_abs_shift_px": float(np.nanpercentile(changed[:, idx], 95))
            if np.isfinite(changed[:, idx]).any()
            else None,
        }
    return {
        "n_frames": int(raw.shape[0]),
        "n_features": int(raw.shape[1]),
        "raw_valid_fraction": float(np.nanmean(raw_valid)) if raw_valid.size else None,
        "filtered_valid_fraction": float(np.nanmean(filtered_valid)) if filtered_valid.size else None,
        "median_abs_shift_px": float(np.nanmedian(changed)) if np.isfinite(changed).any() else None,
        "p95_abs_shift_px": float(np.nanpercentile(changed, 95)) if np.isfinite(changed).any() else None,
        "per_label": per_label,
    }


def apply_coordinate_filters_to_array(
    coords: np.ndarray,
    labels: list[str] | None = None,
    *,
    fps: float | None = None,
    filters: dict[str, Any] | None = None,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Filter a coordinate array without depending on compact agent state."""
    labels = list(labels or [])
    raw = _as_coords_3d(np.asarray(coords), labels)
    if not labels:
        labels = [f"feature_{idx}" for idx in range(raw.shape[1])]
    config = normalize_filter_config(filters)
    params = normalize_filter_parameters(parameters)
    filtered = raw.copy()
    applied: list[str] = []
    notes: list[str] = []

    if config.get("outlier"):
        filtered, removed = _remove_step_outliers(filtered, params["outlier"], labels)
        applied.append("outlier")
        notes.append(f"Outlier filter set {removed} feature-frame coordinate pairs to NaN.")
    if config.get("median"):
        filtered = _median_filter(filtered, params["median"])
        applied.append("median")
    if config.get("savgol"):
        filtered = _savgol_filter(filtered, params["savgol"])
        applied.append("savgol")
    if config.get("kalman"):
        filtered = _kalman_filter(filtered, params["kalman"], fps)
        applied.append("kalman")

    summary = _quality_summary(raw, filtered, labels)
    summary["filters_applied"] = applied
    summary["notes"] = notes
    return {
        "coords_3d": filtered,
        "coords_flat": filtered.reshape(filtered.shape[0], -1),
        "labels": labels,
        "filters_applied": applied,
        "parameters": {name: params[name] for name in applied if name in params},
        "summary": summary,
    }


def apply_filters_to_tracking_dataset(
    dataset: dict[str, Any],
    *,
    filters: dict[str, Any] | None = None,
    parameters: dict[str, Any] | None = None,
) -> CoordinateFilterResult:
    """Apply coordinate filters to an AnalysisSDK tracking dataset."""
    labels = list(dataset.get("labels") or [])
    fps = dataset.get("fps")
    coords = dataset.get("coords_3d")
    if coords is None:
        coords = dataset.get("coords_flat")
    source_path = dataset.get("path") or preferred_coordinate_path(
        dataset.get("coordinate_paths"), preferred="raw"
    )
    if coords is None:
        source_path = source_path or preferred_coordinate_path(
            dataset.get("coordinate_paths"), preferred="raw"
        )
    if coords is None and source_path:
        coords = np.load(source_path)
    if coords is None:
        raise KeyError("Tracking dataset must contain coords_3d, coords_flat, or a coordinate file path.")
    raw = _as_coords_3d(np.asarray(coords), labels)
    filtered = apply_coordinate_filters_to_array(
        raw,
        labels,
        fps=float(fps) if fps else None,
        filters=filters,
        parameters=parameters,
    )
    return CoordinateFilterResult(
        source_path=source_path,
        source_video=dataset.get("video_path") or dataset.get("video_name"),
        labels=filtered["labels"],
        fps=float(fps) if fps else None,
        raw_coords_3d=raw,
        filtered_coords_3d=filtered["coords_3d"],
        filters_applied=filtered["filters_applied"],
        parameters=filtered["parameters"],
        summary=filtered["summary"],
        dataset=dataset,
    )


def _default_filtered_path(source_path: str | None) -> Path:
    if not source_path:
        raise ValueError("Cannot choose a filtered output path without a source coordinate path.")
    source = Path(source_path)
    if source.name.endswith("_raw.npy"):
        return source.with_name(source.name.replace("_raw.npy", "_filtered.npy"))
    if source.name.endswith(".npy"):
        return source.with_name(source.stem + "_filtered.npy")
    return source.with_suffix(".filtered.npy")


def coordinate_records(
    coords_3d: np.ndarray, labels: list[str], *, suffix: str | None = None
) -> list[dict[str, list[float]]]:
    """Convert coordinates to a JSON-friendly per-frame record list."""
    records: list[dict[str, list[float]]] = []
    for frame in np.asarray(coords_3d):
        item: dict[str, list[float]] = {}
        for label, xy in zip(labels, frame):
            key = f"{label}_{suffix}" if suffix else str(label)
            item[key] = [float(xy[0]), float(xy[1])] if np.isfinite(xy).all() else [-1.0, -1.0]
        records.append(item)
    return records


def _update_tracking_metadata(
    metadata_path: str,
    result: CoordinateFilterResult,
    filtered_path: str,
    summary_path: str,
) -> bool:
    path = Path(metadata_path)
    if not path.exists():
        return False
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    datasets = metadata.get("datasets")
    if not isinstance(datasets, dict):
        return False

    source_path = str(result.source_path or "")
    candidates: list[tuple[str, dict[str, Any]]] = []
    for key, info in datasets.items():
        if not isinstance(info, dict):
            continue
        coordinate_paths = info.get("coordinate_paths")
        if isinstance(coordinate_paths, dict) and source_path in {
            str(value) for value in coordinate_paths.values()
        }:
            candidates.append((str(key), info))
    if not candidates and len(datasets) == 1:
        key, info = next(iter(datasets.items()))
        if isinstance(info, dict):
            candidates.append((str(key), info))
    if not candidates:
        return False

    _, dataset_info = candidates[0]
    coordinate_paths = dataset_info.setdefault("coordinate_paths", {})
    if isinstance(coordinate_paths, dict):
        coordinate_paths["filtered"] = filtered_path
    dataset_info["filter_summary_path"] = summary_path
    dataset_info["filter_source_path"] = source_path or None
    dataset_info["filter_created"] = datetime.now().isoformat()
    dataset_info["filters_applied"] = result.filters_applied
    dataset_info["filter_parameters"] = result.parameters
    dataset_info["filter_summary"] = result.summary
    atomic_write_json(path, metadata, newline=False)
    return True


def save_filtered_tracking_dataset(
    result: CoordinateFilterResult,
    *,
    output_path: str | None = None,
    update_metadata: bool = True,
    save_json_records: bool = False,
) -> dict[str, Any]:
    """Save filtered coordinates and a compact summary next to the source file."""
    filtered_path = Path(output_path) if output_path else _default_filtered_path(result.source_path)
    filtered_path = atomic_save_array(filtered_path, result.filtered_coords_flat)

    summary_path = filtered_path.with_name(filtered_path.stem + "_filter_summary.json")
    summary_payload = {
        "source_path": result.source_path,
        "source_video": result.source_video,
        "filtered_path": str(filtered_path),
        "labels": result.labels,
        "fps": result.fps,
        "filters_applied": result.filters_applied,
        "parameters": result.parameters,
        "summary": result.summary,
        "created": datetime.now().isoformat(),
    }
    atomic_write_json(summary_path, summary_payload, newline=False)

    records_path = None
    if save_json_records:
        records_path = filtered_path.with_name(filtered_path.stem + "_records.json")
        atomic_write_json(
            records_path,
            coordinate_records(result.filtered_coords_3d, result.labels, suffix="filtered"),
            indent=None,
            newline=False,
        )

    metadata_updated = False
    metadata_path = result.dataset.get("metadata_path") or (result.dataset.get("artifact") or {}).get(
        "metadata_path"
    )
    if update_metadata and metadata_path:
        metadata_updated = _update_tracking_metadata(
            str(metadata_path),
            result,
            str(filtered_path),
            str(summary_path),
        )

    return {
        "filtered_path": str(filtered_path),
        "summary_path": str(summary_path),
        "records_path": str(records_path) if records_path else None,
        "metadata_path": str(metadata_path) if metadata_path else None,
        "metadata_updated": metadata_updated,
        "summary": result.summary,
        "filters_applied": result.filters_applied,
        "parameters": result.parameters,
    }
