"""Render tracking overlays, calculate kinematic metrics and publish dataset metadata."""

import hashlib
import json
import os
from datetime import datetime
from itertools import combinations
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from tqdm import tqdm

from core.file_store import atomic_save_array, atomic_write_json
from core.tracking_progress import (
    tracking_diagnostics_enabled,
)
from core.tracking_schema import (
    canonical_tracking_id,
)
from core.video_io import video_capture, video_writer
from tools.interactive.overlay_style import point_overlay_style


def _fingerprint(value):
    encoded = json.dumps(value, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def _filename_component(value: str, max_bytes: int) -> str:
    """Leave room for the encoder's suffix and keep user labels inside one filename."""
    clean = value.replace("/", "_").replace("\\", "_").replace("\x00", "_")
    encoded = clean.encode("utf-8")
    if clean == value and len(encoded) <= max_bytes:
        return value
    suffix = "_" + _fingerprint(value)
    return encoded[: max_bytes - len(suffix)].decode("utf-8", errors="ignore") + suffix


def _dataset_key(datasets, base, labels):
    # Preserve the ID of a saved dataset even when another request shares
    # the first three labels used by canonical_tracking_id.
    key = canonical_tracking_id(base, labels)
    previous = datasets.get(key) or {}
    if previous.get("labels") and list(previous["labels"]) != list(labels):
        return f"{key}_{_fingerprint(labels)}"
    return key


def _length(vectors):
    """Euclidean lengths of the coordinate pairs on the last axis."""
    return np.sqrt(np.sum(vectors**2, axis=-1))


def _displacements(points, valid):
    """Measure each track from its own first observation, preserving gaps."""
    result = np.full(valid.shape, np.nan)
    for column in range(points.shape[1]):
        observed = valid[:, column]
        samples = points[observed, column]
        if len(samples):
            result[observed, column] = _length(samples - samples[0])
    return result


def _spatial_metrics(points, valid):
    counts = valid.sum(axis=1)
    centroid = np.full((len(points), 2), np.nan)
    visible = counts > 0
    if visible.any():
        centroid[visible] = np.mean(points[visible], axis=1, where=valid[visible, :, None])
    distances = _length(points - centroid[:, None, :])

    # A bounding box needs at least two complete points in the same frame.
    boxes = np.full((len(points), 3), np.nan)
    enough = counts >= 2
    if enough.any():
        frame_points = points[enough]
        observed = valid[enough, :, None]
        high = np.max(np.where(observed, frame_points, -np.inf), axis=1)
        low = np.min(np.where(observed, frame_points, np.inf), axis=1)
        spans = high - low
        boxes[enough, :2] = spans
        boxes[enough, 2] = spans[:, 0] * spans[:, 1]
    return centroid, distances, boxes


class TrackingOutputMixin:
    def _resolve_video_output_context(self, video_path, feature_tuples):
        if self.long_term_memory_dir:
            ltm_dir = os.path.join(self.long_term_memory_dir, "coordinates")
        else:
            video_parent = os.path.dirname(os.path.abspath(video_path))
            if os.path.basename(video_parent) == "videos":
                ltm_dir = os.path.join(os.path.dirname(video_parent), "long_term_memory", "coordinates")
            else:
                ltm_dir = os.path.join(video_parent, "coordinates")
        ltm_dir = os.path.abspath(ltm_dir)

        base = os.path.splitext(os.path.basename(video_path))[0]
        video_dir = os.path.join(ltm_dir, base)
        os.makedirs(video_dir, exist_ok=True)

        labels = [
            str(feature[0] if isinstance(feature, tuple) else feature) for feature in feature_tuples or []
        ]
        short_features = "_".join(labels[:2]) or "nofeature"
        if len(labels) > 2:
            # A group and the merged track can start with the same two labels.
            short_features += f"_etc_{_fingerprint(labels)}"
        short_features = _filename_component(short_features, 96)
        artifact_prefix = _filename_component(f"{base}_{short_features}", 154)
        return {
            "ltm_dir": ltm_dir,
            "base": base,
            "video_dir": video_dir,
            "short_features": short_features,
            "artifact_prefix": artifact_prefix,
        }

    def get_label_color_map(self, labels):
        cmap = matplotlib.colormaps.get_cmap("gist_rainbow")
        color_map = {}
        for i, label in enumerate(sorted(labels)):
            color = cmap(i / max(1, len(labels)))
            color = (int(color[0] * 255), int(color[1] * 255), int(color[2] * 255))
            color_map[label] = color
        return color_map

    def draw_points_on_frame_bgr(self, frame, frame_coords, label_order, color_map):
        style = point_overlay_style(frame)
        for label_idx, label in enumerate(label_order):
            pt = frame_coords[label_idx]
            if np.isnan(pt).any():
                continue
            x, y = int(pt[0]), int(pt[1])
            color_rgb = color_map[label]
            color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
            alpha = 0.7
            color_with_alpha = tuple(int(c * alpha) for c in color_bgr)
            frame = cv2.circle(frame, (x, y), style.ring_radius, color_with_alpha, -1)
            plus_size = style.cross_size
            frame = cv2.line(
                frame, (x - plus_size, y), (x + plus_size, y), (255, 255, 255), style.line_thickness
            )
            frame = cv2.line(
                frame, (x, y - plus_size), (x, y + plus_size), (255, 255, 255), style.line_thickness
            )
        return frame

    def write_overlay_video(self, video_path, coords_array, label_order, color_map, output_path, fps):
        reshaped = coords_array.reshape(coords_array.shape[0], len(label_order), 2)
        with video_capture(video_path) as cap:
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video for overlay writing: {video_path}")
            size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            with video_writer(output_path, fps, size, source=video_path) as write_frame:
                for frame_idx in tqdm(
                    range(len(reshaped)),
                    desc="Writing overlay video",
                    disable=not tracking_diagnostics_enabled(),
                ):
                    ret, frame = cap.read()
                    if not ret:
                        raise RuntimeError(f"Could not read frame {frame_idx} for overlay: {video_path}")
                    write_frame(
                        self.draw_points_on_frame_bgr(frame, reshaped[frame_idx], label_order, color_map)
                    )

    def calculate_extensive_metrics(
        self, coords, label_order, fps, base, short_features, video_dir, tracking_mode=None
    ):
        """Save frame-aligned arrays. Leave undefined observations and derivatives as NaN."""
        metrics = {}
        n_frames = len(coords)
        n_features = len(label_order)
        points = coords.reshape(n_frames, n_features, 2)
        valid = ~np.isnan(points).any(axis=2)

        def save(name, values):
            stem = _filename_component(f"{base}_{short_features}_{name}", 232)
            path = os.path.join(video_dir, f"{stem}.npy")
            atomic_save_array(path, values)
            metrics[name] = path

        step = _length(np.diff(points, axis=0))
        speeds = np.full(valid.shape, np.nan)
        speeds[1:] = step * fps
        save("speed_px_per_sec", speeds)
        per_frame = np.full(valid.shape, np.nan)
        per_frame[1:] = step
        save("speed_px_per_frame", per_frame)
        acceleration = np.full(valid.shape, np.nan)
        acceleration[1:] = np.diff(speeds, axis=0) * fps
        save("acceleration", acceleration)

        if 1 < n_features <= self.pairwise_metrics_max_features:
            distances = np.full((n_frames, n_features, n_features), np.nan)
            for i, j in combinations(range(n_features), 2):
                distances[:, i, j] = distances[:, j, i] = _length(points[:, i] - points[:, j])
            save("inter_feature_distances", distances)
            names = [label.lower().replace(" ", "_").replace("'", "") for label in label_order]
            for i, j in combinations(range(n_features), 2):
                name = f"distance_{names[i]}_to_{names[j]}"
                if name in metrics:
                    name += f"_{i}_{j}"
                save(name, distances[:, i, j])
            del distances
        elif n_features > self.pairwise_metrics_max_features:
            metrics["inter_feature_distances_skipped"] = (
                f"Skipped pairwise distance metrics because feature count {n_features} exceeds "
                f"limit {self.pairwise_metrics_max_features}."
            )

        save("displacement_from_origin", _displacements(points, valid))
        if 3 <= n_features <= self.angular_metrics_max_features:
            velocity = np.full((n_frames, n_features - 2), np.nan)
            for i in range(n_features - 2):
                angles = self.calculate_angle(points[:, i], points[:, i + 1], points[:, i + 2])
                velocity[1:, i] = np.diff(angles) * fps
            save("angular_velocity", velocity)
        elif n_features > self.angular_metrics_max_features:
            metrics["angular_velocity_skipped"] = (
                f"Skipped angular velocity because feature count {n_features} exceeds "
                f"limit {self.angular_metrics_max_features}."
            )

        centroids, distances_to_center, boxes = _spatial_metrics(points, valid)
        save("centroids", centroids)
        save("distance_from_centroid", distances_to_center)
        save("bounding_box_metrics", boxes)
        return metrics

    def calculate_angle(self, p1, p2, p3):
        """Return the angle at p2 in radians, or NaN for a zero-length arm."""
        v1, v2 = p1 - p2, p3 - p2
        norm = _length(v1) * _length(v2)
        dot = np.sum(v1 * v2, axis=-1)
        cosine = np.divide(dot, norm, out=np.full(np.shape(norm), np.nan), where=norm != 0)
        return np.arccos(np.clip(cosine, -1.0, 1.0))

    def update_metadata(
        self,
        metadata_path,
        base,
        short_features,
        label_order,
        coordinate_paths,
        metrics_data,
        fps,
        total_frames,
        dense_tracking_info=None,
        refinement_info=None,
        output_video=None,
        tracking_mode=None,
        tracking_request=None,
    ):
        """Upsert one dataset and return the ID used by the saved metadata."""
        path = Path(metadata_path)
        metadata = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        datasets = metadata.setdefault("datasets", {})
        tracking_id = _dataset_key(datasets, base, label_order)
        datasets[tracking_id] = {
            "id": tracking_id,
            "video_base": base,
            "labels": label_order,
            "n_frames": total_frames,
            "fps": fps,
            "duration_seconds": total_frames / fps if fps > 0 else 0,
            "created": datetime.now().isoformat(),
            "tracking_mode": tracking_mode or "standard_point_tracking",
            "tracking_request": tracking_request or {},
            "coordinate_paths": coordinate_paths,
            "metric_paths": metrics_data,
            "metadata_path": str(path),
            "dense_tracking": dense_tracking_info or {},
            "refinement": refinement_info or {},
            "data_shapes": {
                "coordinates": f"(frames={total_frames}, labels={len(label_order)}, coords=2)",
                **{name: "See NPY file for shape" for name in metrics_data.keys()},
            },
            **({"output_video": output_video} if output_video else {}),
        }
        atomic_write_json(path, metadata, newline=False)
        return tracking_id
