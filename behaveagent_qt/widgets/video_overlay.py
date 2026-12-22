"""
Video overlay system for displaying tracking and segmentation results.
"""

import logging
import os
import re
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from core.mask_store import open_mask_array

logger = logging.getLogger(__name__)


class VideoOverlay:
    """Manages video overlays for tracking and segmentation."""

    def __init__(self):
        self.tracking_points = {}
        self.segmentation_masks = {}
        self.bboxes = {}
        self.annotations = {}
        self._lazy_masks = None
        self._tracking_coords = None
        self._tracking_label_order = []
        self._tracking_color_map = {}
        self._tracking_instance_groups = []
        self._skeleton_edges = []
        self._show_masks = True
        self._show_tracking = True
        self._show_skeleton = True
        self._show_trails = True

    def set_visibility(
        self,
        *,
        show_masks: bool | None = None,
        show_tracking: bool | None = None,
        show_skeleton: bool | None = None,
        show_trails: bool | None = None,
    ):
        if show_masks is not None:
            self._show_masks = bool(show_masks)
        if show_tracking is not None:
            self._show_tracking = bool(show_tracking)
        if show_skeleton is not None:
            self._show_skeleton = bool(show_skeleton)
        if show_trails is not None:
            self._show_trails = bool(show_trails)

    def add_tracking_point(
        self, frame: int, x: int, y: int, feature_name: str, color: Tuple[int, int, int] = (0, 255, 0)
    ):
        if frame not in self.tracking_points:
            self.tracking_points[frame] = []
        self.tracking_points[frame].append((x, y, feature_name, color))

    def add_segmentation_mask(
        self, frame: int, mask: np.ndarray, color: Tuple[int, int, int] = (255, 0, 0), alpha: float = 0.5
    ):
        if frame not in self.segmentation_masks:
            self.segmentation_masks[frame] = []
        self.segmentation_masks[frame].append((mask, color, alpha))

    def add_bbox(
        self,
        frame: int,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        label: str = "",
        color: Tuple[int, int, int] = (0, 255, 255),
    ):
        if frame not in self.bboxes:
            self.bboxes[frame] = []
        self.bboxes[frame].append((x1, y1, x2, y2, label, color))

    def add_annotation(
        self, frame: int, x: int, y: int, text: str, color: Tuple[int, int, int] = (255, 255, 255)
    ):
        if frame not in self.annotations:
            self.annotations[frame] = []
        self.annotations[frame].append((x, y, text, color))

    def clear_frame(self, frame: int):
        self.tracking_points.pop(frame, None)
        self.segmentation_masks.pop(frame, None)
        self.bboxes.pop(frame, None)
        self.annotations.pop(frame, None)

    def clear_all(self):
        self.clear_tracking_data()
        self.segmentation_masks.clear()
        self.annotations.clear()
        self._release_masks()

    def _release_masks(self):
        masks, self._lazy_masks = self._lazy_masks, None
        close = getattr(masks, "close", None)
        if callable(close):
            close()

    def clear_tracking_data(self):
        self.tracking_points.clear()
        self.bboxes.clear()
        self._tracking_coords = None
        self._tracking_label_order = []
        self._tracking_color_map = {}
        self._tracking_instance_groups = []
        self._skeleton_edges = []

    @staticmethod
    def _tracking_marker_sizes(frame: np.ndarray) -> tuple[int, int, int]:
        height, width = frame.shape[:2]
        min_dim = max(1, min(height, width))
        point_radius = max(2, int(round(min_dim * 0.0035)))
        skeleton_thickness = max(1, int(round(min_dim * 0.0013)))
        trail_thickness = max(1, int(round(min_dim * 0.0011)))
        return point_radius, skeleton_thickness, trail_thickness

    @staticmethod
    def _modern_palette() -> list[tuple[int, int, int]]:
        return [
            (0, 255, 40),
            (0, 140, 255),
            (255, 42, 220),
            (255, 145, 0),
            (255, 36, 78),
            (0, 235, 235),
            (185, 255, 0),
            (145, 80, 255),
            (255, 230, 0),
            (0, 205, 110),
            (255, 95, 0),
            (80, 220, 255),
        ]

    @staticmethod
    def _label_parts(label: str) -> tuple[str, str]:
        text = str(label or "").strip()
        if not text:
            return "", ""
        match = re.match(r"^(obj\d+)_(.+)$", text)
        if match:
            return match.group(1), match.group(2)
        match = re.match(r"^(.+?_\d+)_(.+)$", text)
        if match:
            return match.group(1), match.group(2)
        return "", text

    def _split_lumped_group_by_repeats(self, label_order: list[str], indices: list[int]):
        """When instance prefixes are missing and several subjects' keypoints land
        in one group, recover the instances by detecting the repeating period of
        keypoint names. Universal — makes no assumption about keypoint type."""
        names = []
        for i in indices:
            part = self._label_parts(label_order[i])[1] if i < len(label_order) else ""
            names.append(str(part or "").lower())
        n = len(indices)
        for period in range(1, n):
            if n % period == 0 and n // period >= 2:
                block = names[:period]
                if all(names[k * period : (k + 1) * period] == block for k in range(n // period)):
                    return [indices[k * period : (k + 1) * period] for k in range(n // period)]
        return None

    def _infer_tracking_instance_groups(self, label_order: list[str]) -> list[list[int]]:
        groups: dict[str, list[int]] = {}
        for idx, label in enumerate(label_order):
            group_key, _ = self._label_parts(label)
            group_key = group_key or "__single__"
            groups.setdefault(group_key, []).append(idx)
        group_lists = list(groups.values())
        # No instance prefixes -> recover instances from the repeating keypoint
        # pattern so keypoints from different subjects are never connected or
        # colored as one object.
        if len(group_lists) == 1 and len(group_lists[0]) > 2:
            recovered = self._split_lumped_group_by_repeats(label_order, group_lists[0])
            if recovered:
                group_lists = recovered
        return group_lists

    def _instance_mst_edges(self, indices: list[int]) -> list[tuple[int, int]]:
        """Skeleton for one instance as a minimum spanning tree over the keypoints'
        median pairwise distance across frames. Data-driven and universal: it
        adapts to any keypoint set (animals, people, vehicles, objects) without
        relying on keypoint names, and connects only keypoints of this instance."""
        k = len(indices)
        if k <= 1:
            return []
        coords = self._tracking_coords
        if coords is None or coords.shape[0] == 0:
            return [(i, i + 1) for i in range(k - 1)]
        pts = coords[:, indices, :]
        dist = np.full((k, k), np.inf, dtype=np.float64)
        for i in range(k):
            for j in range(i + 1, k):
                d = np.sqrt(((pts[:, i, :] - pts[:, j, :]) ** 2).sum(axis=1))
                d = d[~np.isnan(d)]
                if d.size:
                    dist[i, j] = dist[j, i] = float(np.median(d))
        in_tree = [0]
        remaining = set(range(1, k))
        edges: list[tuple[int, int]] = []
        while remaining:
            best = None
            for a in in_tree:
                for b in remaining:
                    if np.isfinite(dist[a, b]) and (best is None or dist[a, b] < best[0]):
                        best = (dist[a, b], a, b)
            if best is None:  # remaining keypoints never co-occur — attach arbitrarily
                b = remaining.pop()
                edges.append((in_tree[-1], b))
                in_tree.append(b)
                continue
            _, a, b = best
            edges.append((a, b))
            in_tree.append(b)
            remaining.discard(b)
        return edges

    def _infer_skeleton_edges(self, label_order: list[str]) -> list[tuple[int, int]]:
        group_lists = self._infer_tracking_instance_groups(label_order)

        edges: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for indices in group_lists:
            for li, lj in self._instance_mst_edges(indices):
                a, b = indices[li], indices[lj]
                edge = tuple(sorted((a, b)))
                if edge in seen:
                    continue
                seen.add(edge)
                edges.append((a, b))
        return edges

    def _draw_tracking_geometry(self, frame: np.ndarray, frame_number: int) -> np.ndarray:
        coords = self._tracking_coords
        if coords is None or frame_number < 0 or frame_number >= coords.shape[0]:
            return frame

        point_radius, skeleton_thickness, trail_thickness = self._tracking_marker_sizes(frame)

        if self._show_trails:
            trail_window = max(4, int(os.environ.get("TRACKING_OVERLAY_TRAIL_LENGTH", "10")))
            start_frame = max(1, frame_number - trail_window + 1)
            trail_layer = frame.copy()
            drew_trails = False
            for label_idx, label in enumerate(self._tracking_label_order):
                color_rgb = self._tracking_color_map.get(label, (79, 195, 247))
                color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
                for idx in range(start_frame, frame_number + 1):
                    prev_pt = coords[idx - 1, label_idx]
                    curr_pt = coords[idx, label_idx]
                    if np.isnan(prev_pt).any() or np.isnan(curr_pt).any():
                        continue
                    cv2.line(
                        trail_layer,
                        (int(prev_pt[0]), int(prev_pt[1])),
                        (int(curr_pt[0]), int(curr_pt[1])),
                        color_bgr,
                        trail_thickness,
                        cv2.LINE_AA,
                    )
                    drew_trails = True
            if drew_trails:
                cv2.addWeighted(trail_layer, 0.28, frame, 0.72, 0, dst=frame)

        if self._show_skeleton and self._skeleton_edges:
            skeleton_layer = frame.copy()
            drew_skeleton = False
            for idx_a, idx_b in self._skeleton_edges:
                if idx_a >= coords.shape[1] or idx_b >= coords.shape[1]:
                    continue
                pt_a = coords[frame_number, idx_a]
                pt_b = coords[frame_number, idx_b]
                if np.isnan(pt_a).any() or np.isnan(pt_b).any():
                    continue
                label_a = self._tracking_label_order[idx_a]
                color_rgb = self._tracking_color_map.get(label_a, (79, 195, 247))
                color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
                cv2.line(
                    skeleton_layer,
                    (int(pt_a[0]), int(pt_a[1])),
                    (int(pt_b[0]), int(pt_b[1])),
                    color_bgr,
                    skeleton_thickness,
                    cv2.LINE_AA,
                )
                drew_skeleton = True
            if drew_skeleton:
                cv2.addWeighted(skeleton_layer, 0.60, frame, 0.40, 0, dst=frame)

        for label_idx, label in enumerate(self._tracking_label_order):
            pt = coords[frame_number, label_idx]
            if np.isnan(pt).any():
                continue
            x, y = int(pt[0]), int(pt[1])
            color_rgb = self._tracking_color_map.get(label, (79, 195, 247))
            color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
            cv2.circle(frame, (x, y), point_radius, color_bgr, -1, cv2.LINE_AA)
        return frame

    def apply_overlays(self, frame: np.ndarray, frame_number: int) -> np.ndarray:
        result = frame.copy()

        if self._show_masks:
            result = self._apply_lazy_masks(result, frame_number)

            if frame_number in self.segmentation_masks:
                overlay = result.copy()
                for mask, color, alpha in self.segmentation_masks[frame_number]:
                    if mask.shape[:2] != result.shape[:2]:
                        continue
                    mask_u8 = (mask > 0).astype(np.uint8)
                    mask_colored = np.zeros_like(result)
                    mask_colored[mask_u8 > 0] = color
                    overlay = cv2.addWeighted(overlay, 1.0, mask_colored, alpha, 0)
                    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(overlay, contours, -1, color, 2, cv2.LINE_AA)
                result = overlay

        if frame_number in self.bboxes:
            for x1, y1, x2, y2, label, color in self.bboxes[frame_number]:
                cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
                if label:
                    cv2.putText(result, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        if self._show_tracking:
            result = self._draw_tracking_geometry(result, frame_number)
            if self._tracking_coords is None and frame_number in self.tracking_points:
                point_radius, _skeleton_thickness, _trail_thickness = self._tracking_marker_sizes(result)
                for x, y, _feature_name, color in self.tracking_points[frame_number]:
                    cv2.circle(result, (x, y), point_radius, color, -1, cv2.LINE_AA)

        if frame_number in self.annotations:
            for x, y, text, color in self.annotations[frame_number]:
                cv2.putText(result, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return result

    def load_from_tracking_results(self, tracking_results: Dict[str, Any], video_fps: float = 30.0):
        self.clear_tracking_data()
        coordinate_paths = tracking_results.get("coordinate_paths")
        if not isinstance(coordinate_paths, dict):
            return
        coords_path = coordinate_paths.get("filtered") or coordinate_paths.get("raw")
        if not coords_path:
            return
        try:
            coords = np.load(coords_path)
            label_order = tracking_results.get("labels", [])
            if coords.ndim != 2:
                return
            n_frames, n_cols = coords.shape
            n_features = n_cols // 2
            if n_features <= 0:
                return
            if not label_order or len(label_order) != n_features:
                label_order = [
                    label_order[idx] if idx < len(label_order) else f"feature_{idx}"
                    for idx in range(n_features)
                ]
            self._tracking_coords = coords.reshape(n_frames, n_features, 2).astype(np.float32)
            self._tracking_label_order = list(label_order)
            palette = self._modern_palette()
            self._tracking_instance_groups = self._infer_tracking_instance_groups(self._tracking_label_order)
            self._tracking_color_map = {}
            for group_idx, indices in enumerate(self._tracking_instance_groups):
                color = palette[group_idx % len(palette)]
                for label_idx in indices:
                    if 0 <= int(label_idx) < len(self._tracking_label_order):
                        self._tracking_color_map[self._tracking_label_order[int(label_idx)]] = color
            self._skeleton_edges = self._infer_skeleton_edges(self._tracking_label_order)
        except Exception as e:
            logger.warning("Could not load tracking coordinates. %s", e)

    def set_lazy_masks(self, masks_npy_path: str):
        self._release_masks()
        if not masks_npy_path or not os.path.exists(masks_npy_path):
            return
        try:
            self._lazy_masks = open_mask_array(masks_npy_path, mmap_mode="r")
            if self._lazy_masks.ndim != 4:
                self._release_masks()
        except Exception as exc:
            self._release_masks()
            logger.warning("Could not load masks from %s. %s", masks_npy_path, exc)

    def _apply_lazy_masks(self, frame: np.ndarray, frame_number: int) -> np.ndarray:
        masks = getattr(self, "_lazy_masks", None)
        if masks is None or frame_number >= masks.shape[0]:
            return frame
        overlay = frame.copy()
        colors = self._modern_palette()
        n_masks = masks.shape[1]
        for j in range(n_masks):
            mask = masks[frame_number, j]
            if not np.any(mask):
                continue
            if mask.shape[:2] != frame.shape[:2]:
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (frame.shape[1], frame.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            mask_u8 = (mask > 0).astype(np.uint8)
            color_rgb = colors[j % len(colors)]
            color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
            colored = np.zeros_like(frame)
            colored[mask_u8 > 0] = color_bgr
            overlay = cv2.addWeighted(overlay, 1.0, colored, 0.28, 0)
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, color_bgr, 2, cv2.LINE_AA)
        return overlay

    def load_from_segmentation_results(self, segmentation_results: Dict[str, Any]):
        if "mask_data" in segmentation_results:
            masks_path = segmentation_results["mask_data"].get("masks")
            if masks_path:
                self.set_lazy_masks(masks_path)
