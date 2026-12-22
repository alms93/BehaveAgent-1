"""Write optional diagnostic artifacts for pose training and inference."""

from __future__ import annotations

import json
import math
import os
import re

import cv2
import numpy as np

from core.file_store import atomic_write_json
from tools.interactive.behaveagent_pose.core import (
    _CropPoseDataset,
    _observation_center,
)
from tools.interactive.overlay_style import point_overlay_style


class BehaveAgentDebugMixin:
    def _configure_debug_detector_output(self, output_dir: str, artifact_prefix: str, label_order: list[str]):
        self._debug_detector_heatmap_dir = None
        self._debug_detector_heatmap_count = 0
        self._debug_detector_heatmap_frames = set()
        if not self.debug_detector_heatmaps_enabled:
            return
        raw_frames = os.environ.get("BEHAVEAGENT_POSE_DEBUG_DETECTOR_HEATMAP_FRAMES", "").strip()
        if raw_frames:
            for part in re.split(r"[,\s]+", raw_frames):
                if not part:
                    continue
                try:
                    self._debug_detector_heatmap_frames.add(int(part))
                except ValueError:
                    continue
        show_proposal_boxes = bool(getattr(self, "debug_detector_show_proposal_boxes", False))
        root = os.path.join(output_dir, f"{artifact_prefix}_behaveagent_detector_heatmaps")
        os.makedirs(root, exist_ok=True)
        self._debug_detector_heatmap_dir = root
        metadata = {
            "input_size": int(self.input_size),
            "heatmap_size": int(self.heatmap_size),
            "limit": int(self.debug_detector_heatmap_limit),
            "every_n_frames": int(self.debug_detector_heatmap_every),
            "frame_filter": sorted(self._debug_detector_heatmap_frames),
            "labels": list(label_order),
            "legend": {
                "left_panel": "original frame with selected detector centers and raw heatmap peak candidates",
                "middle_panel": "raw sigmoid center heatmap overlay; dim heat means low detector confidence",
                "right_panel": "per-frame normalized center heatmap overlay; useful for seeing shape when confidence is low",
                "circle": "selected detector center",
                "cross": "crop-pose keypoint predicted inside the selected detector crop",
                "small_gray_dot": "raw detector heatmap candidate before final filtering/linking",
            },
            "show_proposal_boxes": bool(show_proposal_boxes),
        }
        atomic_write_json(os.path.join(root, "metadata.json"), metadata, newline=False)
        self._log(f"[debug detector heatmaps] writing center/heatmap overlays to {root}")

    def _debug_should_save_detector_heatmap(self, frame_idx: int) -> bool:
        if not self.debug_detector_heatmaps_enabled or not self._debug_detector_heatmap_dir:
            return False
        if int(self.debug_detector_heatmap_limit) <= 0:
            return False
        if int(self._debug_detector_heatmap_count) >= int(self.debug_detector_heatmap_limit):
            return False
        if self._debug_detector_heatmap_frames:
            return int(frame_idx) in self._debug_detector_heatmap_frames
        every = int(self.debug_detector_heatmap_every)
        if every > 0:
            return int(frame_idx) >= 0 and int(frame_idx) % every == 0
        return True

    def _save_debug_detector_heatmap_image(
        self,
        frame_rgb: np.ndarray,
        center_prob: np.ndarray,
        detections: list[dict],
        raw_candidates: list[dict],
        frame_idx: int,
        max_objects: int,
    ):
        if not self._debug_should_save_detector_heatmap(frame_idx):
            return
        heat = np.asarray(center_prob, dtype=np.float32)
        if heat.ndim != 2 or heat.size == 0:
            return
        frame_h, frame_w = frame_rgb.shape[:2]
        if frame_h <= 0 or frame_w <= 0:
            return
        view_scale = min(1.0, 860.0 / max(float(frame_h), float(frame_w)))
        view_w = max(1, int(round(frame_w * view_scale)))
        view_h = max(1, int(round(frame_h * view_scale)))
        sx = float(view_w) / max(float(frame_w), 1.0)
        sy = float(view_h) / max(float(frame_h), 1.0)
        base = cv2.cvtColor(
            cv2.resize(frame_rgb, (view_w, view_h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_RGB2BGR
        )
        heat_clean = np.nan_to_num(heat, nan=0.0, posinf=0.0, neginf=0.0)
        raw_u8 = np.clip(heat_clean * 255.0, 0, 255).astype(np.uint8)
        raw_u8 = cv2.resize(raw_u8, (view_w, view_h), interpolation=cv2.INTER_CUBIC)
        heat_max = float(np.max(heat_clean)) if heat_clean.size else 0.0
        norm = heat_clean / max(heat_max, 1e-6)
        norm_u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
        norm_u8 = cv2.resize(norm_u8, (view_w, view_h), interpolation=cv2.INTER_CUBIC)
        raw_overlay = cv2.addWeighted(base, 0.55, cv2.applyColorMap(raw_u8, cv2.COLORMAP_TURBO), 0.45, 0)
        norm_overlay = cv2.addWeighted(base, 0.45, cv2.applyColorMap(norm_u8, cv2.COLORMAP_TURBO), 0.55, 0)
        frame_panel = base.copy()

        def scale_xy(pt: np.ndarray) -> tuple[int, int] | None:
            arr = np.asarray(pt, dtype=np.float32)
            if arr.shape != (2,) or np.isnan(arr).any():
                return None
            return int(round(float(arr[0]) * sx)), int(round(float(arr[1]) * sy))

        def draw_annotations(panel: np.ndarray, *, include_candidates: bool):
            style = point_overlay_style(panel)
            if include_candidates:
                for cand in raw_candidates[:24]:
                    xy = scale_xy(np.asarray(cand.get("center_raw", [np.nan, np.nan]), dtype=np.float32))
                    if xy is None:
                        continue
                    cv2.circle(panel, xy, max(1, style.core_radius - 1), (190, 190, 190), -1, cv2.LINE_AA)
                    cv2.putText(
                        panel,
                        f"{int(cand.get('raw_rank', 0))}:{float(cand.get('score', 0.0)):.2f}",
                        (xy[0] + style.core_radius + 1, xy[1] - style.core_radius),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.30, style.font_scale * 0.8),
                        (220, 220, 220),
                        style.text_thickness,
                        cv2.LINE_AA,
                    )
            for det_idx, det in enumerate(detections):
                color = self._debug_point_color(det_idx)
                center = scale_xy(np.asarray(det.get("center", [np.nan, np.nan]), dtype=np.float32))
                if center is not None:
                    cv2.circle(panel, center, style.ring_radius, color, -1, cv2.LINE_AA)
                    cv2.circle(
                        panel,
                        center,
                        style.ring_radius + style.line_thickness,
                        (0, 0, 0),
                        style.line_thickness,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        panel,
                        f"d{det_idx} s={float(det.get('score', 0.0)):.2f}",
                        (center[0] + style.label_offset, center[1] + style.label_offset),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        style.font_scale,
                        color,
                        style.text_thickness,
                        cv2.LINE_AA,
                    )
                kp = np.asarray(det.get("keypoints", []), dtype=np.float32)
                if kp.ndim == 2 and kp.shape[0] > 0:
                    xy = scale_xy(kp[0])
                    if xy is not None:
                        cv2.drawMarker(
                            panel,
                            xy,
                            color,
                            markerType=cv2.MARKER_TILTED_CROSS,
                            markerSize=style.cross_size * 2,
                            thickness=style.line_thickness,
                            line_type=cv2.LINE_AA,
                        )

        for idx, panel in enumerate((frame_panel, raw_overlay, norm_overlay)):
            draw_annotations(panel, include_candidates=(idx == 0))
        panels = [frame_panel, raw_overlay, norm_overlay]
        header_w = max(view_w * len(panels), 720)
        header = np.zeros((70, header_w, 3), dtype=np.uint8)
        title = (
            f"detector heatmap f={int(frame_idx)} "
            f"dets={len(detections)} raw_candidates={len(raw_candidates)} "
            f"max_objects={int(max_objects)} center_peak={heat_max:.3f}"
        )
        cv2.putText(
            header, title[:150], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA
        )
        subtitle = "original + candidates | raw center heatmap | normalized center heatmap"
        cv2.putText(
            header, subtitle[:170], (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1, cv2.LINE_AA
        )
        grid = np.hstack(panels)
        if grid.shape[1] < header.shape[1]:
            grid = np.hstack(
                [grid, np.zeros((grid.shape[0], header.shape[1] - grid.shape[1], 3), dtype=np.uint8)]
            )
        elif header.shape[1] < grid.shape[1]:
            header = np.hstack(
                [header, np.zeros((header.shape[0], grid.shape[1] - header.shape[1], 3), dtype=np.uint8)]
            )
        count = int(self._debug_detector_heatmap_count)
        out_path = os.path.join(
            str(self._debug_detector_heatmap_dir),
            f"{count:04d}_f{int(frame_idx):06d}_detector_heatmap_bbox.jpg",
        )
        cv2.imwrite(out_path, np.vstack([header, grid]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        self._debug_detector_heatmap_count = count + 1

    def _configure_debug_crop_output(self, output_dir: str, artifact_prefix: str, label_order: list[str]):
        self._debug_crop_dir = None
        self._debug_crop_counts = {}
        self._debug_crop_frames = set()
        if not self.debug_crops_enabled:
            return
        root = os.path.join(output_dir, f"{artifact_prefix}_behaveagent_pose_debug_crops")
        for stage in ("train", "infer", "fallback", "infer_low_quality"):
            os.makedirs(os.path.join(root, stage), exist_ok=True)
            os.makedirs(os.path.join(root, f"{stage}_heatmaps"), exist_ok=True)
            self._debug_crop_counts[stage] = 0
        raw_frames = os.environ.get("BEHAVEAGENT_POSE_DEBUG_CROP_FRAMES", "").strip()
        if raw_frames:
            for part in re.split(r"[,\s]+", raw_frames):
                if not part:
                    continue
                try:
                    self._debug_crop_frames.add(int(part))
                except ValueError:
                    continue
        self._debug_crop_dir = root
        metadata = {
            "input_size": int(self.input_size),
            "heatmap_size": int(self.heatmap_size),
            "crop_size": int(self.crop_size),
            "crop_heatmap_size": int(self.crop_heatmap_size),
            "limit_per_stage": int(self.debug_crop_limit),
            "low_quality_limit": int(self.debug_low_quality_limit),
            "every_n_frames": int(self.debug_crop_every),
            "frame_filter": sorted(self._debug_crop_frames),
            "labels": list(label_order),
            "legend": {
                "target": "filled circle labeled T<index>",
                "prediction": "cross labeled P<index>:<confidence>",
                "low_confidence_prediction": "gray cross",
                "center": "white square",
                "heatmaps": "one contact-sheet image per saved inference/fallback crop; warmer color means higher sigmoid heatmap probability",
                "infer_low_quality": "saved when an unordered keypoint group has missing or ambiguous heatmap candidates",
                "unordered_assignment_debug": "JSONL records where unordered slot assignment looked ambiguous, collapsed, or jumpy",
            },
        }
        atomic_write_json(os.path.join(root, "metadata.json"), metadata, newline=False)
        self._log(f"[debug crops] writing crop images to {root}")

    def _debug_should_save_crop(self, stage: str, frame_idx: int) -> bool:
        if not self.debug_crops_enabled or not self._debug_crop_dir:
            return False
        if stage == "infer_low_quality":
            limit = max(0, int(getattr(self, "debug_low_quality_limit", 80)))
            return limit > 0 and int(self._debug_crop_counts.get(stage, 0)) < limit
        if int(self.debug_crop_limit) <= 0:
            return False
        if int(self._debug_crop_counts.get(stage, 0)) >= int(self.debug_crop_limit):
            return False
        if stage == "train":
            return True
        if self._debug_crop_frames:
            return int(frame_idx) in self._debug_crop_frames
        every = int(self.debug_crop_every)
        return every > 0 and int(frame_idx) % every == 0

    @staticmethod
    def _debug_point_color(local_idx: int) -> tuple[int, int, int]:
        palette = [
            (66, 135, 245),
            (66, 220, 100),
            (245, 105, 66),
            (220, 66, 245),
            (245, 215, 66),
            (66, 220, 245),
        ]
        return palette[int(local_idx) % len(palette)]

    def _save_debug_crop_image(
        self,
        stage: str,
        frame_rgb: np.ndarray,
        crop: tuple[int, int, int, int],
        frame_idx: int,
        *,
        target_points: np.ndarray | None = None,
        target_valid: np.ndarray | None = None,
        pred_points: np.ndarray | None = None,
        pred_confidence: np.ndarray | None = None,
        pred_keep: np.ndarray | None = None,
        center: np.ndarray | None = None,
        heatmaps: np.ndarray | None = None,
        heatmap_points_local: np.ndarray | None = None,
        heatmap_peak_scores: np.ndarray | None = None,
        details: str = "",
    ):
        if not self._debug_should_save_crop(stage, frame_idx):
            return
        x1, y1, x2, y2 = [int(v) for v in crop]
        crop_rgb = frame_rgb[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
        crop_h, crop_w = crop_rgb.shape[:2]
        if crop_h <= 0 or crop_w <= 0:
            return
        scale = max(1.0, min(4.0, 420.0 / max(float(crop_h), float(crop_w))))
        out_w = max(1, int(round(crop_w * scale)))
        out_h = max(1, int(round(crop_h * scale)))
        canvas = cv2.resize(crop_rgb, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
        style = point_overlay_style(canvas)

        def to_canvas(pt: np.ndarray) -> tuple[int, int] | None:
            arr = np.asarray(pt, dtype=np.float32)
            if arr.shape != (2,) or np.isnan(arr).any():
                return None
            return (
                int(round((float(arr[0]) - float(x1)) * scale)),
                int(round((float(arr[1]) - float(y1)) * scale)),
            )

        if target_points is not None:
            pts = np.asarray(target_points, dtype=np.float32)
            valid = (
                np.asarray(target_valid, dtype=bool)
                if target_valid is not None
                else ~np.isnan(pts).any(axis=1)
            )
            for local_idx, pt in enumerate(pts):
                if local_idx >= len(valid) or not bool(valid[local_idx]):
                    continue
                xy = to_canvas(pt)
                if xy is None:
                    continue
                color = self._debug_point_color(local_idx)
                cv2.circle(canvas, xy, style.ring_radius, color, -1, cv2.LINE_AA)
                cv2.circle(
                    canvas,
                    xy,
                    style.ring_radius + style.line_thickness,
                    (0, 0, 0),
                    style.line_thickness,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    f"T{local_idx}",
                    (xy[0] + style.label_offset, xy[1] - style.core_radius),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    style.font_scale,
                    color,
                    style.text_thickness,
                    cv2.LINE_AA,
                )

        if pred_points is not None:
            pts = np.asarray(pred_points, dtype=np.float32)
            conf = (
                np.asarray(pred_confidence, dtype=np.float32)
                if pred_confidence is not None
                else np.ones(pts.shape[0], dtype=np.float32)
            )
            keep = np.asarray(pred_keep, dtype=bool) if pred_keep is not None else ~np.isnan(pts).any(axis=1)
            for local_idx, pt in enumerate(pts):
                xy = to_canvas(pt)
                if xy is None:
                    continue
                color = (
                    self._debug_point_color(local_idx)
                    if local_idx < len(keep) and bool(keep[local_idx])
                    else (140, 140, 140)
                )
                cv2.drawMarker(
                    canvas,
                    xy,
                    color,
                    markerType=cv2.MARKER_TILTED_CROSS,
                    markerSize=style.cross_size * 2,
                    thickness=style.line_thickness,
                    line_type=cv2.LINE_AA,
                )
                val = (
                    float(conf[local_idx]) if local_idx < len(conf) and np.isfinite(conf[local_idx]) else 0.0
                )
                cv2.putText(
                    canvas,
                    f"P{local_idx}:{val:.2f}",
                    (xy[0] + style.label_offset, xy[1] + style.label_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    style.font_scale,
                    color,
                    style.text_thickness,
                    cv2.LINE_AA,
                )

        if center is not None:
            xy = to_canvas(np.asarray(center, dtype=np.float32))
            if xy is not None:
                cv2.rectangle(
                    canvas,
                    (xy[0] - style.core_radius, xy[1] - style.core_radius),
                    (xy[0] + style.core_radius, xy[1] + style.core_radius),
                    (255, 255, 255),
                    style.line_thickness,
                )

        header = np.zeros((64, max(out_w, 320), 3), dtype=np.uint8)
        title = f"{stage} f={int(frame_idx)} crop=({x1},{y1},{x2},{y2})"
        cv2.putText(
            header, title[:110], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )
        if details:
            cv2.putText(
                header,
                details[:110],
                (8, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )
        if canvas.shape[1] < header.shape[1]:
            canvas = np.hstack(
                [canvas, np.zeros((canvas.shape[0], header.shape[1] - canvas.shape[1], 3), dtype=np.uint8)]
            )
        elif header.shape[1] < canvas.shape[1]:
            header = np.hstack(
                [header, np.zeros((header.shape[0], canvas.shape[1] - header.shape[1], 3), dtype=np.uint8)]
            )
        count = int(self._debug_crop_counts.get(stage, 0))
        out_path = os.path.join(
            str(self._debug_crop_dir), stage, f"{count:04d}_f{int(frame_idx):06d}_{stage}.jpg"
        )
        cv2.imwrite(out_path, np.vstack([header, canvas]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        self._save_debug_heatmap_image(
            stage,
            int(frame_idx),
            count,
            crop_rgb,
            heatmaps,
            heatmap_points_local,
            heatmap_peak_scores,
            details=details,
        )
        self._debug_crop_counts[stage] = count + 1

    def _save_debug_heatmap_image(
        self,
        stage: str,
        frame_idx: int,
        count: int,
        crop_rgb: np.ndarray,
        heatmaps: np.ndarray | None,
        points_local: np.ndarray | None,
        peak_scores: np.ndarray | None,
        *,
        details: str = "",
    ):
        if heatmaps is None or not self._debug_crop_dir:
            return
        hm = np.asarray(heatmaps, dtype=np.float32)
        if hm.ndim != 3 or hm.shape[0] <= 0:
            return
        crop_h, crop_w = crop_rgb.shape[:2]
        if crop_h <= 0 or crop_w <= 0:
            return
        scale = max(1.0, min(4.0, 360.0 / max(float(crop_h), float(crop_w))))
        out_w = max(1, int(round(crop_w * scale)))
        out_h = max(1, int(round(crop_h * scale)))
        base = cv2.cvtColor(
            cv2.resize(crop_rgb, (out_w, out_h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_RGB2BGR
        )
        style = point_overlay_style(base)
        pts = np.asarray(points_local, dtype=np.float32) if points_local is not None else None
        peaks = np.asarray(peak_scores, dtype=np.float32) if peak_scores is not None else None
        tiles: list[np.ndarray] = []
        for local_idx in range(hm.shape[0]):
            heat = hm[local_idx]
            if not np.isfinite(heat).any():
                heat_u8 = np.zeros((out_h, out_w), dtype=np.uint8)
                heat_max = 0.0
            else:
                heat = np.nan_to_num(heat, nan=0.0, posinf=0.0, neginf=0.0)
                heat_max = float(np.max(heat))
                heat_u8 = np.clip(heat * 255.0, 0, 255).astype(np.uint8)
                heat_u8 = cv2.resize(heat_u8, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
            colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
            tile = cv2.addWeighted(base, 0.45, colored, 0.55, 0)
            color = self._debug_point_color(local_idx)
            if pts is not None and local_idx < pts.shape[0]:
                pt = pts[local_idx]
                if np.asarray(pt).shape == (2,) and not np.isnan(pt).any():
                    xy = (
                        int(round(float(pt[0]) * float(out_w) / max(float(self.crop_size), 1.0))),
                        int(round(float(pt[1]) * float(out_h) / max(float(self.crop_size), 1.0))),
                    )
                    cv2.drawMarker(
                        tile,
                        xy,
                        color,
                        markerType=cv2.MARKER_TILTED_CROSS,
                        markerSize=style.cross_size * 2,
                        thickness=style.line_thickness,
                        line_type=cv2.LINE_AA,
                    )
            peak_val = (
                float(peaks[local_idx])
                if peaks is not None and local_idx < peaks.shape[0] and np.isfinite(peaks[local_idx])
                else heat_max
            )
            cv2.putText(
                tile,
                f"H{local_idx} peak={peak_val:.3f}",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                tile,
                f"H{local_idx} peak={peak_val:.3f}",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                1,
                cv2.LINE_AA,
            )
            tiles.append(tile)
        if not tiles:
            return
        cols = 2 if len(tiles) > 1 else 1
        rows = int(math.ceil(len(tiles) / float(cols)))
        blank = np.zeros_like(tiles[0])
        padded = tiles + [blank.copy() for _ in range(rows * cols - len(tiles))]
        grid_rows = [np.hstack(padded[row * cols : (row + 1) * cols]) for row in range(rows)]
        grid = np.vstack(grid_rows)
        header = np.zeros((64, max(grid.shape[1], 360), 3), dtype=np.uint8)
        title = f"{stage} heatmaps f={int(frame_idx)} crop_pose_heatmap={self.crop_heatmap_size}"
        cv2.putText(
            header, title[:120], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )
        if details:
            cv2.putText(
                header,
                details[:120],
                (8, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )
        if grid.shape[1] < header.shape[1]:
            grid = np.hstack(
                [grid, np.zeros((grid.shape[0], header.shape[1] - grid.shape[1], 3), dtype=np.uint8)]
            )
        elif header.shape[1] < grid.shape[1]:
            header = np.hstack(
                [header, np.zeros((header.shape[0], grid.shape[1] - header.shape[1], 3), dtype=np.uint8)]
            )
        out_dir = os.path.join(str(self._debug_crop_dir), f"{stage}_heatmaps")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{count:04d}_f{int(frame_idx):06d}_{stage}_heatmaps.jpg")
        cv2.imwrite(out_path, np.vstack([header, grid]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    def _save_debug_training_crops(self, dataset: "_CropPoseDataset"):
        if not self.debug_crops_enabled or not self._debug_crop_dir:
            return
        for sample_idx, sample in enumerate(dataset.samples):
            frame_idx = int(sample["frame_idx"])
            frame = dataset.frames_by_idx.get(frame_idx)
            if frame is None:
                continue
            center_idx = self._unique_center_keypoint_index()
            self._save_debug_crop_image(
                "train",
                frame,
                sample["crop"],
                frame_idx,
                target_points=sample["points"],
                target_valid=sample["valid"],
                center=_observation_center(sample["points"], sample["valid"], center_idx),
                details=f"sample={sample_idx} target input={self.crop_size} heatmap={self.crop_heatmap_size}",
            )

    def _save_debug_augmented_training_crops(self, dataset: "_CropPoseDataset", n_samples: int = 48):
        """Save the *actual augmented* crop-pose inputs the model trains on: RGB
        with any composited distractor animal, the instance-cue location marked
        (yellow), and the supervised target keypoints (red). Lets the synthetic
        compositing be eyeballed for realism and correct cue placement."""
        if not self.debug_crops_enabled or not self._debug_crop_dir or len(dataset) == 0:
            return
        out_dir = os.path.join(self._debug_crop_dir, "augmented")
        os.makedirs(out_dir, exist_ok=True)
        # Boost the distractor rate for the dump so composites are actually shown.
        saved_prob = float(getattr(dataset, "distractor_prob", 0.0))
        if saved_prob > 0.0:
            dataset.distractor_prob = max(saved_prob, 0.85)
        try:
            count = min(int(n_samples), max(1, len(dataset)) * 3)
            for i in range(count):
                idx = i % len(dataset)
                try:
                    item = dataset[idx]
                except Exception:
                    continue
                img = item["image"].numpy()
                rgb = np.clip(img[:3].transpose(1, 2, 0), 0.0, 1.0)
                vis = np.ascontiguousarray((rgb[..., ::-1] * 255).astype(np.uint8))
                h, w = vis.shape[:2]
                if img.shape[0] >= 4:
                    cue = img[3]
                    cy, cx = np.unravel_index(int(np.argmax(cue)), cue.shape)
                    cv2.drawMarker(vis, (int(cx), int(cy)), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
                    cv2.circle(vis, (int(cx), int(cy)), int(0.08 * max(h, w)), (0, 255, 255), 1)
                pts = item["target_points"].numpy()
                valid = item["target_valid"].numpy()
                for k in range(pts.shape[0]):
                    if float(valid[k]) > 0.5:
                        cv2.circle(vis, (int(pts[k, 0]), int(pts[k, 1])), 3, (0, 0, 255), -1)
                cv2.imwrite(os.path.join(out_dir, f"aug_{i:03d}_s{idx}.jpg"), vis)
        finally:
            dataset.distractor_prob = saved_prob
        self._log(f"[debug augmented crops] wrote cue/distractor previews to {out_dir}")

    def _reset_unordered_assignment_debug(self):
        self._unordered_assignment_events = []
        self._unordered_assignment_stats = {
            "enabled": bool(getattr(self, "debug_unordered_assignment_enabled", True)),
            "groups_seen": 0,
            "with_candidate_pool": 0,
            "missing_candidates": 0,
            "extra_candidates": 0,
            "duplicate_candidates": 0,
            "raw_channels_collapsed": 0,
            "low_assignment_margin": 0,
            "large_slot_jump": 0,
            "events_recorded": 0,
            "event_limit": int(getattr(self, "debug_unordered_assignment_event_limit", 500)),
            "margin_fraction_of_spacing": 0.15,
            "candidate_distance_threshold_px": float(self._unordered_duplicate_distance_px(())),
            "jump_threshold_px": float(
                max(
                    20.0,
                    float(getattr(self, "_default_crop_side", 96.0)) * 0.20,
                )
            ),
            "conservative_assignment": bool(getattr(self, "unordered_conservative_assignment", True)),
            "held_slots": 0,
            "accepted_slots": 0,
            "low_margin_groups_held": 0,
            "candidate_pool_pruned": 0,
            "object_local_side_enabled": bool(getattr(self, "object_local_side_enabled", True)),
            "object_local_side_weight": float(getattr(self, "object_local_side_weight", 0.35)),
            "object_local_side_costs_added": 0,
            "object_local_side_templates_initialized": 0,
        }

    def _record_unordered_assignment_debug(
        self,
        *,
        frame_idx: int,
        group_index: int,
        local_indices: list[int],
        det: dict,
        last_slot_pos: np.ndarray,
        candidate_xy: np.ndarray,
        candidate_conf: np.ndarray | None,
        channel_candidate_counts: list[int],
        cost: np.ndarray,
        assignments: list[tuple[int, int]],
        known_slots: list[int],
        assignment_margin: float | None,
        margin_threshold: float,
        candidate_pool_used: bool,
    ):
        if not bool(getattr(self, "debug_unordered_assignment_enabled", True)):
            return
        if not getattr(self, "_unordered_assignment_stats", None):
            self._reset_unordered_assignment_debug()

        stats = self._unordered_assignment_stats
        stats["groups_seen"] = int(stats.get("groups_seen", 0)) + 1
        if candidate_pool_used:
            stats["with_candidate_pool"] = int(stats.get("with_candidate_pool", 0)) + 1

        idxs = [int(v) for v in local_indices]
        group_size = len(idxs)
        candidate_xy = np.asarray(candidate_xy, dtype=np.float32).reshape(-1, 2)
        candidate_count = int(candidate_xy.shape[0])
        if candidate_count < group_size:
            stats["missing_candidates"] = int(stats.get("missing_candidates", 0)) + 1
        if candidate_count > group_size:
            stats["extra_candidates"] = int(stats.get("extra_candidates", 0)) + 1

        candidate_min_dist = self._finite_pair_distance(candidate_xy)
        raw_kp = np.asarray(det.get("keypoints"), dtype=np.float32)
        raw_group = (
            raw_kp[idxs]
            if raw_kp.ndim == 2 and raw_kp.shape[0] > max(idxs, default=-1)
            else np.empty((0, 2), dtype=np.float32)
        )
        raw_min_dist = self._finite_pair_distance(raw_group)
        prev_group = (
            np.asarray(last_slot_pos[idxs], dtype=np.float32)
            if last_slot_pos.ndim == 2 and last_slot_pos.shape[0] > max(idxs, default=-1)
            else np.empty((0, 2), dtype=np.float32)
        )
        prev_min_dist = self._finite_pair_distance(prev_group)

        duplicate_threshold = (
            self._unordered_duplicate_distance_px(idxs)
            if candidate_pool_used
            else self._coincident_peak_radius(idxs)
        )
        jump_threshold = float(stats.get("jump_threshold_px", 20.0))
        reasons: list[str] = []
        if candidate_count < group_size:
            reasons.append("missing_candidates")
        if candidate_count > group_size:
            reasons.append("extra_candidates")
        if candidate_min_dist is not None and candidate_min_dist < max(1e-6, duplicate_threshold):
            stats["duplicate_candidates"] = int(stats.get("duplicate_candidates", 0)) + 1
            reasons.append("duplicate_candidates")
        if raw_min_dist is not None and raw_min_dist < max(1e-6, duplicate_threshold):
            stats["raw_channels_collapsed"] = int(stats.get("raw_channels_collapsed", 0)) + 1
            reasons.append("raw_channels_collapsed")

        cost_arr = np.asarray(cost, dtype=np.float64)
        chosen_costs: list[float] = []
        assigned_pairs: list[dict] = []
        for row, slot in assignments:
            val = None
            if slot in known_slots:
                val = float(cost_arr[row, known_slots.index(slot)])
                chosen_costs.append(val)
            assigned_pairs.append({"candidate": int(row), "slot": int(slot), "cost_px": val})
        max_chosen_cost = max([v for v in chosen_costs if np.isfinite(v)], default=0.0)
        if max_chosen_cost > jump_threshold:
            stats["large_slot_jump"] = int(stats.get("large_slot_jump", 0)) + 1
            reasons.append("large_slot_jump")

        if assignment_margin is not None and assignment_margin <= margin_threshold:
            stats["low_assignment_margin"] = int(stats.get("low_assignment_margin", 0)) + 1
            reasons.append("low_assignment_margin")

        if not reasons:
            return

        severe_reasons = {
            "missing_candidates",
            "raw_channels_collapsed",
            "low_assignment_margin",
            "large_slot_jump",
        }
        if not any(reason in severe_reasons for reason in reasons):
            return

        limit = max(0, int(getattr(self, "debug_unordered_assignment_event_limit", 500)))
        if len(self._unordered_assignment_events) >= limit:
            return

        conf_list = (
            [float(v) for v in np.asarray(candidate_conf, dtype=np.float32).reshape(-1)]
            if candidate_conf is not None
            else []
        )
        event = {
            "frame": int(frame_idx),
            "group_index": int(group_index),
            "local_indices": idxs,
            "reasons": sorted(set(reasons)),
            "candidate_pool_used": bool(candidate_pool_used),
            "candidate_count": candidate_count,
            "channel_candidate_counts": [int(v) for v in channel_candidate_counts],
            "candidate_min_distance_px": None if candidate_min_dist is None else float(candidate_min_dist),
            "raw_channel_min_distance_px": None if raw_min_dist is None else float(raw_min_dist),
            "previous_slot_min_distance_px": None if prev_min_dist is None else float(prev_min_dist),
            "assignment_margin_px": None if assignment_margin is None else float(assignment_margin),
            "max_chosen_cost_px": float(max_chosen_cost),
            "assignments": assigned_pairs,
            "candidate_confidence": conf_list[:8],
            "cost_matrix": np.round(cost_arr, 3).tolist(),
            "cost_matrix_slots": known_slots,
            "margin_threshold_px": float(margin_threshold),
            "duplicate_threshold_px": float(duplicate_threshold),
            "candidate_xy": np.round(candidate_xy[:8], 2).tolist(),
            "raw_group_xy": np.round(raw_group, 2).tolist() if raw_group.size else [],
            "previous_slot_xy": np.round(prev_group, 2).tolist() if prev_group.size else [],
            "fallback": bool(det.get("fallback", False)),
        }
        self._unordered_assignment_events.append(event)
        stats["events_recorded"] = int(len(self._unordered_assignment_events))

    def _write_unordered_assignment_debug(self, output_dir: str, artifact_prefix: str) -> str | None:
        if not self._unordered_assignment_events:
            return None
        path = os.path.join(output_dir, f"{artifact_prefix}_behaveagent_unordered_assignment_debug.jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            for event in self._unordered_assignment_events:
                handle.write(json.dumps(event, sort_keys=True) + "\n")
        return path

    def _candidate_diagnostics(self, max_objects: int) -> dict:
        return {
            "enabled": bool(max_objects > 1),
            "final_track_count": int(max_objects),
            "raw_candidate_limit": int(self._raw_detection_limit(max_objects)),
            "raw_detection_multiplier": float(self.raw_detection_multiplier),
            "raw_detection_extra": int(self.raw_detection_extra),
            "raw_detection_cap": int(self.raw_detection_cap),
            "raw_candidate_nms_frac": float(self.raw_candidate_nms_frac),
            "raw_candidate_nms_floor_px": float(self.raw_candidate_nms_floor_px),
            "duplicate_distance_px": float(self._duplicate_track_distance_px()),
            "duplicate_distance_frac": float(self.duplicate_track_distance_frac),
            "missing_over_duplicate": bool(self.occlusion_missing_over_duplicate),
            "event_occlusion_memory_enabled": bool(self.event_occlusion_memory_enabled),
        }

    def _stream_diagnostics(self) -> dict:
        return {
            "stream_inference_stride": int(getattr(self, "_stream_inference_stride", 1)),
            "stream_offline_fast": dict(getattr(self, "_stream_offline_fast_diag", {})),
            "stream_predicted_frames": int(len(getattr(self, "_stream_predicted_frame_indices", []) or [])),
        }

    def _crop_inference_diagnostics(self) -> dict:
        return {
            "inference_call_counts": {
                "pose_crop_predict_calls": int(getattr(self, "_pose_crop_predict_count", 0)),
                "pose_crop_heatmap_cpu_transfers": int(getattr(self, "_pose_crop_heatmap_cpu_count", 0)),
                "pose_crop_candidate_extractions": int(getattr(self, "_pose_crop_candidate_count", 0)),
            },
            "inference_crop_retry": {
                "enabled": bool(self.retry_bad_pose_crop_enabled),
                "mode": "single_expand_retry",
                "expand": float(self.retry_bad_pose_crop_expand),
                "edge_frac": float(self.retry_bad_pose_crop_edge_frac),
                "shift_frac": float(self.retry_bad_pose_crop_shift_frac),
                "min_score_gain": float(self.retry_bad_pose_crop_min_score_gain),
                "probe_attempts": int(self.retry_bad_pose_crop_probe_attempts),
                "min_accept_rate": float(self.retry_bad_pose_crop_min_accept_rate),
                "backoff_every": int(self.retry_bad_pose_crop_backoff_every),
                "candidates": int(getattr(self, "_pose_crop_retry_candidate_count", 0)),
                "attempts": int(getattr(self, "_pose_crop_retry_count", 0)),
                "accepted": int(getattr(self, "_pose_crop_retry_accept_count", 0)),
                "skipped_by_backoff": int(getattr(self, "_pose_crop_retry_skipped_count", 0)),
            },
        }

    def _association_diagnostics(self, max_objects: int) -> dict:
        return {
            "multiobject_tracking": {
                **{str(k): v for k, v in getattr(self, "_multiobject_tracking_diag", {}).items()},
                "final_tracks_remain_fixed": int(max_objects),
            },
            "identity_recovery_events": list(getattr(self, "_identity_recovery_events", [])),
            "occlusion_memory_events": list(getattr(self, "_occlusion_memory_events", [])),
        }

    def _debug_image_diagnostics(self) -> dict:
        return {
            "debug_crops": {
                "enabled": bool(self.debug_crops_enabled),
                "path": self._debug_crop_dir,
                "counts": {str(k): int(v) for k, v in self._debug_crop_counts.items()},
                "limit_per_stage": int(self.debug_crop_limit),
                "low_quality_limit": int(self.debug_low_quality_limit),
                "ambiguous_peak_ratio": float(self.debug_ambiguous_peak_ratio),
                "every_n_frames": int(self.debug_crop_every),
                "frame_filter": sorted(int(v) for v in self._debug_crop_frames),
            },
            "debug_detector_heatmaps": {
                "enabled": bool(self.debug_detector_heatmaps_enabled),
                "path": self._debug_detector_heatmap_dir,
                "count": int(self._debug_detector_heatmap_count),
                "limit": int(self.debug_detector_heatmap_limit),
                "every_n_frames": int(self.debug_detector_heatmap_every),
                "frame_filter": sorted(int(v) for v in self._debug_detector_heatmap_frames),
            },
        }

    @staticmethod
    def _confidence_diagnostics(
        labels: list[str], confidence: np.ndarray, interpolated_mask: np.ndarray
    ) -> dict:
        return {
            "mean_direct_confidence": float(confidence[~interpolated_mask].mean())
            if np.any(~interpolated_mask)
            else 0.0,
            "per_feature": {
                label: {
                    "mean_confidence": float(confidence[:, idx].mean()),
                    "interpolation_rate": float(interpolated_mask[:, idx].mean()),
                }
                for idx, label in enumerate(labels)
            },
        }

    def _save_track_stages(
        self,
        debug_path: str,
        debug_arrays: dict[str, np.ndarray],
        coords: np.ndarray,
        label_order: list[str],
        groups: list[list[int]],
        object_boxes: np.ndarray | None,
    ) -> dict:
        """Write intermediate tracks and compare each stage to the input anchors."""
        debug_arrays["anchors"] = coords.astype(np.float32, copy=True)
        debug_arrays["label_order"] = np.asarray(label_order)
        np.savez_compressed(debug_path, **debug_arrays)
        stage_report = {
            "detector_centers_vs_anchors": self._detector_anchor_error_report(
                debug_arrays["det_centers"],
                debug_arrays["det_scores"],
                debug_arrays["det_fallback"],
                coords,
                groups,
                object_boxes=object_boxes,
            )
        }
        for stage_name in [
            "linked_coords",
            "anchor_overwritten_coords",
            "anchor_guarded_coords",
            "smoothed_coords",
            "pre_refinement_coords",
            "refined_coords",
            "final_coords",
        ]:
            if stage_name in debug_arrays:
                stage_report[stage_name] = self._stage_anchor_error_report(
                    debug_arrays[stage_name],
                    coords,
                    label_order,
                )
        return {"debug_path": debug_path, "debug_stage_report": stage_report}
