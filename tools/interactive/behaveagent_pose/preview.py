"""Render model predictions, keypoint legends and detail crops for review."""

from __future__ import annotations

import os
import re
import traceback

import cv2
import numpy as np

from core.cancellation import ExecutionCancelled
from core.video_io import video_capture
from tools.interactive.behaveagent_pose.core import (
    nn,
    torch,
)
from tools.interactive.behaveagent_pose.unordered_slots import saved_landmark_warning
from tools.interactive.overlay_style import point_overlay_style


class BehaveAgentPreviewMixin:
    @staticmethod
    def _preview_keypoint_color(index: int) -> tuple[int, int, int]:
        """Return a fluorescent BGR color for one keypoint legend entry."""
        palette = [
            (0, 0, 255),
            (0, 255, 0),
            (255, 0, 255),
            (0, 255, 255),
            (255, 255, 0),
            (0, 128, 255),
            (255, 64, 0),
            (128, 0, 255),
            (0, 255, 128),
            (255, 0, 128),
            (64, 255, 0),
            (255, 128, 0),
        ]
        return palette[int(index) % len(palette)]

    @staticmethod
    def _preview_label_origin(
        *,
        frame_shape: tuple[int, ...],
        point_xy: tuple[int, int],
        text_size: tuple[int, int],
        occupied: list[tuple[int, int, int, int]],
        margin: int = 4,
    ) -> tuple[int, int, int, int]:
        """Place a keypoint label without covering markers or other labels."""
        height, width = int(frame_shape[0]), int(frame_shape[1])
        x, y = point_xy
        text_w, text_h = text_size
        box_w = text_w + 2 * margin
        box_h = text_h + 2 * margin
        distance = max(12, box_h // 2 + 6)
        candidates = [
            (x + distance, y - box_h - distance // 2),
            (x + distance, y + distance // 2),
            (x - box_w - distance, y - box_h - distance // 2),
            (x - box_w - distance, y + distance // 2),
            (x - box_w // 2, y - box_h - distance),
            (x - box_w // 2, y + distance),
        ]

        def clamp(left: int, top: int) -> tuple[int, int, int, int]:
            left = max(2, min(width - box_w - 2, int(left)))
            top = max(36, min(height - box_h - 2, int(top)))
            return left, top, left + box_w, top + box_h

        def overlaps(box: tuple[int, int, int, int]) -> bool:
            return any(
                not (
                    box[2] + 2 <= other[0]
                    or other[2] + 2 <= box[0]
                    or box[3] + 2 <= other[1]
                    or other[3] + 2 <= box[1]
                )
                for other in occupied
            )

        boxes = list(dict.fromkeys(clamp(left, top) for left, top in candidates))
        for box in boxes:
            if not overlaps(box):
                return box

        # Dense predictions can exhaust the positions immediately around a point.
        # Search the remaining tile deterministically, preferring the nearest free
        # location, so labels remain readable instead of silently overlapping.
        search_step = max(6, margin * 2)
        search_boxes = {
            clamp(left, top)
            for top in range(36, max(37, height - box_h + 1), search_step)
            for left in range(2, max(3, width - box_w + 1), search_step)
        }
        search_boxes = sorted(
            search_boxes,
            key=lambda box: (
                ((box[0] + box[2]) // 2 - x) ** 2 + ((box[1] + box[3]) // 2 - y) ** 2,
                box[1],
                box[0],
            ),
        )
        for box in search_boxes:
            if not overlaps(box):
                return box

        return min(
            boxes + search_boxes,
            key=lambda box: sum(
                max(0, min(box[2], other[2]) - max(box[0], other[0]))
                * max(0, min(box[3], other[3]) - max(box[1], other[1]))
                for other in occupied
            ),
        )

    @staticmethod
    def _model_preview_detail_crop(
        frame_shape: tuple[int, ...],
        prediction: dict,
    ) -> tuple[int, int, int, int] | None:
        """Return a contextual square crop containing a prediction and its errors."""
        frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
        xs: list[float] = []
        ys: list[float] = []
        bbox = prediction.get("bbox")
        if bbox is not None:
            box = np.asarray(bbox, dtype=np.float32).reshape(-1)
            if box.size == 4 and np.isfinite(box).all():
                xs.extend([float(box[0]), float(box[2])])
                ys.extend([float(box[1]), float(box[3])])
        keypoints = np.asarray(prediction.get("keypoints", []), dtype=np.float32)
        if keypoints.ndim == 2 and keypoints.shape[1] == 2:
            valid = keypoints[np.isfinite(keypoints).all(axis=1)]
            if valid.size:
                xs.extend(float(value) for value in valid[:, 0])
                ys.extend(float(value) for value in valid[:, 1])
        if not xs or not ys:
            return None

        left, right = min(xs), max(xs)
        top, bottom = min(ys), max(ys)
        content_side = max(right - left, bottom - top, 1.0)
        # Include enough surrounding anatomy to expose an off-body point rather
        # than centering so tightly on the prediction that an error looks valid.
        side = max(content_side * 1.40, min(frame_w, frame_h) * 0.18, 96.0)
        side = min(side, float(max(frame_w, frame_h)))
        center_x = (left + right) * 0.5
        center_y = (top + bottom) * 0.5
        crop_left = center_x - side * 0.5
        crop_top = center_y - side * 0.5
        crop_right = crop_left + side
        crop_bottom = crop_top + side
        if crop_left < 0:
            crop_right -= crop_left
            crop_left = 0.0
        if crop_top < 0:
            crop_bottom -= crop_top
            crop_top = 0.0
        if crop_right > frame_w:
            crop_left -= crop_right - frame_w
            crop_right = float(frame_w)
        if crop_bottom > frame_h:
            crop_top -= crop_bottom - frame_h
            crop_bottom = float(frame_h)
        return (
            max(0, int(np.floor(crop_left))),
            max(0, int(np.floor(crop_top))),
            min(frame_w, int(np.ceil(crop_right))),
            min(frame_h, int(np.ceil(crop_bottom))),
        )

    def _render_model_preview_panel(
        self,
        *,
        frame_rgb: np.ndarray,
        predictions: list[dict],
        label_indices: dict[str, int],
        output_width: int,
        crop_rect: tuple[int, int, int, int] | None,
        header: str,
    ) -> np.ndarray:
        """Render one overview/detail panel with semantic, identity-free markers."""
        frame_h, frame_w = frame_rgb.shape[:2]
        if crop_rect is None:
            left, top, right, bottom = 0, 0, frame_w, frame_h
        else:
            left, top, right, bottom = crop_rect
        left = max(0, min(int(left), frame_w - 1))
        top = max(0, min(int(top), frame_h - 1))
        right = max(left + 1, min(int(right), frame_w))
        bottom = max(top + 1, min(int(bottom), frame_h))
        source = cv2.cvtColor(frame_rgb[top:bottom, left:right], cv2.COLOR_RGB2BGR)
        scale = float(output_width) / max(1.0, float(right - left))
        output_h = max(1, int(round(float(bottom - top) * scale)))
        panel = cv2.resize(source, (int(output_width), output_h), interpolation=cv2.INTER_AREA)
        style = point_overlay_style(panel)
        header_h = min(30, panel.shape[0])
        cv2.rectangle(panel, (0, 0), (panel.shape[1], header_h), (0, 0, 0), -1)
        cv2.putText(
            panel,
            header,
            (8, min(21, header_h - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46 if output_width < 300 else 0.56,
            (255, 255, 255),
            1 if output_width < 300 else 2,
            cv2.LINE_AA,
        )
        occupied: list[tuple[int, int, int, int]] = [(0, 0, panel.shape[1], header_h)]
        markers: list[tuple[int, int, str, tuple[int, int, int], int]] = []
        for prediction in predictions:
            bbox = prediction.get("bbox")
            if bbox is not None:
                box = np.asarray(bbox, dtype=np.float32).reshape(-1)
                if box.size == 4 and np.isfinite(box).all():
                    p1 = (
                        int(round((float(box[0]) - left) * scale)),
                        int(round((float(box[1]) - top) * scale)),
                    )
                    p2 = (
                        int(round((float(box[2]) - left) * scale)),
                        int(round((float(box[3]) - top) * scale)),
                    )
                    if p2[0] >= 0 and p2[1] >= 0 and p1[0] < panel.shape[1] and p1[1] < panel.shape[0]:
                        cv2.rectangle(panel, p1, p2, (210, 210, 210), 1, cv2.LINE_AA)
            keypoints = np.asarray(prediction.get("keypoints", []), dtype=np.float32)
            labels = [str(value) for value in prediction.get("keypoint_labels") or []]
            if keypoints.ndim != 2 or keypoints.shape[1] != 2:
                continue
            for keypoint_index, xy in enumerate(keypoints):
                if not np.isfinite(xy).all():
                    continue
                x = int(round((float(xy[0]) - left) * scale))
                y = int(round((float(xy[1]) - top) * scale))
                if not (0 <= x < panel.shape[1] and 0 <= y < panel.shape[0]):
                    continue
                label = (
                    labels[keypoint_index]
                    if keypoint_index < len(labels)
                    else f"keypoint_{keypoint_index + 1}"
                )
                legend_index = label_indices.setdefault(label, len(label_indices))
                color = self._preview_keypoint_color(legend_index)
                marker_radius = max(4, min(9, style.ring_radius))
                cv2.circle(panel, (x, y), marker_radius, color, -1, cv2.LINE_AA)
                markers.append((x, y, f"K{legend_index + 1}", color, marker_radius))

        for x, y, _tag, _color, marker_radius in markers:
            clearance = marker_radius + 3
            occupied.append((x - clearance, y - clearance, x + clearance, y + clearance))
        for x, y, tag, color, _marker_radius in markers:
            font_scale = 0.34 if output_width < 300 else 0.42
            thickness = 1
            (text_w, text_h), _baseline = cv2.getTextSize(
                tag,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                thickness,
            )
            label_box = self._preview_label_origin(
                frame_shape=panel.shape,
                point_xy=(x, y),
                text_size=(text_w, text_h),
                occupied=occupied,
            )
            occupied.append(label_box)
            cv2.line(
                panel,
                (x, y),
                ((label_box[0] + label_box[2]) // 2, (label_box[1] + label_box[3]) // 2),
                color,
                1,
                cv2.LINE_AA,
            )
            cv2.rectangle(panel, label_box[:2], label_box[2:], (20, 20, 20), -1)
            cv2.putText(
                panel,
                tag,
                (label_box[0] + 4, label_box[3] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )
        return panel

    def _render_model_preview_sheet(
        self,
        *,
        frames_by_idx: dict[int, np.ndarray],
        predictions_by_frame: dict[int, list[dict]],
        output_path: str,
        model_id: str,
    ) -> str:
        tile_w = 640
        keypoint_labels: list[str] = []
        for frame_idx in sorted(predictions_by_frame):
            for pred in predictions_by_frame.get(int(frame_idx), []):
                labels = [str(value) for value in pred.get("keypoint_labels") or []]
                keypoints = np.asarray(pred.get("keypoints", []), dtype=np.float32)
                count = int(keypoints.shape[0]) if keypoints.ndim == 2 else 0
                for kp_idx in range(count):
                    label = labels[kp_idx] if kp_idx < len(labels) else f"keypoint_{kp_idx + 1}"
                    if label not in keypoint_labels:
                        keypoint_labels.append(label)
        label_indices = {label: idx for idx, label in enumerate(keypoint_labels)}

        tiles: list[np.ndarray] = []
        for frame_idx in sorted(frames_by_idx.keys()):
            frame_rgb = frames_by_idx[int(frame_idx)]
            predictions = list(predictions_by_frame.get(int(frame_idx), []))
            overview = self._render_model_preview_panel(
                frame_rgb=frame_rgb,
                predictions=predictions,
                label_indices=label_indices,
                output_width=tile_w,
                crop_rect=None,
                header=f"frame {int(frame_idx)} | overview",
            )
            detail_crops = [self._model_preview_detail_crop(frame_rgb.shape, pred) for pred in predictions]
            detail_crops = [crop for crop in detail_crops if crop is not None]
            detail_rows: list[np.ndarray] = []
            if detail_crops:
                detail_cols = min(4, max(2, len(detail_crops)))
                detail_w = max(120, tile_w // detail_cols)
                detail_panels = [
                    self._render_model_preview_panel(
                        frame_rgb=frame_rgb,
                        predictions=predictions,
                        label_indices=label_indices,
                        output_width=detail_w,
                        crop_rect=crop,
                        header="frame-local detail",
                    )
                    for crop in detail_crops
                ]
                for start in range(0, len(detail_panels), detail_cols):
                    row_panels = detail_panels[start : start + detail_cols]
                    row_h = max(panel.shape[0] for panel in row_panels)
                    row = np.full((row_h, tile_w, 3), 245, dtype=np.uint8)
                    for col, panel in enumerate(row_panels):
                        x0 = col * detail_w
                        row[: panel.shape[0], x0 : x0 + panel.shape[1]] = panel
                    detail_rows.append(row)
            elif predictions:
                detail_rows = []
            else:
                notice = np.full((44, tile_w, 3), 32, dtype=np.uint8)
                cv2.putText(
                    notice,
                    "NO INSTANCES DETECTED IN THIS FRAME",
                    (12, 29),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (80, 210, 255),
                    2,
                    cv2.LINE_AA,
                )
                detail_rows = [notice]
            tiles.append(np.vstack([overview, *detail_rows]))
        if not tiles:
            raise ValueError("No preview frames were rendered.")
        cols = 2 if len(tiles) > 1 else 1
        rows = int(np.ceil(len(tiles) / cols))
        max_h = max(tile.shape[0] for tile in tiles)
        sheet_w = cols * tile_w
        legend_cols = 2 if sheet_w >= 900 and len(keypoint_labels) > 1 else 1
        legend_rows = max(1, int(np.ceil(max(1, len(keypoint_labels)) / legend_cols)))
        legend_row_h = 27
        legend_h = 10 + legend_rows * legend_row_h
        title_h = 66
        sheet = np.full(
            (rows * max_h + title_h + legend_h, sheet_w, 3),
            245,
            dtype=np.uint8,
        )
        cv2.rectangle(sheet, (0, 0), (sheet.shape[1], title_h), (28, 28, 28), -1)
        title = f"identity-free saved model preview: {model_id}"
        if len(title) > 118:
            title = title[:115] + "..."
        cv2.putText(
            sheet,
            title,
            (12, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.64,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            sheet,
            "INDEPENDENT FRAMES | MARKERS ARE SEMANTIC KEYPOINTS, NOT SUBJECT IDENTITIES",
            (12, 51),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (80, 220, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(sheet, (0, title_h), (sheet_w, title_h + legend_h), (42, 42, 42), -1)
        legend_col_w = sheet_w // legend_cols
        for idx, label in enumerate(keypoint_labels):
            row = idx // legend_cols
            col = idx % legend_cols
            left = col * legend_col_w + 12
            center_y = title_h + 8 + row * legend_row_h + legend_row_h // 2
            color = self._preview_keypoint_color(idx)
            cv2.circle(sheet, (left + 7, center_y), 5, color, -1, cv2.LINE_AA)
            legend_text = f"K{idx + 1}  {label}"
            base_scale = 0.46
            available_w = max(40, legend_col_w - 42)
            (base_w, _base_h), _baseline = cv2.getTextSize(
                legend_text,
                cv2.FONT_HERSHEY_SIMPLEX,
                base_scale,
                1,
            )
            fitted_scale = max(
                0.28,
                min(base_scale, base_scale * available_w / max(1, base_w)),
            )
            cv2.putText(
                sheet,
                legend_text,
                (left + 23, center_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                fitted_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        for idx, tile in enumerate(tiles):
            row = idx // cols
            col = idx % cols
            y0 = title_h + legend_h + row * max_h
            x0 = col * tile_w
            sheet[y0 : y0 + tile.shape[0], x0 : x0 + tile.shape[1]] = tile
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        if not cv2.imwrite(output_path, sheet):
            raise OSError(f"Could not write model preview to {output_path}")
        return output_path

    @staticmethod
    def _preview_channels(
        detection: dict, indices: list[int], permutation: list[int] | None
    ) -> tuple[list, list]:
        """Project one detection into requested order, keeping each score with its point."""
        points = np.asarray(detection.get("keypoints", []), dtype=np.float32)
        scores = np.asarray(detection.get("confidence", []), dtype=np.float32)
        if permutation and indices:
            # Each detection occupies one contiguous block in the full model layout.
            order = [permutation[index] - indices[0] for index in indices]
            if points.size:
                points = points[order]
            if scores.size:
                scores = scores[order]
        return points.tolist(), scores.tolist()

    def preview_model_card(
        self,
        video_path: str,
        model_card: dict,
        label_order: list[str],
        output_dir: str,
        artifact_prefix: str,
        frame_indices: list[int] | None = None,
        max_frames: int = 4,
        display_label_map: dict[str, str] | None = None,
    ) -> dict:
        """Render identity-free saved-model predictions on representative frames."""
        if torch is None or nn is None:
            return {"success": False, "message": "Torch unavailable for BehaveAgent model preview."}
        if not label_order:
            return {"success": False, "message": "No labels were provided for saved-model preview."}
        with video_capture(video_path) as cap:
            if not cap.isOpened():
                return {"success": False, "message": f"Could not open video: {video_path}"}
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            return {"success": False, "message": "Could not read video frame count."}
        if frame_indices is None:
            n = max(1, min(int(max_frames or 4), int(total_frames)))
            if total_frames <= n:
                frame_indices = list(range(total_frames))
            else:
                frame_indices = [
                    int(round(v))
                    for v in np.linspace(0.10 * (total_frames - 1), 0.90 * (total_frames - 1), n)
                ]
        frame_indices = sorted({int(v) for v in (frame_indices or []) if 0 <= int(v) < total_frames})
        frame_indices = frame_indices[: max(1, int(max_frames or 4))]
        frames_by_idx = self._decode_specific_frames(video_path, frame_indices)
        if not frames_by_idx:
            return {"success": False, "message": "Could not decode preview frames."}

        runtime_layout, layout_error = self._model_card_runtime_layout(model_card, label_order)
        if layout_error:
            return {"success": False, **layout_error}
        predictions_by_frame: dict[int, list[dict]] = {int(idx): [] for idx in frames_by_idx.keys()}
        try:
            for layout_item in runtime_layout:
                group_idx = int(layout_item["group_index"])
                group_card = layout_item["group_card"]
                group_labels = list(layout_item["group_labels"])
                groups = list(layout_item["groups"])
                ok, load_diag = self._load_model_library_group(
                    group_card=group_card,
                    label_order=self._model_channel_labels(layout_item),
                    groups=groups,
                    output_dir=output_dir,
                    artifact_prefix=f"{artifact_prefix}_preview_group{group_idx + 1}",
                )
                if not ok:
                    return {"success": False, **load_diag}
                for frame_idx, frame_rgb in frames_by_idx.items():
                    detections = self._predict_frame(
                        frame_rgb,
                        max_objects=len(groups),
                        proposal_hints=None,
                        frame_idx=int(frame_idx),
                    )
                    for det_idx, det in enumerate(detections[: len(groups)]):
                        local_indices = groups[det_idx]
                        points, scores = self._preview_channels(
                            det, local_indices, layout_item.get("channel_permutation")
                        )
                        label = (
                            group_labels[local_indices[0]]
                            if local_indices and local_indices[0] < len(group_labels)
                            else f"group {group_idx + 1} slot {det_idx + 1}"
                        )
                        predictions_by_frame[int(frame_idx)].append(
                            {
                                "slot": len(predictions_by_frame[int(frame_idx)]),
                                "group_index": int(group_idx),
                                "detection_index": int(det_idx),
                                "label": label,
                                "keypoint_labels": [
                                    (display_label_map or {}).get(
                                        group_labels[index],
                                        group_labels[index],
                                    )
                                    if 0 <= int(index) < len(group_labels)
                                    else f"keypoint_{local_idx + 1}"
                                    for local_idx, index in enumerate(local_indices)
                                ],
                                "center": np.asarray(
                                    det.get("center", [np.nan, np.nan]), dtype=np.float32
                                ).tolist(),
                                "keypoints": points,
                                "confidence": scores,
                                "score": float(det.get("score", 0.0)),
                                "bbox": (
                                    np.asarray(det.get("bbox"), dtype=np.float32).reshape(-1).tolist()
                                    if det.get("bbox") is not None
                                    else None
                                ),
                            }
                        )
            safe_model_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(model_card.get("id") or "model"))[:96]
            preview_path = os.path.join(output_dir, f"{artifact_prefix}_{safe_model_id}_preview.jpg")
            self._render_model_preview_sheet(
                frames_by_idx=frames_by_idx,
                predictions_by_frame=predictions_by_frame,
                output_path=preview_path,
                model_id=str(model_card.get("id") or "model"),
            )
        except ExecutionCancelled:
            raise
        except Exception as exc:
            return {
                "success": False,
                "message": f"Saved-model preview failed: {exc}",
                "traceback": traceback.format_exc(),
            }
        semantic_labels: list[str] = []
        for frame_predictions in predictions_by_frame.values():
            for prediction in frame_predictions:
                for label in prediction.get("keypoint_labels") or []:
                    label = str(label)
                    if label not in semantic_labels:
                        semantic_labels.append(label)
        return {
            "success": True,
            "model_id": model_card.get("id"),
            "landmark_warning": saved_landmark_warning(model_card),
            "preview_path": preview_path,
            "frame_indices": [int(v) for v in sorted(frames_by_idx.keys())],
            "predictions_by_frame": predictions_by_frame,
            "preview_encoding": {
                "marker_ids": {f"K{index + 1}": str(label) for index, label in enumerate(semantic_labels)},
                "distinct_keypoint_colors": True,
                "detector_boxes_are_neutral_gray": True,
                "identity_free_instances": True,
                "instance_order_is_frame_local": True,
                "temporal_identity_available": False,
                "layout": "contextual_hybrid",
                "frame_count": int(len(frames_by_idx)),
                "qa_scope": ["instance_coverage", "semantic_keypoint_placement"],
            },
        }
