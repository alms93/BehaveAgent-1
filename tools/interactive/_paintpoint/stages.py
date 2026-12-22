"""Write intermediate canvases, overlays and panel metadata for inspection."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from core.media_review import write_review_image
from core.tracking_progress import tracking_diagnostic


class StageOutputMixin:
    def set_stage_output_dir(self, output_dir: str | os.PathLike | None) -> None:
        """Enable or disable structured source/output/overlay stage artifacts."""
        if output_dir is None or str(output_dir).strip() == "":
            self.stage_output_dir = None
            self.save_stage_outputs = False
            return
        self.stage_output_dir = Path(output_dir).expanduser()
        self.save_stage_outputs = True

    @staticmethod
    def _safe_stage_part(value: object, fallback: str = "target") -> str:
        text = str(value or "").strip().lower().replace(os.sep, "_")
        chars = [ch if ch.isalnum() else "_" for ch in text]
        safe = "_".join(part for part in "".join(chars).split("_") if part)
        return safe or str(fallback)

    @staticmethod
    def _target_words(value: object) -> list[str]:
        return re.findall(r"[a-z0-9]+", str(value or "").lower().replace("_", " ").replace("-", " "))

    @classmethod
    def _stage_label_for_target(cls, target: object, fallback: str = "target") -> str:
        words = set(cls._target_words(target))
        if "nose" in words:
            return "nose"
        if "ear" in words or "ears" in words:
            if any(word.isdigit() for word in words) or words.intersection(
                {"one", "other", "first", "second"}
            ):
                return cls._safe_stage_part(target, fallback=fallback)
            if "left" in words:
                return "left_ear"
            if "right" in words:
                return "right_ear"
            return "ear"
        if "body" in words and "center" in words:
            return "body_center"
        return cls._safe_stage_part(target, fallback=fallback)

    @staticmethod
    def _jsonable(value):
        if isinstance(value, np.ndarray):
            return value.astype(float).tolist() if value.dtype.kind in {"f", "i", "u"} else value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {str(k): StageOutputMixin._jsonable(v) for k, v in value.items() if k != "mask"}
        if isinstance(value, (list, tuple)):
            return [StageOutputMixin._jsonable(v) for v in value]
        return value

    @staticmethod
    def _draw_stage_marker(
        img_bgr: np.ndarray,
        point_xy: tuple[float, float],
        color_rgb: tuple[int, int, int],
        label: str | None = None,
    ) -> None:
        x = int(round(float(point_xy[0])))
        y = int(round(float(point_xy[1])))
        color_bgr = (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0]))
        cv2.drawMarker(
            img_bgr,
            (x, y),
            color_bgr,
            markerType=cv2.MARKER_TILTED_CROSS,
            markerSize=12,
            thickness=2,
        )
        if label:
            cv2.putText(
                img_bgr,
                str(label)[:2],
                (x + 5, max(12, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color_bgr,
                1,
                cv2.LINE_AA,
            )

    def _save_point_stage_artifacts(
        self,
        stage_parts: list[str],
        prefix: str,
        *,
        montage: Image.Image,
        prompt: str,
        gemini_output: Image.Image,
        records: list[dict],
        points_by_panel: list[list[np.ndarray | None]],
        point_labels: list[str],
        point_colors_rgb: list[tuple[int, int, int]],
        summary_extra: dict | None = None,
    ) -> None:
        if not bool(getattr(self, "save_stage_outputs", False)) or self.stage_output_dir is None:
            return
        try:
            out_dir = Path(self.stage_output_dir).joinpath(*stage_parts)
            out_dir.mkdir(parents=True, exist_ok=True)
            source_path = out_dir / f"{prefix}_source.png"
            output_path = out_dir / f"{prefix}_gemini_output.png"
            overlay_path = out_dir / f"{prefix}_overlay.png"
            prompt_path = out_dir / f"{prefix}_prompt.txt"
            montage.save(source_path)
            self._save_generated_image(gemini_output, output_path)
            prompt_path.write_text(str(prompt), encoding="utf-8")

            overlay = cv2.cvtColor(np.asarray(montage.convert("RGB")), cv2.COLOR_RGB2BGR)
            panels = []
            for rec, points in zip(records, points_by_panel):
                panel_points = {}
                for idx, point in enumerate(points):
                    label = point_labels[idx] if idx < len(point_labels) else f"point_{idx + 1}"
                    color = point_colors_rgb[idx] if idx < len(point_colors_rgb) else (255, 0, 0)
                    if point is None:
                        panel_points[label] = None
                        continue
                    xy = self._point_to_montage_xy(point, rec)
                    panel_points[label] = self._jsonable(point)
                    if xy is not None:
                        self._draw_stage_marker(overlay, xy, color, label)
                panels.append(
                    {
                        "panel": int(rec.get("panel", len(panels) + 1)),
                        "frame_index": self._jsonable(rec.get("frame_index")),
                        "raw_frame_index": self._jsonable(rec.get("raw_frame_index")),
                        "tile_xywh": self._jsonable(rec.get("tile_xywh")),
                        "image_placement_xywh": self._jsonable(rec.get("image_placement_xywh")),
                        "source_shape_hw": self._jsonable(rec.get("source_shape_hw")),
                        "source_origin_xy": self._jsonable(rec.get("source_origin_xy", [0.0, 0.0])),
                        "source_frame_shape_hw": self._jsonable(rec.get("source_frame_shape_hw")),
                        "points": panel_points,
                    }
                )
            write_review_image(str(overlay_path), overlay)

            summary = {
                "source_montage": str(source_path),
                "prompt_path": str(prompt_path),
                "gemini_output": str(output_path),
                "overlay": str(overlay_path),
                "n_panels": len(records),
                "panels": panels,
            }
            if summary_extra:
                summary.update(self._jsonable(summary_extra))
            (out_dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            tracking_diagnostic(f"[PaintPoint] failed to save stage artifacts: {type(exc).__name__}: {exc}")

    def _save_hybrid_stage_artifacts(
        self,
        stage_parts: list[str],
        prefix: str,
        *,
        montage: Image.Image,
        prompt: str,
        gemini_output: Image.Image,
        records: list[dict],
        annotations: list[dict | list[dict]],
        target: str,
        target_label: str,
        stage: str,
        unordered_group: dict | None = None,
    ) -> None:
        """Persist mask-plus-point source, model output, overlay, and decoding."""
        if not bool(getattr(self, "save_stage_outputs", False)) or self.stage_output_dir is None:
            return
        try:
            out_dir = Path(self.stage_output_dir).joinpath(*stage_parts)
            out_dir.mkdir(parents=True, exist_ok=True)
            source_path = out_dir / f"{prefix}_source.png"
            output_path = out_dir / f"{prefix}_gemini_output.png"
            overlay_path = out_dir / f"{prefix}_overlay.png"
            prompt_path = out_dir / f"{prefix}_prompt.txt"
            montage.save(source_path)
            self._save_generated_image(gemini_output, output_path)
            geometry = self._generation_geometry(gemini_output)
            prompt_path.write_text(str(geometry.get("request_prompt", prompt)), encoding="utf-8")
            request_path = out_dir / f"{prefix}_request_source.png"
            if geometry:
                self._generation_canvas(montage).save(request_path)

            overlay = cv2.cvtColor(
                np.asarray(montage.convert("RGB")),
                cv2.COLOR_RGB2BGR,
            )
            panels: list[dict] = []
            valid_panels = 0
            for rec, annotation_value in zip(records, annotations):
                panel_annotations = (
                    list(annotation_value) if isinstance(annotation_value, list) else [annotation_value]
                )
                instances: list[dict] = []
                for instance_index, annotation in enumerate(panel_annotations):
                    point = annotation.get("point")
                    region = annotation.get("region")
                    refinement_validation = annotation.get("refinement_validation")
                    decoded_valid = bool(annotation.get("valid", False))
                    accepted = decoded_valid and (
                        bool(refinement_validation.get("accepted", False))
                        if isinstance(refinement_validation, dict)
                        else True
                    )
                    if isinstance(region, dict) and region.get("bbox") is not None:
                        x1, y1, x2, y2 = [float(value) for value in region["bbox"]]
                        p1 = self._point_to_montage_xy([x1, y1], rec)
                        p2 = self._point_to_montage_xy([x2, y2], rec)
                        if p1 is not None and p2 is not None:
                            cv2.rectangle(
                                overlay,
                                tuple(int(round(value)) for value in p1),
                                tuple(int(round(value)) for value in p2),
                                (255, 255, 255),
                                2,
                                cv2.LINE_AA,
                            )
                    status = (
                        "REFINED"
                        if accepted and stage == "refined_hybrid"
                        else "COARSE"
                        if accepted
                        else "COARSE KEPT"
                        if annotation.get("retained_coarse_point") is not None
                        else "REJECTED"
                    )
                    if point is not None:
                        xy = self._point_to_montage_xy(point, rec)
                        if xy is not None:
                            self._draw_stage_marker(
                                overlay,
                                xy,
                                (0, 200, 0) if accepted else (255, 150, 0),
                                (f"{target_label}_{instance_index + 1}" if unordered_group else target_label),
                            )
                    retained = annotation.get("retained_coarse_point")
                    if retained is not None:
                        xy = self._point_to_montage_xy(retained, rec)
                        if xy is not None:
                            self._draw_stage_marker(overlay, xy, (0, 220, 255))
                    tx, ty, _, _ = rec["tile_xywh"]
                    cv2.putText(
                        overlay,
                        status,
                        (int(tx) + 65, int(ty) + 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    instances.append(
                        {
                            "selection_status": status.lower().replace(" ", "_"),
                            "selected_point": self._jsonable(point if accepted else retained),
                            "valid": accepted,
                            "decoded_valid": decoded_valid,
                            "point": self._jsonable(point),
                            "region_bbox": self._jsonable(
                                region.get("bbox") if isinstance(region, dict) else None
                            ),
                            "region_area": self._jsonable(
                                region.get("area") if isinstance(region, dict) else None
                            ),
                            "red_marker_count": int(annotation.get("red_marker_count", 0)),
                            "white_region_count": int(annotation.get("white_region_count", 0)),
                            "linked_region_count": int(annotation.get("linked_region_count", 0)),
                            "refinement_validation": self._jsonable(refinement_validation),
                        }
                    )
                panel_valid = all(item["valid"] for item in instances) if instances else False
                valid_panels += int(panel_valid)
                panel = {
                    "panel": int(rec.get("panel", len(panels) + 1)),
                    "frame_index": self._jsonable(rec.get("frame_index")),
                    "raw_frame_index": self._jsonable(rec.get("raw_frame_index")),
                    "tile_xywh": self._jsonable(rec.get("tile_xywh")),
                    "image_placement_xywh": self._jsonable(rec.get("image_placement_xywh")),
                    "source_shape_hw": self._jsonable(rec.get("source_shape_hw")),
                    "source_origin_xy": self._jsonable(rec.get("source_origin_xy", [0.0, 0.0])),
                    "scale_x": rec.get("scale_x"),
                    "scale_y": rec.get("scale_y"),
                    "source_frame_shape_hw": rec.get("source_frame_shape_hw"),
                    "valid": bool(panel_valid),
                }
                if unordered_group:
                    panel["instances"] = instances
                else:
                    panel.update(instances[0] if instances else {})
                panels.append(panel)
            write_review_image(str(overlay_path), overlay)
            summary = {
                "stage": str(stage),
                "generation_geometry": geometry,
                "request_source": str(request_path) if geometry else None,
                "representation": (
                    "unordered_distinct_white_region_masks_and_red_landmark_points"
                    if unordered_group
                    else "paired_white_target_region_mask_and_red_landmark_point"
                ),
                "target": str(target),
                "target_label": str(target_label),
                "source_montage": str(source_path),
                "prompt_path": str(prompt_path),
                "gemini_output": str(output_path),
                "overlay": str(overlay_path),
                "n_panels": len(records),
                "valid_panels": int(valid_panels),
                "panels": panels,
            }
            if unordered_group:
                summary["unordered_group"] = self._jsonable(unordered_group)
            (out_dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            tracking_diagnostic(
                f"[PaintPoint] failed to save hybrid stage artifacts: {type(exc).__name__}: {exc}"
            )

    def _save_object_stage_artifacts(
        self,
        stage_parts: list[str],
        prefix: str,
        *,
        montage: Image.Image,
        prompt: str,
        gemini_output: Image.Image,
        records: list[dict],
        objects_by_panel: list[list[dict]],
        summary_extra: dict | None = None,
    ) -> None:
        if not bool(getattr(self, "save_stage_outputs", False)) or self.stage_output_dir is None:
            return
        try:
            out_dir = Path(self.stage_output_dir).joinpath(*stage_parts)
            out_dir.mkdir(parents=True, exist_ok=True)
            source_path = out_dir / f"{prefix}_source.png"
            output_path = out_dir / f"{prefix}_gemini_output.png"
            overlay_path = out_dir / f"{prefix}_overlay.png"
            prompt_path = out_dir / f"{prefix}_prompt.txt"
            montage.save(source_path)
            self._save_generated_image(gemini_output, output_path)
            prompt_path.write_text(str(prompt), encoding="utf-8")

            overlay = cv2.cvtColor(np.asarray(montage.convert("RGB")), cv2.COLOR_RGB2BGR)
            panels = []
            for rec, objects in zip(records, objects_by_panel):
                panel_objects = []
                for obj in objects:
                    bbox = obj.get("bbox") if isinstance(obj, dict) else None
                    clean_obj = (
                        {k: v for k, v in dict(obj).items() if k != "mask"} if isinstance(obj, dict) else {}
                    )
                    panel_objects.append(self._jsonable(clean_obj))
                    if bbox is None or len(bbox) != 4:
                        continue
                    x1, y1, x2, y2 = [float(v) for v in bbox]
                    p1 = self._point_to_montage_xy([x1, y1], rec)
                    p2 = self._point_to_montage_xy([x2, y2], rec)
                    if p1 is not None and p2 is not None:
                        cv2.rectangle(
                            overlay,
                            (int(round(p1[0])), int(round(p1[1]))),
                            (int(round(p2[0])), int(round(p2[1]))),
                            (0, 255, 0),
                            2,
                        )
                panels.append(
                    {
                        "panel": int(rec.get("panel", len(panels) + 1)),
                        "frame_index": self._jsonable(rec.get("frame_index")),
                        "raw_frame_index": self._jsonable(rec.get("raw_frame_index")),
                        "tile_xywh": self._jsonable(rec.get("tile_xywh")),
                        "image_placement_xywh": self._jsonable(rec.get("image_placement_xywh")),
                        "source_shape_hw": self._jsonable(rec.get("source_shape_hw")),
                        "objects": panel_objects,
                    }
                )
            write_review_image(str(overlay_path), overlay)
            summary = {
                "source_montage": str(source_path),
                "prompt_path": str(prompt_path),
                "gemini_output": str(output_path),
                "overlay": str(overlay_path),
                "n_panels": len(records),
                "panels": panels,
            }
            if summary_extra:
                summary.update(self._jsonable(summary_extra))
            (out_dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            tracking_diagnostic(
                f"[PaintPoint] failed to save object stage artifacts: {type(exc).__name__}: {exc}"
            )
