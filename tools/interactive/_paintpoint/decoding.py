"""Decode generated panels into mask, landmark and bounding-box observations."""

from __future__ import annotations

import json
import math
import re

import cv2
import numpy as np
from PIL import Image

from .markers import ColorBlob, _match_feature_colors_to_blobs, detect_color_blobs
from .montage import _as_point


class DecodingMixin:
    def _extract_montage_points(
        self,
        output_img: Image.Image,
        source_montage: Image.Image,
        records: list[dict],
        feature_colors_rgb: list[tuple[int, int, int]],
    ) -> list[list[np.ndarray | None]]:
        all_points: list[list[np.ndarray | None]] = []
        source_size = source_montage.size
        for rec in records:
            out_tile = self._crop_output_region(output_img, source_size, rec["tile_xywh"])
            blobs = detect_color_blobs(out_tile)
            matched = _match_feature_colors_to_blobs(feature_colors_rgb, blobs)
            frame_points: list[np.ndarray | None] = []
            for blob in matched:
                if blob is None:
                    frame_points.append(None)
                    continue
                frame_points.append(
                    self._map_blob_to_source_point(
                        blob,
                        rec,
                        out_tile.size,
                        output_transform=out_tile.info["output_transform"],
                    )
                )
            all_points.append(frame_points)
        return all_points

    @staticmethod
    def _red_marker_blobs(panel_output: Image.Image) -> list[ColorBlob]:
        """Return red point components from a black/white hybrid output panel."""
        return [
            blob
            for blob in detect_color_blobs(panel_output)
            if float(blob.rgb[0]) >= float(blob.rgb[1]) + 45.0
            and float(blob.rgb[0]) >= float(blob.rgb[2]) + 45.0
        ]

    def _source_region_from_mask_candidate(
        self,
        candidate: dict,
        rec: dict,
        output_tile_size: tuple[int, int],
        *,
        output_transform: tuple[float, float, float, float] | None = None,
    ) -> dict | None:
        """Map one generated white component back to its source crop."""
        out_mask = (np.asarray(candidate.get("mask")) > 0).astype(np.uint8)
        if out_mask.ndim != 2 or not np.any(out_mask):
            return None

        origin_x, origin_y = [float(value) for value in rec.get("source_origin_xy", [0.0, 0.0])]
        src_h, src_w = [int(value) for value in rec["source_shape_hw"]]
        out_w, out_h = [max(1, int(value)) for value in output_tile_size]

        source_mask = self._source_crop_mask(out_mask, rec, output_tile_size, output_transform)
        source_mask = (source_mask > 0).astype(np.uint8)
        frame_h, frame_w = [int(value) for value in (rec.get("source_frame_shape_hw") or [src_h, src_w])]
        frame_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        dst_x1 = max(0, int(round(origin_x)))
        dst_y1 = max(0, int(round(origin_y)))
        dst_x2 = min(frame_w, int(round(origin_x)) + src_w)
        dst_y2 = min(frame_h, int(round(origin_y)) + src_h)
        if dst_x2 <= dst_x1 or dst_y2 <= dst_y1:
            return None
        src_x1 = max(0, -int(round(origin_x)))
        src_y1 = max(0, -int(round(origin_y)))
        src_x2 = src_x1 + (dst_x2 - dst_x1)
        src_y2 = src_y1 + (dst_y2 - dst_y1)
        frame_mask[dst_y1:dst_y2, dst_x1:dst_x2] = source_mask[
            src_y1:src_y2,
            src_x1:src_x2,
        ]
        stats = self._mask_bbox_centroid(frame_mask)
        if stats is None:
            return None
        bbox, centroid, area = stats
        return {
            "mask": frame_mask,
            "bbox": [float(value) for value in bbox],
            "centroid": [float(value) for value in centroid],
            "area": int(area),
            "output_tile_size": [out_w, out_h],
            "source_crop_origin_xy": [origin_x, origin_y],
            "source_crop_shape_hw": [src_h, src_w],
            "source_frame_shape_hw": [frame_h, frame_w],
        }

    @staticmethod
    def _marker_region_distance(marker: ColorBlob, candidate: dict) -> float:
        """Measure component separation in generated-panel pixels.

        The marker overwrites white pixels, so its center-to-mask distance
        depends on marker size and source-crop scaling. Use its actual footprint
        instead. Never use bounding-box containment: panel borders can enclose
        a marker without touching it.
        """
        mask = np.asarray(candidate["mask"], dtype=np.uint8)
        if marker.pixels_yx is None or not np.any(mask):
            return float("inf")
        distances = cv2.distanceTransform(
            (mask == 0).astype(np.uint8),
            cv2.DIST_L2,
            cv2.DIST_MASK_PRECISE,
        )
        return float(distances[marker.pixels_yx].min())

    def _extract_hybrid_annotations(
        self,
        output_img: Image.Image,
        source_montage: Image.Image,
        records: list[dict],
        *,
        require_linked_region: bool,
        region_mode: str = "landmark",
    ) -> list[dict]:
        """Decode one red-linked white mask/point pair per source image."""
        decoded: list[dict] = []
        for rec in records:
            output_tile = self._crop_output_region(
                output_img,
                source_montage.size,
                rec["tile_xywh"],
            )
            red_blobs = self._red_marker_blobs(output_tile)
            point = None
            if len(red_blobs) == 1:
                point = self._map_blob_to_source_point(
                    red_blobs[0],
                    rec,
                    output_tile.size,
                    output_transform=output_tile.info["output_transform"],
                )

            candidate_regions = []
            for candidate in self._white_mask_candidates(
                output_tile,
                suppress_panel_labels=False,
            ):
                region = self._source_region_from_mask_candidate(
                    candidate,
                    rec,
                    output_tile.size,
                    output_transform=output_tile.info["output_transform"],
                )
                if region is not None:
                    candidate_regions.append((candidate, region))
            linked: list[dict] = []
            linked_candidates: list[tuple[dict, dict, float]] = []
            if point is not None:
                for candidate, region in candidate_regions:
                    distance = self._marker_region_distance(red_blobs[0], candidate)
                    # Adjacent pixels, including diagonals and a one-pixel
                    # antialiasing gap, belong to the same rendered structure.
                    if distance <= 2.0:
                        linked.append(region)
                        linked_candidates.append((candidate, region, distance))
            # Ties at zero distance keep the largest mask so a full-target
            # silhouette outranks a stray patch that also contains the marker.
            linked_candidates.sort(
                key=lambda item: (float(item[2]), -int(item[1].get("area", 0))),
            )
            selected = linked_candidates[0][1] if linked_candidates else None
            if selected is not None and red_blobs and str(region_mode).strip().lower() == "full_target":
                # The red association marker may overwrite white mask pixels.
                # Restore that small interior patch before exposing the mask.
                candidate = dict(linked_candidates[0][0])
                repaired_mask = np.asarray(candidate["mask"], dtype=np.uint8).copy()
                marker = red_blobs[0]
                radius = max(1, int(math.ceil(math.sqrt(max(1, marker.area) / math.pi))))
                cv2.circle(
                    repaired_mask,
                    (int(round(marker.x)), int(round(marker.y))),
                    radius,
                    1,
                    -1,
                )
                repaired_candidate = {**candidate, "mask": repaired_mask}
                repaired_region = self._source_region_from_mask_candidate(
                    repaired_candidate,
                    rec,
                    output_tile.size,
                    output_transform=output_tile.info["output_transform"],
                )
                if repaired_region is not None:
                    selected = repaired_region
            valid = point is not None and (selected is not None if require_linked_region else True)
            decoded.append(
                {
                    "valid": bool(valid),
                    "point": point.astype(np.float32) if point is not None else None,
                    "region": selected,
                    "red_marker_count": len(red_blobs),
                    "white_region_count": len(candidate_regions),
                    "linked_region_count": len(linked),
                }
            )
        return decoded

    def _extract_hybrid_unordered_annotations(
        self,
        output_img: Image.Image,
        source_montage: Image.Image,
        records: list[dict],
        *,
        expected_count: int,
    ) -> list[list[dict]]:
        """Decode distinct interchangeable mask/point instances per panel."""
        from scipy.optimize import linear_sum_assignment

        count = max(2, int(expected_count))
        decoded: list[list[dict]] = []
        for rec in records:
            output_tile = self._crop_output_region(
                output_img,
                source_montage.size,
                rec["tile_xywh"],
            )
            red_blobs = self._red_marker_blobs(output_tile)
            markers_and_points = [
                (blob, point)
                for blob in red_blobs
                if (
                    point := self._map_blob_to_source_point(
                        blob,
                        rec,
                        output_tile.size,
                        output_transform=output_tile.info["output_transform"],
                    )
                )
                is not None
            ]
            candidates_and_regions = [
                (candidate, region)
                for candidate in self._white_mask_candidates(
                    output_tile,
                    suppress_panel_labels=False,
                )
                if (
                    region := self._source_region_from_mask_candidate(
                        candidate,
                        rec,
                        output_tile.size,
                        output_transform=output_tile.info["output_transform"],
                    )
                )
                is not None
            ]

            linked_pairs: list[tuple[np.ndarray, dict]] = []
            if markers_and_points and candidates_and_regions:
                cost = np.full((len(markers_and_points), len(candidates_and_regions)), 1e6, dtype=np.float32)
                for point_index, (marker, point) in enumerate(markers_and_points):
                    for region_index, (candidate, region) in enumerate(candidates_and_regions):
                        distance = self._marker_region_distance(marker, candidate)
                        if distance > 2.0:
                            continue
                        centroid = np.asarray(region.get("centroid"), dtype=np.float32)
                        cost[point_index, region_index] = float(
                            np.linalg.norm(point.astype(np.float32) - centroid)
                        )
                point_indices, region_indices = linear_sum_assignment(cost)
                for point_index, region_index in zip(
                    point_indices.tolist(),
                    region_indices.tolist(),
                ):
                    if float(cost[point_index, region_index]) >= 1e5:
                        continue
                    linked_pairs.append(
                        (markers_and_points[point_index][1], candidates_and_regions[region_index][1])
                    )

            linked_pairs.sort(key=lambda item: (float(item[0][0]), float(item[0][1])))
            panel_annotations: list[dict] = []
            for point, region in linked_pairs[:count]:
                panel_annotations.append(
                    {
                        "valid": True,
                        "point": point.astype(np.float32),
                        "region": region,
                        "red_marker_count": len(red_blobs),
                        "white_region_count": len(candidates_and_regions),
                        "linked_region_count": len(linked_pairs),
                    }
                )
            while len(panel_annotations) < count:
                panel_annotations.append(
                    {
                        "valid": False,
                        "point": None,
                        "region": None,
                        "red_marker_count": len(red_blobs),
                        "white_region_count": len(candidates_and_regions),
                        "linked_region_count": len(linked_pairs),
                    }
                )
            decoded.append(panel_annotations)
        return decoded

    @staticmethod
    def _hybrid_refinement_validation(
        coarse: dict | None,
        refined: dict | None,
        *,
        region_mode: str,
    ) -> dict:
        """Validate that refinement still represents the coarse physical target.

        All checks are scale-relative.  Landmark masks may legitimately become
        much tighter, while a ``full_target`` refinement may not collapse to a
        tiny subpart or jump to unrelated content.
        """
        result = {
            "accepted": False,
            "reason": "missing_annotation",
            "region_mode": str(region_mode or "landmark"),
        }
        if not isinstance(coarse, dict) or not isinstance(refined, dict):
            return result
        coarse_region = coarse.get("region")
        refined_region = refined.get("region")
        coarse_point = _as_point(coarse.get("point"))
        refined_point = _as_point(refined.get("point"))
        if (
            not isinstance(coarse_region, dict)
            or not isinstance(refined_region, dict)
            or coarse_point is None
            or refined_point is None
        ):
            return result
        try:
            coarse_bbox = np.asarray(coarse_region["bbox"], dtype=np.float32)
            refined_bbox = np.asarray(refined_region["bbox"], dtype=np.float32)
            coarse_area = float(coarse_region.get("area") or 0.0)
            refined_area = float(refined_region.get("area") or 0.0)
        except (KeyError, TypeError, ValueError):
            return result
        if (
            coarse_bbox.shape != (4,)
            or refined_bbox.shape != (4,)
            or not np.isfinite(coarse_bbox).all()
            or not np.isfinite(refined_bbox).all()
            or coarse_area <= 0
            or refined_area <= 0
        ):
            result["reason"] = "invalid_region_geometry"
            return result

        coarse_width = max(1.0, float(coarse_bbox[2] - coarse_bbox[0]))
        coarse_height = max(1.0, float(coarse_bbox[3] - coarse_bbox[1]))
        coarse_diag = max(1.0, math.hypot(coarse_width, coarse_height))
        area_ratio = refined_area / coarse_area
        point_shift = float(np.linalg.norm(refined_point - coarse_point))
        refined_centroid = np.asarray(refined_region.get("centroid", refined_point), dtype=np.float32)
        coarse_centroid = np.asarray(coarse_region.get("centroid", coarse_point), dtype=np.float32)
        centroid_shift = float(np.linalg.norm(refined_centroid - coarse_centroid))

        coarse_mask = np.asarray(coarse_region.get("mask")) > 0
        refined_mask = np.asarray(refined_region.get("mask")) > 0
        overlap_fraction = None
        if coarse_mask.ndim == 2 and refined_mask.shape == coarse_mask.shape:
            intersection = int(np.logical_and(coarse_mask, refined_mask).sum())
            overlap_fraction = intersection / max(1.0, min(coarse_area, refined_area))

        result.update(
            {
                "area_ratio": float(area_ratio),
                "point_shift_over_coarse_diag": float(point_shift / coarse_diag),
                "centroid_shift_over_coarse_diag": float(centroid_shift / coarse_diag),
                "overlap_over_smaller_region": (
                    float(overlap_fraction) if overlap_fraction is not None else None
                ),
            }
        )

        # Any target type may not jump far outside its own coarse support.
        if point_shift > 1.5 * coarse_diag or centroid_shift > 1.5 * coarse_diag:
            result["reason"] = "refinement_displaced_from_coarse_target"
            return result
        if overlap_fraction is not None and overlap_fraction <= 0.0 and centroid_shift > 0.75 * coarse_diag:
            result["reason"] = "refinement_has_no_spatial_continuity"
            return result

        if str(region_mode or "").strip().lower() == "full_target":
            if area_ratio < 0.10:
                result["reason"] = "full_target_refinement_collapsed_to_subpart"
                return result
            if area_ratio > 6.0:
                result["reason"] = "full_target_refinement_expanded_to_background"
                return result
        elif area_ratio > 4.0:
            result["reason"] = "landmark_refinement_expanded_beyond_local_region"
            return result

        result.update({"accepted": True, "reason": "consistent"})
        return result

    @staticmethod
    def _white_mask_candidates(
        panel_output: Image.Image,
        *,
        suppress_panel_labels: bool = True,
    ) -> list[dict]:
        """Decode white regions, optionally suppressing unlinked montage labels.

        Hybrid mask-plus-point decoding disables positional suppression and uses
        red-point linkage to select the relevant region, so unrelated white
        canvas or label components cannot win merely because they are larger.
        """
        arr = np.asarray(panel_output.convert("RGB"), dtype=np.uint8)
        gray = arr.mean(axis=2).astype(np.float32)
        spread = arr.max(axis=2).astype(np.int16) - arr.min(axis=2).astype(np.int16)
        mask = (gray >= 110.0) & (spread <= 90)
        mask_u8 = mask.astype(np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=2)
        n, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        panel_area = max(1, int(arr.shape[0]) * int(arr.shape[1]))
        min_component_area = max(2, int(round(float(panel_area) * 0.00002)))
        candidates: list[dict] = []
        for comp in range(1, n):
            area = int(stats[comp, cv2.CC_STAT_AREA])
            if area < min_component_area:
                continue
            x = int(stats[comp, cv2.CC_STAT_LEFT])
            y = int(stats[comp, cv2.CC_STAT_TOP])
            w = int(stats[comp, cv2.CC_STAT_WIDTH])
            h = int(stats[comp, cv2.CC_STAT_HEIGHT])
            frac = float(area) / float(panel_area)
            if frac > 0.55:
                continue
            label_area_limit = max(80, int(round(panel_area * 0.0040)))
            label_corner = x < int(arr.shape[1] * 0.18) and y < int(arr.shape[0] * 0.18)
            label_like_shape = w < int(arr.shape[1] * 0.18) and h < int(arr.shape[0] * 0.14)
            if suppress_panel_labels and label_corner and (area < label_area_limit or label_like_shape):
                continue
            comp_mask = (labels == comp).astype(np.uint8)
            candidates.append(
                {
                    "mask": comp_mask,
                    "area_px": area,
                    "bbox_output_xyxy": [float(x), float(y), float(x + w), float(y + h)],
                    "score": float(area),
                }
            )
        candidates.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
        return candidates

    @staticmethod
    def _mask_bbox_centroid(mask: np.ndarray) -> tuple[list[float], list[float], int] | None:
        mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
        ys, xs = np.where(mask_u8 > 0)
        if xs.size == 0 or ys.size == 0:
            return None
        x1 = float(xs.min())
        y1 = float(ys.min())
        x2 = float(xs.max() + 1)
        y2 = float(ys.max() + 1)
        return [x1, y1, x2, y2], [float(xs.mean()), float(ys.mean())], int(xs.size)

    def _extract_montage_objects(
        self,
        output_img: Image.Image,
        source_montage: Image.Image,
        records: list[dict],
        expected_count: int,
    ) -> list[list[dict]]:
        results: list[list[dict]] = []
        source_size = source_montage.size
        count = max(1, int(expected_count))
        for rec in records:
            out_tile = self._crop_output_region(output_img, source_size, rec["tile_xywh"])
            candidates = self._white_mask_candidates(out_tile)
            if count == 1 and candidates:
                union = np.zeros_like(candidates[0]["mask"], dtype=np.uint8)
                for cand in candidates:
                    union |= np.asarray(cand["mask"], dtype=np.uint8)
                selected = [{"mask": union, "area_px": int(union.sum()), "score": float(union.sum())}]
            else:
                selected = candidates[:count]

            origin_x, origin_y = rec.get("source_origin_xy", [0.0, 0.0])

            frame_objects: list[dict] = []
            for cand in selected:
                out_mask = (np.asarray(cand["mask"]) > 0).astype(np.uint8)
                src_mask = self._source_crop_mask(
                    out_mask,
                    rec,
                    out_tile.size,
                    out_tile.info["output_transform"],
                )
                src_mask = (src_mask > 0).astype(np.uint8)
                stats = self._mask_bbox_centroid(src_mask)
                if stats is None:
                    continue
                bbox, centroid, area = stats
                bbox = [
                    float(origin_x) + float(bbox[0]),
                    float(origin_y) + float(bbox[1]),
                    float(origin_x) + float(bbox[2]),
                    float(origin_y) + float(bbox[3]),
                ]
                centroid = [
                    float(origin_x) + float(centroid[0]),
                    float(origin_y) + float(centroid[1]),
                ]
                frame_objects.append(
                    {
                        "mask": src_mask,
                        "bbox": bbox,
                        "centroid": centroid,
                        "area": int(area),
                    }
                )
            results.append(frame_objects[:count])
        return results

    @staticmethod
    def _parse_bbox_json_payload(text: str) -> object:
        decoder = json.JSONDecoder()
        candidates: list[str] = []
        for match in re.finditer(
            r"```(?:json)?\s*(.*?)```", str(text or ""), flags=re.IGNORECASE | re.DOTALL
        ):
            candidates.append(match.group(1))
        candidates.append(str(text or ""))
        for candidate in candidates:
            raw = candidate.strip()
            for idx, ch in enumerate(raw):
                if ch not in "[{":
                    continue
                try:
                    payload, _end = decoder.raw_decode(raw[idx:])
                    return payload
                except json.JSONDecodeError:
                    continue
        raise RuntimeError("Gemini bbox response did not contain valid JSON")

    @staticmethod
    def _panel_number(value: object, fallback: int) -> int:
        if isinstance(value, (int, np.integer)):
            return int(value)
        text = str(value or "").strip()
        if text:
            match = re.search(r"\d+", text)
            if match:
                return int(match.group(0))
        return int(fallback)

    @staticmethod
    def _coerce_norm_box(value: object) -> list[float] | None:
        if isinstance(value, dict):
            keys = ("ymin", "xmin", "ymax", "xmax")
            if all(key in value for key in keys):
                value = [value[key] for key in keys]
            else:
                return None
        if not isinstance(value, (list, tuple)) or len(value) < 4:
            return None
        try:
            box = [float(value[i]) for i in range(4)]
        except (TypeError, ValueError):
            return None
        if not np.isfinite(np.asarray(box, dtype=np.float32)).all():
            return None
        return box

    @classmethod
    def _boxes_by_panel_from_payload(cls, payload: object, panel_count: int) -> list[list[list[float]]]:
        by_panel: list[list[list[float]]] = [[] for _ in range(max(0, int(panel_count)))]

        if isinstance(payload, dict):
            if isinstance(payload.get("panels"), list):
                panel_entries = payload.get("panels") or []
            elif isinstance(payload.get("frames"), list):
                panel_entries = payload.get("frames") or []
            elif isinstance(payload.get("objects"), list):
                panel_entries = [{"panel": 1, "objects": payload.get("objects")}]
            else:
                panel_entries = [payload]
        elif isinstance(payload, list):
            panel_entries = payload
        else:
            panel_entries = []

        for fallback_idx, entry in enumerate(panel_entries, start=1):
            if not isinstance(entry, dict):
                continue
            panel_no = cls._panel_number(
                entry.get("panel", entry.get("panel_id", entry.get("frame", entry.get("frame_index")))),
                fallback_idx,
            )
            if panel_no < 1 or panel_no > panel_count:
                continue
            objects = (
                entry.get("objects")
                if "objects" in entry
                else entry.get("detections", entry.get("bboxes", entry.get("boxes")))
            )
            if objects is None and any(key in entry for key in ("box_2d", "bbox_2d", "bbox", "box")):
                objects = [entry]
            if isinstance(objects, dict):
                objects = [objects]
            if not isinstance(objects, list):
                continue
            for obj in objects:
                if not isinstance(obj, dict):
                    continue
                box = (
                    cls._coerce_norm_box(obj.get("box_2d"))
                    or cls._coerce_norm_box(obj.get("bbox_2d"))
                    or cls._coerce_norm_box(obj.get("bbox"))
                    or cls._coerce_norm_box(obj.get("box"))
                )
                if box is not None:
                    by_panel[panel_no - 1].append(box)
        return by_panel

    @staticmethod
    def _object_from_normalized_montage_box(
        norm_box: list[float], rec: dict, montage_size: tuple[int, int]
    ) -> dict | None:
        montage_w, montage_h = int(montage_size[0]), int(montage_size[1])
        if montage_w <= 0 or montage_h <= 0:
            return None
        y1n, x1n, y2n, x2n = [float(v) for v in norm_box[:4]]
        x1n, x2n = sorted((x1n, x2n))
        y1n, y2n = sorted((y1n, y2n))
        x1_m = float(np.clip(x1n / 1000.0, 0.0, 1.0)) * float(montage_w)
        x2_m = float(np.clip(x2n / 1000.0, 0.0, 1.0)) * float(montage_w)
        y1_m = float(np.clip(y1n / 1000.0, 0.0, 1.0)) * float(montage_h)
        y2_m = float(np.clip(y2n / 1000.0, 0.0, 1.0)) * float(montage_h)

        place_x, place_y, place_w, place_h = [float(v) for v in rec["image_placement_xywh"]]
        ix1 = max(x1_m, place_x)
        iy1 = max(y1_m, place_y)
        ix2 = min(x2_m, place_x + max(1.0, place_w))
        iy2 = min(y2_m, place_y + max(1.0, place_h))
        if ix2 <= ix1 or iy2 <= iy1:
            return None

        src_h, src_w = [int(v) for v in rec["source_shape_hw"]]
        scale_x = max(float(rec.get("scale_x", 1.0)), 1e-6)
        scale_y = max(float(rec.get("scale_y", 1.0)), 1e-6)
        local_x1 = float(np.clip((ix1 - place_x) / scale_x, 0.0, float(src_w)))
        local_x2 = float(np.clip((ix2 - place_x) / scale_x, 0.0, float(src_w)))
        local_y1 = float(np.clip((iy1 - place_y) / scale_y, 0.0, float(src_h)))
        local_y2 = float(np.clip((iy2 - place_y) / scale_y, 0.0, float(src_h)))
        if local_x2 <= local_x1 or local_y2 <= local_y1:
            return None

        x1_i = max(0, min(src_w, int(math.floor(local_x1))))
        y1_i = max(0, min(src_h, int(math.floor(local_y1))))
        x2_i = max(0, min(src_w, int(math.ceil(local_x2))))
        y2_i = max(0, min(src_h, int(math.ceil(local_y2))))
        if x2_i <= x1_i or y2_i <= y1_i:
            return None

        mask = np.zeros((src_h, src_w), dtype=np.uint8)
        mask[y1_i:y2_i, x1_i:x2_i] = 1
        origin_x, origin_y = rec.get("source_origin_xy", [0.0, 0.0])
        bbox = [
            float(origin_x) + local_x1,
            float(origin_y) + local_y1,
            float(origin_x) + local_x2,
            float(origin_y) + local_y2,
        ]
        centroid = [
            float(origin_x) + ((local_x1 + local_x2) / 2.0),
            float(origin_y) + ((local_y1 + local_y2) / 2.0),
        ]
        return {
            "mask": mask,
            "bbox": bbox,
            "centroid": centroid,
            "area": int(mask.sum()),
            "source": "paintpoint_direct_bbox",
            "box_2d": [float(v) for v in norm_box[:4]],
        }

    def _extract_montage_bbox_objects(
        self,
        text: str,
        source_montage: Image.Image,
        records: list[dict],
        expected_count: int,
    ) -> list[list[dict]]:
        payload = self._parse_bbox_json_payload(text)
        boxes_by_panel = self._boxes_by_panel_from_payload(payload, len(records))
        count = max(1, int(expected_count))
        results: list[list[dict]] = []
        for rec, panel_boxes in zip(records, boxes_by_panel):
            frame_objects = []
            for norm_box in panel_boxes[:count]:
                obj = self._object_from_normalized_montage_box(norm_box, rec, source_montage.size)
                if obj is not None:
                    frame_objects.append(obj)
            results.append(frame_objects[:count])
        return results

    def _bbox_output_visualization(
        self, montage: Image.Image, records: list[dict], objects_by_panel: list[list[dict]]
    ) -> Image.Image:
        out = np.zeros((montage.size[1], montage.size[0], 3), dtype=np.uint8)
        for rec, objects in zip(records, objects_by_panel):
            for obj in objects:
                bbox = obj.get("bbox") if isinstance(obj, dict) else None
                if bbox is None or len(bbox) != 4:
                    continue
                p1 = self._point_to_montage_xy([float(bbox[0]), float(bbox[1])], rec)
                p2 = self._point_to_montage_xy([float(bbox[2]), float(bbox[3])], rec)
                if p1 is None or p2 is None:
                    continue
                x1 = int(round(min(p1[0], p2[0])))
                y1 = int(round(min(p1[1], p2[1])))
                x2 = int(round(max(p1[0], p2[0])))
                y2 = int(round(max(p1[1], p2[1])))
                cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), thickness=-1)
        return Image.fromarray(out)
