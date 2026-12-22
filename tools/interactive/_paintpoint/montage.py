"""Build image panels and map generated coordinates to the original frames."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from .markers import ColorBlob


def _is_finite_point(point) -> bool:
    try:
        arr = np.asarray(point, dtype=np.float32).reshape(-1)
        return arr.size >= 2 and bool(np.isfinite(arr[:2]).all())
    except Exception:
        return False


def _as_point(point) -> np.ndarray | None:
    if not _is_finite_point(point):
        return None
    arr = np.asarray(point, dtype=np.float32).reshape(-1)
    return arr[:2].astype(np.float32)


class MontageMixin:
    @staticmethod
    def _point_to_montage_xy(
        point: np.ndarray | list[float] | tuple[float, float] | None,
        rec: dict,
    ) -> tuple[float, float] | None:
        pt = _as_point(point)
        if pt is None:
            return None
        origin_x, origin_y = rec.get("source_origin_xy", [0.0, 0.0])
        place_x, place_y, _place_w, _place_h = rec["image_placement_xywh"]
        return (
            float(place_x) + (float(pt[0]) - float(origin_x) + 0.5) * float(rec["scale_x"]) - 0.5,
            float(place_y) + (float(pt[1]) - float(origin_y) + 0.5) * float(rec["scale_y"]) - 0.5,
        )

    @staticmethod
    def _map_blob_to_source_point(
        blob: ColorBlob,
        rec: dict,
        out_tile_size: tuple[int, int],
        *,
        output_transform: tuple[float, float, float, float] | None = None,
    ) -> np.ndarray | None:
        origin_x, origin_y = rec.get("source_origin_xy", [0.0, 0.0])
        src_h, src_w = rec["source_shape_hw"]

        ax, ay, bx, by = MontageMixin._output_to_source_affine(
            rec,
            out_tile_size,
            output_transform,
        )
        x_local = ax * float(blob[0]) + bx
        y_local = ay * float(blob[1]) + by
        if x_local < -1 or y_local < -1 or x_local > src_w + 1 or y_local > src_h + 1:
            return None

        source_x = float(origin_x) + float(np.clip(x_local, 0, max(0, src_w - 1)))
        source_y = float(origin_y) + float(np.clip(y_local, 0, max(0, src_h - 1)))
        frame_shape = rec.get("source_frame_shape_hw")
        if frame_shape:
            frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
            tol = 1.0
            if (
                source_x < -tol
                or source_y < -tol
                or source_x > float(frame_w - 1) + tol
                or source_y > float(frame_h - 1) + tol
            ):
                return None
            source_x = float(np.clip(source_x, 0, max(0, frame_w - 1)))
            source_y = float(np.clip(source_y, 0, max(0, frame_h - 1)))
        return np.array([source_x, source_y], dtype=np.float32)

    @staticmethod
    def _output_to_source_affine(rec, out_tile_size, output_transform=None):
        """Map generated pixel centers into source-crop pixel centers."""
        tx, ty, tw, th = rec["tile_xywh"]
        px, py, _, _ = rec["image_placement_xywh"]
        sx, sy, ox, oy = output_transform or (
            tw / out_tile_size[0],
            th / out_tile_size[1],
            tx,
            ty,
        )
        ax, ay = sx / rec["scale_x"], sy / rec["scale_y"]
        return (
            ax,
            ay,
            (ox - px + 0.5 * sx) / rec["scale_x"] - 0.5,
            (oy - py + 0.5 * sy) / rec["scale_y"] - 0.5,
        )

    @staticmethod
    def _source_crop_mask(mask, rec, out_tile_size, output_transform=None):
        ax, ay, bx, by = MontageMixin._output_to_source_affine(
            rec,
            out_tile_size,
            output_transform,
        )
        height, width = rec["source_shape_hw"]
        return cv2.warpAffine(
            np.asarray(mask, dtype=np.uint8),
            np.array([[ax, 0, bx], [0, ay, by]], dtype=np.float64),
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    @staticmethod
    def _save_generated_image(img: Image.Image, path: Path) -> None:
        """Keep the request geometry with the PNG for reproducible decoding."""
        metadata = PngInfo()
        geometry = MontageMixin._generation_geometry(img)
        if geometry:
            metadata.add_text("paintpoint_geometry", json.dumps(geometry))
        img.save(path, pnginfo=metadata)

    @staticmethod
    def _generation_geometry(img: Image.Image) -> dict:
        geometry = img.info.get("paintpoint_geometry", {})
        return json.loads(geometry) if isinstance(geometry, str) else geometry

    def _montage_layout(
        self,
        items: list[dict],
        *,
        tile_size: int | None = None,
        max_cols: int | None = None,
    ) -> tuple[int, int, int, int]:
        """Return an aspect-aware ``(cell_w, cell_h, cols, rows)`` layout.

        The selected tile size is the short side of a panel. Wide animal crops
        therefore remain wide instead of being letterboxed into square cells
        that discard most of the model's effective image resolution.
        """
        tile = int(self.montage_tile_size if tile_size is None else tile_size)
        aspects: list[float] = []
        for item in items:
            image_bgr = np.asarray(item.get("image_bgr"))
            if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
                continue
            src_h, src_w = image_bgr.shape[:2]
            if src_h > 0 and src_w > 0:
                aspects.append(float(src_w) / float(src_h))

        aspect = float(np.median(aspects)) if aspects else 1.0
        aspect = float(np.clip(aspect, 0.25, 4.0))
        if aspect >= 1.0:
            cell_w = max(tile, int(round(tile * aspect)))
            cell_h = tile
        else:
            cell_w = tile
            cell_h = max(tile, int(round(tile / aspect)))

        item_count = max(1, len(items))
        column_limit = self.montage_cols if max_cols is None else max_cols
        max_cols = max(1, min(int(column_limit), item_count))
        candidates = []
        for candidate_cols in range(1, max_cols + 1):
            candidate_rows = int(math.ceil(item_count / float(candidate_cols)))
            slots = candidate_cols * candidate_rows
            canvas_aspect = float(candidate_cols * cell_w) / max(float(candidate_rows * cell_h), 1.0)
            unused_fraction = float(slots - item_count) / float(item_count)
            aspect_error = abs(math.log(max(canvas_aspect, 1e-6) / (16.0 / 9.0)))
            candidates.append(
                (
                    aspect_error + unused_fraction,
                    slots,
                    candidate_cols,
                )
            )
        _layout_cost, _slots, cols = min(candidates)
        rows = int(math.ceil(item_count / float(cols)))
        return cell_w, cell_h, cols, rows

    def _build_montage(
        self,
        items: list[dict],
        *,
        tile_size: int | None = None,
        max_cols: int | None = None,
        numbered_panels: bool = False,
    ) -> tuple[Image.Image, list[dict]]:
        content_w, content_h, cols, rows = self._montage_layout(
            items,
            tile_size=tile_size,
            max_cols=max_cols,
        )
        border = max(2, int(round(min(content_w, content_h) * 0.01))) if numbered_panels else 0
        header = max(24, int(round(min(content_w, content_h) * 0.075))) if numbered_panels else 0
        cell_w = content_w + (2 * border)
        cell_h = content_h + header + (2 * border)
        canvas = np.full((rows * cell_h, cols * cell_w, 3), 242, dtype=np.uint8)
        records: list[dict] = []
        for item_idx, item in enumerate(items):
            image_bgr = np.asarray(item["image_bgr"], dtype=np.uint8)
            if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
                image_bgr = np.zeros((content_h, content_w, 3), dtype=np.uint8)
            src_h, src_w = image_bgr.shape[:2]
            row = item_idx // cols
            col = item_idx % cols
            tile_x = col * cell_w
            tile_y = row * cell_h
            if numbered_panels:
                canvas[
                    tile_y : tile_y + cell_h,
                    tile_x : tile_x + cell_w,
                ] = 24
                cv2.putText(
                    canvas,
                    f"P{item_idx + 1:02d}",
                    (tile_x + border + 6, tile_y + border + max(17, header - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.55, min(content_w, content_h) / 420.0),
                    (255, 255, 255),
                    max(1, int(round(min(content_w, content_h) / 220.0))),
                    cv2.LINE_AA,
                )
            content_x = tile_x + border
            content_y = tile_y + border + header
            scale = min(
                content_w / max(float(src_w), 1.0),
                content_h / max(float(src_h), 1.0),
            )
            new_w = max(1, int(round(src_w * scale)))
            new_h = max(1, int(round(src_h * scale)))
            resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            place_x = content_x + (content_w - new_w) // 2
            place_y = content_y + (content_h - new_h) // 2
            canvas[place_y : place_y + new_h, place_x : place_x + new_w] = resized
            rec = dict(item)
            rec.pop("image_bgr", None)
            rec.update(
                {
                    "panel": item_idx + 1,
                    "panel_label": f"P{item_idx + 1:02d}" if numbered_panels else None,
                    "tile_xywh": [tile_x, tile_y, cell_w, cell_h],
                    "image_placement_xywh": [place_x, place_y, new_w, new_h],
                    "scale_x": float(new_w) / max(float(src_w), 1.0),
                    "scale_y": float(new_h) / max(float(src_h), 1.0),
                    "source_shape_hw": [int(src_h), int(src_w)],
                }
            )
            records.append(rec)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb), records

    @staticmethod
    def _build_single_image_canvas(
        item: dict,
        *,
        minimum_short_side: int | None = None,
    ) -> tuple[Image.Image, list[dict]]:
        """Build an undecorated one-image canvas without reducing resolution.

        Static pointing supplies one source frame, so packing it into a montage
        only discards pixels. Refinement crops may be enlarged for the image
        model, but this path never downsamples and never adds panel furniture.
        """
        image_bgr = np.asarray(item["image_bgr"], dtype=np.uint8)
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("single-image PaintPoint input must be an HxWx3 image")
        src_h, src_w = image_bgr.shape[:2]
        if src_h <= 0 or src_w <= 0:
            raise ValueError("single-image PaintPoint input must be non-empty")

        scale = 1.0
        if minimum_short_side is not None:
            scale = max(
                1.0,
                float(max(1, int(minimum_short_side))) / float(min(src_h, src_w)),
            )
        out_w = max(1, int(round(float(src_w) * scale)))
        out_h = max(1, int(round(float(src_h) * scale)))
        canvas = (
            image_bgr.copy()
            if (out_w, out_h) == (src_w, src_h)
            else cv2.resize(image_bgr, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        )
        rec = dict(item)
        rec.pop("image_bgr", None)
        rec.update(
            {
                "panel": 1,
                "panel_label": None,
                "tile_xywh": [0, 0, out_w, out_h],
                "image_placement_xywh": [0, 0, out_w, out_h],
                "scale_x": float(out_w) / float(src_w),
                "scale_y": float(out_h) / float(src_h),
                "source_shape_hw": [int(src_h), int(src_w)],
            }
        )
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb), [rec]

    def _build_hybrid_refinement_montage(
        self,
        items: list[dict],
    ) -> tuple[Image.Image, list[dict]]:
        """Build the visually indexed, high-resolution stage-3 montage."""
        return self._build_montage(
            items,
            tile_size=self.refinement_montage_tile_size,
            max_cols=self.refinement_montage_cols,
            numbered_panels=True,
        )

    @staticmethod
    def _place_bgr_on_tile(
        canvas: np.ndarray, image_bgr: np.ndarray, tile_x: int, tile_y: int, tile: int
    ) -> dict:
        src = np.asarray(image_bgr, dtype=np.uint8)
        if src.ndim != 3 or src.shape[2] != 3:
            src = np.zeros((tile, tile, 3), dtype=np.uint8)
        src_h, src_w = src.shape[:2]
        scale = min(tile / max(float(src_w), 1.0), tile / max(float(src_h), 1.0))
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        resized = cv2.resize(src, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        place_x = int(tile_x + (tile - new_w) // 2)
        place_y = int(tile_y + (tile - new_h) // 2)
        canvas[place_y : place_y + new_h, place_x : place_x + new_w] = resized
        return {
            "place_x": place_x,
            "place_y": place_y,
            "scale_x": float(new_w) / max(float(src_w), 1.0),
            "scale_y": float(new_h) / max(float(src_h), 1.0),
            "source_shape_hw": [int(src_h), int(src_w)],
        }

    @staticmethod
    def _crop_output_region(
        output_img: Image.Image, source_size: tuple[int, int], xywh: list[int]
    ) -> Image.Image:
        out_w, out_h = output_img.size
        geometry = MontageMixin._generation_geometry(output_img)
        src_w, src_h = geometry.get("canvas_size", source_size)
        sx = out_w / max(float(src_w), 1.0)
        sy = out_h / max(float(src_h), 1.0)
        x, y, w, h = xywh
        left, top = int(round(x * sx)), int(round(y * sy))
        tile = output_img.crop(
            (
                left,
                top,
                int(round((x + w) * sx)),
                int(round((y + h) * sy)),
            )
        )
        tile.info["output_transform"] = (1 / sx, 1 / sy, left / sx, top / sy)
        tile.info.pop("paintpoint_geometry", None)
        return tile

    @staticmethod
    def _crop_bounds_around_point(
        frame_shape: tuple[int, ...], point: np.ndarray, side: int
    ) -> tuple[int, int, int, int]:
        _h, _w = int(frame_shape[0]), int(frame_shape[1])
        side = max(1, int(side))
        cx, cy = float(point[0]), float(point[1])
        x1 = int(round(cx - side / 2.0))
        y1 = int(round(cy - side / 2.0))
        x2 = x1 + side
        y2 = y1 + side
        return int(x1), int(y1), int(x2), int(y2)

    @staticmethod
    def _crop_bgr_with_padding(
        frame_bgr: np.ndarray,
        bounds: tuple[int, int, int, int],
    ) -> tuple[np.ndarray, list[float], list[int]]:
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        x1, y1, x2, y2 = [int(v) for v in bounds]
        out_w = max(1, int(x2 - x1))
        out_h = max(1, int(y2 - y1))
        src_x1 = max(0, x1)
        src_y1 = max(0, y1)
        src_x2 = min(w, x2)
        src_y2 = min(h, y2)
        if src_x2 > src_x1 and src_y2 > src_y1:
            crop = frame_bgr[src_y1:src_y2, src_x1:src_x2].copy()
            pad_left = int(src_x1 - x1)
            pad_top = int(src_y1 - y1)
            pad_right = int(x2 - src_x2)
            pad_bottom = int(y2 - src_y2)
            if any(v > 0 for v in (pad_left, pad_top, pad_right, pad_bottom)):
                crop = cv2.copyMakeBorder(
                    crop,
                    max(0, pad_top),
                    max(0, pad_bottom),
                    max(0, pad_left),
                    max(0, pad_right),
                    borderType=cv2.BORDER_CONSTANT,
                    value=(242, 242, 242),
                )
        else:
            channels = int(frame_bgr.shape[2]) if frame_bgr.ndim == 3 else 3
            crop = np.zeros((out_h, out_w, channels), dtype=np.uint8)
        if crop.shape[0] != out_h or crop.shape[1] != out_w:
            crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        return crop, [float(x1), float(y1)], [int(h), int(w)]

    def _refinement_pad_px(self, frame_shape: tuple[int, ...]) -> int:
        h, w = int(frame_shape[0]), int(frame_shape[1])
        max_dim = max(h, w)
        if max_dim <= 0:
            return 1
        return max(1, int(math.ceil(float(max_dim) * float(self.refinement_pad_fraction))))

    def _target_local_crop_bounds(
        self,
        frame_shape: tuple[int, ...],
        points: list[np.ndarray | None],
        *,
        focus_point: np.ndarray | list[float] | tuple[float, float] | None = None,
        pad_reference_shape: tuple[int, ...] | None = None,
    ) -> tuple[int, int, int, int]:
        h, w = int(frame_shape[0]), int(frame_shape[1])
        if h <= 0 or w <= 0:
            return 0, 0, 1, 1
        valid = [
            np.asarray(point, dtype=np.float32).reshape(-1)[:2] for point in points if _is_finite_point(point)
        ]
        if not valid:
            return 0, 0, w, h

        arr = np.stack(valid, axis=0)
        x1 = float(np.nanmin(arr[:, 0]))
        y1 = float(np.nanmin(arr[:, 1]))
        x2 = float(np.nanmax(arr[:, 0]))
        y2 = float(np.nanmax(arr[:, 1]))
        pad = int(self._refinement_pad_px(pad_reference_shape or frame_shape))
        focus = _as_point(focus_point)
        if focus is not None:
            center = focus.astype(np.float32)
            side = max(1, int(pad) * 2)
        else:
            side = int(
                math.ceil(
                    max(
                        float(x2 - x1) + float(pad * 2),
                        float(y2 - y1) + float(pad * 2),
                        1.0,
                    )
                )
            )
            center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)
        return self._crop_bounds_around_point(frame_shape, center, side)

    @staticmethod
    def _refinement_context(
        frames_bgr: list[np.ndarray],
        frame_idx: int,
        refinement_frames_bgr: list[np.ndarray | None] | None,
        refinement_origins_xy: list[list[float] | tuple[float, float] | None] | None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        base_frame = frames_bgr[frame_idx]
        if refinement_frames_bgr is None:
            return base_frame, np.zeros(2, dtype=np.float32), False
        if frame_idx >= len(refinement_frames_bgr):
            raise RuntimeError(
                "PaintPoint raw refinement context is incomplete: "
                f"missing frame {frame_idx} of {len(frames_bgr)}."
            )
        context_frame = refinement_frames_bgr[frame_idx]
        if not isinstance(context_frame, np.ndarray) or context_frame.ndim != 3:
            raise RuntimeError(
                f"PaintPoint raw refinement context is invalid: frame {frame_idx} is not a color image."
            )
        origin = np.zeros(2, dtype=np.float32)
        if refinement_origins_xy is not None:
            if frame_idx >= len(refinement_origins_xy):
                raise RuntimeError(
                    "PaintPoint raw refinement origins are incomplete: "
                    f"missing frame {frame_idx} of {len(frames_bgr)}."
                )
            parsed = _as_point(refinement_origins_xy[frame_idx])
            if parsed is None:
                raise RuntimeError(f"PaintPoint raw refinement origin is invalid for frame {frame_idx}.")
            origin = parsed
        elif context_frame.shape[:2] != base_frame.shape[:2]:
            raise RuntimeError(
                "PaintPoint raw refinement origin is required when the ROI and "
                f"raw frame differ in size (frame {frame_idx})."
            )
        return context_frame, origin, True

    def _hybrid_group_refinement_crop_item(
        self,
        frames_bgr: list[np.ndarray],
        frame_idx: int,
        annotations: list[dict | None],
        *,
        refinement_frames_bgr: list[np.ndarray | None] | None,
        refinement_origins_xy: list[list[float] | tuple[float, float] | None] | None,
        region_mode: str = "landmark",
    ) -> dict | None:
        """Create one refinement crop spanning all valid members of a group."""
        points: list[np.ndarray] = []
        bboxes: list[list[float]] = []
        for annotation in annotations:
            if not isinstance(annotation, dict):
                continue
            point = _as_point(annotation.get("point"))
            region = annotation.get("region")
            bbox = region.get("bbox") if isinstance(region, dict) else None
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            try:
                parsed_bbox = [float(value) for value in bbox]
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(value) for value in parsed_bbox):
                continue
            if point is None and isinstance(region, dict):
                point = _as_point(region.get("centroid"))
            if point is None:
                point = np.asarray(
                    [
                        (parsed_bbox[0] + parsed_bbox[2]) / 2.0,
                        (parsed_bbox[1] + parsed_bbox[3]) / 2.0,
                    ],
                    dtype=np.float32,
                )
            points.append(point)
            bboxes.append(parsed_bbox)
        if not points or not bboxes:
            return None

        x1 = min([bbox[0] for bbox in bboxes] + [float(point[0]) for point in points])
        y1 = min([bbox[1] for bbox in bboxes] + [float(point[1]) for point in points])
        x2 = max([bbox[2] for bbox in bboxes] + [float(point[0]) for point in points])
        y2 = max([bbox[3] for bbox in bboxes] + [float(point[1]) for point in points])

        base_frame = frames_bgr[frame_idx]
        context_frame, base_origin, _uses_raw_context = self._refinement_context(
            frames_bgr,
            frame_idx,
            refinement_frames_bgr,
            refinement_origins_xy,
        )
        width = max(2.0, x2 - x1)
        height = max(2.0, y2 - y1)
        x1 -= width * float(self.refinement_pad_fraction)
        x2 += width * float(self.refinement_pad_fraction)
        y1 -= height * float(self.refinement_pad_fraction)
        y2 += height * float(self.refinement_pad_fraction)

        # Landmark context follows the local support, not the subject's total
        # size. The geometric mean prevents an elongated tail/limb mask from
        # forcing a whole-subject view. Keep the dot at the crop center.
        minimum_side = 64.0
        if len(points) == 1 and region_mode != "full_target":
            side = max(minimum_side, 2.0 * math.sqrt((x2 - x1) * (y2 - y1)))
            # A model can paint the torso instead of the local part. That
            # erroneous support must not turn refinement back into a full view.
            side = min(side, max(minimum_side, 0.25 * max(base_frame.shape[:2])))
            center = points[0].astype(np.float32)
        else:
            side = max(x2 - x1, y2 - y1, minimum_side)
            center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)
        local_bounds = self._crop_bounds_around_point(
            base_frame.shape,
            center,
            int(math.ceil(side)),
        )
        bounds = tuple(
            int(round(float(value) + float(base_origin[index % 2])))
            for index, value in enumerate(local_bounds)
        )
        crop_bgr, raw_crop_origin, _raw_shape_hw = self._crop_bgr_with_padding(
            context_frame,
            bounds,
        )
        coordinate_origin = [
            float(raw_crop_origin[0]) - float(base_origin[0]),
            float(raw_crop_origin[1]) - float(base_origin[1]),
        ]
        item = {
            "image_bgr": crop_bgr,
            "source_origin_xy": coordinate_origin,
            "source_frame_shape_hw": [
                int(base_frame.shape[0]),
                int(base_frame.shape[1]),
            ],
            "frame_index": int(frame_idx),
            "coarse_region_bbox_xyxy": [x1, y1, x2, y2],
            "coarse_points_xy": [point.astype(float).tolist() for point in points],
            "minimum_crop_side_px": float(minimum_side),
        }
        return item
