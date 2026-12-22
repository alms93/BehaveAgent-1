"""Render NeuroSAM mask tracks and reversible regions of interest."""

from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from core.video_io import encoded_video_size, video_capture, video_writer

_TRACK_COLORS = (
    (0, 255, 0),
    (0, 0, 255),
    (255, 0, 0),
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
    (128, 0, 128),
    (0, 165, 255),
)


def normalized_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    mask = mask.astype(np.uint8, copy=False)
    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return mask


def inclusive_bounds(mask: np.ndarray) -> tuple[int, int, int, int]:
    """The saved segmentation format includes the final pixel on each axis."""
    x, y, width, height = cv2.boundingRect(mask)
    return x, y, x + width - 1, y + height - 1


def render_mask_track(
    video_path: str,
    output_path: str,
    mask_store: dict[int, dict[int, np.ndarray]],
    *,
    total_frames: int,
    object_count: int,
    width: int,
    height: int,
    fps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Consume masks by frame and keep one column per seeded object throughout."""
    shape = (total_frames, object_count)
    areas = np.zeros(shape, dtype=np.int64)
    centroids = np.full((*shape, 2), np.nan, dtype=np.float32)
    boxes = np.full((*shape, 4), np.nan, dtype=np.float32)
    masks = np.zeros((*shape, height, width), dtype=np.uint8)
    processed = 0
    with video_capture(video_path) as capture, video_writer(output_path, fps, (width, height)) as write_frame:
        for index in range(total_frames):
            ok, frame = capture.read()
            if not ok:
                break
            processed += 1
            objects = mask_store.pop(index, {})
            if not objects:
                write_frame(frame)
                continue

            overlay = np.zeros_like(frame)
            for obj_id in sorted(objects):
                mask = normalized_mask(objects[obj_id], width, height)
                masks[index, obj_id] = mask
                area = int(np.sum(mask))
                if area == 0:
                    continue
                areas[index, obj_id] = area
                moments = cv2.moments(mask)
                if moments["m00"]:
                    centroids[index, obj_id] = (
                        int(moments["m10"] / moments["m00"]),
                        int(moments["m01"] / moments["m00"]),
                    )
                boxes[index, obj_id] = inclusive_bounds(mask)
                overlay[mask > 0] = _TRACK_COLORS[obj_id % len(_TRACK_COLORS)]
            write_frame(cv2.addWeighted(overlay, 0.5, frame, 0.5, 0))

    if not processed:
        raise RuntimeError("No frames were processed.")
    return areas[:processed], centroids[:processed], boxes[:processed], masks[:processed]


def _roi_sizes(boxes: np.ndarray, width: int, height: int, margin: int) -> list[tuple[int, int]]:
    """Use one stable canvas per animal, including frames with no detection."""
    roi_sizes: list[tuple[int, int]] = []
    for obj_idx in range(boxes.shape[1]):
        max_w = 0
        max_h = 0
        for bbox in boxes[:, obj_idx]:
            if np.isnan(bbox).any():
                continue
            x1, y1, x2, y2 = [int(v) for v in bbox]
            box_w = max(1, x2 - x1 + 1)
            box_h = max(1, y2 - y1 + 1)
            max_w = max(max_w, min(width, box_w + 2 * margin))
            max_h = max(max_h, min(height, box_h + 2 * margin))
        if max_w <= 0 or max_h <= 0:
            max_w = min(width, max(32, 2 * margin + 1))
            max_h = min(height, max(32, 2 * margin + 1))
        roi_sizes.append((int(max_w), int(max_h)))
    return roi_sizes


def render_roi(
    frame: np.ndarray,
    mask: np.ndarray,
    bbox,
    *,
    frame_index: int,
    margin: int,
    render_mode: str,
    size: tuple[int, int] | None = None,
    background_bgr: tuple[int, int, int] = (255, 255, 255),
) -> tuple[np.ndarray, dict]:
    """Crop an anchor tightly or center it on a fixed video canvas."""
    if np.isnan(bbox).any() or not mask.any():
        if size is None:
            raise ValueError("An empty mask requires a fixed ROI size.")
        return np.full((size[1], size[0], 3), background_bgr, dtype=np.uint8), {
            "frame_index": int(frame_index),
            "roi_offset_x": 0,
            "roi_offset_y": 0,
            "crop_x1": None,
            "crop_y1": None,
            "crop_x2": None,
            "crop_y2": None,
            "missing": True,
        }
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in bbox)
    left = max(0, x1 - margin)
    top = max(0, y1 - margin)
    right = min(width, x2 + margin + 1)
    bottom = min(height, y2 + margin + 1)
    crop = frame[top:bottom, left:right]
    foreground = mask[top:bottom, left:right] > 0
    crop_h, crop_w = crop.shape[:2]
    roi_w, roi_h = size or (crop_w, crop_h)
    off_x, off_y = (roi_w - crop_w) // 2, (roi_h - crop_h) // 2
    canvas = np.full((roi_h, roi_w, 3), background_bgr, dtype=np.uint8)
    dest = canvas[off_y : off_y + crop_h, off_x : off_x + crop_w]
    if render_mode == "context_red_outline":
        dest[:] = crop
        contours, _ = cv2.findContours(
            foreground.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            cv2.drawContours(dest, contours, -1, (0, 0, 255), 1)
    else:
        dest[foreground] = crop[foreground]
    return canvas, {
        "frame_index": int(frame_index),
        "roi_offset_x": off_x,
        "roi_offset_y": off_y,
        "crop_x1": left,
        "crop_y1": top,
        "crop_x2": right,
        "crop_y2": bottom,
        "missing": False,
    }


def build_roi_videos(
    video_path: str,
    masks_arr: np.ndarray,
    bboxes_arr: np.ndarray,
    fps: float,
    margin: int = 20,
    background_bgr: tuple[int, int, int] = (255, 255, 255),
    roi_render_mode: str = "masked_white",
) -> tuple[dict, dict]:
    """Render one video and a per-frame coordinate transform per object."""
    source = Path(video_path).expanduser().resolve()
    n_frames, _, height, width = masks_arr.shape
    mode = str(roi_render_mode or "").strip().lower()
    if mode != "context_red_outline":
        mode = "masked_white"
    sizes = _roi_sizes(bboxes_arr, width, height, margin)
    paths, transforms = {}, {}

    with video_capture(str(source)) as capture, ExitStack() as stack:
        writers = []
        for obj_id, size in enumerate(sizes):
            path = str(source.with_name(f"{source.stem}_roi_obj{obj_id}.mp4"))
            writers.append(
                stack.enter_context(video_writer(path, fps or 30.0, size, background_bgr=background_bgr))
            )
            paths[str(obj_id)] = path
            transforms[str(obj_id)] = {
                "roi_video": path,
                "roi_size": list(encoded_video_size(size)),
                "background_bgr": list(background_bgr),
                "render_mode": mode,
                "margin_px": int(margin),
                "frames": [],
            }

        for index in range(n_frames):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Could not read ROI frame {index} of {source}")
            for obj_id, write_frame in enumerate(writers):
                image, transform = render_roi(
                    frame,
                    masks_arr[index, obj_id],
                    bboxes_arr[index, obj_id],
                    frame_index=index,
                    margin=margin,
                    render_mode=mode,
                    size=sizes[obj_id],
                    background_bgr=background_bgr,
                )
                write_frame(image)
                transforms[str(obj_id)]["frames"].append(transform)

    return paths, transforms
