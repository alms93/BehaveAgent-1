"""UI-neutral media preparation for terminal and GUI review surfaces.

The functions here use the project's existing OpenCV/NumPy dependencies and do
not import PyQt.  They validate media before returning it to a front end,
extract frame-accurate stills, render contact sheets, and optionally draw the
same RGB keypoint coordinates used by BehaveAgent tracking results.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from core.file_store import atomic_output_path
from core.video_io import encoded_video_size, video_capture, video_writer


class MediaReviewError(RuntimeError):
    """Base class for media validation and rendering errors."""


class InvalidMediaError(MediaReviewError):
    """Raised when a video/image cannot be decoded."""


class InvalidOverlayError(MediaReviewError):
    """Raised when a coordinate overlay has an incompatible schema."""


@dataclass(frozen=True)
class VideoInfo:
    path: str
    frame_count: int
    fps: float
    width: int
    height: int
    duration_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FrameInfo:
    path: str
    width: int
    height: int
    channels: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MediaArtifact:
    path: str
    kind: str
    source_path: str
    frame_indices: tuple[int, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["frame_indices"] = list(self.frame_indices)
        result["metadata"] = dict(self.metadata)
        return result


@dataclass(frozen=True)
class KeypointOverlay:
    """Specification for a canonical ``.npy`` coordinate overlay."""

    coordinates_path: str
    label_order: tuple[str, ...] = ()
    color_map: Mapping[str, Sequence[int]] = field(default_factory=dict)
    point_radius: int = 5
    show_labels: bool = True
    skeleton_edges: tuple[tuple[int, int], ...] = ()
    trail_length: int = 0
    strict_schema: bool = False

    @classmethod
    def from_review_entry(
        cls,
        entry: Mapping[str, Any],
        *,
        prefer_reviewed: bool = True,
        **overrides: Any,
    ) -> "KeypointOverlay":
        path = None
        if prefer_reviewed:
            path = entry.get("reviewed_anchor_path")
        path = path or entry.get("anchor_coords_path")
        if not path:
            raise InvalidOverlayError("Review entry does not contain an anchor coordinate path.")
        options = {"strict_schema": True, **overrides}
        return cls(
            coordinates_path=os.fspath(path),
            label_order=tuple(str(v) for v in (entry.get("label_order") or [])),
            color_map=dict(entry.get("color_map") or {}),
            **options,
        )

    @classmethod
    def from_tracking_result(
        cls,
        result: Mapping[str, Any],
        **overrides: Any,
    ) -> "KeypointOverlay":
        paths = result.get("coordinate_paths") or {}
        if not isinstance(paths, Mapping):
            paths = {}
        path = paths.get("filtered") or paths.get("raw")
        if not path:
            raise InvalidOverlayError("Tracking result does not contain filtered/raw coordinates.")
        return cls(
            coordinates_path=os.fspath(path),
            label_order=tuple(str(v) for v in (result.get("labels") or [])),
            color_map=dict(result.get("color_map") or {}),
            **overrides,
        )


_DEFAULT_RGB_PALETTE = (
    (56, 189, 248),
    (244, 114, 182),
    (74, 222, 128),
    (250, 204, 21),
    (192, 132, 252),
    (251, 146, 60),
    (45, 212, 191),
    (248, 113, 113),
)


def _resolved_file(path: str | os.PathLike[str], *, kind: str) -> Path:
    resolved = Path(path).expanduser().resolve(strict=False)
    if not resolved.is_file():
        raise InvalidMediaError(f"{kind} file does not exist: {resolved}")
    return resolved


def validate_video_path(path: str | os.PathLike[str]) -> VideoInfo:
    """Open and decode a video before exposing it to a review surface."""

    resolved = _resolved_file(path, kind="Video")
    with video_capture(str(resolved)) as capture:
        if not capture.isOpened():
            raise InvalidMediaError(f"OpenCV could not open video: {resolved}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            raise InvalidMediaError(f"Video opened but its first frame could not be decoded: {resolved}")
        decoded_height, decoded_width = frame.shape[:2]
        width = width or int(decoded_width)
        height = height or int(decoded_height)
        frame_count = max(frame_count, 1)
        if fps <= 0 or not math.isfinite(fps):
            fps = 30.0
        return VideoInfo(
            path=str(resolved),
            frame_count=frame_count,
            fps=fps,
            width=width,
            height=height,
            duration_seconds=float(frame_count) / fps,
        )


def validate_frame_path(path: str | os.PathLike[str]) -> FrameInfo:
    """Validate a still image path and return its decoded dimensions."""

    resolved = _resolved_file(path, kind="Frame")
    image = cv2.imread(str(resolved), cv2.IMREAD_UNCHANGED)
    if image is None or image.size == 0:
        raise InvalidMediaError(f"OpenCV could not decode frame image: {resolved}")
    height, width = image.shape[:2]
    channels = 1 if image.ndim == 2 else int(image.shape[2])
    return FrameInfo(
        path=str(resolved),
        width=int(width),
        height=int(height),
        channels=channels,
    )


def validate_anchor_review_entry(
    entry: Mapping[str, Any],
    *,
    fallback_video_path: str | os.PathLike[str] | None = None,
) -> VideoInfo:
    """Validate one sparse-anchor review entry before opening an editor.

    The anchor editor indexes a flat ``(frames, labels * 2)`` coordinate array
    by absolute video frame number.  Validating that exact contract here keeps
    both GUI front ends from fabricating frames or failing partway through an
    edit because a later sampled frame or coordinate row is unavailable.
    """

    if not isinstance(entry, Mapping):
        raise InvalidOverlayError("Anchor-review entry must be a mapping.")

    video_path = entry.get("video_path") or fallback_video_path
    if not video_path:
        raise InvalidMediaError("Anchor-review entry does not contain a video path.")
    video_info = validate_video_path(os.fspath(video_path))

    raw_labels = entry.get("label_order")
    if not isinstance(raw_labels, Sequence) or isinstance(raw_labels, (str, bytes)) or not raw_labels:
        raise InvalidOverlayError("Anchor-review entry must contain a nonempty label_order.")
    labels = [str(label) for label in raw_labels]

    raw_indices = entry.get("sampled_frame_indices")
    if not isinstance(raw_indices, Sequence) or isinstance(raw_indices, (str, bytes)) or not raw_indices:
        raise InvalidMediaError("Anchor-review entry must contain sampled_frame_indices.")
    frame_indices: list[int] = []
    for raw_index in raw_indices:
        try:
            frame_index = int(raw_index)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidMediaError(f"Invalid sampled frame index: {raw_index!r}.") from exc
        if isinstance(raw_index, (float, np.floating)) and not float(raw_index).is_integer():
            raise InvalidMediaError(f"Invalid sampled frame index: {raw_index!r}.")
        frame_indices.append(_validate_frame_index(frame_index, video_info))

    coordinates_path = entry.get("anchor_coords_path")
    if not coordinates_path:
        raise InvalidOverlayError("Anchor-review entry does not contain an anchor coordinate path.")
    try:
        resolved_coordinates = _resolved_file(os.fspath(coordinates_path), kind="Coordinate")
    except InvalidMediaError as exc:
        raise InvalidOverlayError(str(exc)) from exc
    try:
        coordinates = np.load(
            resolved_coordinates,
            mmap_mode="r",
            allow_pickle=False,
        )
    except Exception as exc:
        raise InvalidOverlayError(f"Could not load coordinate array {resolved_coordinates}: {exc}") from exc
    if not isinstance(coordinates, np.ndarray) or coordinates.ndim != 2:
        shape = getattr(coordinates, "shape", None)
        raise InvalidOverlayError(
            f"Anchor coordinate array must be 2-D with shape (frames, labels*2), got {shape!r}."
        )
    if not (np.issubdtype(coordinates.dtype, np.floating) or np.issubdtype(coordinates.dtype, np.integer)):
        raise InvalidOverlayError(
            f"Anchor coordinate array must have a real numeric dtype, got {coordinates.dtype}."
        )
    expected_columns = len(labels) * 2
    if int(coordinates.shape[1]) != expected_columns:
        raise InvalidOverlayError(
            "Anchor coordinate columns do not match label_order: "
            f"expected {expected_columns}, got {coordinates.shape[1]}."
        )
    if int(coordinates.shape[0]) <= max(frame_indices):
        raise InvalidOverlayError(
            "Anchor coordinate rows do not cover sampled frame "
            f"{max(frame_indices)}: array shape is {coordinates.shape}."
        )

    with video_capture(video_info.path) as capture:
        if not capture.isOpened():
            raise InvalidMediaError(f"OpenCV could not open video: {video_info.path}")
        for frame_index in dict.fromkeys(frame_indices):
            _decode_frame(capture, frame_index, source_path=video_info.path)
    return video_info


def evenly_spaced_frame_indices(
    video: VideoInfo | str | os.PathLike[str],
    count: int,
    *,
    include_endpoints: bool = True,
) -> list[int]:
    """Return deterministic, unique 0-based frame indices."""

    info = video if isinstance(video, VideoInfo) else validate_video_path(video)
    count = min(max(1, int(count)), info.frame_count)
    if count == 1:
        return [max(0, (info.frame_count - 1) // 2)]
    if include_endpoints:
        values = np.linspace(0, info.frame_count - 1, num=count)
    else:
        values = np.linspace(0, info.frame_count - 1, num=count + 2)[1:-1]
    return sorted({int(round(value)) for value in values})


def _validate_frame_index(frame_index: int, info: VideoInfo) -> int:
    frame_index = int(frame_index)
    if frame_index < 0 or frame_index >= info.frame_count:
        raise InvalidMediaError(f"Frame {frame_index} is outside video range 0..{info.frame_count - 1}.")
    return frame_index


def _decode_frame(
    capture: cv2.VideoCapture,
    frame_index: int,
    *,
    source_path: str,
) -> np.ndarray:
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = capture.read()
    if not ok or frame is None or frame.size == 0:
        raise InvalidMediaError(f"Could not decode frame {frame_index} from {source_path}.")
    return frame


def _load_overlay_coordinates(
    overlay: KeypointOverlay,
) -> tuple[np.ndarray, list[str]]:
    path = _resolved_file(overlay.coordinates_path, kind="Coordinate")
    try:
        coordinates = np.load(path, mmap_mode="r")
    except Exception as exc:
        raise InvalidOverlayError(f"Could not load coordinate array {path}: {exc}") from exc
    if overlay.strict_schema and coordinates.ndim != 2:
        raise InvalidOverlayError(
            f"Strict review coordinates must have shape (frames, labels*2), got {coordinates.shape}."
        )
    if coordinates.ndim == 2:
        if coordinates.shape[1] == 0 or coordinates.shape[1] % 2:
            raise InvalidOverlayError(
                f"Coordinate array must have an even, nonzero column count: {coordinates.shape}"
            )
        coordinates = coordinates.reshape(coordinates.shape[0], coordinates.shape[1] // 2, 2)
    elif coordinates.ndim == 3 and coordinates.shape[-1] == 2:
        pass
    else:
        raise InvalidOverlayError(
            "Coordinate array must have shape (frames, labels*2) or "
            f"(frames, labels, 2), got {coordinates.shape}."
        )
    label_count = int(coordinates.shape[1])
    labels = list(overlay.label_order)
    if len(labels) != label_count:
        if overlay.strict_schema:
            raise InvalidOverlayError(
                "Coordinate labels do not match the overlay schema: "
                f"expected {len(labels)}, got {label_count}."
            )
        labels = [
            labels[index] if index < len(labels) else f"feature_{index}" for index in range(label_count)
        ]
    return coordinates, labels


def _color_bgr(
    label: str,
    label_index: int,
    color_map: Mapping[str, Sequence[int]],
) -> tuple[int, int, int]:
    raw = color_map.get(label)
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) < 3:
        raw = _DEFAULT_RGB_PALETTE[label_index % len(_DEFAULT_RGB_PALETTE)]
    try:
        rgb = tuple(int(np.clip(int(value), 0, 255)) for value in raw[:3])
    except (TypeError, ValueError):
        rgb = _DEFAULT_RGB_PALETTE[label_index % len(_DEFAULT_RGB_PALETTE)]
    return rgb[2], rgb[1], rgb[0]


def render_keypoint_overlay(
    frame_bgr: np.ndarray,
    frame_index: int,
    overlay: KeypointOverlay,
    *,
    coordinates: np.ndarray | None = None,
    labels: Sequence[str] | None = None,
) -> np.ndarray:
    """Draw a keypoint overlay on a copy of one BGR frame."""

    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise InvalidOverlayError("Overlay input must be a BGR color frame.")
    if coordinates is None or labels is None:
        coordinates, loaded_labels = _load_overlay_coordinates(overlay)
        labels = loaded_labels
    labels = list(labels)
    output = frame_bgr.copy()
    frame_index = int(frame_index)
    if frame_index < 0 or frame_index >= coordinates.shape[0]:
        if overlay.strict_schema:
            raise InvalidOverlayError(
                f"Frame {frame_index} is outside coordinate range 0..{coordinates.shape[0] - 1}."
            )
        return output

    radius = max(2, int(overlay.point_radius))
    if overlay.trail_length > 0:
        start = max(1, frame_index - int(overlay.trail_length) + 1)
        trail_layer = output.copy()
        drew_trail = False
        for label_index, label in enumerate(labels):
            color = _color_bgr(label, label_index, overlay.color_map)
            for index in range(start, frame_index + 1):
                previous = coordinates[index - 1, label_index]
                current = coordinates[index, label_index]
                if not np.isfinite(previous).all() or not np.isfinite(current).all():
                    continue
                cv2.line(
                    trail_layer,
                    tuple(int(round(value)) for value in previous),
                    tuple(int(round(value)) for value in current),
                    color,
                    max(1, radius // 2),
                    cv2.LINE_AA,
                )
                drew_trail = True
        if drew_trail:
            output = cv2.addWeighted(trail_layer, 0.32, output, 0.68, 0)

    skeleton_layer = output.copy()
    drew_skeleton = False
    for first, second in overlay.skeleton_edges:
        if not (0 <= int(first) < len(labels) and 0 <= int(second) < len(labels)):
            continue
        point_a = coordinates[frame_index, int(first)]
        point_b = coordinates[frame_index, int(second)]
        if not np.isfinite(point_a).all() or not np.isfinite(point_b).all():
            continue
        cv2.line(
            skeleton_layer,
            tuple(int(round(value)) for value in point_a),
            tuple(int(round(value)) for value in point_b),
            _color_bgr(labels[int(first)], int(first), overlay.color_map),
            max(1, radius // 2),
            cv2.LINE_AA,
        )
        drew_skeleton = True
    if drew_skeleton:
        output = cv2.addWeighted(skeleton_layer, 0.60, output, 0.40, 0)

    height, width = output.shape[:2]
    for label_index, label in enumerate(labels):
        point = coordinates[frame_index, label_index]
        if not np.isfinite(point).all() or np.any(point < 0):
            continue
        x, y = (int(round(float(value))) for value in point)
        if not (0 <= x < width and 0 <= y < height):
            continue
        color = _color_bgr(label, label_index, overlay.color_map)
        cv2.circle(output, (x, y), radius + 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(output, (x, y), radius, color, -1, cv2.LINE_AA)
        if overlay.show_labels:
            text_origin = (min(width - 1, x + radius + 3), max(12, y - radius))
            cv2.putText(
                output,
                str(label),
                text_origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                output,
                str(label),
                text_origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )
    return output


def _prepare_output_path(
    output_path: str | os.PathLike[str],
    *,
    source_paths: Sequence[str | os.PathLike[str]],
    allowed_suffixes: set[str],
) -> Path:
    output = Path(output_path).expanduser().resolve(strict=False)
    sources = {Path(path).expanduser().resolve(strict=False) for path in source_paths}
    if output in sources:
        raise MediaReviewError(f"Review output must not overwrite its source artifact: {output}")
    if output.suffix.lower() not in allowed_suffixes:
        raise MediaReviewError(
            f"Output extension {output.suffix!r} is not one of {sorted(allowed_suffixes)}."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def write_review_image(path: str | Path, image: np.ndarray) -> None:
    """Only publish the image once OpenCV has confirmed the write."""
    with atomic_output_path(path) as temporary:
        if not cv2.imwrite(str(temporary), image):
            raise MediaReviewError(f"OpenCV could not write image: {path}")


def extract_video_frame(
    video_path: str | os.PathLike[str],
    frame_index: int,
    output_path: str | os.PathLike[str],
    *,
    overlay: KeypointOverlay | None = None,
) -> MediaArtifact:
    """Extract one frame, optionally with keypoint coordinates overlaid."""

    info = validate_video_path(video_path)
    frame_index = _validate_frame_index(frame_index, info)
    sources: list[str | os.PathLike[str]] = [info.path]
    if overlay is not None:
        sources.append(overlay.coordinates_path)
        coordinates, labels = _load_overlay_coordinates(overlay)
    else:
        coordinates, labels = None, None
    output = _prepare_output_path(
        output_path,
        source_paths=sources,
        allowed_suffixes={".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"},
    )
    with video_capture(info.path) as capture:
        frame = _decode_frame(capture, frame_index, source_path=info.path)
    if overlay is not None:
        frame = render_keypoint_overlay(
            frame,
            frame_index,
            overlay,
            coordinates=coordinates,
            labels=labels,
        )
    write_review_image(output, frame)
    return MediaArtifact(
        path=str(output),
        kind="overlay_frame" if overlay else "video_frame",
        source_path=info.path,
        frame_indices=(frame_index,),
        metadata={
            "timestamp_seconds": frame_index / info.fps,
            "width": int(frame.shape[1]),
            "height": int(frame.shape[0]),
        },
    )


def _letterbox(image: np.ndarray, width: int, height: int) -> np.ndarray:
    source_height, source_width = image.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    canvas = np.full((height, width, 3), 20, dtype=np.uint8)
    x = (width - resized_width) // 2
    y = (height - resized_height) // 2
    canvas[y : y + resized_height, x : x + resized_width] = resized
    return canvas


def create_contact_sheet(
    video_path: str | os.PathLike[str],
    frame_indices: Sequence[int] | None,
    output_path: str | os.PathLike[str],
    *,
    overlay: KeypointOverlay | None = None,
    frame_count: int = 9,
    columns: int | None = None,
    tile_width: int = 360,
    title: str | None = None,
) -> MediaArtifact:
    """Render selected video frames into a labelled review contact sheet."""

    info = validate_video_path(video_path)
    if frame_indices is None:
        indices = evenly_spaced_frame_indices(info, frame_count)
    else:
        indices = []
        seen: set[int] = set()
        for value in frame_indices:
            index = _validate_frame_index(int(value), info)
            if index not in seen:
                seen.add(index)
                indices.append(index)
    if not indices:
        raise MediaReviewError("At least one contact-sheet frame is required.")
    columns = int(columns or min(3, len(indices)))
    if columns < 1:
        raise ValueError("columns must be at least 1.")
    tile_width = max(120, int(tile_width))
    tile_image_height = max(90, int(round(tile_width * info.height / info.width)))
    label_height = 34

    sources: list[str | os.PathLike[str]] = [info.path]
    if overlay is not None:
        sources.append(overlay.coordinates_path)
        coordinates, labels = _load_overlay_coordinates(overlay)
    else:
        coordinates, labels = None, None
    output = _prepare_output_path(
        output_path,
        source_paths=sources,
        allowed_suffixes={".png", ".jpg", ".jpeg"},
    )

    with video_capture(info.path) as capture:
        tiles: list[np.ndarray] = []
        for frame_index in indices:
            frame = _decode_frame(capture, frame_index, source_path=info.path)
            if overlay is not None:
                frame = render_keypoint_overlay(
                    frame,
                    frame_index,
                    overlay,
                    coordinates=coordinates,
                    labels=labels,
                )
            tile = np.full(
                (tile_image_height + label_height, tile_width, 3),
                24,
                dtype=np.uint8,
            )
            tile[:tile_image_height] = _letterbox(frame, tile_width, tile_image_height)
            cv2.putText(
                tile,
                f"frame {frame_index}  |  {frame_index / info.fps:.3f}s",
                (10, tile_image_height + 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
            tiles.append(tile)

    rows = int(math.ceil(len(tiles) / columns))
    title_height = 46 if title else 0
    sheet = np.full(
        (
            title_height + rows * (tile_image_height + label_height),
            columns * tile_width,
            3,
        ),
        14,
        dtype=np.uint8,
    )
    if title:
        cv2.putText(
            sheet,
            str(title),
            (14, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
    for index, tile in enumerate(tiles):
        row, column = divmod(index, columns)
        y = title_height + row * tile.shape[0]
        x = column * tile_width
        sheet[y : y + tile.shape[0], x : x + tile.shape[1]] = tile
    write_review_image(output, sheet)
    return MediaArtifact(
        path=str(output),
        kind="overlay_contact_sheet" if overlay else "contact_sheet",
        source_path=info.path,
        frame_indices=tuple(indices),
        metadata={
            "columns": columns,
            "rows": rows,
            "width": int(sheet.shape[1]),
            "height": int(sheet.shape[0]),
        },
    )


def render_overlay_preview(
    video_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    overlay: KeypointOverlay,
    *,
    start_frame: int = 0,
    end_frame: int | None = None,
    frame_step: int = 1,
    max_frames: int | None = None,
) -> MediaArtifact:
    """Render a frame-accurate keypoint overlay video preview."""

    info = validate_video_path(video_path)
    start_frame = _validate_frame_index(start_frame, info)
    if end_frame is None:
        end_frame = info.frame_count
    end_frame = int(end_frame)
    if end_frame <= start_frame or end_frame > info.frame_count:
        raise InvalidMediaError(f"end_frame must be in {start_frame + 1}..{info.frame_count}.")
    frame_step = int(frame_step)
    if frame_step < 1:
        raise ValueError("frame_step must be at least 1.")
    if max_frames is not None and int(max_frames) < 1:
        raise ValueError("max_frames must be at least 1 when provided.")
    output = _prepare_output_path(
        output_path,
        source_paths=[info.path, overlay.coordinates_path],
        allowed_suffixes={".mp4", ".avi", ".mov"},
    )
    coordinates, labels = _load_overlay_coordinates(overlay)
    output_fps = info.fps / frame_step
    encoded_width, encoded_height = encoded_video_size((info.width, info.height))
    codec = "MJPG" if output.suffix.lower() == ".avi" else "mp4v"
    rendered_indices: list[int] = []
    try:
        with (
            video_capture(info.path) as capture,
            video_writer(
                output, output_fps, (info.width, info.height), codec=codec, source=info.path
            ) as write_frame,
        ):
            for frame_index in range(start_frame, end_frame, frame_step):
                if max_frames is not None and len(rendered_indices) >= int(max_frames):
                    break
                frame = _decode_frame(capture, frame_index, source_path=info.path)
                if frame.shape[1] != info.width or frame.shape[0] != info.height:
                    frame = cv2.resize(frame, (info.width, info.height))
                write_frame(
                    render_keypoint_overlay(
                        frame,
                        frame_index,
                        overlay,
                        coordinates=coordinates,
                        labels=labels,
                    )
                )
                rendered_indices.append(frame_index)
    except MediaReviewError:
        raise
    except RuntimeError as exc:
        raise MediaReviewError(f"Could not create overlay video: {output}") from exc
    return MediaArtifact(
        path=str(output),
        kind="overlay_video",
        source_path=info.path,
        frame_indices=tuple(rendered_indices),
        metadata={
            "fps": output_fps,
            "width": encoded_width,
            "height": encoded_height,
            "source_fps": info.fps,
            "frame_step": frame_step,
        },
    )


# Short aliases for command adapters that use ``/frame`` and contact-sheet
# renderer terminology.
extract_frame = extract_video_frame
render_contact_sheet = create_contact_sheet


__all__ = [
    "FrameInfo",
    "InvalidMediaError",
    "InvalidOverlayError",
    "KeypointOverlay",
    "MediaArtifact",
    "MediaReviewError",
    "VideoInfo",
    "create_contact_sheet",
    "evenly_spaced_frame_indices",
    "extract_frame",
    "extract_video_frame",
    "render_contact_sheet",
    "render_keypoint_overlay",
    "render_overlay_preview",
    "validate_anchor_review_entry",
    "validate_frame_path",
    "validate_video_path",
    "write_review_image",
]
