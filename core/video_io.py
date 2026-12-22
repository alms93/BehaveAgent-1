"""OpenCV resource management for tracking, review and video export."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from core.file_store import atomic_output_path


@contextmanager
def video_capture(path: str) -> Iterator[cv2.VideoCapture]:
    """Release the decoder on early returns, failed reads and cancellation."""
    capture = cv2.VideoCapture(path)
    try:
        yield capture
    finally:
        capture.release()


def encoded_video_size(size: tuple[int, int]) -> tuple[int, int]:
    """Round up to avoid silent truncation of odd dimensions by video encoders."""
    width, height = size
    return width + width % 2, height + height % 2


@contextmanager
def video_writer(
    path: str | Path,
    fps: float,
    size: tuple[int, int],
    *,
    codec: str = "mp4v",
    source: str | Path | None = None,
    background_bgr: tuple[int, int, int] = (0, 0, 0),
) -> Iterator[Callable[[np.ndarray], None]]:
    """Keep the last complete output until a replacement can be decoded.

    Pad only the right and bottom edges of odd frames. Existing coordinates
    remain relative to the original top-left pixel.
    """
    destination = Path(path).resolve()
    if source and Path(source).resolve() == destination:
        raise ValueError("Choose an output file different from the source video.")
    width, height = size
    encoded_size = encoded_video_size(size)
    if min(width, height) <= 0 or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid video dimensions or frame rate: {size} at {fps} FPS.")
    with atomic_output_path(path) as temporary:
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*codec), fps, encoded_size)
        written = 0

        def write_frame(frame: np.ndarray) -> None:
            nonlocal written
            if frame.shape[:2] != (height, width):
                raise ValueError(f"Expected a {width}x{height} video frame, received shape {frame.shape}.")
            if width % 2 or height % 2:
                frame = cv2.copyMakeBorder(
                    frame, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT, value=background_bgr
                )
            writer.write(frame)
            written += 1

        try:
            if not writer.isOpened():
                raise RuntimeError(f"Could not open video writer for {path}")
            yield write_frame
        finally:
            writer.release()

        # OpenCV's write() can silently discard a frame, including on a full disk.
        if not written or not temporary.is_file() or not temporary.stat().st_size:
            raise RuntimeError(f"No video frames were written to {path}")
        with video_capture(str(temporary)) as saved:
            count = int(saved.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            ok, first = saved.read()
            if (
                not ok
                or first is None
                or first.shape[:2] != encoded_size[::-1]
                or (count and count != written)
            ):
                raise RuntimeError(f"Could not verify {written} frames in {path}")
