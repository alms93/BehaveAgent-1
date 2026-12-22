"""Resolve source videos against experiment metadata and the workspace."""

import base64
import errno
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2

from core.artifact_paths import experiment_ltm_dir
from core.experiment_data import VIDEO_EXTENSIONS, resolve_video_reference
from core.video_io import video_capture, video_writer


def _get_preferred_video_path(analysis_data: dict) -> str | None:
    """Return the active/source video path without consuming analysis queues."""
    if not isinstance(analysis_data, dict):
        return None
    preferred = analysis_data.get("active_video_path") or analysis_data.get("video_path")
    if preferred and os.path.exists(preferred):
        return preferred

    videos_map = analysis_data.get("video_metadata", {}).get("videos", {})
    for candidate in videos_map.values():
        path = candidate.get("path") if isinstance(candidate, dict) else None
        if path and os.path.exists(path):
            return path

    search_roots = _video_search_roots(analysis_data)
    for root in search_roots:
        for dirpath, _, filenames in os.walk(root):
            for filename in sorted(filenames):
                if filename.lower().endswith(VIDEO_EXTENSIONS):
                    return os.path.join(dirpath, filename)
    return None


def _video_search_roots(analysis_data: dict) -> list[str]:
    roots: list[str] = []
    candidates = [
        analysis_data.get("video_metadata", {}).get("videos_folder"),
        analysis_data.get("experiment_root"),
        analysis_data.get("working_directory"),
        analysis_data.get("data_dir"),
    ]
    for path in (
        analysis_data.get("active_video_path"),
        analysis_data.get("video_path"),
        analysis_data.get("source_video_path"),
    ):
        if path:
            candidates.append(os.path.dirname(path) if os.path.splitext(path)[1] else path)
    for path in candidates:
        if not path:
            continue
        resolved = os.path.abspath(os.path.expanduser(str(path)))
        if os.path.isdir(resolved) and resolved not in roots:
            roots.append(resolved)
    return roots


def _remember_video_path(analysis_data: dict, video_path: str, *, tracking_target: bool = False) -> str:
    resolved = os.path.abspath(os.path.expanduser(video_path))
    video_metadata = analysis_data.setdefault("video_metadata", {})
    videos = video_metadata.setdefault("videos", {})
    video_name = os.path.basename(resolved)
    videos[video_name] = {
        **videos.get(video_name, {}),
        "filename": video_name,
        "path": resolved,
        "processed": videos.get(video_name, {}).get("processed", False),
        "segmented": videos.get(video_name, {}).get("segmented", False),
        "tracking_status": videos.get(video_name, {}).get("tracking_status", "pending"),
    }
    videos[video_name].pop("tracking_results", None)
    video_metadata["total_videos"] = len(videos)
    if not video_metadata.get("videos_folder"):
        video_metadata["videos_folder"] = os.path.dirname(resolved)
    analysis_data["active_video_path"] = resolved
    analysis_data["video_path"] = resolved
    tracking_state = analysis_data.setdefault("tracking_state", {})
    tracking_state.setdefault("processed_videos", [])
    tracking_state.setdefault("tracking_status", {})
    tracking_state.setdefault("tracking_results", {})
    tracking_state["tracking_status"].setdefault(
        video_name, videos[video_name].get("tracking_status", "pending")
    )
    if tracking_target:
        tracking_state["current_video"] = video_name
    return resolved


def _resolve_video_reference(analysis_data: dict, video_ref: str | None) -> str | None:
    try:
        return resolve_video_reference(analysis_data, video_ref)
    except (FileNotFoundError, ValueError):
        return None


def _get_long_term_memory_dir(analysis_data: dict | None = None) -> str:
    """Return (and create) the active experiment's long-term-memory directory."""
    resolved = experiment_ltm_dir(analysis_data or {})
    resolved.mkdir(parents=True, exist_ok=True)
    return str(resolved)


def _experiment_root_from_analysis(analysis_data: dict | None) -> str | None:
    data = analysis_data or {}
    root = data.get("experiment_root")
    if root:
        resolved = os.path.abspath(os.path.expanduser(str(root)))
        return resolved if os.path.isdir(resolved) else None
    ltm = data.get("long_term_memory_dir")
    if ltm:
        resolved = os.path.abspath(os.path.expanduser(str(ltm)))
        if os.path.basename(resolved) == "long_term_memory":
            parent = os.path.dirname(resolved)
            return parent if os.path.isdir(parent) else None
        return resolved if os.path.isdir(resolved) else None
    return None


def _discover_videos(analysis_data: dict) -> dict:
    """Discover known video files across the active experiment workspace."""
    videos_folder = analysis_data.get("video_metadata", {}).get("videos_folder")
    if not videos_folder:
        inferred = analysis_data.get("video_path")
        if inferred:
            videos_folder = os.path.dirname(inferred)
    discovered: list[str] = []
    for root in _video_search_roots(analysis_data):
        if not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for filename in filenames:
                if filename.lower().endswith(VIDEO_EXTENSIONS):
                    discovered.append(os.path.join(dirpath, filename))
    if not videos_folder and discovered:
        videos_folder = os.path.dirname(sorted(discovered)[0])
    if not videos_folder and not discovered:
        return analysis_data.get("video_metadata", {}).get("videos", {})

    if "video_metadata" not in analysis_data:
        analysis_data["video_metadata"] = {"videos": {}, "videos_folder": videos_folder}
    videos_map = analysis_data["video_metadata"].setdefault("videos", {})
    analysis_data["video_metadata"]["videos_folder"] = videos_folder
    derived_paths = _known_derived_video_paths(analysis_data)
    for vpath in sorted(set(discovered)):
        if os.path.abspath(os.path.expanduser(vpath)) in derived_paths:
            continue
        vname = os.path.basename(vpath)
        if vname not in videos_map:
            videos_map[vname] = {
                "filename": vname,
                "path": vpath,
                "processed": False,
                "segmented": False,
                "tracking_status": "pending",
            }
    return videos_map


def _known_derived_video_paths(analysis_data: dict) -> set[str]:
    context = analysis_data.get("analysis_context") if isinstance(analysis_data, dict) else {}
    derived = context.get("derived_videos") if isinstance(context, dict) else {}
    paths: set[str] = set()
    if not isinstance(derived, dict):
        return paths
    for records in derived.values():
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            path = record.get("path")
            if isinstance(path, str) and path:
                paths.add(os.path.abspath(os.path.expanduser(path)))
    return paths


@contextmanager
def uploaded_video_path(analysis_data: dict, value: str) -> Iterator[str]:
    """Resolve a local video or keep the decoded upload after successful registration."""
    # Avoid constructing filesystem paths from multi-megabyte base64 strings.
    value = os.fspath(value)
    if len(value) < 4096:
        try:
            path = value if os.path.isfile(value) else _resolve_video_reference(analysis_data, value)
        except OSError as exc:
            if exc.errno != errno.ENAMETOOLONG:
                raise
            path = None
        if path:
            yield path
            return

    try:
        video_bytes = base64.b64decode("".join(value.split()), validate=True)
    except ValueError as exc:
        raise ValueError("Could not resolve the video path or decode a base64 video.") from exc
    temporary = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    try:
        with temporary:
            temporary.write(video_bytes)
        yield temporary.name
    except BaseException:
        Path(temporary.name).unlink(missing_ok=True)
        raise


def _clip_range(
    total: int,
    fps: float,
    *,
    first_n_frames: int | None,
    last_n_frames: int | None,
    start_frame: int | None,
    end_frame: int | None,
    start_sec: float | None,
    end_sec: float | None,
) -> tuple[int, int, str]:
    """Translate the selected trim mode into a half-open frame range and filename label."""
    if first_n_frames is not None:
        if first_n_frames <= 0:
            raise ValueError("first_n_frames must be > 0.")
        return 0, min(int(first_n_frames), total), f"first_{first_n_frames}_frames"
    if last_n_frames is not None:
        if last_n_frames <= 0:
            raise ValueError("last_n_frames must be > 0.")
        return max(total - int(last_n_frames), 0), total, f"last_{last_n_frames}_frames"
    if start_frame is not None or end_frame is not None:
        start = int(start_frame) if start_frame is not None else 0
        end = int(end_frame) if end_frame is not None else total
        if not 0 <= start < end <= total:
            raise ValueError(
                f"Invalid frame range start_frame={start} end_frame={end} (total_frames={total})."
            )
        return start, end, f"frames_{start}_{end}"
    if start_sec is not None or end_sec is not None:
        if start_sec is None or end_sec is None or fps <= 0 or end_sec <= start_sec:
            raise ValueError("Need valid start_sec < end_sec with known FPS.")
        start = max(int(round(start_sec * fps)), 0)
        end = min(int(round(end_sec * fps)), total)
        return start, end, f"trimmed_{start_sec:.2f}_{end_sec:.2f}"
    return 0, total, "fullrange"


def write_derived_clip(
    source_path: Path,
    directory: Path,
    *,
    crop: tuple[int, int, int, int] | None,
    first_n_frames: int | None,
    last_n_frames: int | None,
    start_frame: int | None,
    end_frame: int | None,
    start_sec: float | None,
    end_sec: float | None,
) -> tuple[str, int]:
    """Export the complete selection before it becomes the active analysis video."""
    with video_capture(str(source_path)) as cap:
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {source_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        start, end, name = _clip_range(
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
            fps,
            first_n_frames=first_n_frames,
            last_n_frames=last_n_frames,
            start_frame=start_frame,
            end_frame=end_frame,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        if end <= start:
            raise ValueError("Trimmed segment is empty.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if crop is not None:
            x, y, w, h = crop
            if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
                raise ValueError("Invalid crop rectangle.")
            name += f"_cropped_x{x}_y{y}_w{w}_h{h}"
            width, height = w, h
        output = directory / f"{source_path.stem}_{name}.mp4"

        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        with video_writer(output, fps or 30.0, (width, height), source=source_path) as write_frame:
            for index in range(start, end):
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise ValueError(f"Could not read frame {index} from {source_path}.")
                if crop is not None:
                    frame = frame[y : y + height, x : x + width]
                write_frame(frame)
    return str(output.resolve()), end - start
