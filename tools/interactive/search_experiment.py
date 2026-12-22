"""Search experiment videos and summarize metadata and tracking results."""

import os
import re
from datetime import datetime
from typing import Annotated, Any, Dict, Optional

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_core.tools.base import InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from core.experiment_data import VIDEO_EXTENSIONS
from core.state_utils import compact_analysis_data_inplace
from core.video_io import video_capture


def _tracking_result_summary(result: Any) -> dict | None:
    if not isinstance(result, dict):
        return None
    coordinate_paths = (
        result.get("coordinate_paths") if isinstance(result.get("coordinate_paths"), dict) else {}
    )
    return {
        "available": True,
        "video_path": result.get("video_path"),
        "coordinate_paths": {
            key: value for key, value in coordinate_paths.items() if key in {"raw", "filtered"}
        },
        "metadata_path": result.get("metadata_path"),
        "labels": result.get("labels"),
        "tracking_mode": result.get("tracking_mode"),
        "output_video": result.get("output_video"),
    }


def _read_video_basic_metadata(video_path: str, fallback: dict | None = None) -> dict:
    """Read lightweight container metadata without scanning frame contents."""
    fallback = fallback if isinstance(fallback, dict) else {}
    metadata = {
        key: fallback.get(key)
        for key in (
            "width",
            "height",
            "fps",
            "frame_count",
            "n_frames",
            "duration",
            "duration_seconds",
            "resolution",
        )
        if fallback.get(key) is not None
    }
    try:
        import cv2

        with video_capture(video_path) as cap:
            if not cap.isOpened():
                raise RuntimeError("OpenCV could not open video")
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if width > 0:
            metadata["width"] = width
        if height > 0:
            metadata["height"] = height
        if width > 0 and height > 0:
            metadata["resolution"] = f"{width}x{height}"
        if fps > 0:
            metadata["fps"] = fps
        if frame_count > 0:
            metadata["frame_count"] = frame_count
            metadata["n_frames"] = frame_count
        if fps > 0 and frame_count > 0:
            duration = frame_count / fps
            metadata["duration"] = duration
            metadata["duration_seconds"] = duration
        metadata["metadata_read_status"] = "ok"
        return metadata
    except Exception as exc:
        metadata["metadata_read_status"] = "error"
        metadata["metadata_error"] = str(exc)
        return metadata


def _format_float(value: Any, *, digits: int = 2, suffix: str = "") -> str:
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "unknown"


def _format_int(value: Any) -> str:
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return "unknown"


@tool
def video_search(
    state: Annotated[Dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    videos_folder: Optional[str] = None,
) -> Command:
    """Refresh the active experiment video inventory.

    Discovers video files in the active experiment's videos folder, extracts
    condition/subject info from filenames, and reports tracking status without
    choosing or advancing the next tracking target.

    Args:
        videos_folder: Optional compatibility argument. If provided, it must match
            the active experiment's videos folder from analysis state.
    Returns:
        State update with video metadata only. Tracking tools own queue updates.
    """
    try:
        analysis_data = state.get("analysis_data", {})
        state_videos_folder = (
            analysis_data.get("video_metadata", {}).get("videos_folder")
            if isinstance(analysis_data.get("video_metadata"), dict)
            else None
        )
        requested_arg = str(videos_folder or "").strip()
        state_folder = str(state_videos_folder or "").strip()
        if not state_folder:
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=(
                                "Error: No active experiment videos folder is set. "
                                "Select or create an experiment before running video_search."
                            ),
                            tool_call_id=tool_call_id,
                            name="video_search",
                            status="error",
                        )
                    ]
                }
            )
        active_videos_folder = os.path.abspath(os.path.expanduser(state_folder))

        if requested_arg and requested_arg != "videos":
            requested_folder = os.path.abspath(os.path.expanduser(requested_arg))
            if requested_folder != active_videos_folder:
                return Command(
                    update={
                        "messages": [
                            ToolMessage(
                                content=(
                                    "Error: video_search only refreshes the active experiment videos folder. "
                                    f"Active folder: '{active_videos_folder}'. Requested folder: '{requested_folder}'. "
                                    "Import videos into the active experiment before scanning."
                                ),
                                tool_call_id=tool_call_id,
                                name="video_search",
                                status="error",
                            )
                        ]
                    }
                )
        videos_folder = active_videos_folder

        tracking_state = analysis_data.get("tracking_state")
        if not isinstance(tracking_state, dict):
            tracking_state = {}
        processed_videos = tracking_state.get("processed_videos")
        if not isinstance(processed_videos, list):
            processed_videos = []
        tracking_status = tracking_state.get("tracking_status")
        if not isinstance(tracking_status, dict):
            tracking_status = {}
        tracking_results = tracking_state.get("tracking_results")
        if not isinstance(tracking_results, dict):
            tracking_results = {}

        if not os.path.exists(videos_folder):
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=f"Error: Videos folder '{videos_folder}' not found.",
                            tool_call_id=tool_call_id,
                            name="video_search",
                            status="error",
                        )
                    ]
                }
            )

        video_files = [f for f in os.listdir(videos_folder) if f.lower().endswith(VIDEO_EXTENSIONS)]

        if not video_files:
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=f"No video files found in '{videos_folder}'.",
                            tool_call_id=tool_call_id,
                            name="video_search",
                            status="error",
                        )
                    ]
                }
            )

        video_inventory = {
            "conditions": {},
            "subjects": {},
            "videos": {},
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "total_videos": len(video_files),
                "videos_folder": videos_folder,
            },
        }

        patterns = [
            r"(?P<condition>[a-zA-Z0-9_]+)_(?P<subject>subject|subj|sub)?(?P<number>\d+)",
            r"(?P<condition>[a-zA-Z0-9_]+)_(?P<number>\d+)",
        ]

        for video_file in video_files:
            video_path = os.path.join(videos_folder, video_file)

            video_metadata = analysis_data.get("video_metadata", {}).get("videos", {}).get(video_file, {})
            basic_metadata = _read_video_basic_metadata(video_path, video_metadata)

            state_status = tracking_status.get(video_file)
            metadata_status = video_metadata.get("tracking_status")
            processed = (
                bool(video_metadata.get("processed", False))
                or video_file in processed_videos
                or state_status == "completed"
            )
            resolved_status = state_status or metadata_status or ("completed" if processed else "pending")
            tracking_result = tracking_results.get(video_file)
            video_info = {
                "filename": video_file,
                "path": video_path,
                "condition": video_metadata.get("condition"),
                "subject": video_metadata.get("subject"),
                "processed": processed,
                "tracking_status": resolved_status,
                "tracking_result": _tracking_result_summary(tracking_result),
                **basic_metadata,
            }

            if not video_info["condition"] or not video_info["subject"]:
                for pattern in patterns:
                    match = re.search(pattern, video_file, re.IGNORECASE)
                    if match:
                        condition = match.group("condition").lower()
                        subject_num = match.group("number")

                        video_info["condition"] = condition
                        video_info["subject"] = int(subject_num)
                        break

            if video_info["condition"]:
                condition = video_info["condition"]
                if condition not in video_inventory["conditions"]:
                    video_inventory["conditions"][condition] = {"subjects": set(), "videos": []}
                if video_info["subject"]:
                    video_inventory["conditions"][condition]["subjects"].add(int(video_info["subject"]))
                video_inventory["conditions"][condition]["videos"].append(video_file)

                if video_info["subject"]:
                    subject_key = f"{condition}_subject_{video_info['subject']}"
                    if subject_key not in video_inventory["subjects"]:
                        video_inventory["subjects"][subject_key] = {
                            "condition": condition,
                            "number": int(video_info["subject"]),
                            "videos": [],
                        }
                    video_inventory["subjects"][subject_key]["videos"].append(video_file)

            video_inventory["videos"][video_file] = video_info

        for condition in video_inventory["conditions"]:
            video_inventory["conditions"][condition]["subjects"] = sorted(
                list(video_inventory["conditions"][condition]["subjects"])
            )

        status_counts: dict[str, int] = {}
        for info in video_inventory["videos"].values():
            status = str(info.get("tracking_status") or "pending")
            status_counts[status] = status_counts.get(status, 0) + 1
        conditions_lines = "\n".join(
            f"| {cond} | {len(data['subjects'])} | {len(data['videos'])} |"
            for cond, data in sorted(video_inventory["conditions"].items())
        )
        subjects_lines = "\n".join(
            f"| {subj} | {len(data['videos'])} |"
            for subj, data in sorted(video_inventory["subjects"].items())
        )
        status_lines = "\n".join(f"| {status} | {count} |" for status, count in sorted(status_counts.items()))
        technical_lines = "\n".join(
            f"| {video} | {info.get('resolution') or 'unknown'} | "
            f"{_format_float(info.get('fps'), digits=2)} | "
            f"{_format_float(info.get('duration_seconds') or info.get('duration'), digits=2, suffix='s')} | "
            f"{_format_int(info.get('frame_count') or info.get('n_frames'))} |"
            for video, info in sorted(video_inventory["videos"].items())
        )
        unprocessed_lines = "\n".join(
            f"- {video}" for video, info in sorted(video_inventory["videos"].items()) if not info["processed"]
        )

        summary = f"""
# Video Inventory

Found {len(video_files)} videos in '{videos_folder}'

## Conditions ({len(video_inventory["conditions"])})
| Condition | Subjects | Videos |
|---|---:|---:|
{conditions_lines or "| None parsed | 0 | 0 |"}

## Subjects ({len(video_inventory["subjects"])})
| Subject | Videos |
|---|---:|
{subjects_lines or "| None parsed | 0 |"}

## Tracking Status
Processed Videos: {len([v for v in video_files if video_inventory["videos"][v]["processed"]])}/{len(video_files)}

| Status | Videos |
|---|---:|
{status_lines or "| pending | 0 |"}

## Video Technical Metadata
| Video | Resolution | FPS | Duration | Frames |
|---|---:|---:|---:|---:|
{technical_lines or "| None | unknown | unknown | unknown | unknown |"}

## Unprocessed Videos
{unprocessed_lines or "None"}

The video inventory has been saved to the analysis state.
The tracking queue was not changed; tracking tools choose the next target from explicit user intent or current per-video status.
"""

        analysis_data.pop("experiment_data", None)
        analysis_data["video_inventory"] = video_inventory
        video_metadata_state = analysis_data.setdefault("video_metadata", {})
        existing_videos = video_metadata_state.get("videos")
        if not isinstance(existing_videos, dict):
            existing_videos = {}
        merged_videos = dict(existing_videos)
        for video_name, video_info in video_inventory["videos"].items():
            previous = existing_videos.get(video_name)
            merged_videos[video_name] = {
                **(previous if isinstance(previous, dict) else {}),
                **video_info,
            }
        video_metadata_state["videos_folder"] = videos_folder
        video_metadata_state["inventory_video_count"] = len(video_files)
        video_metadata_state["total_videos"] = len(merged_videos)
        video_metadata_state["videos"] = merged_videos
        compact_analysis_data_inplace(analysis_data)

        return Command(
            update={
                "analysis_data": analysis_data,
                "messages": [ToolMessage(content=summary, tool_call_id=tool_call_id, name="video_search")],
            }
        )

    except Exception as e:
        import traceback

        error_message = f"Error in video_search: {str(e)}\n{traceback.format_exc()}"
        return Command(update={"messages": [ToolMessage(content=error_message, tool_call_id=tool_call_id)]})
