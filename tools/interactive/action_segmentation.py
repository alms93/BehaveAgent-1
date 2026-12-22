"""Prepare video for Gemini and convert temporal behavior annotations back to source time."""

import base64
import os
import re
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Annotated, Dict, Optional

import cv2
import numpy as np
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import ToolException, tool
from langchain_core.tools.base import InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from core.artifact_paths import experiment_ltm_dir
from core.codex_runtime import CODEX_RUNTIME, runtime_kind
from core.file_store import atomic_write_json
from core.runtime_inference import create_runtime_llm
from core.video_io import video_capture, video_writer

try:
    from google import generativeai as genai
    from google.generativeai import types as genai_types

    GOOGLE_GENAI_AVAILABLE = True
except ImportError:
    GOOGLE_GENAI_AVAILABLE = False
    print("Warning: google-generativeai library not found. ActionSegmentation tool will not be available.")


def load_example_video(behavior_name: str = "rearing") -> Optional[Dict]:
    """
    Load example video clip for a specific behavior from the examples folder.

    Args:
        behavior_name: Name of the behavior (default: "rearing")

    Returns:
        Dictionary containing video data and metadata, or None if not found
    """
    examples_dir = Path("action_videos/examples")
    if not examples_dir.exists():
        print(f"ActionSegmentation: Examples directory not found: {examples_dir}")
        return None

    video_path = examples_dir / "clip.mp4"

    if not video_path.exists():
        print(f"ActionSegmentation: No example video clip found: {video_path}")
        return None

    print(f"ActionSegmentation: Found example video clip for '{behavior_name}': {video_path.name}")

    try:
        with video_capture(str(video_path)) as cap:
            if not cap.isOpened():
                print(f"ActionSegmentation: Could not open video file: {video_path}")
                return None

            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        return {
            "behavior": behavior_name,
            "video_path": str(video_path),
            "fps": fps,
            "frame_count": frame_count,
            "duration": duration,
            "width": width,
            "height": height,
            "description": f"Example video clip of {behavior_name} behavior ({duration:.2f}s)",
        }

    except Exception as e:
        print(f"ActionSegmentation: Error loading example video {video_path}: {str(e)}")
        return None


def save_gemini_output_to_json(
    raw_output: str,
    video_path: str,
    user_question: str,
    timing_adjustment: float,
    analysis_data: Dict,
    *,
    model_used: str = "gemini-2.5-pro",
    runtime: str = "direct_api",
) -> str:
    """
    Save raw Gemini output as JSON in long_term_memory folder.

    Args:
        raw_output: Raw text output from Gemini
        video_path: Path to the analyzed video
        user_question: User's question about the video
        timing_adjustment: Timing adjustment factor applied
        analysis_data: Current analysis data for context

    Returns:
        str: Path to the saved JSON file
    """
    try:
        long_term_memory_dir = experiment_ltm_dir(analysis_data)
        action_segmentation_dir = long_term_memory_dir / "action_segmentation"
        action_segmentation_dir.mkdir(parents=True, exist_ok=True)

        video_name = Path(video_path).stem
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_filename = f"{video_name}_action_segmentation_{timestamp}.json"
        json_path = action_segmentation_dir / json_filename

        output_data = {
            "metadata": {
                "video_path": video_path,
                "video_name": video_name,
                "user_question": user_question,
                "timestamp": datetime.now().isoformat(),
                "timing_adjustment": timing_adjustment,
                "model_used": model_used,
                "runtime": runtime,
                "tool_version": "1.0",
            },
            "raw_gemini_output": raw_output,
            "analysis_context": {
                "gemini_optimization": analysis_data.get("gemini_optimization", {}),
                "video_metadata": analysis_data.get("video_metadata", {}),
                "analysis_context": analysis_data.get("analysis_context", {}),
            },
            "parsed_segments": parse_gemini_temporal_output(raw_output),
        }

        atomic_write_json(json_path, output_data, ensure_ascii=False, newline=False)

        print(f"ActionSegmentation: Raw Gemini output saved to: {json_path}")
        return str(json_path)

    except Exception as e:
        print(f"ActionSegmentation: Warning - Failed to save raw output to JSON: {str(e)}")
        return ""


def time_str_to_seconds(time_str):
    parts = list(map(float, time_str.replace(",", ".").split(":")))
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    elif len(parts) == 2:
        return parts[0] * 60 + parts[1]
    elif len(parts) == 1:
        return parts[0]
    raise ValueError(f"Invalid time string format: {time_str}")


def parse_gemini_temporal_output(text_output: str, video_duration_seconds: Optional[float] = None):
    """
    Parse the output from Gemini model to extract temporal information.
    Returns a list of dictionaries with start and end times.
    """
    segments = []
    pattern = re.compile(
        r"^((?:\d{1,2}:)?(?:\d{1,2}:)?\d{1,2}(?:[.,]\d+)?)\s*-\s*((?:\d{1,2}:)?(?:\d{1,2}:)?\d{1,2}(?:[.,]\d+)?)\s*:\s*([^\n]+)((?:\n(?!\s*((?:\d{1,2}:)?(?:\d{1,2}:)?\d{1,2}(?:[.,]\d+)?)\s*-)[^\n]*)*)",
        re.MULTILINE,
    )
    for match in pattern.finditer(text_output):
        start_str, end_str, label, description_block = match.groups()
        try:
            start_time = time_str_to_seconds(start_str)
            end_time = time_str_to_seconds(end_str)
        except ValueError as e:
            print(f"Skipping segment due to time parsing error: {e} for label '{label.strip()}'")
            continue

        if video_duration_seconds is not None:
            if start_time >= video_duration_seconds:
                print(
                    f"Skipping segment '{label.strip()}' starting at {start_time:.2f}s (video duration {video_duration_seconds:.2f}s)"
                )
                continue
            if end_time > video_duration_seconds:
                print(
                    f"Clamping end time for segment '{label.strip()}' from {end_time:.2f}s to video duration {video_duration_seconds:.2f}s"
                )
                end_time = video_duration_seconds

        if end_time <= start_time:
            print(
                f"Skipping segment '{label.strip()}' due to end time ({end_time:.2f}s) <= start time ({start_time:.2f}s)"
            )
            continue

        segments.append(
            {
                "start": start_time,
                "end": end_time,
                "label": label.strip(),
                "description": description_block.strip(),
            }
        )
    if not segments and text_output:
        print("Warning: Regex parsing failed to find any segments in the model output.")
    return segments


def preprocess_video_for_gemini(video_path: str, optimization_config: Dict) -> Dict:
    """Resample a video for action localization and return its time conversion.

    Every source frame is retained. A slower frame rate expands the timeline
    for the model, so predicted timestamps must be scaled back to source time.
    """
    if not optimization_config.get("enabled", False):
        return {
            "processed_video_path": video_path,
            "original_fps": None,
            "slowdown_factor": 1.0,
            "resolution_scale": 1.0,
            "timing_adjustment": 1.0,
        }

    action_video_dir = Path("action_videos")
    action_video_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = action_video_dir / f"{Path(video_path).stem}_gemini_optimized_{timestamp}.mp4"

    with video_capture(video_path) as cap:
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        resolution_scale = optimization_config.get("resolution_scale", 2)
        target_fps = optimization_config.get("target_fps", 1)
        if min(original_fps, resolution_scale, target_fps) <= 0:
            raise ValueError("Video frame rates and resolution scale must be positive.")
        new_width = int(original_width // resolution_scale)
        new_height = int(original_height // resolution_scale)
        slowdown_factor = original_fps / target_fps
        frame_count = 0
        with video_writer(str(output_path), target_fps, (new_width, new_height)) as write_frame:
            print(f"Preprocessing video: {video_path}")
            print(f"Original: {original_width}x{original_height} @ {original_fps} FPS")
            print(f"Processed: {new_width}x{new_height} @ {target_fps} FPS")
            print(f"Slowdown factor: {slowdown_factor:.2f}x")
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                write_frame(cv2.resize(frame, (new_width, new_height)))
                frame_count += 1
                if frame_count % 100 == 0:
                    print(f"Processed {frame_count}/{total_frames} frames")

    if not frame_count:
        raise ValueError(f"No frames could be read from {video_path}")
    print(f"Video preprocessing complete: {output_path}")
    return {
        "processed_video_path": str(output_path),
        "original_fps": original_fps,
        "slowdown_factor": slowdown_factor,
        "resolution_scale": resolution_scale,
        "timing_adjustment": 1.0 / slowdown_factor,
    }


def adjust_gemini_timestamps(gemini_output: str, timing_adjustment: float) -> str:
    """
    Adjust timestamps from Gemini output based on video slowdown.

    Args:
        gemini_output: String containing Gemini's analysis with timestamps
        timing_adjustment: Factor to multiply timestamps by

    Returns:
        str: Adjusted output with corrected timestamps
    """
    if timing_adjustment == 1.0:
        return gemini_output

    timestamp_pattern = r"(\d{1,2}):(\d{2})"

    def adjust_timestamp(match):
        minutes = int(match.group(1))
        seconds = int(match.group(2))

        total_seconds = minutes * 60 + seconds

        adjusted_seconds = total_seconds * timing_adjustment

        if adjusted_seconds < 1.0:
            return f"00:00 (≈{adjusted_seconds:.3f}s)"

        adjusted_minutes = int(adjusted_seconds // 60)
        adjusted_seconds_remainder = adjusted_seconds % 60

        return f"{adjusted_minutes:02d}:{adjusted_seconds_remainder:06.3f}"

    adjusted_output = re.sub(timestamp_pattern, adjust_timestamp, gemini_output)

    adjustment_note = f"\n\n**Note**: Timestamps have been adjusted by a factor of {timing_adjustment:.2f}x to account for video slowdown processing."
    adjusted_output += adjustment_note

    return adjusted_output


def _codex_action_montages(
    video_path: str,
    analysis_data: Dict,
    *,
    max_frames: int = 96,
    frames_per_sheet: int = 12,
) -> tuple[list[str], float, float]:
    """Create timestamp-labelled contact sheets for subscription vision."""
    with video_capture(video_path) as cap:
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or frame_count <= 0:
            raise ValueError("Video metadata is incomplete; cannot sample timestamps.")
        duration = frame_count / fps
        sample_count = min(max_frames, max(12, int(np.ceil(duration)) + 1))
        indices = np.linspace(0, max(0, frame_count - 1), sample_count, dtype=int)
        sample_interval = duration / max(1, sample_count - 1)
        output_dir = experiment_ltm_dir(analysis_data) / "action_segmentation" / "codex_contact_sheets"
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_name = Path(video_path).stem
        cells: list[np.ndarray] = []
        sheets: list[str] = []
        cell_width, cell_height = 360, 300

        def save_sheet(sheet_index: int) -> None:
            if not cells:
                return
            blank = np.full(
                (cell_height, cell_width, 3),
                255,
                dtype=np.uint8,
            )
            padded = list(cells)
            while len(padded) < frames_per_sheet:
                padded.append(blank.copy())
            rows = [np.hstack(padded[row : row + 4]) for row in range(0, frames_per_sheet, 4)]
            sheet = np.vstack(rows)
            path = output_dir / (f"{video_name}_{stamp}_sheet_{sheet_index:02d}.jpg")
            if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                raise OSError(f"Could not save contact sheet {path}")
            sheets.append(str(path))
            cells.clear()

        sheet_index = 1
        for frame_index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = cap.read()
            if not ok:
                continue
            scale = min(
                cell_width / max(1, frame.shape[1]),
                (cell_height - 36) / max(1, frame.shape[0]),
            )
            resized = cv2.resize(
                frame,
                (
                    max(1, int(round(frame.shape[1] * scale))),
                    max(1, int(round(frame.shape[0] * scale))),
                ),
            )
            cell = np.full((cell_height, cell_width, 3), 255, dtype=np.uint8)
            x = (cell_width - resized.shape[1]) // 2
            y = 34 + (cell_height - 34 - resized.shape[0]) // 2
            cell[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
            timestamp = int(frame_index) / fps
            cv2.putText(
                cell,
                f"t={timestamp:.2f}s  frame={int(frame_index)}",
                (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            cells.append(cell)
            if len(cells) == frames_per_sheet:
                save_sheet(sheet_index)
                sheet_index += 1
        save_sheet(sheet_index)
    if not sheets:
        raise ValueError("No video frames could be sampled.")
    return sheets, duration, sample_interval


def _run_codex_action_segmentation(
    video_path: str,
    user_question: str,
    analysis_data: Dict,
) -> tuple[str, str]:
    sheets, duration, sample_interval = _codex_action_montages(
        video_path,
        analysis_data,
    )
    prompt = (
        "Analyze these timestamp-labelled contact sheets in chronological order "
        f"for this behavioral-video question:\n\n{user_question}\n\n"
        f"Video duration: {duration:.2f}s. Approximate sampling interval: "
        f"{sample_interval:.2f}s.\n\n"
        "Report visible bouts as `MM:SS.sss - MM:SS.sss: label` followed by a "
        "short visual justification. Do not claim timing precision finer than "
        "the sampling interval and do not invent behavior between sampled frames. "
        "If the sampling cannot establish the requested behavior, say so plainly."
    )
    content: list[dict] = [{"type": "text", "text": prompt}]
    for sheet in sheets:
        with open(sheet, "rb") as image_file:
            encoded = base64.b64encode(image_file.read()).decode("ascii")
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
            }
        )
    llm = create_runtime_llm(
        analysis_data.get("model_option"),
        analysis_data=analysis_data,
        temperature=0.1,
    )
    response = llm.invoke([HumanMessage(content=content)])
    text = str(getattr(response, "content", "") or "").strip()
    if not text:
        raise ValueError("Codex returned no action-segmentation result.")
    saved = save_gemini_output_to_json(
        text,
        video_path,
        user_question,
        1.0,
        analysis_data,
        model_used=str(analysis_data.get("_settings", {}).get("codex/model") or "Codex default"),
        runtime=CODEX_RUNTIME,
    )
    return text, saved


@tool
def action_segmentation(
    state: Annotated[Dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    user_question: str,
    video_file_path: Optional[str] = None,
) -> Command:
    """Analyze a video to detect when specific behaviors occur and their duration.

    Uses a VLM to temporally segment behaviors. Good for questions like:
    - "When does the mouse groom?"
    - "How long does the animal spend in the corner?"
    - "What are the start/end times of rearing bouts?"

    Args:
        user_question: The question about behavior timing to answer.
        video_file_path: Path to the video. If omitted, uses the current video in state.
    Returns:
        Command: State update with the model's textual response.
    """
    final_video_path = video_file_path
    analysis_data = state.get("analysis_data", {})
    if not final_video_path:
        final_video_path = analysis_data.get("video_path")

    if not final_video_path or not os.path.exists(final_video_path):
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"Error: Video path '{final_video_path}' not found or not specified.",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    if runtime_kind(analysis_data.get("_settings", {})) == CODEX_RUNTIME:
        try:
            text, saved = _run_codex_action_segmentation(
                final_video_path,
                user_question,
                analysis_data,
            )
            content = (
                f"Results for video: {os.path.basename(final_video_path)}\n\n"
                f"{text}\n\n"
                f"Sampling-limited Codex result saved to: `{saved}`"
            )
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=content,
                            tool_call_id=tool_call_id,
                            name="action_segmentation",
                        )
                    ]
                }
            )
        except Exception as exc:
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=f"Error during Codex action segmentation: {exc}",
                            tool_call_id=tool_call_id,
                            name="action_segmentation",
                            status="error",
                        )
                    ]
                }
            )

    if not GOOGLE_GENAI_AVAILABLE:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content="Error: google-generativeai library is not installed. This tool is unavailable.",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    google_api_key = os.environ.get("GOOGLE_API_KEY")
    if not google_api_key:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content="Error: GOOGLE_API_KEY not found in environment variables.",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    try:
        genai.configure(api_key=google_api_key)
    except Exception as e:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"Error configuring Google GenAI with API key: {str(e)}",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    print(f"ActionSegmentation: Processing video '{final_video_path}' for question: '{user_question}'")
    video_file_for_api = None
    final_text_response = "Action segmentation could not be completed."

    try:
        gemini_optimization = analysis_data.get("gemini_optimization", {})
        video_to_upload = final_video_path
        timing_adjustment = 1.0

        gemini_cache = analysis_data.get("gemini_video_cache", {})
        cache_key = f"{video_to_upload}_{gemini_optimization.get('enabled', False)}_{gemini_optimization.get('resolution_scale', 1)}_{gemini_optimization.get('target_fps', 1)}"

        cached_video_info = gemini_cache.get(cache_key)

        if gemini_optimization.get("enabled", False):
            if cached_video_info and os.path.exists(cached_video_info.get("processed_video_path", "")):
                print("ActionSegmentation: Using cached processed video...")
                video_to_upload = cached_video_info["processed_video_path"]
                timing_adjustment = cached_video_info["timing_adjustment"]
                print(f"ActionSegmentation: Using cached optimized video: {video_to_upload}")
                print(f"ActionSegmentation: Cached timing adjustment factor: {timing_adjustment}")
            else:
                print("ActionSegmentation: Applying Gemini video optimization...")

                preprocessing_result = preprocess_video_for_gemini(final_video_path, gemini_optimization)

                video_to_upload = preprocessing_result["processed_video_path"]
                timing_adjustment = preprocessing_result["timing_adjustment"]

                gemini_cache[cache_key] = {
                    "processed_video_path": video_to_upload,
                    "timing_adjustment": timing_adjustment,
                    "original_video_path": final_video_path,
                    "optimization_settings": gemini_optimization.copy(),
                    "cached_at": datetime.now().isoformat(),
                }
                analysis_data["gemini_video_cache"] = gemini_cache

                print(f"ActionSegmentation: Using optimized video: {video_to_upload}")
                print(f"ActionSegmentation: Timing adjustment factor: {timing_adjustment}")
                print("ActionSegmentation: Cached video info for future use")

        display_name_for_upload = f"ActionSeg User Video - {os.path.basename(video_to_upload)}"

        gemini_file_cache = analysis_data.get("gemini_file_cache", {})
        file_cache_key = (
            f"{video_to_upload}_{os.path.getmtime(video_to_upload) if os.path.exists(video_to_upload) else 0}"
        )

        cached_file_info = gemini_file_cache.get(file_cache_key)

        if cached_file_info and cached_file_info.get("file_uri"):
            print("ActionSegmentation: Using cached Gemini file URI...")
            try:
                video_file_for_api = genai.get_file(name=cached_file_info["file_name"])
                print(
                    f"ActionSegmentation: Retrieved cached file. File ID: {video_file_for_api.name}, URI: {video_file_for_api.uri}"
                )
            except Exception as e:
                print(f"ActionSegmentation: Failed to retrieve cached file, will re-upload. Error: {e}")
                cached_file_info = None

        if not cached_file_info or not cached_file_info.get("file_uri"):
            print(f"ActionSegmentation: Uploading file {video_to_upload} to Google GenAI...")
            video_file_for_api = genai.upload_file(path=video_to_upload, display_name=display_name_for_upload)
            print(
                f"ActionSegmentation: File uploaded. File ID: {video_file_for_api.name}, URI: {video_file_for_api.uri}"
            )

            gemini_file_cache[file_cache_key] = {
                "file_name": video_file_for_api.name,
                "file_uri": video_file_for_api.uri,
                "video_path": video_to_upload,
                "cached_at": datetime.now().isoformat(),
            }
            analysis_data["gemini_file_cache"] = gemini_file_cache
            print("ActionSegmentation: Cached file info for future use")

        processing_start_time = time.time()
        while video_file_for_api.state.name == "PROCESSING":
            if time.time() - processing_start_time > 300:
                raise ToolException("Timeout: Video processing by Google GenAI took too long.")
            print("ActionSegmentation: Waiting for file to be processed...")
            time.sleep(10)
            video_file_for_api = genai.get_file(name=video_file_for_api.name)

        if video_file_for_api.state.name == "FAILED":
            error_message = (
                f"ActionSegmentation: Video file processing failed by Google. URI: {video_file_for_api.uri}"
            )
            print(error_message)
            return Command(
                update={"messages": [ToolMessage(content=error_message, tool_call_id=tool_call_id)]}
            )

        print(
            f"ActionSegmentation: File is active. State: {video_file_for_api.state.name}. URI: {video_file_for_api.uri}"
        )

        model_name_str = "gemini-2.5-pro"
        model_instance = genai.GenerativeModel(model_name_str)

        example_video = None
        if "rearing" in user_question.lower():
            example_video = load_example_video(behavior_name="rearing")
            if example_video:
                print(
                    f"ActionSegmentation: Including example video clip for rearing behavior: {example_video['description']}"
                )
            else:
                print("ActionSegmentation: No example video clip found for rearing behavior")

        if example_video:
            final_user_question_for_model = f"""
{user_question}

I have provided an example video clip showing what this behavior looks like ({example_video["duration"]:.2f} seconds). Please use this example as reference to identify similar instances of this behavior in the main video and provide accurate timestamps.
"""
        else:
            final_user_question_for_model = f"{user_question}"

        print(f"ActionSegmentation: Final question for model: {final_user_question_for_model}")

        contents = [video_file_for_api]

        if example_video:
            try:
                example_video_path = example_video["video_path"]
                example_display_name = (
                    f"Example {example_video['behavior']} behavior - {os.path.basename(example_video_path)}"
                )

                print(f"ActionSegmentation: Uploading example video to Gemini: {example_video_path}")
                example_video_file = genai.upload_file(
                    path=example_video_path, display_name=example_display_name
                )

                processing_start_time = time.time()
                while example_video_file.state.name == "PROCESSING":
                    if time.time() - processing_start_time > 120:
                        print(
                            "ActionSegmentation: Warning - Example video processing timeout, continuing without it"
                        )
                        break
                    print("ActionSegmentation: Waiting for example video to be processed...")
                    time.sleep(5)
                    example_video_file = genai.get_file(name=example_video_file.name)

                if example_video_file.state.name == "ACTIVE":
                    contents.append(example_video_file)
                    print(f"ActionSegmentation: Added example video: {example_video_path}")
                else:
                    print("ActionSegmentation: Example video processing failed, continuing without it")

            except Exception as e:
                print(f"ActionSegmentation: Error adding example video: {str(e)}")

        contents.append(final_user_question_for_model)

        generation_config = genai_types.GenerationConfig(response_mime_type="text/plain", temperature=0.3)

        print(f"ActionSegmentation: Calling Gemini model '{model_name_str}'...")
        response = model_instance.generate_content(
            contents=contents, generation_config=generation_config, stream=True
        )

        full_response_text_list = []
        try:
            for chunk in response:
                if hasattr(chunk, "text") and chunk.text:
                    full_response_text_list.append(chunk.text)
                elif hasattr(chunk, "candidates") and chunk.candidates:
                    candidate = chunk.candidates[0]
                    if hasattr(candidate, "finish_reason") and candidate.finish_reason:
                        if candidate.finish_reason == 1:
                            continue
                        elif candidate.finish_reason == 2:
                            print("ActionSegmentation: Warning - Response truncated due to max tokens")
                            continue
                        elif candidate.finish_reason == 3:
                            return Command(
                                update={
                                    "messages": [
                                        ToolMessage(
                                            content="Error: Response blocked by safety filters. The video content or question may have triggered content policy restrictions. Please try rephrasing your question or using a different video.",
                                            tool_call_id=tool_call_id,
                                        )
                                    ]
                                }
                            )
                        elif candidate.finish_reason == 4:
                            return Command(
                                update={
                                    "messages": [
                                        ToolMessage(
                                            content="Error: Response blocked due to recitation concerns. Please try rephrasing your question.",
                                            tool_call_id=tool_call_id,
                                        )
                                    ]
                                }
                            )
                        else:
                            print(
                                f"ActionSegmentation: Warning - Unexpected finish_reason: {candidate.finish_reason}"
                            )
        except Exception as chunk_error:
            print(f"ActionSegmentation: Error processing response chunks: {chunk_error}")
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=f"Error processing model response: {str(chunk_error)}",
                            tool_call_id=tool_call_id,
                        )
                    ]
                }
            )

        if not full_response_text_list:
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content="Error: The model did not provide any text response. This may be due to content policy restrictions or the video content not being suitable for analysis. Please try with a different video or rephrase your question.",
                            tool_call_id=tool_call_id,
                        )
                    ]
                }
            )

        final_text_response = "".join(full_response_text_list)
        print("ActionSegmentation: Model response received:")
        print("=" * 80)
        print(final_text_response)
        print("=" * 80)

        raw_output_for_json = final_text_response
        json_path = save_gemini_output_to_json(
            raw_output_for_json, final_video_path, user_question, timing_adjustment, analysis_data
        )

        if example_video:
            analysis_data["example_video_used"] = {
                "behavior": "rearing",
                "video_path": example_video["video_path"],
                "duration": example_video["duration"],
                "fps": example_video["fps"],
                "frame_count": example_video["frame_count"],
                "timestamp": datetime.now().isoformat(),
            }

        if timing_adjustment != 1.0:
            print(f"ActionSegmentation: Adjusting timestamps with factor {timing_adjustment}")
            final_text_response = adjust_gemini_timestamps(final_text_response, timing_adjustment)

        response_content = f"Results for video: {os.path.basename(final_video_path)}\n\n{final_text_response}"

        if json_path:
            response_content += f"\n\n📁 Raw Gemini output saved to: `{json_path}`"

        return Command(
            update={"messages": [ToolMessage(content=response_content, tool_call_id=tool_call_id)]}
        )

    except Exception as e:
        error_details = traceback.format_exc()
        error_message = (
            f"Error during action segmentation: {str(e)}\n\nTechnical details:\n```\n{error_details}\n```"
        )
        print(f"ActionSegmentation: {error_message}")
        return Command(update={"messages": [ToolMessage(content=error_message, tool_call_id=tool_call_id)]})
    finally:
        if video_file_for_api and video_file_for_api.name:
            gemini_file_cache = analysis_data.get("gemini_file_cache", {})
            is_cached = any(
                cache_info.get("file_name") == video_file_for_api.name
                for cache_info in gemini_file_cache.values()
            )

            if not is_cached:
                try:
                    print(
                        f"ActionSegmentation: Cleaning up - deleting uploaded file {video_file_for_api.name}."
                    )
                    genai.delete_file(name=video_file_for_api.name)
                except Exception as e_delete:
                    print(
                        f"ActionSegmentation: Warning - Could not delete uploaded file {video_file_for_api.name} during cleanup. Error: {e_delete}"
                    )
            else:
                print(f"ActionSegmentation: Keeping cached file {video_file_for_api.name} for future use.")

        if "example_video_file" in locals() and example_video_file and example_video_file.name:
            try:
                print(
                    f"ActionSegmentation: Cleaning up - deleting example video file {example_video_file.name}."
                )
                genai.delete_file(name=example_video_file.name)
            except Exception as e_delete:
                print(
                    f"ActionSegmentation: Warning - Could not delete example video file {example_video_file.name} during cleanup. Error: {e_delete}"
                )
