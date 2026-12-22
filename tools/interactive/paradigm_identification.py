"""Identify the experimental paradigm from sampled video frames and metadata."""

import base64
import json
import os
import time
from datetime import datetime
from io import BytesIO
from typing import Annotated, Dict

import cv2
import numpy as np
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import ToolException, tool
from langchain_core.tools.base import InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from PIL import Image

from core.analysis_sdk import AnalysisSDK
from core.artifact_paths import experiment_ltm_dir
from core.codex_runtime import CODEX_RUNTIME, runtime_kind
from core.file_store import atomic_write_json
from core.llm import GOOGLE_MODEL, _detect_provider, create_llm, resolve_model_name
from core.message_utils import PARADIGM_CARD_PREFIX, extract_json_object
from core.paradigm_state import (
    compact_paradigm_context_inplace,
    compact_paradigm_identity,
    compact_paradigm_state,
    unparsed_paradigm_state,
)
from core.runtime_inference import create_runtime_llm
from core.video_io import video_capture

try:
    from google import generativeai as genai

    GOOGLE_GENAI_AVAILABLE = True
except ImportError:
    GOOGLE_GENAI_AVAILABLE = False

PARADIGM_FAMILIES = {
    "open_field": "exploration",
    "novel_object_recognition": "learning_memory",
    "novel_object": "learning_memory",
    "elevated_plus_maze": "anxiety",
    "elevated_zero_maze": "anxiety",
    "light_dark_box": "anxiety",
    "social_interaction": "social",
    "social_preference": "social",
    "resident_intruder": "social",
    "three_chamber": "social",
    "fear_conditioning": "learning_memory",
    "contextual_fear": "learning_memory",
    "cued_fear": "learning_memory",
    "home_cage": "home_cage",
    "home_cage_social": "home_cage",
    "morris_water_maze": "learning_memory",
    "barnes_maze": "learning_memory",
    "t_maze": "learning_memory",
    "y_maze": "learning_memory",
    "lever_pressing": "sensorimotor",
    "operant_conditioning": "sensorimotor",
    "rotarod": "sensorimotor",
    "beam_walk": "sensorimotor",
    "forced_swim": "anxiety",
    "tail_suspension": "anxiety",
    "grooming": "home_cage",
    "sleep": "home_cage",
    "circling": "sensorimotor",
    "seizure": "other_scientific_assay",
}

SYSTEM_PROMPT = """\
You are a neuroscience and behavior expert. Analyze the provided behavioral experiment media and respond with a single JSON object (no markdown fences). The JSON must have these keys:
{
  "paradigm_label": "<snake_case paradigm name at the specificity of 'elevated_plus_maze' or 'morris_water_maze'. Use the standard neuroscience name if you recognize the paradigm. If you do not recognize it, generate a descriptive label from what you observe — prioritize the primary behavior and apparatus over the species (e.g. 'consummatory_licking_assay', 'delayed_alternation_maze'). Avoid generic labels like 'home_cage' or 'other_scientific_assay' unless no structured task or apparatus is visible at all.>",
  "paradigm_family": "<one of: exploration, anxiety, social, learning_memory, sensorimotor, feeding_consummatory, home_cage, other_scientific_assay>",
  "paradigm_familiar": <true if this is a paradigm you recognize from neuroscience training knowledge, false if you are generating a label from observation>,
  "paradigm_description": "<1-2 sentence plain-English description of the experiment>",
  "classification_evidence": "<1-2 sentences explaining why this paradigm was chosen>",
  "competing_hypotheses": [
    {"label": "<paradigm_name>", "confidence_pct": <integer 0-100>, "evidence_for": "<short reason>", "evidence_against": "<short reason or null>"}
  ],
  "overall_confidence": "<HIGH | MEDIUM | LOW>",
  "what_would_change": "<brief note on what visual cue would shift classification, e.g. 'presence of objects → NOR'>",
  "species": "<mouse, rat, drosophila, zebrafish, primate, human, or other — if other, be specific (e.g. c_elegans, pig, chicken). Use the most specific label that matches what you see in the video.>",
  "num_subjects": <integer>,
  "camera_angle": "<top_view | side_view | oblique | front_view>",
  "camera_distance_scale": <integer 1-7, 1=close-up 7=very distant>,
  "arena_description": "<brief description of the arena/environment>",
  "key_behaviors": ["<behavior1>", "<behavior2>", ...],
  "behavioral_goals": ["<metric/goal1>", "<metric/goal2>", ...],
  "suggested_features": [
    {"name": "<keypoint_name>", "description": "<what it is>", "visible": true, "rationale": "<why track it>"}
  ],
  "not_trackable_features": [
    {"name": "<keypoint_name>", "description": "<what it is>", "visible": false, "rationale": "<why not trackable>"}
  ],
  "overall_rationale": "<why these features and goals matter for this paradigm>"
}
IMPORTANT:
- "paradigm_familiar" must be JSON boolean true or false (not a string).
- "competing_hypotheses" MUST contain 3-5 paradigm candidates ranked by confidence, even when the top hypothesis is very confident. Always show alternatives with evidence for and against.
- Confidence percentages across all hypotheses should sum to ~100%.
- Only include features with "visible": true in suggested_features; put the rest in not_trackable_features."""


def _extract_frames_from_video(video_path: str, n_frames: int = 5) -> list[np.ndarray]:
    """Extract n evenly spaced frames from a video (start, early-mid, mid, late-mid, end)."""
    with video_capture(video_path) as cap:
        if not cap.isOpened():
            raise ToolException(f"Cannot open video: {video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 1:
            raise ToolException(f"Video has no frames: {video_path}")
        indices = np.linspace(0, total - 1, n_frames, dtype=int)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret:
                frames.append(frame)
    if not frames:
        raise ToolException(f"Could not read any frames from: {video_path}")
    return frames


def _encode_frame_b64(frame: np.ndarray, fmt: str = "jpeg") -> str:
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    buf = BytesIO()
    img.save(buf, format=fmt.upper(), quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def _get_video_metadata(video_path: str) -> dict:
    with video_capture(video_path) as cap:
        meta = {}
        if cap.isOpened():
            meta["fps"] = cap.get(cv2.CAP_PROP_FPS)
            meta["frame_count"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            meta["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            meta["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if meta["fps"] > 0:
                meta["duration_sec"] = meta["frame_count"] / meta["fps"]
    return meta


def _call_gemini_with_video(video_path: str, model_name: str) -> str:
    """Upload full video to Gemini and get paradigm analysis."""
    google_api_key = os.environ.get("GOOGLE_API_KEY")
    if not google_api_key:
        raise ToolException("GOOGLE_API_KEY not set.")
    genai.configure(api_key=google_api_key)
    model = genai.GenerativeModel(model_name)
    video_file = genai.upload_file(path=video_path, display_name=f"ParadigmID-{os.path.basename(video_path)}")
    waited = 0
    while video_file.state.name == "PROCESSING":
        if waited > 120:
            raise ToolException("Timeout: Gemini video processing exceeded 120s.")
        time.sleep(5)
        waited += 5
        video_file = genai.get_file(name=video_file.name)
    if video_file.state.name != "ACTIVE":
        raise ToolException(f"Gemini file upload failed. State: {video_file.state.name}")
    try:
        response = model.generate_content(contents=[video_file, SYSTEM_PROMPT], stream=True)
        result = "".join([chunk.text for chunk in response if chunk.text])
    finally:
        try:
            genai.delete_file(name=video_file.name)
        except Exception:
            pass
    return result


def _frame_message(frames: list[np.ndarray]) -> HumanMessage:
    content_parts = [
        {
            "type": "text",
            "text": f"I'm showing you {len(frames)} evenly spaced frames from a behavioral experiment video (first frame to last frame). Analyze them.\n\n{SYSTEM_PROMPT}",
        }
    ]
    for frame in frames:
        b64 = _encode_frame_b64(frame)
        content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    return HumanMessage(content=content_parts)


def _call_llm_with_frames(frames: list[np.ndarray], model_name: str) -> str:
    """Send extracted frames as images to any LangChain-supported LLM."""
    llm = create_llm(model_name, temperature=0)
    response = llm.invoke([_frame_message(frames)])
    return response.content


def _call_codex_with_frames(
    frames: list[np.ndarray],
    model_name: str,
    analysis_data: dict,
) -> str:
    llm = create_runtime_llm(
        model_name,
        analysis_data=analysis_data,
        temperature=0,
    )
    response = llm.invoke([_frame_message(frames)])
    return response.content


def _parse_paradigm_json(raw: str) -> dict | None:
    """Extract the JSON object from the LLM response."""
    return extract_json_object(raw)


def _ensure_paradigm_family(parsed: dict) -> dict:
    """Fill in paradigm_family from lookup if missing or generic."""
    label = parsed.get("paradigm_label", "")
    family = parsed.get("paradigm_family", "")
    if not family or family == "other_scientific_assay":
        looked_up = PARADIGM_FAMILIES.get(label)
        if looked_up:
            parsed["paradigm_family"] = looked_up
    return parsed


def _save_to_experiment(analysis_data: dict, video_path: str, parsed: dict, raw_summary: str) -> str:
    """Save paradigm results to the experiment's long_term_memory folder."""
    paradigm_dir = os.path.join(str(experiment_ltm_dir(analysis_data)), "paradigm")
    os.makedirs(paradigm_dir, exist_ok=True)

    video_stem = os.path.splitext(os.path.basename(video_path))[0] if video_path else "unknown"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(paradigm_dir, f"{video_stem}_{timestamp}_paradigm.json")

    payload = {
        "video_path": video_path,
        "timestamp": timestamp,
        "parsed": parsed,
        "raw_summary": raw_summary,
    }
    atomic_write_json(out_path, payload, newline=False)
    return out_path


def _confidence_bar(pct: int, width: int = 10) -> str:
    filled = round(pct / 100 * width)
    return "\u2588" * filled + "\u2591" * (width - filled)


def _format_reply(parsed: dict, save_path: str) -> str:
    """Format a readable markdown reply from the parsed paradigm JSON."""
    lines = ["# Experimental Paradigm Identification\n"]

    # Classification
    label = parsed.get("paradigm_label", "unknown")
    family = parsed.get("paradigm_family", "unknown")
    desc = parsed.get("paradigm_description", "")
    evidence = parsed.get("classification_evidence", "")

    familiar = parsed.get("paradigm_familiar")
    fam_note = ""
    if familiar is True:
        fam_note = " (recognized standard paradigm)"
    elif familiar is False:
        fam_note = " (observation-based label)"
    lines.append(f"**Paradigm:** `{label}` ({family}){fam_note}")
    if desc:
        lines.append(f"> {desc}")
    if evidence:
        lines.append(f"\n**Why this classification:** {evidence}")

    # Competing hypotheses
    hypotheses = parsed.get("competing_hypotheses", [])
    if hypotheses:
        lines.append("\n## Competing Hypotheses\n")
        lines.append("```")
        for i, h in enumerate(hypotheses):
            lbl = h.get("label", "?")
            pct = h.get("confidence_pct", 0)
            bar = _confidence_bar(pct)
            ev_for = h.get("evidence_for", "")
            ev_against = h.get("evidence_against")
            prefix = "\u251c\u2500\u2500" if i < len(hypotheses) - 1 else "\u2514\u2500\u2500"
            reason = ev_for
            if ev_against:
                reason += f"; ruled out: {ev_against}"
            lines.append(f"{prefix} {lbl:<24s} {bar}  {pct:3d}%  \u2014 {reason}")
        lines.append("```")

        confidence = parsed.get("overall_confidence", "")
        change = parsed.get("what_would_change", "")
        if confidence:
            lines.append(f"\n**Overall confidence:** {confidence}")
        if change:
            lines.append(f"**What would change this:** {change}")

    # Scene
    lines.append("\n## Scene\n")
    lines.append("| | |")
    lines.append("|---|---|")
    lines.append(f"| **Species** | {parsed.get('species', '?')} |")
    lines.append(f"| **Subjects** | {parsed.get('num_subjects', '?')} |")
    lines.append(
        f"| **Camera** | {parsed.get('camera_angle', '?')} (distance {parsed.get('camera_distance_scale', '?')}/7) |"
    )
    arena = parsed.get("arena_description")
    if arena:
        lines.append(f"| **Arena** | {arena} |")
    behaviors = parsed.get("key_behaviors", [])
    if behaviors:
        lines.append(f"| **Key behaviors** | {', '.join(behaviors)} |")

    # Behavioral goals
    goals = parsed.get("behavioral_goals", [])
    if goals:
        lines.append("\n## Behavioral Goals\n")
        for g in goals:
            lines.append(f"- {g}")

    # Tracking features
    features = parsed.get("suggested_features", [])
    if features:
        lines.append("\n## Suggested Tracking Features\n")
        lines.append("| Keypoint | Description | Rationale |")
        lines.append("|----------|-------------|-----------|")
        for f in features:
            lines.append(f"| `{f.get('name', '')}` | {f.get('description', '')} | {f.get('rationale', '')} |")

    not_trackable = parsed.get("not_trackable_features", [])
    if not_trackable:
        lines.append("\n## Not Trackable from Current View\n")
        for f in not_trackable:
            lines.append(f"- ~~{f.get('name', '')}~~ — {f.get('rationale', '')}")

    # Rationale
    rationale = parsed.get("overall_rationale")
    if rationale:
        lines.append(f"\n## Rationale\n\n{rationale}")

    lines.append(f"\n---\n*Saved to: `{save_path}`*")
    lines.append(
        "\n[DISPLAY NOTE: Show this entire report to the user as-is. Do not summarize or paraphrase.]"
    )
    return "\n".join(lines)


def _paradigm_card_payload(parsed: dict, save_path: str, video_path: str | None) -> dict:
    return {
        "type": "paradigm_identification_card",
        "video_name": os.path.basename(video_path) if video_path else "",
        "label": parsed.get("paradigm_label", "unknown"),
        "family": parsed.get("paradigm_family", "unknown"),
        "familiar": parsed.get("paradigm_familiar"),
        "description": parsed.get("paradigm_description", ""),
        "evidence": parsed.get("classification_evidence", ""),
        "hypotheses": parsed.get("competing_hypotheses", []) or [],
        "confidence": parsed.get("overall_confidence", ""),
        "what_would_change": parsed.get("what_would_change", ""),
        "scene": {
            "species": parsed.get("species", "?"),
            "subjects": parsed.get("num_subjects", "?"),
            "camera": parsed.get("camera_angle", "?"),
            "camera_distance_scale": parsed.get("camera_distance_scale", "?"),
            "arena": parsed.get("arena_description", ""),
            "behaviors": parsed.get("key_behaviors", []) or [],
        },
        "behavioral_goals": parsed.get("behavioral_goals", []) or [],
        "suggested_features": parsed.get("suggested_features", []) or [],
        "not_trackable_features": parsed.get("not_trackable_features", []) or [],
        "rationale": parsed.get("overall_rationale", ""),
        "saved_path": save_path,
    }


def _scene_payload(parsed: dict, video_path: str | None, save_path: str | None = None) -> dict:
    scene = {
        "species": parsed.get("species"),
        "num_subjects": parsed.get("num_subjects"),
        "camera_angle": parsed.get("camera_angle"),
        "camera_distance_scale": parsed.get("camera_distance_scale"),
        "arena_description": parsed.get("arena_description"),
        "paradigm_label": parsed.get("paradigm_label"),
        "paradigm_family": parsed.get("paradigm_family"),
        "overall_confidence": parsed.get("overall_confidence"),
        "source_tool": "paradigm_identification",
        "source_video": video_path,
        "source_video_name": os.path.basename(video_path) if video_path else None,
        "saved_path": save_path,
    }
    return {key: value for key, value in scene.items() if value not in (None, "", [])}


def _with_paradigm_card_payload(reply: str, payload: dict) -> str:
    return PARADIGM_CARD_PREFIX + " " + json.dumps(payload, separators=(",", ":"), default=str) + "\n" + reply


def _paradigm_tool_message(tool_call_id: str, content: str, *, status: str = "success") -> ToolMessage:
    return ToolMessage(
        content=content,
        tool_call_id=tool_call_id,
        name="paradigm_identification",
        status=status,
    )


@tool
def paradigm_identification(
    state: Annotated[Dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    video_path: str | None = None,
) -> Command:
    """Identify the experimental paradigm by visually inspecting the active video.

    Call this WITHOUT video_path — it uses the active video from state; pass
    video_path only to analyze a different video.

    Returns structured paradigm identification (paradigm label, family, suggested
    tracking features, behavioral goals, and camera metadata) and saves it to the
    experiment's long_term_memory/paradigm/ folder.

    Args:
        video_path: Optional. A specific video file; omit to use the active video.
    """
    analysis_data = state.get("analysis_data", {})

    requested_video = video_path
    try:
        video_path = AnalysisSDK(analysis_data).resolve_video_path(video_path)
    except (FileNotFoundError, ValueError) as exc:
        return Command(
            update={
                "messages": [
                    _paradigm_tool_message(
                        tool_call_id,
                        f"Error: Could not resolve video reference {requested_video!r}: {exc}",
                        status="error",
                    )
                ]
            }
        )

    model_name = resolve_model_name(analysis_data.get("model_option"))
    provider = _detect_provider(model_name)
    selected_runtime = runtime_kind(analysis_data.get("_settings", {}))
    is_gemini = provider == "google" and selected_runtime != CODEX_RUNTIME

    # For Gemini video upload, use the native genai SDK with the same model name
    gemini_model = model_name if is_gemini else GOOGLE_MODEL

    try:
        if is_gemini and GOOGLE_GENAI_AVAILABLE and not model_name.lower().startswith("gemini-2.5-"):
            raw = _call_gemini_with_video(video_path, gemini_model)
        else:
            frames = _extract_frames_from_video(video_path, n_frames=5)
            raw = (
                _call_codex_with_frames(frames, model_name, analysis_data)
                if selected_runtime == CODEX_RUNTIME
                else _call_llm_with_frames(frames, model_name)
            )
    except Exception as e:
        return Command(
            update={
                "messages": [
                    _paradigm_tool_message(
                        tool_call_id,
                        f"Error during paradigm identification: {e}",
                        status="error",
                    )
                ]
            }
        )

    parsed = _parse_paradigm_json(raw)
    if not parsed:
        save_path = _save_to_experiment(analysis_data, video_path, {}, raw)
        ctx = dict(analysis_data.get("analysis_context", {}) or {})
        ctx["paradigm_state"] = unparsed_paradigm_state(raw, artifact=save_path, video_path=video_path)
        compact_paradigm_context_inplace(ctx)
        return Command(
            update={
                "analysis_data": {**analysis_data, "analysis_context": ctx},
                "messages": [
                    _paradigm_tool_message(
                        tool_call_id,
                        f"# Paradigm Identification\n\n{raw}\n\n*(Saved to: {save_path})*",
                    )
                ],
            }
        )

    parsed = _ensure_paradigm_family(parsed)
    video_meta = _get_video_metadata(video_path)
    parsed["video_metadata"] = video_meta

    save_path = _save_to_experiment(analysis_data, video_path, parsed, raw)

    ctx = dict(analysis_data.get("analysis_context", {}) or {})
    ctx["paradigm"] = compact_paradigm_identity(parsed)
    scene = _scene_payload(parsed, video_path, save_path)
    ctx["scene"] = scene
    video_scene = ctx.get("video_scene")
    if not isinstance(video_scene, dict):
        video_scene = {}
        ctx["video_scene"] = video_scene
    if isinstance(video_scene, dict) and video_path:
        video_scene[os.path.basename(video_path)] = scene
    ctx["paradigm_state"] = compact_paradigm_state(parsed, artifact=save_path, video_path=video_path)
    compact_paradigm_context_inplace(ctx)
    updated_ad = {**analysis_data, "analysis_context": ctx}

    reply = _with_paradigm_card_payload(
        _format_reply(parsed, save_path),
        _paradigm_card_payload(parsed, save_path, video_path),
    )
    return Command(
        update={"analysis_data": updated_ad, "messages": [_paradigm_tool_message(tool_call_id, reply)]}
    )
