"""Select images for visual inspection and apply review verdicts to experiment artifacts."""

import base64
import glob
import json
import logging
import os
import re
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.tools.base import InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from core import state_store
from core.codex_runtime import CODEX_RUNTIME, runtime_kind
from core.experiment_data import (
    match_video_reference,
    resolve_video_reference,
    video_reference_roots,
)
from core.llm import create_llm, resolve_model_name
from core.message_utils import (
    VISUAL_INSPECT_UI_PREFIX,
    visual_inspect_descriptive_summary_for_context,
    visual_inspect_qa_status,
)
from core.runtime_inference import create_runtime_llm
from core.video_io import video_capture
from tools.interactive.pointing_presentation import format_pointing_disposition
from tools.interactive.pointing_qa import (
    update_pointing_visual_qa_after_inspection as _update_pointing_visual_qa_after_inspection,
)

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


# The pointing gate and conversation summaries parse the same verdict format.
QA_RESPONSE_CONTRACT = """

---
Answer in this exact format, verdict first:

QA_STATUS: PASS | PARTIAL | FAIL | UNCERTAIN
FAILURE_MODE: none | wrong_object | wrong_part | offset | drift | identity_swap | occluded | mask_bleed | mask_collapse | out_of_frame | low_contrast | ambiguous_image | other
REASON: at most 40 words, concrete and visual
EVIDENCE: what in the image shows this — describe locations in words, never pixel numbers
WOULD_CHANGE_VERDICT: what you would need to see to judge differently

Rules:
- Put the verdict first. Never bury it in prose.
- UNCERTAIN is a correct and preferred answer when the image cannot settle the question. Do not guess to appear decisive.
- Judge only what is visible. Do not infer from what the analysis was supposed to show.
- PASS includes harmless visible imprecision that would not materially affect the stated intended use.
- PARTIAL means the output remains usable for the intended use with a material but non-blocking caveat.
- FAIL requires a blocking error that makes the output materially misleading or unusable for the intended use.
- Do not report pixel coordinates; you cannot estimate them reliably.
- Emit one complete block per image when several images are given, labelled by image number."""


# Per-stage inspection rubrics.  Each states what must be true and the failure
# modes to look for, so the standard does not have to be reinvented in every
# ad-hoc custom prompt.
QA_RUBRICS = {
    "qa_source_frame_selection": """You are selecting representative unannotated source frames before grounding, segmentation, tracking, or another visual analysis stage.

Must be true: the requested subjects, objects, or apparatus features are visibly present, sufficiently unoccluded, in frame, and resolved well enough for the stated downstream use.
Look for: target occlusion; motion blur; glare or shadows that merge with the target; cropping at an image edge; a target that is too small or low-contrast; a frame that does not contain every feature the next stage needs. Do not expect or evaluate anchor dots, masks, boxes, or other annotations on these raw source frames.""",
    "qa_grounding_anchors": """You are checking grounded anchor points drawn on video frames before a tracking model is trained.

Must be true: each labelled dot sits on the named body part of the intended individual; the same label means the same body part on every frame; every requested label is present.
Look for: correct animal but wrong body part; correct body part but wrong individual; left/right or other symmetric labels swapped; a dot placed on a shadow, reflection, bedding, or apparatus; a requested label missing entirely.""",
    "qa_pointing_landmarks": """You are checking a clean overlay of named point landmarks returned by a pointing tool.

Must be true: every saturated colored marker identifies its requested named landmark, corner, edge, center, body part, object, or apparatus feature well enough for the intended downstream use; every requested compact marker ID is present and unambiguous. PASS harmless localization imprecision and marker-center ambiguity that would not materially affect that use. Do not require pixel-perfect placement or infer a pixel threshold from marker size. Use PARTIAL when a point remains usable with a material but non-blocking caveat. FAIL only a missing, swapped, wrong-target, or materially biased point that is unusable for the intended analysis. For thick boundaries or walls, identify the requested physical surface; do not assume the outermost visible rim is the relevant boundary.
Look for: a marker on the wrong object or nearby distractor; confusion between physically distinct requested surfaces; a localization error large enough to materially bias the intended measurement; swapped marker IDs; a requested point missing. Do not require segmentation masks.""",
    "qa_pointing_outputs": """You are checking separate clean point and segmentation-mask outputs from one pointing-tool request.

Must be true: in point-overlay images every saturated colored requested marker identifies its named landmark well enough for the intended use; in mask-overlay images every requested mask selects the correct named object, zone, or body part at the requested semantic scope and is usable for the intended analysis.
For points and masks, PASS minor visible imprecision that would not materially bias the intended measurement. Do not infer or enforce a strict pixel or IoU threshold from the overlay. Use PARTIAL when the correct target remains usable with a material but non-blocking caveat.
Look for: a wrong, missing, swapped, or materially biased point landmark in point overlays. FAIL a mask only for a blocking semantic error: the target is absent or collapsed to an unusable fragment; the wrong object or body part is selected; the requested scope is substantially wrong (for example, a full person when only the head was requested); distinct targets are merged; or substantial unrelated floor, apparatus, animal, shadow, or another object is included.
Judge each image according to its output type; do not treat internal segmentation prompt seeds or exclusion points as requested landmarks.""",
    "qa_tracking_overlay": """You are checking predicted keypoints drawn on video frames after tracking.

Must be true: keypoints lie on the animal in an anatomically plausible arrangement; the skeleton does not fold or self-cross; each identity colour stays with the same animal across frames.
Look for: points on background or apparatus; skeleton collapsed toward a single point; identities swapped between animals from one frame to the next; points frozen in place while the animal moves; points lagging consistently behind the animal.
For multi-frame trajectory tails, do not call a long total path a teleportation or identity swap merely because it spans a large part of the arena. A teleportation requires an abrupt frame-to-frame discontinuity visible at the plotted temporal resolution or supported by an adjacent-frame numeric check. Treat paths connected across missing samples as an invalid QA rendering that must be regenerated with gaps preserved, not as evidence that the underlying tracking failed.""",
    "qa_tracking_model_preview": """You are checking a saved tracking-model preview made from independent predictions on sparse representative frames before full-video inference.

Must be true: the expected number of physical instances is detected in each shown frame; every requested semantic keypoint lies on the correct anatomical part or object feature; no requested point is missing, duplicated onto one target, placed on background/apparatus, or materially off-target for the intended downstream use.
Look for: wrong instance count; missed or duplicate detections; off-body or wrong-part keypoints; collapsed keypoints; gross detector boxes that exclude the target; poses, scales, occlusions, or locations where the saved model is visibly unusable.
Identity does not exist in this preview. Repeated-instance marker ordering is arbitrary and frame-local because temporal linking has not run. Never assess identity consistency, identity swaps, trajectory continuity, frozen points, temporal lag, speed, or movement from this artifact. `identity_swap` is not a valid failure mode for a saved-model preview.""",
    "qa_segmentation_masks": """You are checking segmentation mask overlays for semantic fitness, not pixel-perfect contours.

For an image containing Source frame, Binary mask, and Overlay views, these are three aligned views of ONE candidate. Give ONE QA_STATUS for the whole image. White pixels in the binary view select the candidate; black pixels do not. Use this view when the overlay color resembles the object. Compare its position with the source to detect wrong-target masks. Do not reject an unannotated source subpanel as a missing mask.

Must be true: each mask selects the correct requested object, zone, or body part at the requested semantic scope and is usable for the intended analysis.
PASS minor boundary roughness, small holes, modest under-coverage, or modest spill that would not materially bias the intended measurement. Do not infer or enforce a strict IoU threshold from an overlay.
Look for: blocking semantic errors. FAIL only when the requested target is absent or the mask collapses to an unusable fragment; the wrong object or body part is selected; the scope is substantially broader or narrower than requested (for example, a full person instead of a requested head, or a tail materially included in a requested torso-only mask); distinct targets are merged; or substantial unrelated floor, wall, apparatus, shadow, animal, or another object is included.
Use PARTIAL when the correct semantic target is selected but a visible limitation could materially affect the intended measurement while the mask remains usable with an explicit caveat.""",
    "qa_geometry_landmarks": """You are checking static geometry landmarks (arena corners, zone boundaries, ROIs) drawn on a frame.

Must be true: each landmark identifies the requested physical boundary well enough for the intended downstream use; corners form the expected shape; zones tile the arena without gaps or overlaps; for a fixed arena the same landmark is in the same place on every frame. PASS harmless localization imprecision that would not materially change the derived geometry. For thick walls, distinguish the accessible-surface boundary from exterior or top rims rather than treating visual inset alone as an error.
Look for: confusion between physically distinct requested boundaries; a landmark on an unrelated floor marking, seam, or shadow; corners that do not form the expected polygon; a zone boundary error large enough to materially misplace the area the animal can actually reach.
When an ROI polygon was derived from a mask that already passed mask QA, judge whether the polygon preserves that accepted mask's identity, location, and analysis-relevant geometry. Do not reopen mask-contour completeness here or demand a replacement mask; use `qa_segmentation_masks` when the mask itself has not yet been accepted.""",
    "qa_crop_selection": """You are checking whether a crop or region of interest is suitable before tracking.

Must be true: the subject is fully inside the crop on every sampled frame with margin to spare; the subject is large enough to resolve the requested body parts.
Look for: the animal clipped at any edge; the crop excluding part of the arena the animal uses; the subject so small that the requested parts cannot be distinguished.""",
    "qa_plot": """You are checking a generated plot before it is used to support a claim.

Must be true: axes are labelled with units; the plot actually supports the specific claim being made; no data is clipped out of range; the legend matches the plotted series.
Direct labels or unambiguous category tick labels are equivalent to a legend. Counts and percentages already state their units through labels such as bouts, count, or %. Do not demand multi-frame evidence from a static ROI-definition plot unless the intended use explicitly requires temporal validation.
Look for: genuinely ambiguous labels; missing physical units where they matter; scaling that exaggerates or hides the effect; empty or NaN regions left unmarked; a claim that the plotted data does not show.""",
    "qa_paradigm_setup": """You are checking that an experimental setup is what the analysis assumes.

Must be true: the apparatus is fully visible and identifiable; the number of animals matches what is expected; lighting and contrast are adequate to see the subject throughout.
Look for: apparatus cut off by the frame; more or fewer animals than expected; occluding hardware, cables or hands; lighting changes across the sampled frames.""",
}


def _apply_pending_pointing_qa_plan(
    analysis_data: dict,
    image_paths: list[str],
    analysis_goal: str,
    custom_prompt: str | None,
) -> tuple[str, str | None]:
    """Use the typed QA plan that owns any pending pointing overlay."""
    try:
        context = state_store.read_memory(analysis_data)
    except Exception:
        return analysis_goal, custom_prompt
    pending_qa = context.get("pointing_visual_qa")
    if not isinstance(pending_qa, dict) or pending_qa.get("status") not in {
        "pending",
        "reviewed",
        "partial",
        "fail",
        "uncertain",
    }:
        return analysis_goal, custom_prompt
    pending_paths = {
        os.path.realpath(str(path))
        for path in (pending_qa.get("image_paths") or [])
        if isinstance(path, str) and path
    }
    inspected_paths = {os.path.realpath(str(path)) for path in image_paths if isinstance(path, str) and path}
    if not pending_paths.intersection(inspected_paths):
        return analysis_goal, custom_prompt
    stored_goal = str(pending_qa.get("analysis_goal") or "").strip()
    stored_prompt = str(pending_qa.get("custom_prompt") or "").strip()
    return (
        stored_goal or analysis_goal,
        stored_prompt or custom_prompt,
    )


def _visual_inspect_tool_message(
    tool_call_id: str,
    content: str,
    *,
    artifact: list[str] | None = None,
    status: str = "success",
) -> ToolMessage:
    return ToolMessage(
        content=content,
        tool_call_id=tool_call_id,
        name="visual_inspect_tool",
        artifact=artifact or [],
        status=status,
    )


def _promote_visual_inspection_context_summary(analysis_data: dict, response_content: str) -> bool:
    """Store model-facing visual facts in analysis_context, not top-level state."""
    visual_context_summary = visual_inspect_descriptive_summary_for_context(response_content)
    if not visual_context_summary:
        return False
    analysis_data.pop("visual_inspection_context_summary", None)
    state_store.memory(analysis_data)["visual_inspection_context_summary"] = visual_context_summary
    return True


class _InspectionInputError(ValueError):
    """A request or media error with a message that can be returned to the agent."""


@dataclass(frozen=True)
class _InspectionImage:
    path: str
    description: str
    frame_index: int | None = None


def _is_visual_inspect_message(message: Any) -> bool:
    return getattr(message, "name", None) == "visual_inspect_tool"


def _newest_paths(paths: list[str], max_count: int) -> list[str]:
    unique: dict[str, str] = {}
    for path in paths:
        resolved = resolve_image_path(path)
        if resolved:
            unique[os.path.realpath(resolved)] = resolved
    return sorted(
        unique.values(),
        key=lambda item: os.path.getmtime(item) if os.path.exists(item) else 0,
        reverse=True,
    )[:max_count]


_PLOT_PATHS = (
    r"[^\s]+\.(?:png|jpg|jpeg)",
    r"long_term_memory/[^\s]+\.(?:png|jpg|jpeg)",
    r"conversation_histories/[^\s]+\.(?:png|jpg|jpeg)",
    r"tmp/plots/[^\s]+\.(?:png|jpg|jpeg)",
)


def _recent_plot_paths(messages: list, analysis_data: dict, limit: int) -> list[str]:
    """Include attached plots and paths reported by tools, skipping prior inspections."""
    candidates = []
    for message in messages[-10:]:
        if _is_visual_inspect_message(message):
            continue
        artifacts = getattr(message, "artifact", None) or []
        if isinstance(artifacts, str):
            artifacts = [artifacts]
        candidates.extend(
            path for path in artifacts if isinstance(path, str) and path.lower().endswith(IMAGE_EXTENSIONS)
        )
        content = getattr(message, "content", None)
        if isinstance(content, str):
            for pattern in _PLOT_PATHS:
                candidates.extend(re.findall(pattern, content))
    resolved = [resolve_image_path(path, analysis_data) for path in dict.fromkeys(candidates)]
    return _newest_paths([path for path in resolved if path], limit)


def _collect_inspection_images(
    analysis_data: dict,
    messages: list,
    *,
    inspection_type: str,
    video_path: str | None,
    overlay_video_path: str | None,
    frame_indices: list[int] | None,
    num_frames: int,
    image_paths: list[str] | None,
) -> tuple[list[_InspectionImage], str | None]:
    """Keep each source frame and description with the image through deduplication and sampling."""
    images: dict[str, _InspectionImage] = {}

    def add(path: str, description: str, frame: int | None = None) -> None:
        if os.path.isfile(path):
            images.setdefault(os.path.realpath(path), _InspectionImage(path, description, frame))

    if inspection_type in {"video_frames", "combined"}:
        try:
            video_path = overlay_video_path or resolve_video_reference(analysis_data, video_path)
        except (FileNotFoundError, ValueError) as exc:
            raise _InspectionInputError(
                f"Error: No unambiguous video found for frame extraction: {exc}"
            ) from exc
        try:
            for index, path in extract_video_frames(video_path, num_frames, frame_indices):
                add(path, f"Frame {index} from video", index)
        except Exception as exc:
            raise _InspectionInputError(f"Error extracting video frames: {exc}") from exc

    if inspection_type in {"images", "plots", "combined"}:
        for path in image_paths or []:
            if path and os.path.isfile(path):
                add(path, f"Image: {os.path.basename(path)}")
            else:
                logger.warning("Image not found: %s", path)

    if not images and inspection_type in {"plots", "combined"}:
        limit = 1 if inspection_type == "plots" else 4
        for path in _recent_plot_paths(messages, analysis_data, limit):
            add(path, f"Recent plot: {os.path.basename(path)}")
    if not images:
        raise _InspectionInputError("No images found for analysis. Please provide video_path or image_paths.")
    return list(images.values()), video_path


def _representative_subset(values: list[Any], max_count: int) -> list[Any]:
    """Keep evenly distributed representatives, including both endpoints."""
    if max_count <= 0:
        return []
    if len(values) <= max_count:
        return list(values)
    if max_count == 1:
        return [values[len(values) // 2]]
    positions = [round(index * (len(values) - 1) / (max_count - 1)) for index in range(max_count)]
    return [values[position] for position in positions]


def _discovery_visual_policy(analysis_data: dict) -> tuple[int, int] | None:
    discovery = analysis_data.get("discovery")
    if not isinstance(discovery, dict) or not bool(discovery.get("active")):
        return None
    budget = analysis_data.get("discovery_budget")
    if not isinstance(budget, dict):
        budget = discovery.get("config")
    if not isinstance(budget, dict):
        return None
    from core.discovery_resources import discovery_visual_call_limit

    return (
        discovery_visual_call_limit(
            analysis_data,
            max(0, int(budget.get("max_vlm_calls", 0) or 0)),
        ),
        max(1, int(budget.get("max_images_per_visual_call", 3) or 3)),
    )


def _claim_discovery_visual_call(analysis_data: dict, max_calls: int) -> tuple[bool, int]:
    """Atomically claim one visual call across all Discovery workers."""
    from core.discovery_resources import claim_discovery_visual_call

    return claim_discovery_visual_call(analysis_data, max_calls)


_TIMESTAMPED_ARTIFACT = re.compile(
    r"^(?P<stem>.+?)_(?P<date>\d{8})_(?P<time>\d{6})_(?P<micro>\d{6})_(?P<suffix>[^/]+)$"
)


def _closest_timestamped_artifact(img_path: str, roots: list[Path], max_seconds: float = 300.0) -> str | None:
    """Find the real artifact when a ``<stem>_<YYYYMMDD>_<HHMMSS>_<us>_<suffix>`` name was guessed.

    Tool artifacts such as pointing overlays carry a creation timestamp; agents
    sometimes retype it (e.g. ``..._000000_points_overlay.png``). Pick the
    sibling with the same stem and suffix whose timestamp is closest, within
    ``max_seconds``.
    """
    match = _TIMESTAMPED_ARTIFACT.match(os.path.basename(img_path))
    if not match:
        return None
    try:
        wanted = datetime.strptime(match["date"] + match["time"], "%Y%m%d%H%M%S")
    except ValueError:
        return None
    rel_dir = os.path.dirname(img_path)
    best: tuple[float, str] | None = None
    for root in roots:
        folder = Path(rel_dir) if os.path.isabs(rel_dir) else root / rel_dir
        if not folder.is_dir():
            continue
        for candidate in folder.glob(f"{glob.escape(match['stem'])}_*_{glob.escape(match['suffix'])}"):
            if not candidate.is_file():
                continue
            found = _TIMESTAMPED_ARTIFACT.match(candidate.name)
            if not found or found["stem"] != match["stem"] or found["suffix"] != match["suffix"]:
                continue
            try:
                stamp = datetime.strptime(found["date"] + found["time"], "%Y%m%d%H%M%S")
            except ValueError:
                continue
            gap = abs((stamp - wanted).total_seconds())
            if gap <= max_seconds and (best is None or gap < best[0]):
                best = (gap, str(candidate))
    return best[1] if best else None


def resolve_image_path(img_path: str, analysis_data: dict | None = None) -> str | None:
    """Locate an image while keeping relative experiment artifacts scoped to their study."""
    if not img_path:
        return None
    path = Path(img_path)
    if path.is_absolute() and path.is_file():
        return str(path)

    project = Path(__file__).resolve().parents[2]
    root = (analysis_data or {}).get("experiment_root")
    experiment = Path(root).expanduser().resolve() if root else None
    if experiment and not path.is_absolute() and (experiment / path).is_file():
        return str(experiment / path)

    local_artifact = path.parts and path.parts[0] in {"long_term_memory", "conversation_histories"}
    for candidate in (project / path, path.resolve()):
        if not candidate.is_file():
            continue
        if experiment and local_artifact and not candidate.resolve().is_relative_to(experiment):
            continue
        return str(candidate)

    search_dirs = [project / "tmp" / "plots"]
    if experiment:
        search_dirs.extend(
            [experiment / "plots", experiment / "long_term_memory" / "inspection" / "trajectories"]
        )
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        direct = directory / path.name
        if direct.is_file():
            return str(direct)
        if path.suffix in IMAGE_EXTENSIONS:
            for candidate in directory.rglob(glob.escape(path.name)):
                if candidate.is_file():
                    return str(candidate)

    return _closest_timestamped_artifact(str(path), [experiment or Path.cwd()])


def get_vlm_for_visual_inspection(
    model_name: str,
    analysis_data: Optional[Dict[str, Any]] = None,
):
    """Get the appropriate VLM for visual inspection based on model selection"""
    settings = analysis_data.get("_settings", {}) if isinstance(analysis_data, dict) else {}
    reasoning_effort = str(settings.get("visual_inspect/reasoning_effort") or "low").strip()
    if runtime_kind(settings) == CODEX_RUNTIME:
        return create_runtime_llm(
            model_name,
            analysis_data=analysis_data,
            temperature=0.1,
            reasoning_effort=reasoning_effort,
        )
    return create_llm(
        model_name,
        temperature=0.1,
        reasoning_effort=reasoning_effort,
    )


def extract_video_frames(
    video_path: str, num_frames: int = 3, frame_indices: Optional[List[int]] = None
) -> List[Tuple[int, str]]:
    """Save frames in request order or take an evenly spaced sample."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    extracted_frames = []
    with video_capture(video_path) as cap:
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        logger.info("Video info: %d frames, %.2f fps, %.2fs duration", total_frames, fps, duration)

        if not frame_indices:
            count = min(total_frames, num_frames)
            frame_indices = [int(i * total_frames / count) for i in range(count)]
        for frame_idx in frame_indices:
            if not 0 <= frame_idx < total_frames:
                logger.warning("Frame index %s is outside the video (%d frames)", frame_idx, total_frames)
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if ok:
                extracted_frames.append((frame_idx, save_frame(frame, frame_idx, video_path)))
    return extracted_frames


def save_frame(frame: np.ndarray, frame_idx: int, video_path: str) -> str:
    """Reserve a distinct output for each inspection, including simultaneous sessions."""
    plots_dir = Path(__file__).resolve().parents[2] / "tmp" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"frame_{Path(video_path).stem}_{frame_idx:06d}_{timestamp}_"
    with NamedTemporaryFile(dir=plots_dir, prefix=prefix, suffix=".png", delete=False) as output:
        frame_path = output.name
    try:
        if not cv2.imwrite(frame_path, frame):
            raise OSError(f"Could not write frame {frame_idx} to {frame_path}")
    except BaseException:
        with suppress(OSError):
            os.unlink(frame_path)
        raise
    logger.info("Saved frame %d to %s", frame_idx, frame_path)
    return frame_path


def encode_image_to_base64(image_path: str) -> str:
    """Encode image to base64 string"""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")


def _response_content_text(content: Any) -> str:
    """Normalize provider-specific response content to the tool's text contract."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict) and isinstance(content.get("text"), str):
        return content["text"]
    return str(content or "")


def analyze_visual_content(vlm, images: List[str], analysis_prompt: str) -> str:
    """Send a complete image batch and return the provider's nonempty response."""
    if not images:
        raise _InspectionInputError("No images were supplied for visual analysis.")
    if len(images) > 1:
        analysis_prompt = (
            analysis_prompt.rstrip()
            + "\n\nWhen multiple images are provided, report findings separately by image number/name. "
            "Do not merge conclusions across images that diagnose different things."
        )
    if "QA_STATUS:" not in analysis_prompt:
        analysis_prompt = analysis_prompt.rstrip() + QA_RESPONSE_CONTRACT
    content_parts = [{"type": "text", "text": analysis_prompt}]

    for index, path in enumerate(images, start=1):
        resolved = path if os.path.isabs(path) else resolve_image_path(path)
        if not resolved or not os.path.isfile(resolved):
            raise _InspectionInputError(f"Image not found: {path}")
        data = encode_image_to_base64(resolved)
        if not data:
            raise _InspectionInputError(f"Image is empty: {resolved}")
        mime = "image/jpeg" if resolved.lower().endswith((".jpg", ".jpeg")) else "image/png"
        content_parts.append({"type": "text", "text": f"Image {index}: {os.path.basename(resolved)}"})
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{data}"},
            }
        )

    response = vlm.invoke([HumanMessage(content=content_parts)])
    text = _response_content_text(response.content)
    if not text.strip():
        raise _InspectionInputError("The visual model returned an empty response.")
    return text


def _apply_stage_rubric(
    analysis_prompt: str,
    analysis_goal: str,
    intended_use: Optional[str] = None,
) -> str:
    """Prepend the stage rubric and the intended downstream use to a prompt.

    Quality is only answerable relative to a use: tracking good enough for zone
    occupancy may be useless for posture.  When the caller states the use, the
    verdict is about fitness for it rather than about abstract quality.
    """
    rubric = QA_RUBRICS.get(str(analysis_goal or "").strip())
    blocks = []
    if rubric:
        blocks.append(rubric.strip())
    if intended_use and str(intended_use).strip():
        blocks.append(
            "Intended downstream use of this data: "
            f"{str(intended_use).strip()}\n"
            "Judge fitness for that specific use, not abstract quality. Data can be "
            "adequate for a coarse measure and inadequate for a fine one; say which."
        )
    if not blocks:
        return analysis_prompt
    blocks.append(str(analysis_prompt or "").strip())
    if str(analysis_goal or "").strip() == "qa_tracking_model_preview":
        blocks.append(
            "Non-negotiable stage boundary: this preview has no temporal identity. "
            "Ignore any custom request to compare instance identity or marker assignment "
            "between frames; judge only per-frame detection coverage and semantic placement."
        )
    return "\n\n".join(block for block in blocks if block)


def _prompt_source_label(custom_prompt: Optional[str], analysis_goal: str) -> str:
    if custom_prompt and custom_prompt.strip():
        return "custom_prompt"
    built_in_goals = {
        "general_inspection",
        "behavioral_patterns",
        "experimental_setup",
        "data_quality",
        "plot_analysis",
    }
    if analysis_goal in built_in_goals:
        return "generated_generic_goal"
    return "generated_custom_goal"


def _known_tracking_overlay_paths(analysis_data: dict) -> set[str]:
    """Collect rendered tracking media registered in current experiment state."""
    overlay_keys = {
        "output_video",
        "output_videos",
        "overlay_video",
        "rendered_video",
        "preview_path",
    }
    roots: list[Any] = [analysis_data.get("tracking_state")]
    try:
        context = state_store.read_memory(analysis_data)
        roots.extend(
            [
                context.get("tracking_results"),
                context.get("tracking_model_reuse_preview"),
            ]
        )
    except Exception:
        pass

    paths: set[str] = set()

    def visit(value: Any, depth: int = 0) -> None:
        if depth > 6:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                if key in overlay_keys:
                    if isinstance(item, str) and item:
                        paths.add(os.path.realpath(item))
                    elif isinstance(item, list):
                        for path in item:
                            if isinstance(path, str) and path:
                                paths.add(os.path.realpath(path))
                elif isinstance(item, (dict, list)):
                    visit(item, depth + 1)
        elif isinstance(value, list):
            for item in value:
                visit(item, depth + 1)

    for root in roots:
        visit(root)
    return paths


def _known_tracking_model_preview_paths(analysis_data: dict) -> set[str]:
    """Collect the identity-free sparse previews registered for model reuse."""
    records: list[Any] = []
    try:
        context = state_store.read_memory(analysis_data)
        records.extend(list(context.get("tracking_model_previews") or []))
    except Exception:
        pass
    pending = analysis_data.get("pending_actions")
    if isinstance(pending, dict):
        action = pending.get("tracking_model_preview")
        if isinstance(action, dict):
            records.extend(list(action.get("candidates") or []))
    paths: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        path = record.get("preview_path")
        if isinstance(path, str) and path:
            paths.add(os.path.realpath(resolve_image_path(path, analysis_data) or path))
    return paths


def _tracking_model_preview_qa_input_error(
    analysis_data: dict,
    *,
    inspection_type: str,
    image_paths: list[str] | None,
    analysis_goal: str,
) -> str | None:
    """Keep sparse model previews out of temporal tracking QA."""
    goal = str(analysis_goal or "").strip()
    normalized_type = str(inspection_type or "").strip().lower()
    known_previews = _known_tracking_model_preview_paths(analysis_data)
    requested = {
        os.path.realpath(str(path)) for path in (image_paths or []) if isinstance(path, str) and path
    }
    requested_previews = requested & known_previews
    if requested_previews and goal != "qa_tracking_model_preview":
        return (
            "Saved-model previews are identity-free sparse predictions and must use "
            '`analysis_goal="qa_tracking_model_preview"`. They cannot be inspected '
            "as full tracking overlays or used to judge temporal identity."
        )
    if goal != "qa_tracking_model_preview":
        return None
    if not requested:
        return (
            "`qa_tracking_model_preview` requires explicit registered preview "
            "`image_paths`; raw video frames are not saved-model predictions."
        )
    if normalized_type not in {"images", "plots", "combined"}:
        return (
            f"`qa_tracking_model_preview` received inspection_type={inspection_type!r}. "
            'Set `inspection_type="images"` to inspect the supplied preview `image_paths`; '
            "raw video frames are not saved-model predictions."
        )
    if not requested.issubset(known_previews):
        return (
            "`qa_tracking_model_preview` accepts only registered saved-model preview "
            "images from the current tracking-model decision."
        )
    return None


def _resolve_tracking_overlay_video(analysis_data: dict, video_ref: Any) -> str | None:
    """Return the registered tracking overlay meant by ``video_ref``.

    Accepts the overlay itself (absolute, relative to the experiment or run
    folder, or by name) or the source video it was rendered from, when exactly
    one registered overlay belongs to that source.
    """
    known = sorted(path for path in _known_tracking_overlay_paths(analysis_data) if os.path.isfile(path))
    ref = video_ref or analysis_data.get("video_path")
    if not known or not isinstance(ref, (str, os.PathLike)) or not str(ref).strip():
        return None
    aliases = {path: {f"{Path(path).parent.name}_{Path(path).name}"} for path in known}
    try:
        return match_video_reference(ref, known, roots=video_reference_roots(analysis_data), aliases=aliases)
    except (FileNotFoundError, ValueError):
        pass
    try:
        source = resolve_video_reference(analysis_data, ref)
    except (FileNotFoundError, ValueError):
        return None
    try:
        return match_video_reference(Path(source).name, known, aliases=aliases)
    except (FileNotFoundError, ValueError):
        return None


def _tracking_overlay_qa_input_error(
    analysis_data: dict,
    *,
    inspection_type: str,
    video_path: str | None,
    image_paths: list[str] | None,
    analysis_goal: str,
) -> str | None:
    """Reject tracking QA that would inspect unannotated source frames."""
    if str(analysis_goal or "").strip() != "qa_tracking_overlay":
        return None
    normalized_type = str(inspection_type or "").strip().lower()
    if normalized_type in {"images", "plots"} and image_paths:
        return None
    if normalized_type in {"video_frames", "combined"}:
        candidate = video_path or analysis_data.get("video_path")
        if (
            isinstance(candidate, (str, os.PathLike))
            and str(candidate)
            and _resolve_tracking_overlay_video(analysis_data, candidate)
        ):
            return None
        known = sorted(os.path.basename(path) for path in _known_tracking_overlay_paths(analysis_data))
        listing = (
            f" Registered overlay videos: {known[:10]}." if known else " No overlay video is registered yet."
        )
        return (
            "`qa_tracking_overlay` requires rendered tracking overlays, but the "
            "requested video is not a registered overlay video. Raw source frames "
            "cannot verify predicted keypoints. Render or reuse tracking overlay "
            "images/video, then inspect those exact artifacts." + listing
        )
    return (
        "`qa_tracking_overlay` requires explicit rendered overlay `image_paths` "
        "or a registered tracking overlay video."
    )


def _grounding_anchor_qa_input_error(
    *,
    inspection_type: str,
    image_paths: list[str] | None,
    analysis_goal: str,
) -> str | None:
    if str(analysis_goal or "").strip() != "qa_grounding_anchors":
        return None
    normalized_type = str(inspection_type or "").strip().lower()
    if image_paths and normalized_type in {"images", "plots", "combined"}:
        overlay_markers = ("anchor", "annotated", "overlay", "preview")
        unmarked_paths = [
            path
            for path in image_paths
            if not any(marker in os.path.basename(str(path)).lower() for marker in overlay_markers)
        ]
        if not unmarked_paths:
            return None
        return (
            "`qa_grounding_anchors` is only for rendered anchor-dot overlays, but "
            "one or more supplied images are not identified as annotated overlays: "
            f"{', '.join(os.path.basename(str(path)) for path in unmarked_paths)}. "
            "For unannotated candidate frames use `qa_source_frame_selection`; do not "
            "ask an anchor rubric to look for dots that have not been rendered."
        )
    return (
        "`qa_grounding_anchors` requires rendered anchor-overlay `image_paths`; raw "
        "video frames contain no anchor dots to judge. Use "
        "`qa_source_frame_selection` when inspecting unannotated source frames."
    )


def _inspection_inputs(
    analysis_data: dict,
    *,
    inspection_type: str | None,
    video_path: str | None,
    image_paths: list[str] | None,
    frame_indices: list[int] | None,
    analysis_goal: str,
) -> tuple[str, list[str] | None, str | None]:
    """Resolve paths and validate the stage-specific evidence before sampling."""
    input_error = None
    if inspection_type is None:
        if image_paths and (video_path or frame_indices):
            input_error = (
                'Both image and video inputs were supplied. Set `inspection_type="images"` '
                'to inspect only image_paths, `"video_frames"` for frames only, or '
                '`"combined"` for both.'
            )
        inspection_type = "images" if image_paths else "video_frames"
    else:
        inspection_type = inspection_type.strip().lower()
        if inspection_type not in {"video_frames", "images", "plots", "combined"}:
            input_error = (
                f"Unknown inspection_type={inspection_type!r}. Use "
                '`"video_frames"`, `"images"`, `"plots"`, or `"combined"`.'
            )
    input_error = input_error or _grounding_anchor_qa_input_error(
        inspection_type=inspection_type,
        image_paths=image_paths,
        analysis_goal=analysis_goal,
    )
    if input_error:
        raise _InspectionInputError(input_error)
    # All QA gates must compare the same experiment-resolved paths that
    # image loading uses. Preserve missing paths for validation.
    if image_paths:
        image_paths = [resolve_image_path(path, analysis_data) or path for path in image_paths]
    model_preview_qa_error = _tracking_model_preview_qa_input_error(
        analysis_data,
        inspection_type=inspection_type,
        image_paths=image_paths,
        analysis_goal=analysis_goal,
    )
    if model_preview_qa_error:
        raise _InspectionInputError(model_preview_qa_error)
    overlay_video_path = None
    if str(analysis_goal or "").strip() == "qa_tracking_overlay" and str(
        inspection_type or ""
    ).strip().lower() in {"video_frames", "combined"}:
        overlay_video_path = _resolve_tracking_overlay_video(analysis_data, video_path)
        if overlay_video_path:
            video_path = overlay_video_path
    tracking_qa_error = _tracking_overlay_qa_input_error(
        analysis_data,
        inspection_type=inspection_type,
        video_path=video_path,
        image_paths=image_paths,
        analysis_goal=analysis_goal,
    )
    if tracking_qa_error:
        raise _InspectionInputError(tracking_qa_error)
    return inspection_type, image_paths, overlay_video_path


def _cached_inspection(
    analysis_data: dict,
    tool_call_id: str,
    *,
    images_to_analyze: list[str],
    inspection_type: str,
    analysis_goal: str,
    custom_prompt: str | None,
    intended_use: str | None,
) -> Command | None:
    """Return a previous verdict before claiming a Discovery visual call."""
    try:
        from core.derived_artifact_registry import find_cached_visual_qa

        cached_qa = find_cached_visual_qa(
            analysis_data,
            custom_prompt=custom_prompt,
            inspected_paths=images_to_analyze,
            analysis_goal=analysis_goal,
            intended_use=intended_use,
        )
    except Exception:
        logger.warning("Could not load cached visual inspection.", exc_info=True)
        return None
    if not cached_qa:
        return None
    status = str(cached_qa.get("qa_status") or "UNKNOWN").upper()
    response_content = (
        "## Visual Inspection Results\n\n"
        f"QA_STATUS: {status}\n"
        "REUSED_UNCHANGED_QA: true\n"
        f"ARTIFACT_ID: {cached_qa.get('artifact_id')}\n"
        f"REASON: These exact artifact file hashes were already inspected for "
        f"`{analysis_goal}` and have not changed.\n"
        f"PRIOR_RESULT: {cached_qa.get('result_excerpt') or 'See the durable artifact QA history.'}\n"
    )
    updated_analysis_data = dict(analysis_data)
    updated_analysis_data["visual_inspection_results"] = {
        "inspection_type": inspection_type,
        "images_analyzed": len(images_to_analyze),
        "image_paths": images_to_analyze,
        "analysis_goal": analysis_goal,
        "prompt_source": "cached_artifact_qa",
        "analysis_result": response_content,
        "timestamp": datetime.now().isoformat(),
    }
    _promote_visual_inspection_context_summary(
        updated_analysis_data,
        response_content,
    )
    return Command(
        update={
            "messages": [
                _visual_inspect_tool_message(
                    tool_call_id,
                    response_content,
                    artifact=images_to_analyze,
                )
            ],
            "analysis_data": updated_analysis_data,
        }
    )


def _format_inspection(response_data: dict, sampling_limit: int | None) -> str:
    inspection_type = response_data["inspection_type"]
    analysis_goal = response_data["analysis_goal"]
    prompt_source = response_data["prompt_source"]
    images_to_analyze = response_data["image_paths"]
    analysis_result = response_data["analysis_result"]
    prompt_note = ""
    if prompt_source != "custom_prompt":
        prompt_note = (
            "\n**Prompt Note:** Generated fallback prompt used. For QA of a previous "
            "step, a task-specific `custom_prompt` is preferred.\n"
        )

    response_content = f"""## Visual Inspection Results

**Inspection Type:** {inspection_type}
**Images Analyzed:** {len(images_to_analyze)}
**Analysis Goal:** {analysis_goal}
**Prompt Source:** {prompt_source}
{prompt_note}

### Analysis Results:
{analysis_result}

### Images Analyzed:
{chr(10).join(f"- {os.path.basename(img)}" for img in images_to_analyze)}
"""
    overall_status = visual_inspect_qa_status(analysis_result)
    if overall_status == "PARTIAL":
        response_content += (
            "\n**QA disposition:** Usable with the stated caveat. Treat this as a "
            "terminal QA outcome for the intended use; do not regenerate and reinspect "
            "solely for cosmetic polish unless the user requested publication-ready styling.\n"
        )
    if sampling_limit is not None:
        response_content += (
            f"\n**Discovery Sampling:** Limited to {sampling_limit} representative images "
            "for this globally budgeted visual-inspection call.\n"
        )
    return response_content


def _apply_inspection_review(updated_analysis_data: dict, response_content: str) -> str:
    """Update pending pointing decisions and registered artifacts with this verdict."""
    response_data = updated_analysis_data["visual_inspection_results"]
    images_to_analyze = response_data["image_paths"]
    prompt_source = response_data["prompt_source"]
    analysis_goal = response_data["analysis_goal"]
    analysis_result = response_data["analysis_result"]
    intended_use = response_data["intended_use"]
    custom_prompt = response_data["custom_prompt"]
    qa_disposition: dict[str, Any] | None = None
    try:
        context = state_store.read_memory(updated_analysis_data)
        qa_disposition = _update_pointing_visual_qa_after_inspection(
            context,
            analysis_data=updated_analysis_data,
            images_to_analyze=images_to_analyze,
            response_data=response_data,
            prompt_source=prompt_source,
            analysis_goal=analysis_goal,
            analysis_result=analysis_result,
        )
        updated_analysis_data["analysis_context"] = context
    except Exception:
        logger.warning("Failed to clear pending pointing visual QA.", exc_info=True)
    if qa_disposition:
        public_disposition = {key: value for key, value in qa_disposition.items() if key != "gate_updates"}
        response_data["pointing_qa_disposition"] = public_disposition
        response_content += format_pointing_disposition(public_disposition)
    _promote_visual_inspection_context_summary(
        updated_analysis_data,
        response_content,
    )
    try:
        from core.derived_artifact_registry import (
            apply_visual_qa_to_derived_artifacts,
        )

        derived_qa = apply_visual_qa_to_derived_artifacts(
            updated_analysis_data,
            custom_prompt=custom_prompt,
            inspected_paths=images_to_analyze,
            qa_status=visual_inspect_qa_status(analysis_result),
            details={
                "timestamp": response_data["timestamp"],
                "analysis_goal": analysis_goal,
                "intended_use": intended_use,
                "image_paths": images_to_analyze,
                "result_excerpt": analysis_result[:1200],
            },
        )
        if derived_qa["updated"] or derived_qa["deleted"]:
            response_data["derived_artifact_qa"] = derived_qa
    except Exception:
        logger.warning("Failed to update derived-artifact QA.", exc_info=True)
    return response_content


def _inspection_error(tool_call_id: str, message: str) -> Command:
    return Command(update={"messages": [_visual_inspect_tool_message(tool_call_id, message, status="error")]})


@tool
def visual_inspect_tool(
    state: Annotated[Dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    inspection_type: Optional[str] = None,
    video_path: Optional[str] = None,
    num_frames: int = 3,
    frame_indices: Optional[List[int]] = None,
    image_paths: Optional[List[str]] = None,
    analysis_goal: str = "general_inspection",
    custom_prompt: Optional[str] = None,
    intended_use: Optional[str] = None,
) -> Command:
    """Visually inspect video frames, images, or plots using a vision-language model.

    Use when you need qualitative visual understanding: checking tracking quality,
    verifying paradigm setup, inspecting plot outputs, or answering "what does this
    look like" questions. Extracts frames and sends them to a VLM for analysis.

    Does NOT return reliable pixel coordinates. To estimate, localize, or return
    x/y coordinates of named points or keypoints (e.g. a mouse's nose, body center,
    tail base) on one or more frames, use `pointing_tool` instead — even when the
    request is phrased as a free-form prompt to "estimate" or "localize" points.

    QA of a pipeline stage: set `analysis_goal` to the matching rubric and pass
    `intended_use`. The rubric supplies the failure modes to check; your
    `custom_prompt` should add only what is specific to this experiment. Rubrics:
    `qa_source_frame_selection`, `qa_grounding_anchors`, `qa_pointing_landmarks`,
    `qa_pointing_outputs`,
    `qa_tracking_model_preview`, `qa_tracking_overlay`, `qa_segmentation_masks`, `qa_geometry_landmarks`,
    `qa_crop_selection`, `qa_plot`, `qa_paradigm_setup`.

    Saved-model preview sheets must use `qa_tracking_model_preview`: they contain
    identity-free predictions on independent sparse frames, so never ask them to
    establish identity swaps or any other temporal tracking behavior.

    Returns a verdict line `QA_STATUS: PASS|PARTIAL|FAIL|UNCERTAIN` plus the named
    failure mode and a short reason. Treat FAIL and UNCERTAIN as blocking for the
    affected artifact: repair the step or narrow the analysis, do not proceed as
    if the check passed. Pointing outputs are dispositioned individually: PASS
    outputs remain usable, PARTIAL pointing outputs remain usable with an explicit
    caveat, and only FAIL masks are removed.
    During Discovery Mode, the run-wide visual-call budget is enforced here and
    each call is limited to three evenly distributed representative images.

    Args:
        inspection_type: "video_frames" | "images" | "plots" | "combined".
            Omitted: image-only inputs use "images"; otherwise "video_frames".
            Mixed image/video inputs require an explicit mode.
        video_path: Path to video (for frame extraction). Defaults to current video.
        num_frames: Number of evenly-spaced frames to extract (default 3).
        frame_indices: Specific frame numbers to extract (overrides num_frames).
        image_paths: List of image file paths to analyze directly.
        analysis_goal: A `qa_*` rubric name for stage QA, or a short description
            for open-ended inspection.
        custom_prompt: Experiment-specific detail to add to the rubric. State what
            produced the image and what was supposed to be true.
        intended_use: What the inspected data will be used for downstream (e.g.
            "zone occupancy from centroid", "grooming bouts from nose-paw distance").
            The verdict is about fitness for this use, not abstract quality.
    """
    try:
        analysis_data = state.get("analysis_data", {})
        inspection_type, image_paths, overlay_video_path = _inspection_inputs(
            analysis_data,
            inspection_type=inspection_type,
            video_path=video_path,
            image_paths=image_paths,
            frame_indices=frame_indices,
            analysis_goal=analysis_goal,
        )
        model_option = resolve_model_name(analysis_data.get("model_option"))
        discovery_policy = _discovery_visual_policy(analysis_data)
        discovery_sampling_limited = False
        discovery_image_limit: int | None = None
        if discovery_policy is not None:
            _max_calls, max_images = discovery_policy
            discovery_image_limit = max_images
            if frame_indices and len(frame_indices) > max_images:
                frame_indices = _representative_subset(list(frame_indices), max_images)
                discovery_sampling_limited = True
            if not frame_indices and int(num_frames) > max_images:
                num_frames = max_images
                discovery_sampling_limited = True
            if image_paths and len(image_paths) > max_images:
                image_paths = _representative_subset(list(image_paths), max_images)
                discovery_sampling_limited = True

        images, video_path = _collect_inspection_images(
            analysis_data,
            state.get("messages", []),
            inspection_type=inspection_type,
            video_path=video_path,
            overlay_video_path=overlay_video_path,
            frame_indices=frame_indices,
            num_frames=num_frames,
            image_paths=image_paths,
        )
        if discovery_image_limit is not None and len(images) > discovery_image_limit:
            images = _representative_subset(images, discovery_image_limit)
            discovery_sampling_limited = True
        images_to_analyze = [image.path for image in images]
        analysis_context = [image.description for image in images]
        inspected_frame_indices = [image.frame_index for image in images if image.frame_index is not None]

        analysis_goal, custom_prompt = _apply_pending_pointing_qa_plan(
            analysis_data,
            images_to_analyze,
            analysis_goal,
            custom_prompt,
        )

        cached = _cached_inspection(
            analysis_data,
            tool_call_id,
            images_to_analyze=images_to_analyze,
            inspection_type=inspection_type,
            analysis_goal=analysis_goal,
            custom_prompt=custom_prompt,
            intended_use=intended_use,
        )
        if cached is not None:
            return cached

        if discovery_policy is not None:
            max_calls, _ = discovery_policy
            claimed, used = _claim_discovery_visual_call(analysis_data, max_calls)
            if not claimed:
                return _inspection_error(
                    tool_call_id,
                    "Discovery Mode visual-inspection budget is exhausted "
                    f"({used}/{max_calls} calls). Do not call visual inspection "
                    "again in this Discovery run; continue from existing visual "
                    "evidence and saved artifacts.",
                )

        vlm = get_vlm_for_visual_inspection(model_option, analysis_data)

        print(
            f"{VISUAL_INSPECT_UI_PREFIX} "
            + json.dumps(
                {
                    "type": "visual_inspect_status",
                    "stage": "frames_ready",
                    "image_paths": images_to_analyze,
                    "images_analyzed": len(images_to_analyze),
                    "inspection_type": inspection_type,
                    "analysis_goal": analysis_goal,
                    "prompt_source": _prompt_source_label(custom_prompt, analysis_goal),
                },
                sort_keys=True,
            ),
            flush=True,
        )

        if custom_prompt and custom_prompt.strip():
            analysis_prompt = custom_prompt
        else:
            analysis_prompt = generate_analysis_prompt(analysis_goal, analysis_context, inspection_type)
        # A named stage rubric applies even when the agent wrote its own prompt:
        # the rubric carries the standard, the custom prompt carries the specifics.
        analysis_prompt = _apply_stage_rubric(analysis_prompt, analysis_goal, intended_use)
        prompt_source = _prompt_source_label(custom_prompt, analysis_goal)

        analysis_result = analyze_visual_content(vlm, images_to_analyze, analysis_prompt)

        response_data = {
            "video_path": video_path if inspection_type in ("video_frames", "combined") else None,
            "frame_indices": inspected_frame_indices,
            "intended_use": intended_use,
            "custom_prompt": custom_prompt,
            "inspection_type": inspection_type,
            "images_analyzed": len(images_to_analyze),
            "image_paths": images_to_analyze,
            "analysis_goal": analysis_goal,
            "prompt_source": prompt_source,
            "prompt_used": analysis_prompt,
            "analysis_result": analysis_result,
            "timestamp": datetime.now().isoformat(),
        }
        summary = _format_inspection(
            response_data, discovery_image_limit if discovery_sampling_limited else None
        )
        updated_analysis_data = {**analysis_data, "visual_inspection_results": response_data}
        response_content = _apply_inspection_review(updated_analysis_data, summary)

        return Command(
            update={
                "messages": [
                    _visual_inspect_tool_message(
                        tool_call_id,
                        response_content,
                        artifact=[path for path in images_to_analyze if os.path.exists(path)],
                    )
                ],
                "analysis_data": updated_analysis_data,
            }
        )

    except _InspectionInputError as exc:
        return _inspection_error(tool_call_id, str(exc))
    except Exception as exc:
        logger.exception("Visual inspection tool failed")
        return _inspection_error(tool_call_id, f"Error in visual inspection: {exc}")


def generate_analysis_prompt(goal: str, context: List[str], inspection_type: str) -> str:
    """Generate appropriate analysis prompt based on goal and context"""

    base_prompt = f"""You are an expert behavioral analysis system performing visual inspection.

**Context:** {", ".join(context)}
**Inspection Type:** {inspection_type}

Please analyze the provided images and provide insights relevant to behavioral research.
"""

    if goal == "general_inspection":
        return (
            base_prompt
            + """
**Analysis Tasks:**
1. Describe what you observe in the images
2. Identify any behavioral patterns or notable features
3. Note any experimental setup or environmental conditions
4. Suggest potential analysis approaches based on the visual content
5. Identify any technical issues or quality concerns

Provide a comprehensive but concise analysis suitable for scientific research.
"""
        )

    elif goal == "behavioral_patterns":
        return (
            base_prompt
            + """
**Focus on Behavioral Analysis:**
1. Identify specific behaviors visible in the images
2. Note behavioral states or transitions
3. Observe movement patterns or postures
4. Identify any behavioral context or triggers
5. Suggest relevant behavioral metrics to track

Focus on behaviors that would be important for scientific analysis.
"""
        )

    elif goal == "experimental_setup":
        return (
            base_prompt
            + """
**Focus on Experimental Context:**
1. Identify the experimental paradigm or setup
2. Note environmental conditions and features
3. Identify experimental apparatus or equipment
4. Note any experimental conditions or treatments
5. Assess experimental validity and controls

Focus on understanding the experimental context and methodology.
"""
        )

    elif goal == "data_quality":
        return (
            base_prompt
            + """
**Focus on Data Quality Assessment:**
1. Assess image/video quality and clarity
2. Identify potential tracking or analysis challenges
3. Note any artifacts, noise, or technical issues
4. Assess lighting, contrast, and visibility
5. Suggest quality improvements if needed

Focus on technical aspects that affect analysis quality.
"""
        )

    elif goal == "plot_analysis":
        return (
            base_prompt
            + """
**Focus on Plot/Visualization Analysis:**
1. Interpret the data shown in the plots
2. Identify trends, patterns, or anomalies
3. Assess the quality and clarity of visualizations
4. Note any statistical or analytical insights
5. Suggest improvements or additional analyses

Focus on understanding and interpreting the plotted data.
"""
        )

    else:
        return (
            base_prompt
            + f"""
**Custom Goal:** {goal}

Please provide a detailed analysis focused on this specific goal while considering the visual content and context provided.
"""
        )
