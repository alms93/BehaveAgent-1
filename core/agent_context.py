"""Build deterministic prompt context from experiment state.

The agent receives pending approvals, reusable models and active data
without a separate model call.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from core import state_store
from core.context_budget import (
    AGENT_CONTEXT_CHAR_BUDGET,
)
from core.experiment_design import experiment_design_context_lines
from core.message_utils import raw_message_text
from core.runtime_settings import optional_tool_enabled
from core.state_utils import (
    get_pending_actions,
    pointing_mask_is_usable,
    pointing_point_is_usable,
)
from core.tracking_dataset_registry import list_accepted_tracking_datasets
from core.tracking_schema import preferred_coordinate_path, tracking_result_has_coordinates

DISCOVERY_ANALYSIS_WORKER_PROFILE = "discovery_analysis_worker"


def is_discovery_analysis_worker(analysis_data: dict[str, Any] | None) -> bool:
    """Return whether this graph turn is an isolated Discovery analysis task."""
    data = analysis_data if isinstance(analysis_data, dict) else {}
    return data.get("_agent_prompt_profile") == DISCOVERY_ANALYSIS_WORKER_PROFILE


def last_user_text(messages: list[Any] | tuple[Any, ...] | None) -> str:
    for message in reversed(messages or []):
        role = str(getattr(message, "type", "") or getattr(message, "role", "")).lower()
        class_name = message.__class__.__name__.lower()
        if role == "human" or class_name == "humanmessage":
            text = raw_message_text(message)
            if text:
                return text
    return ""


def human_message_count(messages: list[Any] | tuple[Any, ...] | None) -> int:
    """Count real user messages in a graph conversation."""
    count = 0
    for message in messages or []:
        role = str(getattr(message, "type", "") or getattr(message, "role", "")).lower()
        class_name = message.__class__.__name__.lower()
        if role == "human" or class_name == "humanmessage":
            count += 1
    return count


def model_decision_autonomy_allowed(
    analysis_data: dict[str, Any] | None = None,
    messages: list[Any] | tuple[Any, ...] | None = None,
) -> bool:
    """Whether this run may choose reuse versus fresh training without pausing.

    Discovery Mode is an explicit autonomous workflow, and so is a run under the
    autonomous review policy (setting ``review/policy``). Regular chat remains
    confirmation-first unless the latest user request explicitly asks the agent
    to run the analysis automatically or make the decisions itself.
    """
    data = analysis_data if isinstance(analysis_data, dict) else {}
    from core.learning_ledger import review_policy

    if review_policy(data) == "autonomous":
        return True
    discovery = data.get("discovery")
    if isinstance(discovery, dict) and bool(discovery.get("active")):
        return True

    text = " ".join(last_user_text(messages).lower().split())
    if not text:
        return False
    if re.search(r"\bautonom(?:ous|ously)\b", text):
        return True
    return any(
        phrase in text
        for phrase in (
            "analyze automatically",
            "analyse automatically",
            "analysis automatically",
            "run automatically",
            "do this automatically",
            "do the analysis automatically",
            "make the decisions yourself",
            "decide for yourself",
            "choose for me",
            "without asking me",
            "without my input",
            "without user input",
            "without input from me",
            "without further confirmation",
        )
    )


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in terms)


def _explicit_pointing_qa_acceptance(text: str) -> bool:
    normalized = " ".join(str(text or "").strip().lower().split())
    if normalized in {
        "accept",
        "use anyway",
        "use it anyway",
        "good enough",
        "manual accept",
        "proceed anyway",
        "continue anyway",
    }:
        return True
    return _has_any(
        normalized,
        (
            "accept the qa",
            "accept this qa",
            "accept the mask",
            "accept the pointing",
            "use the failed mask anyway",
            "use the blocked mask anyway",
            "proceed despite the qa",
            "continue despite the qa",
        ),
    )


def _looks_like_video_segmentation(text: str) -> bool:
    return _has_any(
        text,
        (
            "video segmentation",
            "segment video",
            "through the video",
            "whole video",
            "all frames",
            "every frame",
            "moving object",
            "moving objects",
            "tracked object",
            "tracked objects",
            "segment tracked",
        ),
    )


def _looks_like_pointing_request(text: str) -> bool:
    # Match prose words, not substrings in filenames such as Image64.mp4.
    text = re.sub(r"\S+\.(?:mp4|avi|mov|mkv|png|jpe?g|tiff?)\b", "", text, flags=re.IGNORECASE)
    if _looks_like_video_segmentation(text):
        return False
    # Interaction/proximity between moving subjects is a tracking-analysis task,
    # not evidence that static geometry must be grounded.  Route to pointing only
    # when the request also names a genuinely static spatial target.
    if _has_any(
        text,
        ("track", "trajectory", "pose", "body_center", "body center", "centroid"),
    ) and not _has_any(
        text,
        (
            "landmark",
            "corner",
            "arena",
            "zone",
            "roi",
            "object mask",
            "region mask",
            "static",
            "single frame",
            "this frame",
            "image",
        ),
    ):
        return False
    if _has_any(
        text,
        (
            "pointing",
            "landmark",
            "corner",
            "arena",
            "boundary",
            "scale marker",
            "static",
            "single frame",
            "this frame",
            "image",
            "zone",
            "object mask",
            "region mask",
            "interaction",
            "distance to",
            "time in zone",
            "occupancy",
        ),
    ):
        return True
    return _has_any(text, ("segment", "mask", "outline")) and not _has_any(
        text,
        ("video", "frames", "tracked", "moving", "trajectory"),
    )


def _looks_like_end_to_end_analysis(text: str) -> bool:
    """Route explicit complete workflows above any individual subtask keyword."""
    return _has_any(
        text,
        (
            "end to end",
            "end-to-end",
            "complete experiment",
            "complete analysis",
            "full analysis",
            "work autonomously",
            "autonomously perform",
        ),
    ) and _has_any(
        text,
        (
            "analyze",
            "analyse",
            "analysis",
            "experiment",
            "process all",
            "quantify",
        ),
    )


def _looks_like_preview_approval(text: str) -> bool:
    lowered = text.lower()
    if _has_any(
        lowered,
        ("not ok", "not okay", "not good", "bad preview", "wrong model", "doesn't work", "does not work"),
    ):
        return False
    if _has_any(lowered, ("looks good", "that one", "previewed model")):
        return True
    return bool(re.search(r"\b(use|run|approve|approved|ok|okay)\b", lowered))


def _looks_like_fresh_training_confirmation(text: str) -> bool:
    normalized = " ".join(text.lower().split())
    return normalized in {
        "yes",
        "y",
        "yes please",
        "ok",
        "okay",
        "go ahead",
        "please do",
        "do it",
    } or _has_any(
        normalized,
        ("train fresh", "fresh model", "start training"),
    )


def _active_video_name(data: dict[str, Any]) -> str:
    path = data.get("active_video_path") or data.get("video_path")
    return os.path.basename(str(path)) if path else "none"


def _active_scene(data: dict[str, Any]) -> dict[str, Any]:
    context = state_store.read_memory(data)
    if not isinstance(context, dict):
        return {}
    active_name = _active_video_name(data)
    video_scene = context.get("video_scene") or {}
    if isinstance(video_scene, dict):
        for key in (active_name, os.path.splitext(active_name)[0]):
            item = video_scene.get(key)
            if isinstance(item, dict) and item:
                return item
    scene = context.get("scene")
    if isinstance(scene, dict) and scene:
        return scene
    return {}


def _scene_subject_count(scene: dict[str, Any]) -> int | None:
    try:
        count = int(scene.get("num_subjects"))
    except Exception:
        return None
    return count if count > 0 else None


def _scene_line(data: dict[str, Any]) -> str | None:
    scene = _active_scene(data)
    if not scene:
        return None
    bits: list[str] = []
    count = _scene_subject_count(scene)
    species = str(scene.get("species") or "subject").strip()
    if count:
        bits.append(f"{count} {species}(s)")
    elif species:
        bits.append(species)
    camera = scene.get("camera_angle")
    if camera:
        bits.append(str(camera))
    if not bits:
        return None
    return "- Observed scene: " + "; ".join(bits)


def _short_text(value: Any, max_chars: int = 220) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def _latest_visual_inspection_line(data: dict[str, Any]) -> str | None:
    context = state_store.read_memory(data)
    result = data.get("visual_inspection_results") or context.get("visual_inspection_results")
    if isinstance(result, dict) and result.get("analysis_result"):
        from core.message_utils import visual_inspect_summary_for_context

        scope = {
            key: result[key]
            for key in ("video_path", "frame_indices", "analysis_goal", "intended_use", "custom_prompt")
            if result.get(key) is not None
        }
        if not scope.get("video_path"):
            scope["image_paths"] = result.get("image_paths", [])[:3]
        # Old records did not store the source or intended use separately.
        # Preserve their prompt as evidence, without guessing source identity.
        if not scope.get("intended_use"):
            scope["recorded_prompt"] = _short_text(result.get("prompt_used"), 450)
        return (
            "- Latest visual inspection (reuse only for matching source/features/use): "
            + _short_text(json.dumps(scope, ensure_ascii=False), 1200)
            + "\n"
            + visual_inspect_summary_for_context(str(result["analysis_result"]))
        )
    summary = context.get("visual_inspection_context_summary")
    if not isinstance(summary, str) or not summary.strip():
        summary = data.get("visual_inspection_context_summary")
    if not isinstance(summary, str) or not summary.strip():
        result = context.get("visual_inspection_results") or data.get("visual_inspection_results")
        if isinstance(result, dict):
            analysis_result = result.get("analysis_result")
            if isinstance(analysis_result, str) and analysis_result.strip():
                try:
                    from core.message_utils import visual_inspect_descriptive_summary_for_context

                    summary = visual_inspect_descriptive_summary_for_context(analysis_result)
                except Exception:
                    summary = ""
    summary = _short_text(summary, max_chars=1000)
    if not summary:
        return None
    return f"- Latest visual inspection: {summary}"


def _named_items(values: Any, max_items: int = 4) -> list[str]:
    if not isinstance(values, list):
        return []
    names: list[str] = []
    for item in values:
        if isinstance(item, dict):
            name = item.get("name") or item.get("label")
        else:
            name = item
        if name:
            names.append(str(name))
        if len(names) >= max_items:
            break
    return names


def _paradigm_state_lines(data: dict[str, Any]) -> list[str]:
    context = state_store.read_memory(data)
    if not isinstance(context, dict):
        return []
    paradigm = context.get("paradigm")
    if not isinstance(paradigm, dict) or not paradigm:
        return []

    label = paradigm.get("label") or paradigm.get("paradigm_label")
    family = paradigm.get("family") or paradigm.get("paradigm_family")
    confidence = paradigm.get("confidence") or paradigm.get("overall_confidence")
    if not label:
        return []

    bits = [f"- Paradigm: `{label}`"]
    details: list[str] = []
    if family:
        details.append(f"family=`{family}`")
    if confidence:
        details.append(f"confidence=`{confidence}`")
    scene = _active_scene(data)
    state = context.get("paradigm_state")
    if not isinstance(state, dict):
        state = {}
    saved_path = state.get("artifact") or state.get("saved_path")
    if not saved_path and isinstance(scene, dict):
        saved_path = scene.get("saved_path")
    if details:
        bits[0] += " (" + ", ".join(details) + ")"
    if saved_path:
        bits[0] += f"; artifact=`{saved_path}`"

    if isinstance(scene, dict) and scene.get("arena_description"):
        bits.append(f"- Arena: {_short_text(scene.get('arena_description'))}")

    goals = _named_items(state.get("behavioral_goals"), max_items=3)
    if goals:
        bits.append(f"- Behavioral goals: {'; '.join(goals)}")
    suggested = _named_items(state.get("suggested_features"), max_items=4)
    if suggested:
        bits.append(f"- Suggested tracking features: {'; '.join(suggested)}")
    return bits


def _video_count(data: dict[str, Any]) -> int:
    videos = (data.get("video_metadata") or {}).get("videos") or {}
    return len(videos) if isinstance(videos, dict) else 0


def _video_inventory_entries(data: dict[str, Any]) -> dict[str, Any]:
    metadata = data.get("video_metadata") or {}
    videos = metadata.get("videos") if isinstance(metadata, dict) else {}
    if isinstance(videos, dict) and videos:
        return {str(name): info for name, info in videos.items()}

    inventory = data.get("video_inventory") or {}
    videos = inventory.get("videos") if isinstance(inventory, dict) else {}
    if isinstance(videos, dict) and videos:
        return {str(name): info for name, info in videos.items()}
    return {}


def _video_inventory_status(info: Any) -> str:
    if not isinstance(info, dict):
        return "unknown"
    status = info.get("tracking_status") or info.get("status")
    if status:
        return str(status)
    if info.get("processed"):
        return "processed"
    return "pending"


def _video_inventory_line(data: dict[str, Any], max_items: int = 8) -> str | None:
    videos = _video_inventory_entries(data)
    if not videos:
        return None

    active_name = _active_video_name(data)
    ordered_names: list[str] = []
    if active_name in videos:
        ordered_names.append(active_name)
    ordered_names.extend(name for name in sorted(videos) if name != active_name)

    entries = [f"{name} [{_video_inventory_status(videos.get(name))}]" for name in ordered_names[:max_items]]
    omitted = len(ordered_names) - len(entries)
    if omitted > 0:
        entries.append(f"...and {omitted} more")
    return "- Videos: " + ", ".join(entries)


def _experiment_file_inventory_line(data: dict[str, Any], max_items: int = 8) -> str | None:
    """Summarize non-video experiment inputs through the canonical SDK inventory."""

    try:
        # Import lazily: AnalysisSDK owns file discovery and this prompt module
        # should not create a second, subtly different filesystem scanner.
        from core.analysis_sdk import AnalysisSDK

        files = AnalysisSDK(data).list_experiment_files()
    except Exception:
        return None
    if not files:
        return None
    kind_counts: dict[str, int] = {}
    for item in files:
        kind = str(item.get("kind") or "data_file")
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
    counts = ", ".join(f"{count} {kind}" for kind, count in sorted(kind_counts.items()))
    examples = [
        f"{item.get('label') or item.get('id')} [{item.get('kind') or 'data_file'}]"
        for item in files[:max_items]
    ]
    omitted = len(files) - len(examples)
    if omitted > 0:
        examples.append(f"...and {omitted} more")
    return (
        f"- Experiment files: {len(files)} ({counts}). "
        + ", ".join(examples)
        + ". Resolve exact paths with `list_experiment_files()`."
    )


def _completed_tracking_count(
    data: dict[str, Any],
    coordinate_artifacts: list[dict[str, Any]] | None = None,
) -> int:
    tracking_state = data.get("tracking_state") or {}
    status = tracking_state.get("tracking_status") or {}
    results = tracking_state.get("tracking_results") or {}
    completed = (
        sum(
            1
            for name, value in status.items()
            if value == "completed" and tracking_result_has_coordinates(results.get(name))
        )
        if isinstance(status, dict)
        else 0
    )
    artifacts = (
        coordinate_artifacts if coordinate_artifacts is not None else _tracking_coordinate_artifacts(data)
    )
    return max(completed, len(artifacts))


def _tracking_result_count(
    data: dict[str, Any],
    coordinate_artifacts: list[dict[str, Any]] | None = None,
) -> int:
    tracking_state = data.get("tracking_state") or {}
    results = tracking_state.get("tracking_results") if isinstance(tracking_state, dict) else {}
    count = (
        sum(tracking_result_has_coordinates(item) for item in results.values())
        if isinstance(results, dict)
        else 0
    )
    artifacts = (
        coordinate_artifacts if coordinate_artifacts is not None else _tracking_coordinate_artifacts(data)
    )
    return max(count, len(artifacts))


def _tracking_coordinate_artifacts(data: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        from core.artifact_registry import build_artifact_registry

        # Raw/filtered files are representations of one result, not two runs.
        by_video = {}
        for item in build_artifact_registry(data):
            if item.get("kind") == "tracking_coordinates" and item.get("exists"):
                key = item.get("source_video") or item.get("label") or item["path"]
                by_video.setdefault(key, item)
        return list(by_video.values())
    except Exception:
        return []


def _short_path(path: Any, limit: int = 180) -> str:
    text = str(path or "").strip()
    if len(text) <= limit:
        return text
    return "..." + text[-max(0, limit - 3) :]


def _tracking_artifact_lines(
    data: dict[str, Any],
    max_items: int = 3,
    coordinate_artifacts: list[dict[str, Any]] | None = None,
) -> list[str]:
    active_name = _active_video_name(data)
    items: list[tuple[str, dict[str, Any]]] = []
    tracking_state = data.get("tracking_state") or {}
    results = tracking_state.get("tracking_results") if isinstance(tracking_state, dict) else {}
    if isinstance(results, dict):
        if active_name in results and isinstance(results[active_name], dict):
            items.append((active_name, results[active_name]))
        for name, item in results.items():
            if len(items) >= max_items:
                break
            if name == active_name or not isinstance(item, dict):
                continue
            items.append((str(name), item))

    lines: list[str] = []
    for name, item in items[:max_items]:
        if not tracking_result_has_coordinates(item):
            if item.get("error"):
                lines.append(f"- Tracking failed for `{name}`: {str(item['error'])[:250]}")
            continue
        overlay_info = item.get("tracking_overlay") or item.get("overlay_source") or {}
        rendered_overlay = (
            item.get("output_video") or item.get("overlay_video") or overlay_info.get("rendered_video")
        )
        overlay_status = (
            f"rendered_overlay=`{_short_path(rendered_overlay)}`"
            if rendered_overlay
            else "rendered_overlay=none; live_overlay_from_coordinates=true"
        )
        labels = item.get("labels") or []
        label_count = len(labels) if isinstance(labels, list) else "unknown"
        bits = [
            f"tracking artifact `{name}`: labels={label_count}",
            overlay_status,
            "load with `get_accepted_tracking_dataset(video)` or `load_tracking_dataset(video=video)`",
        ]
        lines.append("- " + "; ".join(bits))

    seen_paths = {
        str(preferred_coordinate_path(item.get("coordinate_paths") or {}) or "")
        for _, item in items
        if isinstance(item, dict)
    }
    artifacts = (
        coordinate_artifacts if coordinate_artifacts is not None else _tracking_coordinate_artifacts(data)
    )
    for artifact in artifacts:
        if len(lines) >= max_items:
            break
        path = str(artifact.get("path") or "")
        if path in seen_paths:
            continue
        label_count = (
            len(artifact.get("labels") or []) if isinstance(artifact.get("labels"), list) else "unknown"
        )
        bits = [
            f"tracking artifact `{artifact.get('label') or 'tracking'}`: labels={label_count}",
            "rendered_overlay=none; live_overlay_from_coordinates=true",
            "load with `get_accepted_tracking_dataset(video)` or `load_tracking_dataset(video=video)`",
        ]
        lines.append("- " + "; ".join(bits))
    return lines


def _accepted_tracking_dataset_lines(data: dict[str, Any], *, max_items: int = 4) -> list[str]:
    records = list_accepted_tracking_datasets(data)
    if not records:
        return []

    # A first-N registry preview is misleading for experiment-scale analyses:
    # insertion or lexicographic order can place every preview item in one
    # condition.  Group records by their actual coordinate schema so the compact
    # context communicates full coverage without enumerating every video.
    schemas: dict[tuple[str, tuple[str, ...], tuple[str, ...]], list[dict[str, Any]]] = {}
    for record in records:
        labels = tuple(str(item) for item in (record.get("labels") or []))
        filters = tuple(str(item) for item in (record.get("filters_applied") or []))
        signature = (str(record.get("coordinate_key") or "unknown"), labels, filters)
        schemas.setdefault(signature, []).append(record)

    lines = [
        f"- {len(records)} accepted tracking dataset(s) are available across "
        f"{len(schemas)} coordinate schema(s). Use `list_accepted_tracking_datasets()` "
        "to enumerate the complete registry; the examples below are representative, not exhaustive."
    ]
    ordered = sorted(
        schemas.items(),
        key=lambda item: (-len(item[1]), item[0][0], item[0][1]),
    )
    for (coordinate_key, labels, filters), group in ordered[:max_items]:
        examples = []
        for item in group[:2]:
            dataset_id = str(item.get("id") or "tracking_dataset")
            video = str(item.get("video") or "").strip()
            examples.append(f"{dataset_id} ({video})" if video else dataset_id)
        labels_text = ", ".join(labels) if labels else "unspecified"
        filters_text = ", ".join(filters) if filters else "none"
        notes = next(
            (
                [str(note) for note in record.get("notes") or [] if str(note).strip()]
                for record in group
                if record.get("notes")
            ),
            [],
        )
        semantic_note = next(
            (note for note in notes if "semantic" in note.lower()),
            "",
        )
        note_text = f" Semantics: {semantic_note}" if semantic_note else ""
        lines.append(
            f"- Accepted tracking schema: {len(group)} dataset(s); key=`{coordinate_key}`; "
            f"labels=[{labels_text}]; filters=[{filters_text}]; example dataset(s)="
            f"{', '.join(examples)}.{note_text} Reuse the accepted selection; do not switch "
            "raw/filtered unless the user accepts a new dataset."
        )
    if len(schemas) > max_items:
        lines.append(
            f"- {len(schemas) - max_items} additional accepted coordinate schema(s) remain "
            "available through `list_accepted_tracking_datasets()`."
        )
    return lines


def _derived_artifact_lines(data: dict[str, Any], *, max_items: int = 5) -> list[str]:
    context = state_store.read_memory(data)
    registry = context.get("derived_artifacts") if isinstance(context, dict) else {}
    if not isinstance(registry, dict):
        return []
    lines: list[str] = []
    for record in list(registry.values())[:max_items]:
        if not isinstance(record, dict):
            continue
        rid = str(record.get("id") or "derived_artifact")
        artifact_type = str(record.get("artifact_type") or "derived")
        scope = record.get("scope") if isinstance(record.get("scope"), dict) else {}
        video = scope.get("video")
        video_part = f" for {video}" if video else ""
        depends = record.get("depends_on") if isinstance(record.get("depends_on"), dict) else {}
        depends_parts = []
        for key in ("tracking", "geometry", "behavior_rules", "calibration"):
            value = depends.get(key)
            if value in (None, "", [], {}):
                continue
            if isinstance(value, list):
                text = ",".join(str(item) for item in value[:3])
            else:
                text = str(value)
            depends_parts.append(f"{key}={text}")
        depends_part = f", depends: {'; '.join(depends_parts)}" if depends_parts else ""
        qa = record.get("qa_status")
        qa_part = f", QA={qa}" if qa else ""
        lines.append(
            f"- Derived artifact available: `{rid}` {artifact_type}{video_part}{qa_part}{depends_part}. "
            "Match type/scope/dependencies/parameters with "
            "`find_compatible_derived_artifact(...)`, then reuse via "
            "`get_derived_artifact(...)`; inspect manifest paths only when needed."
        )
    return lines


def _pointing_result_count(data: dict[str, Any]) -> int:
    context = state_store.read_memory(data)
    points = context.get("pointing_points") or {}
    masks = context.get("pointing_masks") or {}
    usable_mask_count = (
        sum(1 for item in masks.values() if pointing_mask_is_usable(item)) if isinstance(masks, dict) else 0
    )
    usable_point_count = (
        sum(1 for item in points.values() if pointing_point_is_usable(item))
        if isinstance(points, dict)
        else 0
    )
    return usable_point_count + usable_mask_count


def _pointing_frame_batches(data: dict[str, Any]) -> dict[str, Any]:
    context = state_store.read_memory(data)
    batches = context.get("pointing_frame_points") if isinstance(context, dict) else {}
    return batches if isinstance(batches, dict) else {}


def _pointing_frame_batch_count(data: dict[str, Any]) -> int:
    return len(_pointing_frame_batches(data))


def _pointing_frame_batch_lines(data: dict[str, Any], *, max_items: int = 4) -> list[str]:
    lines: list[str] = []
    for batch_id, batch in list(_pointing_frame_batches(data).items())[:max_items]:
        if not isinstance(batch, dict):
            continue
        targets = batch.get("targets") if isinstance(batch.get("targets"), list) else []
        target_count = len(targets)
        bits = [
            f"pointing frame batch `{batch_id}`",
            f"frames={batch.get('frame_count') or len(batch.get('frame_indices') or [])}",
            f"points={batch.get('point_count')}",
            f"missing={batch.get('missing_count', 0)}",
        ]
        if target_count:
            bits.append(f"targets={target_count}")
        coordinates_path = batch.get("coordinates_path")
        if coordinates_path:
            bits.append(f"coordinates=`{coordinates_path}`")
        bits.append("load JSON in `python_repl_tool` when needed")
        lines.append("- " + "; ".join(str(bit) for bit in bits if bit is not None))
    return lines


def _accepted_geometry_lines(data: dict[str, Any], *, max_items: int = 4) -> list[str]:
    context = state_store.read_memory(data)
    registry = context.get("accepted_geometries") if isinstance(context, dict) else {}
    if not isinstance(registry, dict):
        return []
    records = [item for item in registry.values() if isinstance(item, dict)]
    if not records:
        return []
    videos: set[str] = set()
    for item in records:
        scope = item.get("scope") if isinstance(item.get("scope"), dict) else {}
        video = str(item.get("video") or scope.get("video") or "").strip()
        if video:
            videos.add(video)
    kinds: dict[str, int] = {}
    for item in records:
        kind = str(item.get("kind") or "geometry")
        kinds[kind] = kinds.get(kind, 0) + 1
    lines: list[str] = [
        f"- Accepted geometry registry: {len(records)} record(s) across {len(videos)} video(s); "
        + ", ".join(f"{kind}={count}" for kind, count in sorted(kinds.items()))
        + ". Use `list_accepted_geometries()` for the complete per-video registry."
    ]
    for geometry in records[:max_items]:
        if not isinstance(geometry, dict):
            continue
        gid = str(geometry.get("id") or "geometry")
        kind = str(geometry.get("kind") or "geometry")
        scope = geometry.get("scope") if isinstance(geometry.get("scope"), dict) else {}
        video = geometry.get("video") or scope.get("video")
        video_part = f" for {video}" if video else ""
        bounds = _format_bounds_px(geometry.get("bounds_px"))
        bounds_part = f", bounds_px={bounds}" if bounds else ""
        qa = geometry.get("qa_status")
        qa_part = f", QA={qa}" if qa else ""
        labels = scope.get("labels") if isinstance(scope.get("labels"), list) else []
        labels_part = f", labels={','.join(str(item) for item in labels[:6])}" if labels else ""
        lines.append(
            f"- Accepted geometry available: `{gid}` {kind}{video_part}{bounds_part}{labels_part}{qa_part}. "
            "Reuse it; do not rerun pointing unless the user asks to refine."
        )
    return lines


def _segmentation_track_lines(data: dict[str, Any], *, max_items: int = 4) -> list[str]:
    """Summarize temporal mask tracks through the canonical SDK registry."""
    try:
        from core.analysis_sdk import AnalysisSDK

        tracks = AnalysisSDK(data).list_segmentation_masks()
    except Exception:
        return []
    if not tracks:
        return []
    representations: dict[str, int] = {}
    videos: set[str] = set()
    for item in tracks:
        representation = str(item.get("representation") or "temporal_mask_track")
        representations[representation] = representations.get(representation, 0) + 1
        source_video = str(item.get("source_video") or "").strip()
        if source_video:
            videos.add(Path(source_video).name)
    lines = [
        f"- Accepted temporal segmentation registry: {len(tracks)} mask track(s) "
        f"across {len(videos)} video(s); "
        + ", ".join(f"{representation}={count}" for representation, count in sorted(representations.items()))
        + ". Use `list_segmentation_masks()` and "
        "`load_segmentation_mask_frame(frame_index, dataset_id=...)` for "
        "frame-indexed object geometry."
    ]
    for item in tracks[:max_items]:
        labels = item.get("object_labels") or []
        label_part = f", objects={','.join(str(value) for value in labels[:4])}" if labels else ""
        lines.append(
            f"- Temporal mask track available: `{item.get('id')}` for "
            f"{Path(str(item.get('source_video') or item.get('label') or '')).name}"
            f", representation={item.get('representation') or 'temporal_mask_track'}"
            f"{label_part}. Reuse this frame-indexed track."
        )
    return lines


def _format_bounds_px(bounds: Any) -> str:
    if not isinstance(bounds, dict):
        return ""
    try:
        left = _format_px(bounds["left"])
        top = _format_px(bounds["top"])
        right = _format_px(bounds["right"])
        bottom = _format_px(bounds["bottom"])
    except Exception:
        return ""
    return f"({left},{top})-({right},{bottom})"


def _format_px(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.2f}".rstrip("0").rstrip(".")


def _pending_preview(data: dict[str, Any]) -> dict[str, Any] | None:
    pending = get_pending_actions(data)
    for action_type in (
        "tracking_model_preview",
        "tracking_model_reuse",
    ):
        preview = pending.get(action_type)
        if isinstance(preview, dict) and preview and not isinstance(preview.get("approved_selection"), dict):
            return preview
    return None


def _approved_tracking_model_selection(
    data: dict[str, Any],
) -> dict[str, Any] | None:
    pending = get_pending_actions(data)
    for action_type in ("tracking_model_preview", "tracking_model_reuse"):
        item = pending.get(action_type)
        approval = item.get("approved_selection") if isinstance(item, dict) else None
        if isinstance(approval, dict):
            return approval
    return None


def tracking_model_approval(
    data: dict[str, Any],
    messages: list[Any] | tuple[Any, ...] | None = None,
) -> dict[str, Any] | None:
    """Return stored approval or recover one proven by an older tool result."""
    stored = _approved_tracking_model_selection(data)
    if stored or not messages:
        return stored

    pending = get_pending_actions(data)
    decision = pending.get("tracking_model_preview")
    if not isinstance(decision, dict):
        decision = pending.get("tracking_model_reuse")
    if not isinstance(decision, dict):
        return None
    candidates = [
        str(item.get("id") or "").strip()
        for item in (decision.get("candidates") or [])
        if isinstance(item, dict) and str(item.get("id") or "").strip()
    ]
    if not candidates:
        return None
    try:
        created_count = int(decision.get("user_message_count_at_creation", 0))
    except (TypeError, ValueError):
        created_count = 0

    user_count = 0
    calls: dict[str, dict[str, Any]] = {}
    for message in messages:
        role = str(getattr(message, "type", "") or getattr(message, "role", "")).lower()
        class_name = message.__class__.__name__.lower()
        if role == "human" or class_name == "humanmessage":
            user_count += 1
            continue

        if role == "ai" or class_name == "aimessage":
            if user_count <= created_count:
                continue
            for call in getattr(message, "tool_calls", None) or []:
                if isinstance(call, dict):
                    name = str(call.get("name") or "")
                    args = call.get("args") or {}
                    call_id = str(call.get("id") or call.get("tool_call_id") or "")
                else:
                    name = str(getattr(call, "name", "") or "")
                    args = getattr(call, "args", {}) or {}
                    call_id = str(getattr(call, "id", "") or getattr(call, "tool_call_id", ""))
                if name != "tracking_and_pose_estimation" or not isinstance(args, dict):
                    continue
                action = str(args.get("model_reuse_action") or "")
                action_family = (
                    "fine_tune"
                    if action in {"fine_tune_existing", "fine_tune_previewed"}
                    else "use"
                    if action in {"use_existing", "use_previewed"}
                    else ""
                )
                called_model_id = str(args.get("model_id") or "").strip()
                matched_model_id = next(
                    (
                        candidate_id
                        for candidate_id in candidates
                        if called_model_id == candidate_id
                        or called_model_id.startswith(candidate_id)
                        or candidate_id.startswith(called_model_id)
                    ),
                    None,
                )
                if call_id and action_family and called_model_id and matched_model_id:
                    calls[call_id] = {
                        "reuse_action": action,
                        "action_family": action_family,
                        "model_id": matched_model_id,
                        "request_fingerprint": str(decision.get("request_fingerprint") or ""),
                        "approved_user_message_count": user_count,
                        "recovered_from_history": True,
                    }
            continue

        if role == "tool" or class_name == "toolmessage":
            call_id = str(getattr(message, "tool_call_id", "") or "")
            approval = calls.get(call_id)
            if not approval:
                continue
            content = raw_message_text(message).lower()
            if "still waiting for your saved-model decision" not in content:
                return approval
    return None


def _tracking_model_reuse_memory(data: dict[str, Any]) -> str:
    context = state_store.read_memory(data)
    memory = context.get("tracking_model_reuse_memory") if isinstance(context, dict) else ""
    return " ".join(str(memory or "").split())


def _pending_anchor_review(data: dict[str, Any]) -> dict[str, Any] | None:
    pending = get_pending_actions(data)
    review = pending.get("anchor_review")
    if isinstance(review, dict) and review.get("anchor_review_required"):
        return review
    return None


def _pending_tracking_training(data: dict[str, Any]) -> dict[str, Any] | None:
    pending = get_pending_actions(data)
    item = pending.get("tracking_training_required")
    return item if isinstance(item, dict) and item else None


def _pending_pointing_visual_qa(data: dict[str, Any]) -> dict[str, Any] | None:
    context = state_store.read_memory(data)
    qa = context.get("pointing_visual_qa")
    if not isinstance(qa, dict) or qa.get("status") not in {"pending", "partial", "fail", "uncertain"}:
        return None
    return qa


def _preview_ids(preview: dict[str, Any] | None) -> list[str]:
    if not isinstance(preview, dict):
        return []
    ids: list[str] = []
    for item in preview.get("candidates") or []:
        if isinstance(item, dict) and item.get("id"):
            ids.append(str(item["id"]))
    return ids


def resolve_pending_model_candidate_id(
    text: str,
    ids: list[str],
) -> str | None:
    """Resolve an unambiguous natural-language candidate reference."""
    lowered = text.lower().strip()
    numeric = re.fullmatch(r"#?(\d+)", lowered)
    if numeric:
        index = int(numeric.group(1)) - 1
        if 0 <= index < len(ids):
            return ids[index]
    indexed = re.search(
        r"\b(?:option|candidate|model)\s*#?(\d+)\b",
        lowered,
    )
    if indexed:
        index = int(indexed.group(1)) - 1
        if 0 <= index < len(ids):
            return ids[index]
    for model_id in ids:
        model_low = model_id.lower()
        if model_low and (model_low in lowered or model_low[:12] in lowered):
            return model_id

    generic_terms = {
        "approve",
        "candidate",
        "existing",
        "model",
        "name",
        "one",
        "preview",
        "previewed",
        "run",
        "saved",
        "that",
        "the",
        "this",
        "tracking",
        "use",
        "with",
    }
    terms = {
        term
        for term in re.findall(
            r"[a-z0-9]+(?:[-_][a-z0-9]+)*",
            lowered,
        )
        if len(term) >= 4 and term not in generic_terms
    }
    if not terms:
        return None
    scored = [
        (
            sum(term in model_id.lower() for term in terms),
            model_id,
        )
        for model_id in ids
    ]
    best_score = max((score for score, _model_id in scored), default=0)
    matches = [model_id for score, model_id in scored if score == best_score and score > 0]
    if len(matches) == 1:
        return matches[0]
    return None


def infer_agent_intent(
    analysis_data: dict[str, Any] | None = None, messages: list[Any] | None = None
) -> tuple[str, str]:
    """Infer a coarse request class from state and the latest user text."""
    data = analysis_data if isinstance(analysis_data, dict) else {}
    text = last_user_text(messages)
    low = text.lower()

    if _pending_anchor_review(data):
        return "pending_anchor_review", "high"

    approved_selection = tracking_model_approval(data, messages)
    if approved_selection and _has_any(
        low,
        (
            "continue",
            "resume",
            "retry",
            "try again",
            "fixed cuda",
            "fixed gpu",
        ),
    ):
        return "tracking_approved_model_retry", "high"

    training_required = _pending_tracking_training(data)
    if training_required and _looks_like_fresh_training_confirmation(low):
        return "tracking_train_fresh", "high"

    preview = _pending_preview(data)
    preview_ids = _preview_ids(preview)
    if preview:
        explicit_id = resolve_pending_model_candidate_id(
            low,
            preview_ids,
        )
        if _has_any(low, ("train fresh", "fresh model", "ignore saved", "start over")):
            return "tracking_train_fresh", "high"
        if _has_any(low, ("fine tune", "fine-tune", "finetune", "adapt", "not perfect", "needs improvement")):
            return "tracking_model_fine_tune", "high"
        if explicit_id or _looks_like_preview_approval(low):
            confidence = "high" if explicit_id or len(preview_ids) == 1 else "medium"
            return "tracking_existing_model_approval", confidence
        return "tracking_model_preview_waiting", "high"

    if _has_any(low, ("use existing", "saved model", "existing model", "reusable model", "trained model")):
        return "tracking_model_reuse_request", "high"
    if _looks_like_end_to_end_analysis(low):
        return "analysis_request", "high"
    if _has_any(low, ("segment", "mask", "outline")) and _looks_like_video_segmentation(low):
        return "segmentation_request", "medium"
    if _looks_like_pointing_request(low):
        return "pointing_request", "medium"
    if _has_any(low, ("track", "pose", "keypoint", "centroid", "center", "centre", "trajectory")):
        return "tracking_request", "medium"
    if _has_any(low, ("segment", "mask", "outline")):
        return "segmentation_request", "medium"
    if _has_any(low, ("plot", "graph", "quantify", "metric", "analyze", "analyse", "statistics")):
        return "analysis_request", "medium"
    if _has_any(low, ("add data", "add file", "open file", "load video", "import video")):
        return "data_management", "medium"
    if _has_any(low, ("debug", "bug", "fix", "implement", "audit", "code")):
        return "code_development", "medium"
    return "general", "low"


def _pending_action_summary(data: dict[str, Any]) -> str:
    pending = get_pending_actions(data)
    if not pending:
        return "none"
    return ", ".join(sorted(str(key) for key in pending.keys()))


def _frontend_context_lines(
    data: dict[str, Any],
    settings: Any | None,
) -> list[str]:
    if not isinstance(settings, dict):
        return []
    frontend = str(settings.get("frontend/kind") or "").strip().lower()
    if frontend == "cli":
        videos_folder = str((data.get("video_metadata") or {}).get("videos_folder") or "").strip()
        lines = [
            "- Active interface: terminal CLI. Never direct the user to GUI buttons, cards, dialogs, or upload controls.",
            "- CLI data commands: `/add PATH` imports a file and `/files` lists experiment files.",
        ]
        if videos_folder:
            lines.append(f"- Active experiment videos directory: `{videos_folder}`.")
        lines.append(
            "- Treat short affirmative and numbered replies as references to the immediately preceding assistant turn when that interpretation is unambiguous."
        )
        return lines
    if frontend == "gui":
        return ["- Active interface: desktop GUI. UI controls and review dialogs are available."]
    return []


def _disabled_tool_message(label: str) -> str:
    return f"`{label}` is disabled in Settings > Tools; do not call it. Use existing data/core analysis or tell the user this capability must be enabled."


def _recommendation_for_intent(
    intent: str,
    data: dict[str, Any],
    text: str,
    settings: Any | None = None,
    approved_selection: dict[str, Any] | None = None,
) -> str | None:
    preview = _pending_preview(data)
    preview_ids = _preview_ids(preview)
    explicit_id = resolve_pending_model_candidate_id(
        text,
        preview_ids,
    )
    pointing_qa = _pending_pointing_visual_qa(data)

    if pointing_qa:
        if not optional_tool_enabled(settings, "visual_inspect_tool"):
            return "Pointing output has unreviewed overlay images, but `visual_inspect_tool` is disabled. Warn the user before using the points/masks downstream."
        status = str(pointing_qa.get("status") or "pending")
        if status in {"partial", "fail", "uncertain"}:
            retained_masks = [
                str(label) for label in pointing_qa.get("retained_mask_labels") or [] if str(label)
            ]
            limited_masks = [
                str(label) for label in pointing_qa.get("limited_mask_labels") or [] if str(label)
            ]
            deleted_masks = [
                str(label) for label in pointing_qa.get("deleted_mask_labels") or [] if str(label)
            ]
            unresolved_masks = [
                str(label) for label in pointing_qa.get("unresolved_mask_labels") or [] if str(label)
            ]
            retained_points = [
                str(label) for label in pointing_qa.get("retained_point_labels") or [] if str(label)
            ]
            limited_points = [
                str(label) for label in pointing_qa.get("limited_point_labels") or [] if str(label)
            ]
            blocked_points = [
                str(label) for label in pointing_qa.get("blocked_point_labels") or [] if str(label)
            ]
            if _explicit_pointing_qa_acceptance(text):
                return (
                    f"The user appears to accept pointing QA status `{status}`. Proceed only if necessary, "
                    "state the QA caveat clearly, and avoid treating the reference as high-confidence."
                )
            if retained_masks or retained_points:
                repair = deleted_masks + unresolved_masks + blocked_points
                repair_text = f" Rerun or re-inspect only: {', '.join(repair)}." if repair else ""
                usable_parts = []
                if retained_masks:
                    usable_parts.append("masks " + ", ".join(retained_masks))
                if retained_points:
                    usable_parts.append("points " + ", ".join(retained_points))
                limitation_parts = []
                if limited_masks:
                    limitation_parts.append("masks " + ", ".join(limited_masks))
                if limited_points:
                    limitation_parts.append("points " + ", ".join(limited_points))
                limitation_text = (
                    " The following outputs are usable with the stored QA caveat "
                    "and must not be automatically rerun: " + "; ".join(limitation_parts) + "."
                    if limitation_parts
                    else ""
                )
                return (
                    "Pointing QA retained these outputs as usable: "
                    f"{'; '.join(usable_parts)}. Use only those retained outputs; "
                    "do not reconstruct or search for deleted/blocked outputs."
                    f"{limitation_text}"
                    f"{repair_text}"
                )
            return (
                f"The latest pointing QA status is `{status}`. Do not use those points/masks downstream. "
                "Rerun `pointing_tool` with corrected, more specific targets or ask the user for manual correction/acceptance."
            )
        if status == "reviewed":
            if _explicit_pointing_qa_acceptance(text):
                return "The user appears to accept the reviewed pointing output. Proceed with a clear QA caveat if the visual review was not clearly good."
            return (
                "A visual QA review exists for the latest pointing output. Read the stored `last_visual_inspection` result: "
                "proceed only if the review explicitly says the points/masks are usable, otherwise rerun `pointing_tool` with corrected targets or ask the user."
            )
        analysis_goal = str(pointing_qa.get("analysis_goal") or "qa_pointing_landmarks")
        return (
            "Before using the latest pointing points/masks for analysis, call `visual_inspect_tool` "
            'with `inspection_type="images"`, the pending pointing overlay image_paths, '
            f"`analysis_goal={analysis_goal!r}`, and "
            "`custom_prompt=analysis_data['analysis_context']['pointing_visual_qa']['custom_prompt']`."
        )

    if intent == "pending_anchor_review":
        return (
            "Preserve the pending anchor-review action unless the user explicitly requests new grounding or retracking. "
            "For an explicit redo, call tracking_and_pose_estimation with the revised tracking_objects, "
            "model_reuse_action='train_fresh', and force_retrack=True. "
            "Report new grounding only when the tool confirms it ran; a waiting-for-review response is not a completed redo."
        )
    if intent == "tracking_approved_model_retry":
        if not optional_tool_enabled(settings, "tracking_and_pose_estimation"):
            return _disabled_tool_message("Tracking and pose estimation")
        approval = approved_selection or _approved_tracking_model_selection(data) or {}
        action = str(approval.get("reuse_action") or "use_existing")
        model_id = str(approval.get("model_id") or "").strip()
        if model_id:
            return (
                "Retry the already approved tracking request with "
                f"`model_reuse_action={action!r}` and `model_id={model_id!r}`. "
                "Do not ask for model confirmation again."
            )
        return (
            "Retry the already approved tracking request with "
            f"`model_reuse_action={action!r}`. Do not ask for confirmation again."
        )
    if intent == "tracking_existing_model_approval":
        if not optional_tool_enabled(settings, "tracking_and_pose_estimation"):
            return _disabled_tool_message("Tracking and pose estimation")
        if explicit_id:
            return f'Call `tracking_and_pose_estimation` with `model_reuse_action="use_existing"`, `model_id="{explicit_id}"`.'
        if len(preview_ids) == 1:
            return 'Call `tracking_and_pose_estimation` with `model_reuse_action="use_previewed"`.'
        return "Ask for the specific `model_id`; multiple previews are pending."
    if intent == "tracking_model_fine_tune":
        if not optional_tool_enabled(settings, "tracking_and_pose_estimation"):
            return _disabled_tool_message("Tracking and pose estimation")
        if explicit_id:
            return f'Call `tracking_and_pose_estimation` with `model_reuse_action="fine_tune_existing"`, `model_id="{explicit_id}"`.'
        if len(preview_ids) == 1:
            return 'Call `tracking_and_pose_estimation` with `model_reuse_action="fine_tune_previewed"`.'
        return "Ask which previewed `model_id` should be fine-tuned."
    if intent == "tracking_train_fresh":
        if not optional_tool_enabled(settings, "tracking_and_pose_estimation"):
            return _disabled_tool_message("Tracking and pose estimation")
        return 'Call `tracking_and_pose_estimation` with `model_reuse_action="train_fresh"`.'
    if intent == "tracking_model_reuse_request":
        if not optional_tool_enabled(settings, "tracking_and_pose_estimation"):
            return _disabled_tool_message("Tracking and pose estimation")
        return 'Call `tracking_and_pose_estimation` with `model_reuse_action="use_existing"`; let the tool preview compatible models.'
    if intent == "tracking_model_preview_waiting":
        return "Wait for the user's saved-model choice; do not train fresh unless asked."
    if intent == "tracking_request":
        if not optional_tool_enabled(settings, "tracking_and_pose_estimation"):
            return _disabled_tool_message("Tracking and pose estimation")
        count = _scene_subject_count(_active_scene(data))
        if count:
            return (
                "Use `tracking_and_pose_estimation` for the requested keypoint tracking. "
                f"Observed active-video subject count is {count}; use that count when the user asks to track all animals/subjects."
            )
        return "Use `tracking_and_pose_estimation` for the requested keypoint tracking."
    if intent == "pointing_request":
        if not optional_tool_enabled(settings, "pointing_tool"):
            return _disabled_tool_message("Pointing and image segmentation")
        return "Use `pointing_tool`; pass separate `segmentation_targets` entries for multiple static objects or regions."
    if intent == "segmentation_request":
        if not optional_tool_enabled(settings, "NEUROSAM"):
            return _disabled_tool_message("Video segmentation")
        return "Use `NEUROSAM` for video-wide/tracked object masks; use `pointing_tool` only for points/keypoints on specific or sampled frames, not for whole-video tracking."
    if intent == "analysis_request":
        return None
    return None


def _pointing_request_notes(text: str, data: dict[str, Any]) -> list[str]:
    low = text.lower()
    notes: list[str] = []
    if (
        not _looks_like_end_to_end_analysis(low)
        and _looks_like_pointing_request(low)
        and _has_any(low, ("interaction", "distance", "near", "contact", "zone", "occupancy"))
    ):
        if _tracking_result_count(data):
            notes.append(
                "Combine pointing outputs with existing tracking coordinates in `python_repl_tool` for interaction metrics."
            )
        else:
            notes.append(
                "If interaction depends on moving subjects, get tracking coordinates before computing interaction metrics."
            )
    masks = state_store.cget(data, "pointing_masks") or {}
    if isinstance(masks, dict) and any(pointing_mask_is_usable(item) for item in masks.values()):
        notes.append(
            "Static masks are available through `load_pointing_mask(label)` inside `python_repl_tool`; machine-readable masks are stored as `.h5d`."
        )
    return notes


def _analysis_request_notes(text: str, settings: Any | None = None) -> list[str]:
    low = text.lower()
    if not _has_any(
        low,
        ("threshold", "treshold", "cutoff", "cut-off", "contact", "near", "proximity", "inside", "outside"),
    ):
        return []
    if _has_any(
        low,
        (
            "use the following operational definitions exactly",
            "use the provided operational definitions exactly",
            "apply these definitions exactly",
            "frozen operational definitions",
            "without changing the frozen operational definitions",
        ),
    ):
        return []
    if not optional_tool_enabled(settings, "visual_inspect_tool"):
        return []
    return [
        "For visually meaningful thresholds, create representative frame/overlay examples around candidate cutoffs and use `visual_inspect_tool` with a task-specific calibration prompt before finalizing the threshold."
    ]


def _tracking_request_notes(text: str, data: dict[str, Any]) -> list[str]:
    low = text.lower()
    notes: list[str] = []
    if _has_any(low, ("track", "pose", "keypoint", "trajectory")):
        count = _scene_subject_count(_active_scene(data))
        if count:
            notes.append(
                f"Observed subject count for active video: {count}. Use it for all-subject tracking; do not override a user's request for one specific subject."
            )
        feature_like = bool(
            re.search(
                r"\b(center|centre|centroid|keypoint|point|pose|body|head|base|tip|corner|bbox|box)\b", low
            )
        )
        if not feature_like:
            notes.append("Missing decision: tracking features/keypoints are not explicit.")
        if _video_count(data) > 1 and not _has_any(
            low, ("this video", "current video", "single video", "all videos", "experiment", "shared")
        ):
            notes.append("Missing decision: ask once for `single_video` versus `experiment_shared`.")
    return notes


def _published_repl_results_lines(
    data: dict[str, Any],
    *,
    max_records: int = 30,
    char_budget: int = AGENT_CONTEXT_CHAR_BUDGET,
) -> list[str]:
    context = state_store.read_memory(data)
    records = context.get("python_repl_results") if isinstance(context, dict) else None
    if not isinstance(records, list) or not records:
        return []

    # Keep only records that carry a real published payload (skip publish_result
    # calls that saved nothing renderable).
    payload_keys = ("facts", "metrics", "data", "table", "notes")
    meaningful: list[tuple[str, dict]] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        payload = {key: rec[key] for key in payload_keys if rec.get(key) not in (None, {}, [], "")}
        if not payload:
            continue
        payload.update({key: rec[key] for key in ("id", "revision", "result_path", "preview") if key in rec})
        meaningful.append((str(rec.get("title") or "Python REPL result"), payload))

    recent = meaningful[-max_records:]
    if not recent:
        return []

    rendered: list[str] = []
    used = 0
    omitted = 0
    for title, payload in reversed(recent):
        try:
            body = json.dumps(payload, default=str, ensure_ascii=False)
        except Exception:
            body = str(payload)
        line = f"- `{title}`: {body}"
        if used + len(line) > char_budget:
            handle = {key: payload[key] for key in ("id", "revision", "result_path") if key in payload}
            handle["preview_omitted"] = True
            line = "- " + json.dumps(handle, ensure_ascii=False)
            if used + len(line) > char_budget:
                omitted = len(recent) - len(rendered)
                break
        rendered.append(line)
        used += len(line)

    if not rendered:
        return []

    rendered.reverse()
    header = [
        "\n## Published REPL Results (durable memory)",
        "These are compact previews, not complete tables. Load exact disk-backed values with `get_published_result(id)` inside Python; serialize reports from those values. For selected exact text use `read_experiment_file(file=result_path, start=0)` and its continuation offset.",
    ]
    if omitted:
        header.append(
            f"({omitted} older published result(s) omitted; inspect `analysis_data['analysis_context']['python_repl_results']` in the REPL for the full set.)"
        )
    return header + rendered


def _append_context_section(lines: list[str], title: str, section_lines: list[str]) -> None:
    if not section_lines:
        return
    lines.append(f"\n### {title}")
    lines.extend(section_lines)


def _bounded_context_lines(
    section_lines: list[str],
    *,
    char_budget: int,
    omitted_label: str,
) -> list[str]:
    if char_budget <= 0:
        return []
    kept: list[str] = []
    used = 0
    omitted = 0
    for line in section_lines:
        text = str(line)
        next_used = used + len(text) + 1
        if next_used > char_budget:
            omitted += 1
            continue
        kept.append(text)
        used = next_used
    if omitted:
        kept.append(
            f"- {omitted} {omitted_label} omitted from this section; inspect helper APIs when needed."
        )
    return kept


REPL_THRASH_THRESHOLD = 5


def _consecutive_python_repl_calls(messages: list[Any] | tuple[Any, ...] | None) -> int:
    """Count trailing python_repl_tool results since the last user message.

    The streak is interrupted by a different tool's result or a new user turn,
    so this measures "how many times in a row has the agent just run code".
    """
    count = 0
    for message in reversed(messages or []):
        role = str(getattr(message, "type", "") or getattr(message, "role", "")).lower()
        class_name = message.__class__.__name__.lower()
        if role == "human" or class_name == "humanmessage":
            break
        if role == "tool" or class_name == "toolmessage":
            if getattr(message, "name", None) == "python_repl_tool":
                count += 1
            else:
                break
    return count


def _repl_thrash_nudge(messages: list[Any] | tuple[Any, ...] | None) -> str | None:
    streak = _consecutive_python_repl_calls(messages)
    if streak < REPL_THRASH_THRESHOLD:
        return None
    nudge = (
        f"You have called `python_repl_tool` {streak} times in a row this turn. Stop exploring: "
        "if you already have the values needed, give the user the final answer now and use "
        "`publish_result(...)` for tabular results. Do not re-probe artifact schemas you already "
        "inspected or re-read your own REPL logs; reuse a structured artifact once you have read it."
    )
    if streak >= REPL_THRASH_THRESHOLD + 3:
        nudge += (
            " If the data or a tool cannot give you what you need (e.g. grounding returned nothing), "
            "STOP now and tell the user plainly what is blocking you and what you recommend — do not "
            "keep re-running variations of the same code."
        )
    return nudge


def _review_policy_lines(data: dict[str, Any]) -> list[str]:
    from core.learning_ledger import review_policy

    if review_policy(data) != "autonomous":
        return [
            "- Shared library changes: when the user wants a stored operational definition changed, ask "
            "whether it is a correction for every experiment (`change_type='correction'`; experiments that "
            "used the earlier version keep it), a variant for this setup only (`change_type='setup_variant'` "
            "with a scope), or an override for this experiment only (`change_type='override'`, "
            "`provided_by='user'`). Once the user is satisfied with a result, offer to publish the code that "
            "produced it to the method library (`publish_method(...)`).",
        ]
    return [
        "- Review policy: `autonomous` (unattended; nobody will answer). Do not pause for confirmation. "
        "Saved tracking models: preview compatible candidates; reuse one whose preview passes visual QA, "
        "fine-tune one whose keypoints match but whose preview fails, train fresh only when none is "
        "compatible. These decisions are logged.",
        "- Operational definitions: before quantifying a behavior, check the library (Lab Memory). If a "
        "definition fits, `operational_definition_library(action='use', definition_id=...)` and apply it "
        "exactly (its version is pinned; do not store a copy). If this setup needs a different rule (other "
        "scale or apparatus), store `action='accept', change_type='setup_variant', definition_id=<original>, "
        "scope={...}, change_reason=...`; never rewrite a shared entry (corrections need a person). If one "
        "does not fit at all, `action='decline'` with the reason in `change_reason`. Every behavior the "
        "library lacks must be stored before you compare groups: "
        "`operational_definition_library(action='accept', term=..., definition=..., scope=...)`, one per "
        "behavior, with the full computable rule (thresholds, units, bout and missing-data rules).",
        "- Definitions with `provided_by: user` are the researcher's rules and are binding: apply every "
        "stated step exactly; where a rule is silent on uncertain or missing keypoints, follow the keypoint "
        "rules in the python_repl_tool description. If a measurement a rule needs is unreliable, improve the "
        "tracking first (re-track, fine-tune, fix points shown to be wrong); never drop frames by confidence. "
        "The primary result applies the rule to all tracked frames; report any other removal of frames, "
        "animals or time periods (start or end cuts, quality filters) as a separate sensitivity result. Only "
        "if the rule cannot be applied even with better tracking, store your own rule as a setup variant "
        "with a `change_reason`, and say so in the report. Store a rule the researcher gives you verbatim "
        "with `provided_by='user'` and no change_type: it is saved for all future studies; use "
        "`change_type='override'` only if the researcher says it is for this experiment only.",
        "- Before the final report, publish the code behind the reported numbers once as one clean "
        "function: `publish_method('<short-id>', function=<fn>, title=..., computes=..., inputs=...)`, with "
        "experiment-specific paths and values as arguments. It must run from the tracked keypoints to the "
        "reported values (no precomputed inputs), and the reported numbers must come from it. Code for a "
        "researcher's rule is checked against that rule when published; the analysis is complete only when "
        "the check passes. A changed library method goes in as a new version (same id, `change_reason`) or a "
        "new id with `adapted_from=<id>`.",
    ]


def _study_request_text(messages: list[Any] | tuple[Any, ...] | None) -> str:
    """The first substantial user request (what the study is about)."""
    for message in list(messages or []):
        if isinstance(message, dict):
            role, content = message.get("role") or message.get("type"), message.get("content")
        else:
            role, content = getattr(message, "type", None), getattr(message, "content", None)
        if role not in ("human", "user"):
            continue
        if isinstance(content, list):
            content = " ".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
        text = str(content or "").strip()
        if len(text) >= 40:
            return text
    return last_user_text(messages)


def _lab_memory_lines(data: dict[str, Any], messages: list[Any] | tuple[Any, ...] | None) -> list[str]:
    try:
        from core.lab_memory import context_lines

        return context_lines(data, query_text=_study_request_text(messages))
    except Exception:
        return []


def build_agent_context_prompt(
    analysis_data: dict[str, Any] | None = None,
    *,
    messages: list[Any] | tuple[Any, ...] | None = None,
    settings: Any | None = None,
) -> str:
    """Return a compact dynamic context block for the system prompt."""
    data = analysis_data if isinstance(analysis_data, dict) else {}
    text = last_user_text(messages)
    if not data and not text:
        return ""

    intent, confidence = infer_agent_intent(data, list(messages or []))
    coordinate_artifacts = _tracking_coordinate_artifacts(data)
    lines = [
        "\n## Agent Context",
        f"- Intent: `{intent}` ({confidence} confidence)",
        f"- Active experiment: `{data.get('experiment_id') or 'none'}`",
        f"- Active video: `{_active_video_name(data)}`",
        f"- Data inventory: {_video_count(data)} video(s); {_completed_tracking_count(data, coordinate_artifacts)} completed tracking run(s); {_tracking_result_count(data, coordinate_artifacts)} tracking result set(s); {_pointing_result_count(data)} pointing result set(s); {_pointing_frame_batch_count(data)} pointing frame batch(es)",
        f"- Pending action(s): {_pending_action_summary(data)}",
    ]
    lines.extend(_frontend_context_lines(data, settings))
    lines.extend(_review_policy_lines(data))
    _append_context_section(
        lines,
        "Experimental Design",
        experiment_design_context_lines(data),
    )
    video_inventory_line = _video_inventory_line(data)
    if video_inventory_line:
        lines.append(video_inventory_line)
    experiment_file_line = _experiment_file_inventory_line(data)
    if experiment_file_line:
        lines.append(experiment_file_line)
    scene_line = _scene_line(data)
    if scene_line:
        lines.append(scene_line)
    visual_line = _latest_visual_inspection_line(data)
    if visual_line:
        lines.append(visual_line)
    lines.extend(_paradigm_state_lines(data))
    lines.extend(_accepted_tracking_dataset_lines(data))
    lines.extend(_derived_artifact_lines(data))
    lines.extend(_tracking_artifact_lines(data, coordinate_artifacts=coordinate_artifacts))
    lines.extend(_pointing_frame_batch_lines(data))
    lines.extend(_accepted_geometry_lines(data))
    lines.extend(_segmentation_track_lines(data))

    preview = _pending_preview(data)
    preview_ids = _preview_ids(preview)
    if preview_ids:
        lines.append(f"- Pending preview model ID(s): {', '.join(preview_ids[:5])}")
    approved_selection = tracking_model_approval(data, messages)
    if approved_selection:
        approved_action = str(approved_selection.get("reuse_action") or "use_existing")
        approved_model_id = str(approved_selection.get("model_id") or "").strip()
        model_clause = f" model `{approved_model_id}`" if approved_model_id else " the approved model action"
        lines.append(
            f"- Tracking model already approved:{model_clause} via `{approved_action}`. "
            "For retry/continue after a runtime failure, reuse this exact selection and "
            "request; do not ask for model confirmation again. A changed model, video "
            "scope, or keypoint request requires a new preview/confirmation."
        )
    reuse_memory = _tracking_model_reuse_memory(data)
    if reuse_memory:
        lines.append(f"- {reuse_memory}")

    review = _pending_anchor_review(data)
    if review:
        mode = review.get("mode") or "anchor_review"
        lines.append(
            f"- Anchor review waiting: `{mode}`. Tracking is paused for manual anchor review in the GUI; "
            "no coordinates exist yet. Do NOT switch to `use_existing` or search for coordinate files. "
            "Ask the user to approve the anchor review, or — if they do not want to review — to disable "
            "'Review anchors before tracking' in Settings and re-run tracking."
        )

    training_required = _pending_tracking_training(data)
    if training_required:
        if model_decision_autonomy_allowed(data, messages) or _looks_like_fresh_training_confirmation(text):
            next_step = (
                "Proceed with `tracking_and_pose_estimation` using `model_reuse_action='train_fresh'` "
                "if the run's GPU and artifact policy permits it."
            )
        else:
            next_step = "Wait for the user to confirm fresh training before calling the tracking tool again."
        lines.append(
            "- Tracking did NOT run: no compatible saved model was found, so no coordinates exist yet. "
            f"{next_step} Do NOT call `select_tracking_datasets` or search for coordinate files — "
            "none exist for this request yet."
        )

    pointing_qa = _pending_pointing_visual_qa(data)
    if pointing_qa:
        image_paths = [str(path) for path in (pointing_qa.get("image_paths") or [])[:4]]
        status = str(pointing_qa.get("status") or "pending")
        kind = str(pointing_qa.get("kind") or "outputs")
        verdict = str(pointing_qa.get("verdict") or "").upper()
        if status == "pending":
            detail = "not all images inspected yet"
        else:
            reason = (pointing_qa.get("last_visual_inspection") or {}).get("result_excerpt") or ""
            detail = f"inspection returned `{verdict or 'no verdict'}`"
            first_line = _short_text(str(reason).splitlines()[0] if reason else "", 160)
            if first_line:
                detail += f" — {first_line}"
        retained_masks = [str(label) for label in pointing_qa.get("retained_mask_labels") or [] if str(label)]
        limited_masks = [str(label) for label in pointing_qa.get("limited_mask_labels") or [] if str(label)]
        deleted_masks = [str(label) for label in pointing_qa.get("deleted_mask_labels") or [] if str(label)]
        unresolved_masks = [
            str(label) for label in pointing_qa.get("unresolved_mask_labels") or [] if str(label)
        ]
        retained_points = [
            str(label) for label in pointing_qa.get("retained_point_labels") or [] if str(label)
        ]
        limited_points = [str(label) for label in pointing_qa.get("limited_point_labels") or [] if str(label)]
        blocked_points = [str(label) for label in pointing_qa.get("blocked_point_labels") or [] if str(label)]
        lines.append(f"- Pointing visual QA gate ({kind}): `{status}` ({detail}).")
        if retained_masks:
            lines.append(
                "  - Usable retained mask(s): "
                + ", ".join(f"`{label}`" for label in retained_masks)
                + ". These may be used downstream."
            )
        if limited_masks:
            lines.append(
                "  - QA-limited retained mask(s): "
                + ", ".join(f"`{label}`" for label in limited_masks)
                + ". Keep and use them with the stored visual-inspection caveat; do not delete or automatically rerun them."
            )
        if deleted_masks:
            lines.append(
                "  - Deleted failed mask(s): "
                + ", ".join(f"`{label}`" for label in deleted_masks)
                + ". Do not search metadata for them; rerun pointing only for these labels."
            )
        if unresolved_masks:
            lines.append(
                "  - Preserved but blocked mask(s): "
                + ", ".join(f"`{label}`" for label in unresolved_masks)
                + ". Inspect their individual overlays before use."
            )
        if retained_points:
            lines.append(
                "  - Usable retained point(s): "
                + ", ".join(f"`{label}`" for label in retained_points)
                + ". These may be used downstream."
            )
        if limited_points:
            lines.append(
                "  - QA-limited retained point(s): "
                + ", ".join(f"`{label}`" for label in limited_points)
                + ". Keep and use them with the stored visual-inspection caveat; "
                "do not automatically rerun them."
            )
        if blocked_points:
            lines.append(
                "  - Blocked point(s): "
                + ", ".join(f"`{label}`" for label in blocked_points)
                + ". Rerun or correct only these point landmarks."
            )
        if not retained_masks and not retained_points:
            lines.append(
                "  - Do not use the latest pointing output downstream unless the "
                "review passes or the user manually accepts it."
            )
        for path in image_paths:
            lines.append(f"  - `{path}`")

    thrash_nudge = _repl_thrash_nudge(messages)
    if thrash_nudge:
        lines.append(f"- ⚠ {thrash_nudge}")

    recommendation = _recommendation_for_intent(
        intent,
        data,
        text,
        settings,
        approved_selection=approved_selection,
    )
    if recommendation:
        lines.append(f"- Recommended next action: {recommendation}")

    notes = _tracking_request_notes(text, data)
    notes.extend(_pointing_request_notes(text, data))
    notes.extend(_analysis_request_notes(text, settings))
    for note in notes:
        lines.append(f"- {note}")

    lines.extend(_published_repl_results_lines(data))
    # Last, so the state lines above keep their own headings.
    if not is_discovery_analysis_worker(data):
        _append_context_section(lines, "Lab Memory", _lab_memory_lines(data, messages))

    return "\n".join(lines) + "\n"


def build_discovery_method_context_prompt(analysis_data: dict[str, Any]) -> str:
    """Reuse canonical schema/geometry summaries without result or review history."""
    from core.discovery_contracts import outcome_restricted_value

    context = state_store.read_memory(analysis_data)
    projected = {
        "analysis_context": outcome_restricted_value(
            {
                key: context.get(key) or {}
                for key in (
                    "accepted_tracking_datasets",
                    "accepted_geometries",
                    "derived_artifacts",
                )
            }
        )
    }
    return "\n".join(
        [
            *_accepted_tracking_dataset_lines(projected, max_items=6),
            *_accepted_geometry_lines(projected, max_items=6),
            *_bounded_context_lines(
                _derived_artifact_lines(projected, max_items=8),
                char_budget=4000,
                omitted_label="method artifact line(s)",
            ),
        ]
    )


def build_discovery_context_prompt(
    analysis_data: dict[str, Any] | None = None,
    *,
    messages: list[Any] | tuple[Any, ...] | None = None,
    settings: Any | None = None,
) -> str:
    """Return a priority-ordered compact context digest for Discovery Mode roles."""
    data = analysis_data if isinstance(analysis_data, dict) else {}
    if not data and not last_user_text(messages):
        return ""

    coordinate_artifacts = _tracking_coordinate_artifacts(data)
    lines = [
        "\n## Discovery Compact Agent Context",
        f"- Active experiment: `{data.get('experiment_id') or 'none'}`",
        f"- Active video: `{_active_video_name(data)}`",
        f"- Data inventory: {_video_count(data)} video(s); {_completed_tracking_count(data, coordinate_artifacts)} completed tracking run(s); {_tracking_result_count(data, coordinate_artifacts)} tracking result set(s); {_pointing_result_count(data)} pointing result set(s); {_pointing_frame_batch_count(data)} pointing frame batch(es)",
        f"- Pending action(s): {_pending_action_summary(data)}",
    ]

    video_inventory_line = _video_inventory_line(data)
    if video_inventory_line:
        lines.append(video_inventory_line)
    experiment_file_line = _experiment_file_inventory_line(data)
    if experiment_file_line:
        lines.append(experiment_file_line)
    scene_line = _scene_line(data)
    if scene_line:
        lines.append(scene_line)
    visual_line = _latest_visual_inspection_line(data)
    if visual_line:
        lines.append(visual_line)

    _append_context_section(
        lines,
        "Experimental Design",
        experiment_design_context_lines(data),
    )

    critical_lines: list[str] = []
    review = _pending_anchor_review(data)
    if review:
        mode = review.get("mode") or "anchor_review"
        critical_lines.append(
            f"- Anchor review waiting: `{mode}`. Tracking is paused; no coordinates exist yet."
        )
    training_required = _pending_tracking_training(data)
    if training_required:
        critical_lines.append(
            "- Tracking did NOT run: no compatible saved model was found, so no coordinates exist yet."
        )
    pointing_qa = _pending_pointing_visual_qa(data)
    if pointing_qa and not bool(pointing_qa.get("usable")):
        status = str(pointing_qa.get("status") or "pending")
        critical_lines.append(
            f"- Pointing visual QA gate: `{status}`; do not use latest pointing output downstream unless accepted."
        )
    _append_context_section(lines, "Critical Gates", critical_lines)

    accepted_lines: list[str] = []
    accepted_lines.extend(_accepted_tracking_dataset_lines(data, max_items=6))
    accepted_lines.extend(_accepted_geometry_lines(data, max_items=6))
    accepted_lines.extend(_segmentation_track_lines(data, max_items=6))
    accepted_lines.extend(_paradigm_state_lines(data))
    _append_context_section(lines, "Accepted State", accepted_lines)

    reusable_lines: list[str] = []
    reusable_lines.extend(
        _bounded_context_lines(
            _derived_artifact_lines(data, max_items=8),
            char_budget=6_000,
            omitted_label="derived artifact line(s)",
        )
    )
    reusable_lines.extend(
        _bounded_context_lines(
            _tracking_artifact_lines(
                data,
                max_items=4,
                coordinate_artifacts=coordinate_artifacts,
            ),
            char_budget=3_000,
            omitted_label="tracking artifact line(s)",
        )
    )
    reusable_lines.extend(
        _bounded_context_lines(
            _pointing_frame_batch_lines(data, max_items=4),
            char_budget=3_000,
            omitted_label="pointing frame batch line(s)",
        )
    )
    _append_context_section(lines, "Reusable Artifacts", reusable_lines)

    published_lines = _published_repl_results_lines(data, max_records=8, char_budget=4_000)
    if published_lines:
        lines.extend(published_lines)

    return "\n".join(lines) + "\n"


def build_runtime_context_prompt(
    analysis_data: dict[str, Any] | None = None,
    *,
    messages: list[Any] | tuple[Any, ...] | None = None,
    settings: Any | None = None,
) -> str:
    """Build the role-appropriate dynamic context for one agent turn.

    Discovery analysis workers consume the same compact, canonical evidence
    packet as the orchestration roles. Regular GUI/CLI chat retains its richer
    conversational context and recommendations.
    """
    if is_discovery_analysis_worker(analysis_data):
        return build_discovery_context_prompt(
            analysis_data,
            messages=messages,
            settings=settings,
        )
    return build_agent_context_prompt(
        analysis_data,
        messages=messages,
        settings=settings,
    )
