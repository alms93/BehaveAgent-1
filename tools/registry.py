"""Centralized tool registry with settings-based filtering.

REPL execution lives in ``core.repl``; its result/diagnostic/dependency helpers
live in ``core.repl_results`` / ``core.repl_diagnostics`` / ``core.repl_dependencies``.
This module wires those together into the ``python_repl_tool`` and registers the
agent's tool set. The leading-underscore re-exports below preserve import paths
used elsewhere in the codebase and tests.
"""

import json
import logging
import os
import threading
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Dict

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_core.tools.base import InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from core import state_store
from core.analysis_sdk import AnalysisSDK, make_repl_globals
from core.artifact_registry import build_artifact_registry
from core.derived_artifact_registry import capture_registration_failures
from core.repl import python_repl
from core.repl_dependencies import (
    _detect_optional_dependency_preflight,
    _extract_missing_dependency_name,
    install_python_package,
)
from core.repl_diagnostics import _classify_repl_error
from core.repl_results import (
    _compact_repl_error,
    _compact_repl_success,
    _extract_json_blocks,
    _is_substantive_json_result,
    _new_repl_results,
    _published_artifact_paths,
    _record_repl_result,
    _write_repl_log,
)
from core.repl_results import _extract_artifact_paths as _extract_artifact_paths
from core.repl_results import _extract_stdout_facts as _extract_stdout_facts
from core.runtime_settings import settings_bool, settings_int
from core.state_utils import pointing_mask_is_usable, pointing_point_is_usable
from tools.tool_catalog import TOOL_NAME_TO_SETTING_KEY

_REPL_EXECUTION_LOCK = threading.Lock()

logger = logging.getLogger(__name__)

__all__ = [
    "python_repl_tool",
    "load_agent_skill",
    "operational_definition_library",
    "lab_memory",
    "install_python_package",
    "get_all_tools",
    "get_tools",
]


def _auto_register_published_artifacts(
    analysis_data: dict,
    published_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Register explicitly published output paths not covered by a manifest."""
    if not published_results:
        return []
    sdk = AnalysisSDK(analysis_data)
    covered = {
        os.path.realpath(str(path))
        for record in sdk.list_derived_artifacts()
        if isinstance(record, dict)
        for path in (record.get("paths", {}).values() if isinstance(record.get("paths"), dict) else [])
    }
    root = Path(
        str(analysis_data.get("experiment_root") or analysis_data.get("working_directory") or Path.cwd())
    ).expanduser()
    accepted = sdk.get_accepted_tracking_dataset()
    registered: list[dict[str, Any]] = []
    for preview in published_results:
        result = preview
        # The context preview may truncate a large output bundle. Register the
        # exact declared payload, not just the paths that fit in that preview.
        if result.get("id"):
            result = sdk.get_published_result(str(result["id"])) or result
        # A published FAIL verdict documents a failed check; registering it as
        # an artifact bundle would trigger fail-closed deletion of the very
        # files it references.
        if str(result.get("qa_status") or "").strip().upper().startswith("FAIL"):
            continue
        candidates = _published_artifact_paths(result)
        existing: dict[str, str] = {}
        for label, value in candidates.items():
            candidate = Path(value).expanduser()
            if not candidate.is_absolute():
                candidate = root / candidate
            try:
                resolved = candidate.resolve()
            except (OSError, RuntimeError, ValueError):
                continue
            real = os.path.realpath(str(resolved))
            if resolved.is_file() and real not in covered:
                existing[label] = str(resolved)
        if not existing:
            continue
        result_id = str(result.get("id") or "published_repl_result")
        published_dependencies = result.get("depends_on")
        depends_on: dict[str, Any] = (
            dict(published_dependencies)
            if isinstance(published_dependencies, dict)
            else {"inputs": published_dependencies}
            if published_dependencies
            else {}
        )
        depends_on["published_result"] = result_id
        if isinstance(accepted, dict) and accepted.get("id"):
            depends_on.setdefault("tracking", str(accepted["id"]))
        try:
            record = sdk.register_derived_artifact(
                f"{result_id}_artifacts",
                title=f"{result.get('title') or 'Published REPL result'} artifacts",
                artifact_type="repl_output_bundle",
                paths=existing,
                depends_on=depends_on,
                parameters=(result.get("parameters") if isinstance(result.get("parameters"), dict) else {}),
                qa_status=result.get("qa_status"),
                status="generated",
                created_by="python_repl_tool",
                notes=(
                    "Automatically registered because publish_result() explicitly "
                    "identified these existing output paths."
                ),
            )
        except Exception:
            logger.warning(
                "Auto-registration of published artifacts failed for %s; the published "
                "result itself is preserved.",
                result_id,
                exc_info=True,
            )
            continue
        covered.update(os.path.realpath(path) for path in existing.values())
        preview.setdefault("derived_artifact_ids", []).append(record["id"])
        registered.append(record)
    return registered


def _derived_artifact_revisions(analysis_data: dict) -> dict[str, int]:
    revisions: dict[str, int] = {}
    for record in AnalysisSDK(analysis_data).list_derived_artifacts():
        if not isinstance(record, dict) or not record.get("id"):
            continue
        try:
            revision = int(record.get("revision") or 0)
        except (TypeError, ValueError):
            revision = 0
        revisions[str(record["id"])] = revision
    return revisions


def _changed_derived_artifact_ids(
    analysis_data: dict,
    before: dict[str, int],
) -> list[str]:
    after = _derived_artifact_revisions(analysis_data)
    return sorted(
        artifact_id
        for artifact_id, revision in after.items()
        if artifact_id not in before or revision != before[artifact_id]
    )


def _tool_command(
    tool_call_id: str, content: str, artifacts: list[str] | None, analysis_data: dict, status: str = "success"
) -> Command:
    return Command(
        update={
            "messages": [
                ToolMessage(
                    content=content,
                    tool_call_id=tool_call_id,
                    name="python_repl_tool",
                    artifact=artifacts or [],
                    status=status,
                )
            ],
            "analysis_data": analysis_data,
        }
    )


def _dependency_request_text(package: str, detail: str, analysis_data: dict | None, ask_hint: str) -> str:
    """Tool text for a missing optional package.

    In an unattended run nobody can approve an installation, so the agent is
    told to continue without the package instead of asking.
    """
    try:
        from core.learning_ledger import review_policy

        unattended = review_policy(analysis_data) == "autonomous"
    except Exception:
        unattended = False
    if unattended:
        return (
            "OPTIONAL_DEPENDENCY_UNAVAILABLE\n"
            f"package={package}\n"
            f"{detail}\n"
            f"This run is unattended: nobody can approve an installation, so `{package}` will not be installed. "
            f"Do not import `{package}` again. Continue with packages that are already installed or with "
            "BehaveAgent tools, and note the substitution in the report. If it is a module you wrote, keep its "
            "code in the cell or load it with exec(open(path).read()) instead of importing it."
        )
    return f"MISSING_DEPENDENCY_REQUEST\npackage={package}\n{detail}\n" + ask_hint


def _json_responder(
    tool_name: str,
    tool_call_id: str,
    analysis_data: dict,
) -> Callable[..., Command]:
    """Bind JSON replies to one call while returning its updated experiment state."""

    def respond(payload: dict[str, Any], status: str = "success") -> Command:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"{tool_name.upper()}\n" + json.dumps(payload, indent=2, sort_keys=True),
                        tool_call_id=tool_call_id,
                        name=tool_name,
                        status=status,
                    )
                ],
                "analysis_data": analysis_data,
            }
        )

    return respond


def _bind_repl_analysis_context(analysis_data: dict) -> None:
    analysis_context = state_store.memory(analysis_data)
    artifact_registry = build_artifact_registry(analysis_data)
    analysis_context["artifacts"] = artifact_registry
    python_repl.globals["analysis_data"] = analysis_data

    segmentation_state = analysis_data.get("segmentation_state") or {}
    segmentation_by_video = (
        segmentation_state.get("segmentation_results") if isinstance(segmentation_state, dict) else None
    )
    seg_results = None
    if isinstance(segmentation_by_video, dict) and segmentation_by_video:
        active_video = os.path.basename(
            str(analysis_data.get("active_video_path") or analysis_data.get("video_path") or "")
        )
        current_video = str(segmentation_state.get("current_video") or "")
        seg_results = segmentation_by_video.get(active_video) or segmentation_by_video.get(current_video)
        if seg_results is None and len(segmentation_by_video) == 1:
            seg_results = next(iter(segmentation_by_video.values()))
    if not isinstance(seg_results, dict):
        seg_results = analysis_context.get("segmentation_results", {}) or {}
    mask_data = seg_results.get("mask_data", {}) if isinstance(seg_results, dict) else {}
    python_repl.globals["segmentation_mask_data"] = mask_data
    python_repl.globals["segmentation_masks_path"] = mask_data.get("masks")
    python_repl.globals["segmentation_areas_path"] = mask_data.get("areas")
    python_repl.globals["segmentation_centroids_path"] = mask_data.get("centroids")
    python_repl.globals["segmentation_bboxes_path"] = mask_data.get("bboxes")

    python_repl.globals["pointing_points"] = {
        str(label): item
        for label, item in (analysis_context.get("pointing_points", {}) or {}).items()
        if pointing_point_is_usable(item)
    }
    python_repl.globals["pointing_masks"] = {
        str(label): item
        for label, item in (analysis_context.get("pointing_masks", {}) or {}).items()
        if pointing_mask_is_usable(item)
    }
    python_repl.globals.update(make_repl_globals(analysis_data))
    python_repl._refresh_core_bindings()


@tool
def load_agent_skill(
    state: Annotated[Dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    skill_id_or_title: str,
) -> Command:
    """Activate an enabled reusable agent skill for system-context injection.

    Use this after reading the compact Available Skills index in the system
    prompt and deciding that a skill is relevant to the current request. Pass
    the skill id, title, filename, or file path. Do not call this when no listed
    skill clearly applies.
    """
    analysis_data = state.get("analysis_data", {})
    skills_settings = analysis_data.get("skills_settings") or {}
    if not skills_settings.get("skills/auto_enabled", True):
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content="Skills are disabled in settings.",
                        tool_call_id=tool_call_id,
                        name="load_agent_skill",
                        status="error",
                    )
                ],
                "analysis_data": analysis_data,
            }
        )

    from core.skill_library import find_skill, list_enabled_skill_index

    skills_dir = skills_settings.get("paths/skills")
    skill = find_skill(skill_id_or_title, skills_dir=skills_dir)
    if not skill:
        # Playbooks (protocols) have their own library.
        from core.skill_library import resolve_protocols_dir

        skill = find_skill(
            skill_id_or_title,
            skills_dir=str(resolve_protocols_dir(skills_settings.get("paths/protocols"))),
            seed_defaults=False,
        )
    if not skill:
        available = list_enabled_skill_index(skills_dir=skills_dir)
        names = ", ".join(f"{item.get('id')} ({item.get('title')})" for item in available[:12]) or "none"
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"No enabled skill matched `{skill_id_or_title}`. Available skills: {names}",
                        tool_call_id=tool_call_id,
                        name="load_agent_skill",
                        status="error",
                    )
                ],
                "analysis_data": analysis_data,
            }
        )

    active = analysis_data.setdefault("active_skills", [])
    if not isinstance(active, list):
        active = []
        analysis_data["active_skills"] = active
    loaded_ids = {str(item.get("id") or "") for item in active if isinstance(item, dict)}
    skill_id = str(skill.get("id") or "")
    from core.learning_ledger import record_learning_event

    record_learning_event(
        analysis_data,
        "skill_loaded",
        skill_id=skill_id,
        title=str(skill.get("title") or ""),
        skill_type=str(skill.get("type") or "skill"),
        already_active=skill_id in loaded_ids,
    )
    if skill_id in loaded_ids:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=(
                            f"Skill `{skill_id}` is already active. Its instructions are injected into "
                            "system context on each agent step."
                        ),
                        tool_call_id=tool_call_id,
                        name="load_agent_skill",
                    )
                ],
                "analysis_data": analysis_data,
            }
        )

    max_active = settings_int(skills_settings.get("skills/max_active", 1), 1, minimum=1)
    evicted = []
    overflow_count = max(0, len(active) - max_active + 1)
    if overflow_count:
        evicted = [
            str(item.get("id") or item.get("title") or "unknown")
            for item in active[:overflow_count]
            if isinstance(item, dict)
        ]
        del active[:overflow_count]

    active.append(
        {
            "id": skill_id,
            "title": skill.get("title", ""),
            "description": skill.get("description", ""),
            "when_to_use": skill.get("when_to_use", ""),
            "tags": skill.get("tags", []),
            "file_path": skill.get("file_path", ""),
            "loaded_by": "load_agent_skill",
        }
    )
    if str(skill.get("type") or "") == "protocol":
        from core import lab_memory as _lab_memory

        previous = _lab_memory.pinned_items(analysis_data, "playbook").get(skill_id) or {}
        _lab_memory.pin_item(
            analysis_data,
            "playbook",
            skill_id,
            skill.get("version") or 1,
            title=skill.get("title"),
            file_path=skill.get("file_path"),
            suggested=previous.get("suggested"),
            match_terms=previous.get("match_terms"),
            loaded=True,
        )

    eviction_note = ""
    if evicted:
        eviction_note = f" Deactivated older active skill(s): {', '.join(evicted)}."

    return Command(
        update={
            "messages": [
                ToolMessage(
                    content=(
                        f"Activated skill `{skill_id}` ({skill.get('title') or skill_id}). "
                        "Its full instructions will be injected into system context on the next agent step."
                        f"{eviction_note}"
                    ),
                    tool_call_id=tool_call_id,
                    name="load_agent_skill",
                )
            ],
            "analysis_data": analysis_data,
        }
    )


@tool
def operational_definition_library(
    state: Annotated[Dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    action: str,
    term: str = "",
    definition: str = "",
    query: str = "",
    definition_id: str = "",
    aliases: Any = None,
    scope: Any = None,
    status: str = "accepted",
    limit: int = 8,
    provided_by: str = "agent",
    change_reason: str = "",
    change_type: str = "",
    version: str = "",
) -> Command:
    """Search, reuse and maintain the global operational definition library.

    The library is shared by all experiments. Each experiment pins the version
    of every definition it uses, so later changes never alter earlier results.

    Actions:
    - `search`: find stored definitions by term, with a fit check against this
      study (camera scale, paradigm). Do this before defining a behavior such as
      freezing, object investigation, arm entry, zone entry, immobility,
      contact, interaction, or approach.
    - `use`: adopt a stored definition by `definition_id` for this experiment
      and apply it exactly as written. Its version is pinned here;
      `version='latest'` moves the pin to the newest version. Use this instead
      of storing a copy.
    - `decline`: record, with the reason in `change_reason`, that a stored
      definition does not fit this study; it is not offered again here.
    - `list`: return all stored definitions.
    - `accept` / `save` / `update`: store a definition. Use `accept` only after
      the user confirms a proposed operational definition, or, when the review
      policy is `autonomous`, for every definition you adopt (recorded as
      accepted by policy). A change to a stored definition needs
      `definition_id`, `change_reason` and a `change_type`:
        - `correction`: a new version of the same entry for every experiment;
          experiments that used the earlier version keep it. An unattended run
          may not correct a definition made in another experiment.
        - `setup_variant`: a separate entry for this setup, linked to the
          original, which stays unchanged. Pass `scope` describing the setup,
          for example {"setup": "...", "frame_size": "656x656"}.
        - `override`: the researcher's own rule for this experiment only
          (`provided_by='user'`); the shared library is not changed. Use it
          only when the researcher says the rule is for this experiment only;
          a rule the researcher gives for future studies is saved to the
          library even if `override` is requested.
      A new entry for a behavior that a similar accepted definition already
      covers is refused unless `change_reason` says why a separate definition
      is needed.
    - `delete`: only when the user explicitly asks to remove a library entry.

    A rule the researcher gives you: `action='accept'`, `provided_by='user'`,
    the full text verbatim, no `change_type`. It is saved in the shared library
    as a binding researcher rule for all future studies and ranks above agent
    rules for the same behaviour.
    `provided_by='user'` marks a definition the user or lab gave you; store it
    verbatim. Such definitions are binding (`binding: true` in results): apply
    every stated step exactly. If a measurement they need is unreliable, improve
    the tracking (re-track, fine-tune, fix points shown to be wrong); never drop
    frames by confidence. Any other removal of frames, animals or time periods is
    a separate sensitivity result. Code published for them is checked against
    the rule automatically.
    """
    analysis_data = state.get("analysis_data", {})
    respond = _json_responder("operational_definition_library", tool_call_id, analysis_data)
    try:
        from tools.interactive.definition_library import DefinitionActions

        library = DefinitionActions(analysis_data, action, respond)
        if library.action in {"search", "find"}:
            return library.search(query or term, limit)
        if library.action == "list":
            return library.list_entries()
        if library.action in {"use", "reuse", "apply"}:
            return library.use(definition_id, version)
        if library.action in {"decline", "reject", "skip"}:
            return library.decline(definition_id, change_reason)
        if library.action in {"accept", "save", "update"}:
            return library.save(
                term=term,
                definition=definition,
                definition_id=definition_id,
                aliases=aliases,
                scope=scope,
                status=status,
                provided_by=provided_by,
                change_reason=change_reason,
                change_type=change_type,
                messages=state.get("messages") or [],
            )
        if library.action == "delete":
            return library.delete(definition_id)
        return respond(
            {
                "error": "Unknown action. Use search, use, decline, list, accept, save, update, or delete.",
                "action": library.action,
            },
            status="error",
        )
    except Exception as exc:
        return respond({"error": str(exc), "traceback": traceback.format_exc()}, status="error")


@tool
def lab_memory(
    state: Annotated[Dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    action: str = "status",
    mode: str = "",
    kind: str = "",
    item_id: str = "",
    reason: str = "",
) -> Command:
    """Show or change how this experiment uses the shared lab libraries.

    Saved pose models, operational definitions, playbooks, analysis methods and
    lessons from fixed errors are shared by all experiments. Each experiment has
    a reuse mode:
    - `suggest` (default): matching library items are offered with a fit check;
      nothing is applied silently, and the versions used here are pinned.
    - `off`: the definition, playbook and method libraries are hidden for this
      experiment (a fresh start); new items can still be saved. Saved pose
      models keep their own preview-and-choose step.

    Actions:
    - `status`: reuse mode, pinned items, overrides, declined items and setup.
    - `set_mode` with `mode` ('suggest' or 'off') and `reason`: use mode='off'
      when the user says not to reuse earlier definitions, playbooks or methods.
    - `decline` with `kind` ('definition', 'playbook' or 'method'), `item_id` and
      `reason`: record that a suggested item does not fit this study (for
      example another apparatus, design or camera scale), so it is not applied
      or offered again here.
    """
    analysis_data = state.get("analysis_data", {})
    respond = _json_responder("lab_memory", tool_call_id, analysis_data)
    try:
        from core import lab_memory as memory

        normalized_action = str(action or "status").strip().lower()
        if normalized_action in {"status", "show"}:
            return respond({"action": "status", **memory.status_payload(analysis_data)})
        if normalized_action in {"set_mode", "mode", "set_reuse"}:
            result = memory.set_reuse_mode(analysis_data, mode, reason=reason, set_by="agent_on_request")
            note = (
                "Definition, playbook and method libraries are hidden for this experiment."
                if result["mode"] == "off"
                else "Library items will be offered with a fit check."
            )
            return respond({"action": "set_mode", **result, "note": note})
        if normalized_action in {"decline", "reject"}:
            item_kind = str(kind or "").strip().lower()
            version = (
                memory.pinned_version(analysis_data, item_kind, item_id)
                if item_kind in memory.ITEM_KINDS
                else None
            )
            record = memory.decline_item(analysis_data, item_kind, item_id, reason, version=version)
            return respond({"action": "decline", "declined": record})
        return respond(
            {
                "error": "Unknown action. Use status, set_mode or decline.",
                "action": normalized_action,
            },
            status="error",
        )
    except Exception as exc:
        return respond({"error": str(exc), "action": str(action or "")}, status="error")


@tool
def python_repl_tool(
    state: Annotated[Dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    query: Annotated[str, "Python source code to run, not a description of the step in words."],
) -> Command:
    """Run self-contained Python for analysis, plots, tables, and artifact I/O.

    Setup: Pre-imported numpy as np, matplotlib.pyplot as plt, os, json. Calls are
    isolated: load or recompute needed values inside each query. REPL helpers are
    pre-bound globals — Do not import `analysis_sdk` or use `from analysis_sdk import ...`;
    call helpers directly, or call methods on the pre-bound `analysis_sdk` object.

    Helpers: list_data(), list_artifacts(), resolve_artifact(),
    list_tracking_models(),
    get_accepted_tracking_dataset(), accept_tracking_dataset(),
    list_published_results(), get_published_result(),
    list_derived_artifacts(), get_derived_artifact(),
    find_compatible_derived_artifact(), register_derived_artifact(),
    select_tracking_datasets(), load_tracking_dataset(),
    apply_filters_to_tracking_dataset(), save_filtered_tracking_dataset(),
    pointing/mask loaders, resolve_video_path(), load_video_frame(), safe_imread(),
    safe_imshow(), describe_array().
    Shared method library (code from earlier studies): find_methods(query),
    load_method(id), validate_method(id, passed, evidence), and
    publish_method(id, function=..., title=..., computes=..., inputs=...).
    Code saved in this experiment: load_saved_code(path_or_artifact_id) runs a saved `.py`
    file and returns its functions; `exec` and `importlib` are blocked.

    Video path contract: before passing a video reference to raw cv2/imageio APIs,
    resolve it with `video_path = resolve_video_path(video_ref)`. Registered bare
    filenames are also resolved automatically at the REPL video-I/O boundary;
    ambiguous or unregistered references fail explicitly rather than opening as an
    empty capture.

    Image contract: `load_video_frame(...)` returns a dict; use result["frame"] for
    image pixels. That value and `safe_imread(...)` always return channel-last RGB arrays.
    Pass them directly to imageio, matplotlib, or `safe_imshow`; do not swap color channels.
    Use result["fps"] / result["frame_index"] for metadata, not the
    whole dict in imshow/imsave. `dataset = load_tracking_dataset(record)` returns
    a DICTIONARY, not a tuple. Read `dataset["coords_3d"]`, `dataset["label_indices"]`,
    and `dataset["fps"]` by key; do not tuple-unpack the return value. Other keys
    include coordinate_key, coords_flat, and labels. Use per-label indexing via
    `dataset["coords_3d"][:, dataset["label_indices"]["nose"], :]`. Semantic lookup is allowed only
    when unique; exact stored labels remain available for multi-animal data. Remember that
    coords_3d has only x/y channels. `dataset["confidence"]` holds aligned (frames, labels)
    model scores, or None when not produced; NaNs mean unknown confidence.
    `confidence_path` identifies the source, including when coordinates are filtered.
    Do not search model-weight folders for confidence.

    Uncertain and missing keypoints (every analysis):
    - Confidence is the tracker's own score, not accuracy. Unusual postures (rearing, grooming,
      curling) lower it even when the point is right, and they are often the behaviour being scored.
      Low confidence alone is never a reason to remove, mask or down-weight a point; use it to
      choose frames to check.
    - Remove a point only with evidence from this video that it is wrong: a visual check shows it
      is not on the body part (including when the part is hidden), or it is physically impossible:
      it moves more than one body length between consecutive frames, or lies more than one body
      length from a neighbouring keypoint of the same animal. Never judge a point by where it lies
      in the arena (a rearing nose is legitimately over the wall).
    - Explicit instructions on missing values or unchanged coordinates take precedence over these
      defaults. If a required point is missing and the frame must fail qualification, apply that rule
      before grouping events. Joining events does not authorize filling coordinates.
    - Only when instructions are silent, linearly interpolate bounded gaps of up to 0.2 s in removed
      or untracked points. Leave other gaps missing and affected frames unscored. Report coverage per
      animal and per group.
    - Any other rule that removes points or frames (for example a confidence threshold): report the
      percent of each scored behaviour's frames it removes, per group. If it removes more than 5% of
      a behaviour, visually check a sample of the removed frames and use it only if most checked
      points are wrong.
    - A researcher's definition (`provided_by: user`): apply every stated step exactly. The primary
      result applies it to all tracked frames; any other removal of frames, animals or time periods
      (start or end cuts, quality filters) is a separate sensitivity result, never instead of it.
      Code published for it with publish_method is checked against the rule automatically.

    coords_flat is 2D; do not use `coords` or `coordinates`. When helpers return an artifact dict, use fields
    like path/label/id instead of string methods on the whole dict. Inspect JSON geometry
    schemas before computing; zones may be rectangles with left/right/top/bottom or polygons.
    `list_accepted_geometries()` and `get_accepted_geometry()` hydrate complete durable
    records on demand. For an accepted region mask, use
    `load_pointing_mask(geometry_id)`, or `load_pointing_mask(label, video_path=...)`
    when the same label exists in multiple videos.

    Mask contract: `load_pointing_mask(...)` and `load_segmentation_mask_frame(...)`
    return DICTIONARIES containing a 2D numeric array in `result["mask"]`.
    Keep the dictionary for metadata/provenance; pass only `result["mask"]` to
    NumPy/OpenCV or `mask_to_polygon()` / `mask_to_bbox()`. For example,
    `region = load_pointing_mask(geometry_id); polygon = mask_to_polygon(region["mask"])`.
    Do not call `.astype()`, `.shape`, or `.reshape()` on the dictionary, or wrap
    the whole dictionary in `np.asarray()`. Image pixels similarly live in
    `load_video_frame(...)["frame"]`; tracking arrays live in
    `load_tracking_dataset(...)["coords_3d"]` or `["coords_flat"]`.

    Scientific binary inputs such as EEGLAB `.set`/`.fdt` pairs appear in
    `list_experiment_files()` as `data_file` artifacts. Inspect their registered paths and
    read them directly with ordinary scientific Python libraries; they are intentionally not
    decoded by `load_experiment_file_text()`.

    Rules: Shell/process execution is unavailable — `subprocess`, `os.system`, `ffmpeg`, and
    dynamic `__import__`/`importlib` are blocked; for video/image/array work use the pre-imported
    numpy plus `cv2` and `imageio` (import them normally), never external commands.
    The current working directory is the active experiment root; save new files there or use
    relative paths, not repo-root paths. After schema discovery, prefer one cohesive
    deterministic call that computes, saves, publishes the complete result, and
    registers its artifact bundle. Split plotting/report assembly only when it depends on
    reviewing that result. When a receipt has context_complete=false, retrieve missing
    details using resolve_artifact(log_name, kind="python_repl_log")["path"] or its
    published_result_ids; avoid recomputing results just to recover omitted output. Give meaningful
    checkpoints a stable `result_id` plus `depends_on` and `parameters`; retrieve them
    with `get_published_result(...)`. Before recomputing a file-backed result, call
    `find_compatible_derived_artifact(...)` with exact type/scope/dependencies/parameters.
    Inspect keys/shapes/dtypes before indexing; do
    not assume object counts, feature counts, or mask dimensions. For cKDTree/distance queries,
    filter query points with np.isfinite(...).all(axis=1) before querying. There is no
    recall_result() helper; inspect analysis_data["analysis_context"]["python_repl_results"]
    for prior compact records. Call plt.show() to save plots. Use publish_result(...) or
    remember_result(...) for complete JSON-compatible facts, metrics, tables, and artifact paths.
    Only previews enter context; get_published_result(...) loads the complete disk payload
    inside Python. Serialize that payload directly when assembling reports. For exact text
    readback, use read_experiment_file(file=..., start=0), then its next_start offset. For
    reusable arbitrary derived outputs saved on disk, call
    register_derived_artifact("stable_id", paths=..., depends_on=..., parameters=...,
    qa_status=...) or pass one manifest dictionary containing an id, label, or title.
    Paths must identify files, not directories; use a list for multiple files.
    Returned manifests always store `paths` as a name-to-file DICTIONARY: iterate
    `manifest["paths"].values()` for filenames, even if registration used a list.
    If registration fails, repair the same artifact ID using saved files.
    This lets discovery runs reuse them without carrying large data in context.
    For "all tracking models" or model-library inventory, call
    list_tracking_models() for the complete shared registry. Use
    list_tracking_models(scope="experiment") only when the user explicitly asks which
    model snapshots were copied into the active experiment.
    """
    logger.info("=== Starting python_repl_tool execution ===")

    plot_paths = []
    result_parts = []

    analysis_data = state.get("analysis_data", {})
    analysis_context = state_store.memory(analysis_data)
    result_start = (
        len(analysis_context.get("python_repl_results") or [])
        if isinstance(analysis_context.get("python_repl_results"), list)
        else 0
    )
    derived_before = _derived_artifact_revisions(analysis_data)

    preflight_package, preflight_reason = _detect_optional_dependency_preflight(query)
    if preflight_package:
        result_parts.append(
            _dependency_request_text(
                preflight_package,
                f"The analysis is about to use `{preflight_package}` for {preflight_reason or 'an optional feature'}; "
                "the cell was not run.",
                analysis_data,
                "Ask the user whether it should be installed into the current environment before switching to a weaker fallback.",
            )
        )
        return _tool_command(tool_call_id, "\n".join(result_parts), plot_paths, analysis_data)

    output = ""
    registration_failures = {}
    try:
        # The REPL engine is a process-wide singleton with shared globals,
        # stdout capture, cwd, and matplotlib patches; parallel tool calls in
        # one batch must not interleave inside it.
        with _REPL_EXECUTION_LOCK, capture_registration_failures(registration_failures):
            _bind_repl_analysis_context(analysis_data)
            run_result = python_repl.run_structured(query)
        output = run_result.stdout or ""
        plot_paths = list(run_result.plot_paths)
        if run_result.error:
            raise Exception(run_result.error)
        published_results = _new_repl_results(analysis_data, result_start)
        if not published_results:
            json_results = _extract_json_blocks(output or "")
            substantive = [item for item in json_results if _is_substantive_json_result(item)]
            if substantive:
                AnalysisSDK(analysis_data).publish_result(
                    "Structured REPL result",
                    data=substantive[-1],
                    notes=(
                        "Automatically retained from structured JSON stdout because "
                        "publish_result() was not called explicitly."
                    ),
                )
                published_results = _new_repl_results(analysis_data, result_start)
        with capture_registration_failures(registration_failures):
            _auto_register_published_artifacts(analysis_data, published_results)
        log_path = _write_repl_log(
            analysis_data,
            query=query,
            status="partial" if registration_failures else "success",
            stdout=output or "",
            error_text=(json.dumps(list(registration_failures.values())) if registration_failures else ""),
        )
        changed_derived_ids = _changed_derived_artifact_ids(
            analysis_data,
            derived_before,
        )
        _record_repl_result(
            analysis_data,
            status="partial" if registration_failures else "success",
            log_path=log_path,
            stdout=output or "",
        )
        try:
            from core.lessons import note_repl_success

            note_repl_success(analysis_data, query)
        except Exception:
            logger.debug("Lesson capture failed.", exc_info=True)
        try:
            from core.method_library import printed_method_source

            shown_method = printed_method_source(analysis_data, output or "")
        except Exception:
            shown_method = ""
        result_parts.append(
            _compact_repl_success(
                output or "",
                plot_paths,
                log_path,
                published_results,
                changed_derived_ids,
                list(registration_failures.values()),
                verbatim_reason=f"source of saved method `{shown_method}`" if shown_method else "",
            )
        )
    except Exception as e:
        error_info = traceback.format_exc()
        full_error_text = f"{str(e)}\nTraceback:\n{error_info}"
        logger.error(f"Error in python_repl_tool: {full_error_text}")
        log_path = _write_repl_log(
            analysis_data,
            query=query,
            status="error",
            stdout=output or "",
            error_text=full_error_text,
        )
        # A late plotting/reporting failure must not erase earlier explicit
        # checkpoints from the same call. Publish/register those successful
        # stages before returning the structured error.
        published_results = _new_repl_results(analysis_data, result_start)
        with capture_registration_failures(registration_failures):
            registered_partial = _auto_register_published_artifacts(
                analysis_data,
                published_results,
            )
        changed_derived_ids = _changed_derived_artifact_ids(
            analysis_data,
            derived_before,
        )
        dependency_name = _extract_missing_dependency_name(
            full_error_text,
            local_dirs=[analysis_data.get("experiment_root")],
            code=query,
        )
        if dependency_name:
            result_parts.append(
                _dependency_request_text(
                    dependency_name,
                    f"The analysis requires the optional Python package `{dependency_name}`.",
                    analysis_data,
                    "Ask the user whether it should be installed into the current environment before retrying.",
                )
                + (f"\nFull traceback/log: {log_path}" if log_path else "")
            )
        else:
            error_summary = _classify_repl_error(full_error_text, analysis_data)
            try:
                parsed_type = json.loads(error_summary.split("\n", 1)[1]).get("type")
            except Exception:
                parsed_type = None
            _record_repl_result(
                analysis_data,
                status="error",
                log_path=log_path,
                error_type=parsed_type,
            )
            result_parts.append(
                _compact_repl_error(full_error_text, analysis_data, log_path, stdout=output, query=query)
            )
            try:
                from core.lessons import note_repl_error

                lesson_hint = note_repl_error(analysis_data, query, full_error_text)
            except Exception:
                lesson_hint = ""
            if lesson_hint:
                result_parts.append(lesson_hint)
        if published_results:
            result_parts.append(
                json.dumps(
                    {
                        "durable_partial_results": published_results,
                        "registered_partial_artifacts": [
                            item.get("id") for item in registered_partial if isinstance(item, dict)
                        ],
                        "next_action": (
                            "Reuse these published checkpoints; retry only the failed downstream stage."
                        ),
                    },
                    default=str,
                )
            )
        if changed_derived_ids or registration_failures:
            result_parts.append(
                "REPL_DERIVED_ARTIFACTS\n"
                + json.dumps(
                    {
                        "derived_artifact_ids": changed_derived_ids,
                        "registration_failures": list(registration_failures.values()),
                    }
                )
            )
        if plot_paths:
            result_parts.append(
                json.dumps(
                    {
                        "plots_generated_before_error": plot_paths[:12],
                        "note": "These figures were saved before the failure; do not regenerate them.",
                    }
                )
            )

    # Code published in this call for a researcher's definition is checked
    # against that rule now, outside the REPL lock; the verdict is shown here.
    try:
        from core.rule_check import process_pending, render_results

        rule_text = render_results(process_pending(analysis_data))
        if rule_text:
            result_parts.append(rule_text)
    except Exception:
        logger.warning("Researcher rule check failed.", exc_info=True)

    status = (
        "error"
        if registration_failures or any(str(part).startswith("REPL_ERROR_SUMMARY") for part in result_parts)
        else "success"
    )
    return _tool_command(tool_call_id, "\n".join(result_parts), plot_paths, analysis_data, status=status)


def get_all_tools():
    """Return the full list of available tools including interactive tools."""
    from interactive_tools import interactive_tools

    return [python_repl_tool, load_agent_skill, operational_definition_library, lab_memory] + [
        t for t in interactive_tools if t is not python_repl_tool
    ]


def get_tools(settings=None):
    """Get tools list, filtering out disabled tools based on settings."""
    all_tools = get_all_tools()
    settings = dict(settings or {})

    filtered = []
    for t in all_tools:
        tool_name = getattr(t, "name", None)
        if tool_name == "load_agent_skill":
            if not settings_bool(settings.get("skills/auto_enabled", True), True):
                continue
        if tool_name and tool_name in TOOL_NAME_TO_SETTING_KEY:
            settings_key = TOOL_NAME_TO_SETTING_KEY[tool_name]
            if not settings_bool(settings.get(f"tools/{settings_key}", True), True):
                continue
        filtered.append(t)

    return filtered
