"""
BehaveAgent LangGraph orchestration — simple ReAct agent loop.

Architecture:
    agent ↔ tools

The agent decides what to do and executes tools through the ReAct loop.
"""

import json
import logging
import os
import time
from contextlib import nullcontext
from typing import Literal

import matplotlib.pyplot as plt
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables.config import RunnableConfig
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from core import state_store
from core.analysis_sdk import AnalysisSDK
from core.artifact_registry import build_artifact_registry
from core.cancellation import ExecutionCancelled, raise_if_cancelled
from core.context_budget import CURRENT_REPL_CODE_CHARS
from core.conversation_memory import (
    render_conversation_memory,
    select_conversation_window,
)
from core.derived_artifact_registry import (
    declared_output_validation_issues,
    derived_artifact_validation_issues,
)
from core.discovery_resources import discovery_gpu_slot, discovery_gpu_tools_pending
from core.llm import (
    OPENAI_MODEL,
    create_llm,
    create_llm_with_tools,
    model_provider,
    requires_exact_tool_call_history,
)
from core.message_utils import (
    clean_orphan_tool_messages,
    extract_json_object,
    extract_usage_from_ai_message,
    fold_current_turn_messages,
    merge_token_usage_into_analysis_data,
    message_content_text,
    prepare_messages_for_context,
    summarize_context_messages,
)
from core.repl_results import _published_artifact_paths
from core.run_metrics import record_llm_call, record_tool_batch
from core.run_traces import record_llm_trace, record_tool_batch_trace
from core.runtime_settings import settings_int
from core.skill_learning import query_requests_skill_creation
from core.state import BehaveState
from core.state_store import save_ledger
from core.state_utils import compact_analysis_data_inplace, deep_merge_inplace, get_pending_action
from tools.registry import get_tools, install_python_package

logger = logging.getLogger(__name__)

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("matplotlib.font_manager").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)

plt.set_loglevel("warning")


# Skills integration
#
# Skills are activated on demand via `load_agent_skill`. Active skill bodies are
# loaded from the markdown library and injected as SystemMessages every turn so
# the generic ToolMessage summarizer cannot strip their workflow instructions.

MAX_ACTIVE_SKILL_PROMPT_CHARS = 20_000


def _is_skill_creation_skill(skill: dict) -> bool:
    haystack = " ".join(
        str(skill.get(key) or "") for key in ("id", "title", "summary", "when_to_use")
    ).lower()
    tags = {str(tag).strip().lower() for tag in (skill.get("tags") or [])}
    return (
        "create" in tags
        and "skill" in tags
        and ("create" in haystack or "draft" in haystack or "save" in haystack)
    )


def _normalize_active_skills_for_state(analysis_data: dict) -> list[dict]:
    active = analysis_data.get("active_skills")
    if not isinstance(active, list):
        analysis_data["active_skills"] = []
        return []

    normalized: list[dict] = []
    seen_ids: set[str] = set()
    for item in active:
        if not isinstance(item, dict):
            continue
        skill_id = str(item.get("id") or "").strip()
        title = str(item.get("title") or skill_id).strip()
        if not skill_id and not title:
            continue
        dedupe_key = skill_id or title.lower()
        if dedupe_key in seen_ids:
            continue
        seen_ids.add(dedupe_key)
        normalized_item = {
            key: item[key]
            for key in ("id", "title", "description", "when_to_use", "tags", "file_path", "loaded_by")
            if key in item
        }
        normalized.append(normalized_item)

    skills_settings = analysis_data.get("skills_settings") or {}
    max_active = settings_int(skills_settings.get("skills/max_active", 1), 1, minimum=1)
    if len(normalized) > max_active:
        normalized = normalized[-max_active:]

    if normalized != active:
        analysis_data["active_skills"] = normalized
    return normalized


def _load_active_skill_content(skill: dict, skills_dir: str | None) -> dict:
    from core.skill_library import find_skill, load_skill

    file_path = str(skill.get("file_path") or "").strip()
    loaded = None
    if file_path and os.path.exists(file_path):
        try:
            loaded = load_skill(file_path)
        except Exception as exc:
            logger.warning("Failed to load active skill from %s: %s", file_path, exc)
    if loaded is None:
        ref = str(skill.get("id") or skill.get("title") or "").strip()
        if ref:
            try:
                loaded = find_skill(ref, skills_dir=skills_dir)
            except Exception as exc:
                logger.warning("Failed to find active skill %s: %s", ref, exc)
    return loaded or skill


def _active_skill_messages(analysis_data: dict) -> list[SystemMessage]:
    active = _normalize_active_skills_for_state(analysis_data)
    if not active:
        return []

    skills_settings = analysis_data.get("skills_settings") or {}
    skills_dir = skills_settings.get("paths/skills")
    blocks: list[str] = [
        "## Active Skill Instructions",
        "These reusable skill instructions were activated earlier in this run and are injected directly into system context. Apply a skill when it is relevant to the user's current request. Do not call `load_agent_skill` again for an active skill.",
    ]

    for index, item in enumerate(active, start=1):
        skill = _load_active_skill_content(item, skills_dir)
        skill_id = str(skill.get("id") or item.get("id") or f"active-skill-{index}").strip()
        title = str(skill.get("title") or item.get("title") or skill_id).strip()
        file_path = str(skill.get("file_path") or item.get("file_path") or "").strip()
        when_to_use = str(
            skill.get("when_to_use") or skill.get("description") or item.get("description") or ""
        ).strip()
        content = str(skill.get("content") or item.get("content") or "").strip()
        if len(content) > MAX_ACTIVE_SKILL_PROMPT_CHARS:
            content = (
                content[:MAX_ACTIVE_SKILL_PROMPT_CHARS].rstrip()
                + "\n... [active skill instructions truncated; shorten this skill in the Skills manager] ..."
            )
        blocks.extend(
            [
                "",
                f"### Active Skill {index}: {title}",
                f"- ID: `{skill_id}`",
                f"- File: `{file_path or 'unknown'}`",
            ]
        )
        if when_to_use:
            blocks.extend(["", "#### When To Use", when_to_use])
        if content:
            blocks.extend(["", "#### Instructions", content])
        else:
            blocks.append(
                "\n#### Instructions\nNo full instruction body could be loaded; use the active skill metadata and file path above."
            )

    return [SystemMessage(content="\n".join(blocks).strip())]


def _compact_skill_index_prompt(skill_index: list[dict]) -> str:
    """One-line-per-skill index, used once a skill is already active.

    The full index (summary + when-to-use + tags per skill) is only needed while
    choosing a skill. After one is loaded, a compact id/title list is enough to
    let the agent switch, at a fraction of the per-turn tokens.
    """
    lines = [
        "## Other Available Skills",
        "Already-active skill instructions are below. To switch, call `load_agent_skill(id)` only if one of these is clearly more relevant:",
    ]
    added = False
    for skill in skill_index[:12]:
        skill_id = str(skill.get("id") or "").strip()
        title = str(skill.get("title") or skill_id).strip()
        if skill_id:
            lines.append(f"- `{skill_id}` — {title}")
            added = True
    return "\n".join(lines) if added else ""


def _build_skill_messages(analysis_data: dict, query: str | None) -> list[SystemMessage]:
    from core.skill_library import format_skill_index_system_prompt, list_enabled_skill_index

    skills_settings = analysis_data.get("skills_settings") or {}
    active_messages = _active_skill_messages(analysis_data)

    if not skills_settings.get("skills/auto_enabled", True):
        return active_messages
    normalized_query = (query or "").strip()
    if not normalized_query:
        return active_messages
    skills_dir = skills_settings.get("paths/skills")
    try:
        skill_index = list_enabled_skill_index(skills_dir=skills_dir)
    except Exception as exc:
        logger.warning(f"Failed to build skill index: {exc}")
        return active_messages
    loaded_ids = {
        str(skill.get("id") or "")
        for skill in (analysis_data.get("active_skills") or [])
        if isinstance(skill, dict)
    }
    if not query_requests_skill_creation(normalized_query):
        skill_index = [skill for skill in skill_index if not _is_skill_creation_skill(skill)]
    if loaded_ids:
        skill_index = [skill for skill in skill_index if str(skill.get("id") or "") not in loaded_ids]
    if not skill_index:
        return active_messages
    if active_messages:
        compact = _compact_skill_index_prompt(skill_index)
        return ([SystemMessage(content=compact)] if compact else []) + active_messages
    prompt = format_skill_index_system_prompt(skill_index)
    if not prompt:
        return active_messages
    return [SystemMessage(content=prompt)] + active_messages


def _study_request_text(messages: list) -> str:
    """The first substantial user request of the conversation."""
    for message in messages or []:
        if not isinstance(message, HumanMessage):
            continue
        content = message.content
        if isinstance(content, list):
            content = " ".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
        text = str(content or "").strip()
        if len(text) >= 40:
            return text
    return _get_last_user_text(messages) or ""


def _suggested_playbook_messages(analysis_data: dict, messages: list) -> list[SystemMessage]:
    """Offer the best-matching playbook from the lab library (suggest mode only)."""
    try:
        from core.lab_memory import playbook_message_text, suggested_playbook

        playbook = suggested_playbook(analysis_data, _study_request_text(messages))
    except Exception as exc:
        logger.debug("Playbook suggestion failed: %s", exc)
        return []
    if not playbook:
        return []
    active_ids = {
        str(item.get("id") or "")
        for item in analysis_data.get("active_skills") or []
        if isinstance(item, dict)
    }
    if str(playbook.get("id") or "") in active_ids:
        return []
    return [SystemMessage(content=playbook_message_text(playbook))]


# Skill drafting


def draft_skill_from_conversation(messages: list, analysis_data: dict | None, model_name: str) -> dict:
    """Draft a reusable skill from recent conversation context."""
    analysis_data = analysis_data or {}
    transcript_parts: list[str] = []

    for msg in messages[-14:]:
        content = getattr(msg, "content", None)
        if not isinstance(content, str) or not content.strip():
            continue
        if isinstance(msg, HumanMessage):
            role = "User"
        elif isinstance(msg, AIMessage):
            role = "Assistant"
        else:
            continue
        transcript_parts.append(f"{role}: {content.strip()}")

    if not transcript_parts:
        raise ValueError("Not enough conversation content to draft a skill.")

    draft_system = """You convert a conversation into a reusable markdown skill specification.

Return JSON only with these keys:
- title
- description
- when_to_use
- tags
- content

Rules:
- Keep the skill practical and concise.
- tags must be a JSON array of short strings.
- content should be plain text instructions suitable for a markdown skill body.
- Do not mention the conversation itself or the user by name."""

    user_prompt = (
        "Draft a reusable skill from this recent conversation.\n\n"
        f"Current model: {model_name}\n"
        f"Known analysis context keys: {', '.join(sorted((analysis_data.get('analysis_context') or {}).keys())) or 'None'}\n\n"
        "Conversation:\n" + "\n".join(transcript_parts)
    )

    from core.codex_runtime import CODEX_RUNTIME, runtime_kind

    runtime_settings = analysis_data.get("_settings", {})
    if runtime_kind(runtime_settings) == CODEX_RUNTIME:
        from core.runtime_inference import create_runtime_llm

        llm = create_runtime_llm(
            model_name,
            analysis_data=analysis_data,
        )
    else:
        llm = create_llm(model_name)
    response = llm.invoke([SystemMessage(content=draft_system), HumanMessage(content=user_prompt)])
    parsed = extract_json_object(getattr(response, "content", ""))
    if not isinstance(parsed, dict):
        raise ValueError("Failed to parse drafted skill JSON.")

    title = str(parsed.get("title", "")).strip()
    content = str(parsed.get("content", "")).strip()
    if not title or not content:
        raise ValueError("Drafted skill is missing a title or instructions.")

    tags = parsed.get("tags", [])
    if isinstance(tags, str):
        tags = [tag.strip() for tag in tags.split(",") if tag.strip()]
    elif not isinstance(tags, list):
        tags = []

    return {
        "title": title,
        "description": str(parsed.get("description", "")).strip(),
        "when_to_use": str(parsed.get("when_to_use", "")).strip(),
        "tags": [str(tag).strip() for tag in tags if str(tag).strip()],
        "content": content,
        "enabled": True,
    }


# Dependency install helper


def _handle_dependency_request(text: str, analysis_data: dict) -> str | None:
    """If a tool output contains MISSING_DEPENDENCY_REQUEST, return a user-facing message."""
    import re

    if not isinstance(text, str) or "MISSING_DEPENDENCY_REQUEST" not in text:
        return None
    match = re.search(r"package=([A-Za-z0-9_.-]+)", text)
    if match:
        pkg = match.group(1)
        from core.agent_context import is_discovery_analysis_worker
        from core.learning_ledger import review_policy

        discovery_worker = is_discovery_analysis_worker(analysis_data)
        if not discovery_worker and review_policy(analysis_data) == "autonomous":
            # Unattended run: nobody can answer an install question, so the
            # agent continues with what is installed.
            return None
        analysis_data["_pending_dependency"] = pkg

        if discovery_worker:
            return (
                f"Required optional dependency `{pkg}` is unavailable. Preserve completed "
                "artifacts and report this dependency as an autonomous-task blocker."
            )
        return (
            f"The analysis needs the optional Python package `{pkg}`.\n"
            f"Reply **yes** to install it, or **no** to skip."
        )
    return None


def _is_affirmative(text: str | None) -> bool:
    low = (text or "").strip().lower()
    return low in {"yes", "y", "ok", "okay", "sure", "please do", "install it", "go ahead", "yes please"}


def _is_negative(text: str | None) -> bool:
    low = (text or "").strip().lower()
    return low in {"no", "n", "nope", "don't", "do not", "skip", "cancel", "not now"}


def _collapse_exact_repeated_text(text: str) -> str:
    """Collapse exact duplicate LLM text blocks before they reach the chat UI."""
    collapsed = str(text or "")
    while True:
        stripped = collapsed.strip()
        if len(stripped) < 80:
            return collapsed
        replacement = None
        midpoint = len(stripped) // 2
        for cut in range(max(1, midpoint - 4), min(len(stripped), midpoint + 5)):
            first = stripped[:cut].strip()
            second = stripped[cut:].strip()
            if first and first == second:
                replacement = first
                break
        if replacement is None:
            paragraphs = stripped.split("\n\n")
            if len(paragraphs) % 2 == 0:
                half = len(paragraphs) // 2
                first_half = [p.strip() for p in paragraphs[:half]]
                second_half = [p.strip() for p in paragraphs[half:]]
                if first_half and first_half == second_half:
                    replacement = "\n\n".join(first_half)
        if replacement is None or replacement == stripped:
            return collapsed
        collapsed = replacement


# Graph nodes


def _refresh_system_prompt(messages: list, settings, analysis_data: dict) -> list:
    """Refresh the first system message with the latest static system prompt."""
    from prompt import get_system_prompt

    refreshed = SystemMessage(content=get_system_prompt(settings, analysis_data, messages=messages))
    if messages and isinstance(messages[0], SystemMessage):
        return [refreshed] + list(messages[1:])
    return [refreshed] + list(messages or [])


def _dynamic_context_messages(analysis_data: dict, messages: list, settings) -> list[SystemMessage]:
    """The per-turn state block, as a trailing message.

    Kept OUT of the first system message so the static prefix stays byte-stable
    across turns (cacheable). Placed last so the freshest state is the most
    salient thing before the model decides its next action.
    """
    from core.agent_context import build_runtime_context_prompt

    block = (build_runtime_context_prompt(analysis_data, messages=messages, settings=settings) or "").strip()
    if not block:
        return []
    return [SystemMessage(content=block, additional_kwargs={"behaveagent_dynamic_context": True})]


def _normalize_provider_system_messages(
    messages: list,
    model_name: str | None,
) -> list:
    """Adapt canonical system blocks to provider message constraints.

    Anthropic accepts one leading system block, while BehaveAgent intentionally
    assembles static, memory, skill, and fresh dynamic context as separate
    system messages. Coalesce those blocks in their original order for Claude;
    other providers retain the byte-for-byte canonical message sequence.
    """
    if not model_name or model_provider(model_name) != "anthropic":
        return list(messages)
    stable_parts: list[str] = []
    dynamic_parts: list[str] = []
    non_system_messages = []
    for message in messages:
        if isinstance(message, SystemMessage):
            text = str(message.content or "").strip()
            if not text:
                continue
            if (message.additional_kwargs or {}).get("behaveagent_dynamic_context"):
                dynamic_parts.append(text)
            else:
                stable_parts.append(text)
        else:
            non_system_messages.append(message)
    normalized: list = []
    if stable_parts:
        # Append changing state at the end so Anthropic can reuse the system prefix.
        normalized.append(
            SystemMessage(
                content=[
                    {
                        "type": "text",
                        "text": "\n\n".join(stable_parts),
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            )
        )
    normalized.extend(non_system_messages)
    # Serialize eligible history in a stable block format across calls. Mark
    # a breakpoint behind the tail that REPL compaction can still rewrite.
    marked = False
    latest_markable = len(normalized) - 8
    for index in range(len(normalized) - 1, -1, -1):
        message = normalized[index]
        if not isinstance(message, (HumanMessage, ToolMessage)):
            continue
        text = getattr(message, "content", None)
        if not (isinstance(text, str) and text.strip()):
            continue
        block: dict = {"type": "text", "text": text}
        if not marked and index <= latest_markable:
            block["cache_control"] = {"type": "ephemeral"}
            marked = True
        normalized[index] = message.model_copy(update={"content": [block]})
    if dynamic_parts:
        normalized.append(HumanMessage(content="\n\n".join(dynamic_parts)))
    return normalized


def _is_blank_final_content(content) -> bool:
    """True when an assistant reply carries no usable text (e.g. '' or [])."""
    if content is None:
        return True
    if isinstance(content, str):
        return not content.strip()
    if isinstance(content, list):
        for item in content:
            if isinstance(item, str) and item.strip():
                return False
            if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
                return False
        return True
    return False


def _tool_names_since_last_user(messages: list) -> set[str]:
    names: set[str] = set()
    for message in reversed(messages or []):
        if isinstance(message, HumanMessage):
            break
        name = getattr(message, "name", None)
        if name:
            names.add(str(name))
    return names


def _current_repl_receipts(messages: list) -> list[dict]:
    """Read structured output declarations from this turn, never from prose."""
    receipts: list[dict] = []
    decoder = json.JSONDecoder()
    for message in reversed(messages or []):
        if isinstance(message, HumanMessage):
            break
        if str(getattr(message, "name", "") or "") != "python_repl_tool":
            continue
        content = str(getattr(message, "content", "") or "")
        payloads: list[dict] = []
        for marker in ("REPL_RESULT_MEMORY\n", "REPL_DERIVED_ARTIFACTS\n"):
            start = content.rfind(marker)
            if start < 0:
                continue
            try:
                payload, _end = decoder.raw_decode(content[start + len(marker) :].lstrip())
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                payloads.append(payload)
        receipts.extend(payloads)
    return receipts


def _analysis_finalization_issues(
    analysis_data: dict,
    messages: list,
) -> list[str]:
    """Validate only analysis-critical state produced in the current turn."""
    current_tools = _tool_names_since_last_user(messages)
    issues: list[str] = []
    context = state_store.read_memory(analysis_data)

    if "pointing_tool" in current_tools:
        gate = context.get("pointing_visual_qa")
        if isinstance(gate, dict):
            status = str(gate.get("status") or "pending").lower()
            if status in {"pending", "uncertain", "fail"} or not bool(gate.get("usable")):
                issues.append(f"pointing output has not passed its required visual-QA gate (status={status})")

    if "python_repl_tool" in current_tools:
        receipts = _current_repl_receipts(messages)
        registration_failures: dict[str, str] = {}
        # Receipts are newest first. A successful retry clears only its own
        # artifact's earlier failure; unrelated successful calls do not.
        for receipt in reversed(receipts):
            for aid in receipt.get("derived_artifact_ids") or []:
                registration_failures.pop(str(aid), None)
            for failure in receipt.get("registration_failures") or []:
                if isinstance(failure, dict) and failure.get("artifact_id"):
                    registration_failures[str(failure["artifact_id"])] = str(failure.get("error"))
        issues.extend(
            f"derived artifact {aid}: registration failed ({error}); "
            "repair registration using the saved files without recomputing successful analysis"
            for aid, error in registration_failures.items()
        )
        current_artifact_ids = {
            str(item)
            for receipt in receipts
            for item in receipt.get("derived_artifact_ids") or []
            if str(item)
        }
        for item in derived_artifact_validation_issues(
            analysis_data,
            artifact_ids=current_artifact_ids,
        )[:8]:
            issues.append(f"derived artifact {item.get('artifact_id')}: {item.get('message')}")
        # Receipt "artifacts" also contains paths mentioned in inspection stdout
        # and temporary preview plots. Neither declares a final deliverable.
        # Only published outputs and registered manifests carry that contract.
        paths: set[str] = set()
        sdk = AnalysisSDK(analysis_data)
        for receipt in receipts:
            for result in receipt.get("published_results") or []:
                if isinstance(result, dict) and result.get("id"):
                    try:
                        result = sdk.get_published_result(str(result["id"])) or result
                    except (OSError, ValueError) as exc:
                        issues.append(f"published result {result['id']}: {exc}")
                        continue
                paths.update(_published_artifact_paths(result).values())
        issues.extend(declared_output_validation_issues(analysis_data, paths))
    return list(dict.fromkeys(issues))


def _pending_tracking_model_decision_message(analysis_data: dict, messages: list) -> str | None:
    """Return the manual model-choice boundary message for the current turn."""
    from core.agent_context import human_message_count, model_decision_autonomy_allowed

    if model_decision_autonomy_allowed(analysis_data, messages):
        return None
    current_user_count = human_message_count(messages)
    for action_type in ("tracking_model_preview", "tracking_model_reuse", "tracking_training_required"):
        pending = get_pending_action(analysis_data, action_type)
        if not isinstance(pending, dict) or not pending.get("requires_user_confirmation"):
            continue
        try:
            created_user_count = int(pending.get("user_message_count_at_creation", current_user_count))
        except (TypeError, ValueError):
            created_user_count = current_user_count
        if current_user_count > created_user_count:
            continue
        if action_type in {"tracking_model_preview", "tracking_model_reuse"}:
            return (
                "I found saved tracking model candidates and paused before grounding or training. "
                "Reply with which model to use or fine-tune, ask me to train fresh, "
                "or ask for more information."
            )
        return (
            "No compatible saved tracking model is available, so I paused before grounding or training. "
            "Please confirm that you want me to train a fresh model."
        )
    return None


def prepare_agent_messages(
    messages: list,
    analysis_data: dict,
    settings: dict | None = None,
) -> list:
    """Build the canonical prompt payload shared by every agent runtime."""
    from core.agent_context import is_discovery_analysis_worker

    settings = dict(settings or {})
    _normalize_active_skills_for_state(analysis_data)
    discovery_worker = is_discovery_analysis_worker(analysis_data)
    refreshed = _refresh_system_prompt(messages, settings, analysis_data)
    last_user_text = _get_last_user_text(refreshed)
    # A Discovery worker may use a skill deliberately activated for the run,
    # but the generic catalogue is chat-time discovery assistance and can bias
    # an otherwise open scientific survey toward whichever workflows happen to
    # be installed.
    skill_messages = (
        _active_skill_messages(analysis_data)
        if discovery_worker
        else _build_skill_messages(analysis_data, last_user_text or "")
    )
    if not discovery_worker:
        skill_messages = list(skill_messages) + _suggested_playbook_messages(analysis_data, refreshed)
    dynamic_context_messages = _dynamic_context_messages(
        analysis_data,
        refreshed,
        settings,
    )
    transcript = list(refreshed[1:])
    window = select_conversation_window(transcript, settings)
    memory_block = ""
    if not discovery_worker:
        memory_block = render_conversation_memory(
            analysis_data,
            raw_start_index=window.raw_start_index,
            raw_completed_turn_count=window.completed_turn_count,
        )
    memory_messages = [SystemMessage(content=memory_block)] if memory_block else []
    assembled = (
        [refreshed[0]]
        + memory_messages
        + list(window.messages)
        + list(skill_messages)
        + list(dynamic_context_messages)
    )

    stored_context_diag = summarize_context_messages(refreshed)
    raw_context_diag = summarize_context_messages(assembled)
    model_name = analysis_data.get("model_option")
    exact_tool_history = bool(model_name) and requires_exact_tool_call_history(model_name)
    # Reasoning-model response items are cryptographically linked to their
    # tool calls. Replacing an earlier AI/tool step with a digest, or changing
    # its call arguments, makes the provider reject the continuation.
    folded = assembled if exact_tool_history else fold_current_turn_messages(assembled)
    prepared = prepare_messages_for_context(
        folded,
        preserve_tool_call_arguments=exact_tool_history,
        recent_repl_code_chars=settings_int(
            settings.get("context/recent_repl_code_chars", CURRENT_REPL_CODE_CHARS),
            CURRENT_REPL_CODE_CHARS,
            minimum=0,
        ),
    )
    prepared = clean_orphan_tool_messages(prepared)
    prepared = _normalize_provider_system_messages(
        prepared,
        model_name,
    )
    compact_context_diag = summarize_context_messages(prepared)
    analysis_data["context_window_diagnostics"] = {
        "stored_transcript": stored_context_diag,
        "conversation_window": {
            "total_turns": window.total_turn_count,
            "completed_turns_retained": window.completed_turn_count,
            "raw_start_index": window.raw_start_index,
            "estimated_tokens": window.estimated_tokens,
        },
        "raw": raw_context_diag,
        "sent_to_llm": compact_context_diag,
    }
    if compact_context_diag.get("total_chars", 0) > 120_000:
        logger.warning(
            "Large LLM context: raw=%s chars, sent=%s chars, messages=%s, largest=%s",
            raw_context_diag.get("total_chars"),
            compact_context_diag.get("total_chars"),
            compact_context_diag.get("message_count"),
            compact_context_diag.get("largest_messages"),
        )
    return prepared


PROGRESS_STALL_MESSAGE_LIMIT = 140
# Reminders before a run may end with a researcher's rule whose published code failed its check.
RULE_CHECK_NUDGES = 2
PROGRESS_STATE_REGRESSION_LIMIT = 3
PROGRESS_IDENTICAL_FAILURE_LIMIT = 3


def _repeated_tool_failure(messages: list, *, since: int) -> str | None:
    """Detect equivalent failures without treating unrelated inspections as repair.

    A successful call of the affected tool or a changed error starts a new
    streak. REPL inspection alone is not progress: it must produce a checkpoint.
    The caller bounds this history to the current user turn.
    """
    streaks = {}
    operations = {}
    for message in messages[max(0, since) :]:
        if isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                args = call.get("args") or {}
                target = {
                    key: args[key]
                    for key in (
                        "video_path",
                        "target_video_paths",
                        "image_paths",
                        "file",
                        "model_id",
                        "artifact_id",
                    )
                    if key in args
                }
                operations[call.get("id")] = json.dumps(target, sort_keys=True, default=str)
        if not isinstance(message, ToolMessage):
            continue
        name = message.name
        operation = (name, operations.get(message.tool_call_id, "{}"))
        content = str(message.content or "")
        failed = (
            message.status == "error"
            or ("REPL_ERROR_SUMMARY" in content and "REPL_RESULT_MEMORY" not in content)
            or (
                message.name == "tracking_and_pose_estimation"
                and content.startswith("Saved-model tracking failed")
            )
        )
        if not failed:
            if name != "python_repl_tool" or any(
                receipt.get("derived_artifact_ids")
                or receipt.get("artifacts")
                or any(_result_is_checkpoint(result) for result in receipt.get("published_results") or [])
                for receipt in _current_repl_receipts([message])
            ):
                streaks.pop(operation, None)
            continue
        error = next(
            (line.strip() for line in content.splitlines() if line.startswith("Error: ")), content.strip()
        )
        if "CUDA out of memory" in error:
            # Allocator byte counts and process IDs vary between equivalent
            # resource failures; they do not make another retry a new strategy.
            error = "CUDA out of memory"
        previous, count = streaks.get(operation, (None, 0))
        streaks[operation] = (error, count + 1 if previous == error else 1)
    for (name, _target), (error, count) in streaks.items():
        if count >= PROGRESS_IDENTICAL_FAILURE_LIMIT:
            return f"{name}: {error[:500]}"
    return None


def _result_is_checkpoint(result: dict) -> bool:
    """Explicit publication counts as progress; copied inspection stdout does not."""
    return isinstance(result, dict) and not any(
        str(note).startswith("Automatically retained from structured JSON stdout")
        for note in result.get("notes") or []
    )


def _progress_fingerprint(analysis_data: dict) -> list:
    """Compact counts of durable domain state used to detect stalled runs."""
    context = state_store.read_memory(analysis_data)
    tracking_state = analysis_data.get("tracking_state") or {}
    statuses = tracking_state.get("tracking_status") or {}
    segmentation_state = analysis_data.get("segmentation_state") or {}
    segmentation_by_video = (
        segmentation_state.get("segmentation_results") if isinstance(segmentation_state, dict) else None
    )
    legacy_segmentation = context.get("segmentation_results")
    segmentation_progress = (
        len(segmentation_by_video)
        if isinstance(segmentation_by_video, dict)
        else (1 if isinstance(legacy_segmentation, dict) and legacy_segmentation else 0)
    )
    return [
        sum(1 for value in statuses.values() if str(value or "") == "completed"),
        sum(
            1
            for video, result in (tracking_state.get("tracking_results") or {}).items()
            if statuses.get(video) == "completed" and isinstance(result, dict) and not result.get("error")
        ),
        sum(
            max(1, int(result.get("revision") or 1))
            for result in context.get("python_repl_results") or []
            if _result_is_checkpoint(result)
        ),
        len(context.get("derived_artifacts") or {}),
        len(context.get("accepted_tracking_datasets") or []),
        len(context.get("accepted_geometries") or {}),
        len(context.get("pointing_points") or {}),
        len(context.get("pointing_masks") or {}),
        segmentation_progress,
    ] + _output_progress(analysis_data)


# Agents often save tables and figures with ordinary file writes, and store definitions, methods or models in
# the lab library, without publishing a REPL result. Both are durable output and count as progress.
_OUTPUT_DIRNAMES = ("derived_artifacts", "plots")
_OUTPUT_FILE_SCAN_LIMIT = 20000
_LIBRARY_WRITE_EVENTS = frozenset(
    {
        "definition_saved",
        "definition_revised",
        "definition_variant",
        "definition_deviation",
        "method_published",
        "skill_drafted",
        "tracking_model_registered",
    }
)
OUTPUT_PROGRESS_FIELDS = 2


def _output_progress(analysis_data: dict) -> list:
    """Files in the experiment's output folders and entries stored in the lab library this experiment.

    Only counted for an experiment with its own root. Files can be removed again (clean-up), so these counts
    raise the progress mark but are not checked for regressions.
    """
    root = (analysis_data or {}).get("experiment_root")
    if not root:
        return [0] * OUTPUT_PROGRESS_FIELDS
    base = os.path.abspath(os.path.expanduser(str(root)))
    files = 0
    stack = [os.path.join(base, name) for name in _OUTPUT_DIRNAMES]
    while stack and files < _OUTPUT_FILE_SCAN_LIMIT:
        try:
            with os.scandir(stack.pop()) as entries:
                for entry in entries:
                    if entry.name.startswith(".") or entry.name == "__pycache__":
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        files += 1
        except OSError:
            continue
    writes = 0
    try:
        from core.learning_ledger import ledger_path

        path = ledger_path(analysis_data)
        if path is not None and os.path.isfile(path):
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    try:
                        if (json.loads(line) or {}).get("event") in _LIBRARY_WRITE_EVENTS:
                            writes += 1
                    except (ValueError, AttributeError):
                        continue
    except Exception:
        pass
    return [files, writes]


def _stalled_message_growth(analysis_data: dict, *, message_count: int, input_len: int) -> int:
    """Messages accumulated this run since durable analysis state last advanced.

    A run that keeps producing results (new tracked videos, published REPL
    results, registered artifacts, accepted datasets/geometries, pointing
    output, new files in its output folders, entries stored in the lab
    library) keeps its budget; only unproductive growth counts toward the stop.
    The graph recursion limit remains the absolute backstop.
    """
    fingerprint = _progress_fingerprint(analysis_data)
    guard = analysis_data.get("_progress_guard")
    stale_guard = (
        not isinstance(guard, dict)
        or len(guard.get("high_watermark", guard.get("fingerprint", []))) != len(fingerprint)
        or int(guard.get("messages_at_progress", 0) or 0) > int(message_count)
        or guard.get("input_len", input_len) != input_len
    )
    if stale_guard:
        guard = {
            "fingerprint": fingerprint,
            "high_watermark": fingerprint,
            "messages_at_progress": int(message_count),
            "regressions": 0,
            "input_len": input_len,
        }
        analysis_data["_progress_guard"] = guard
    else:
        high = guard.get("high_watermark", guard["fingerprint"])
        previous = guard["fingerprint"]
        # Deletion and recreation of the same state are not forward progress.
        # Keep a per-domain high-water mark, rather than resetting on any change.
        advanced = any(now > best for now, best in zip(fingerprint, high))
        if advanced:
            guard["messages_at_progress"] = int(message_count)
            guard["regressions"] = 0
        elif any(now < before for now, before in zip(fingerprint[:-OUTPUT_PROGRESS_FIELDS], previous)):
            guard["regressions"] = int(guard.get("regressions", 0)) + 1
        guard["high_watermark"] = [max(now, best) for now, best in zip(fingerprint, high)]
        guard["fingerprint"] = fingerprint
        guard["input_len"] = input_len
    guard["cycle_detected"] = guard.get("regressions", 0) >= PROGRESS_STATE_REGRESSION_LIMIT
    baseline = max(int(guard.get("messages_at_progress", input_len) or 0), int(input_len))
    return int(message_count) - baseline


def _call_agent(state: BehaveState, config: RunnableConfig) -> Command[Literal["agent", "tools", "__end__"]]:
    """Main agent node: invoke the LLM and decide whether to call tools or end."""
    raise_if_cancelled()
    analysis_data = state.get("analysis_data", {}) or {}
    from core.agent_context import is_discovery_analysis_worker

    discovery_worker = is_discovery_analysis_worker(analysis_data)
    compact_analysis_data_inplace(analysis_data)
    messages = state.get("messages", []) or []

    pending_model_message = _pending_tracking_model_decision_message(analysis_data, messages)
    if pending_model_message:
        return Command(
            update={"messages": [AIMessage(content=pending_model_message)], "analysis_data": analysis_data},
            goto="__end__",
        )

    pending_dep = analysis_data.pop("_pending_dependency", None)
    if pending_dep:
        if discovery_worker:
            msg = AIMessage(
                content=(
                    f"Required optional dependency `{pending_dep}` is unavailable in this autonomous "
                    "analysis worker. Preserve any completed artifacts and record this dependency as "
                    "the blocker.\n\nANALYSIS_STATUS: partial"
                )
            )
            return Command(
                update={"messages": [msg], "analysis_data": analysis_data},
                goto="__end__",
            )
        last_user = _get_last_user_text(messages)
        if _is_affirmative(last_user):
            ok, output = install_python_package(pending_dep)
            snippet = output[:400] + "..." if len(output) > 400 else output
            if ok:
                installed = analysis_data.setdefault("installed_runtime_dependencies", [])
                if pending_dep not in installed:
                    installed.append(pending_dep)
                msg = AIMessage(content=f"Installed `{pending_dep}`. Retrying.\n\n{snippet}".strip())
                return Command(update={"messages": [msg], "analysis_data": analysis_data}, goto="agent")
            else:
                msg = AIMessage(content=f"Installation of `{pending_dep}` failed.\n\n{snippet}".strip())
                return Command(update={"messages": [msg], "analysis_data": analysis_data}, goto="__end__")
        elif _is_negative(last_user):
            msg = AIMessage(content=f"Skipping installation of `{pending_dep}`. Continuing without it.")
            return Command(update={"messages": [msg], "analysis_data": analysis_data}, goto="__end__")
        analysis_data["_pending_dependency"] = pending_dep
        msg = AIMessage(
            content=(
                f"The analysis needs the optional Python package `{pending_dep}`.\n"
                "Reply **yes** to install it, or **no** to skip."
            )
        )
        return Command(update={"messages": [msg], "analysis_data": analysis_data}, goto="__end__")

    # Prepare LLM call
    model_name = analysis_data.get("model_option") or config["configurable"].get("model", OPENAI_MODEL)
    settings = dict(analysis_data.get("_settings") or {})
    for key, value in (analysis_data.get("skills_settings") or {}).items():
        settings.setdefault(key, value)

    current_tools = get_tools(settings)
    llm = create_llm_with_tools(
        model_name,
        current_tools,
        streaming=bool(analysis_data.get("stream_chat_tokens", True)),
        reasoning_effort=analysis_data.get("reasoning_effort"),
    )
    try:
        input_len = state.get("input_messages_len", [0])[0] if state.get("input_messages_len") else 0
    except Exception:
        input_len = len(messages)
    messages_for_llm = prepare_agent_messages(
        messages,
        analysis_data,
        settings,
    )

    # Safety: stop only when the run stalls — many consecutive messages without
    # any new durable analysis output. Productive long runs keep their budget.
    stalled = _stalled_message_growth(analysis_data, message_count=len(messages), input_len=input_len)
    cycle_detected = bool((analysis_data.get("_progress_guard") or {}).get("cycle_detected"))
    repeated_failure = _repeated_tool_failure(messages, since=input_len)
    if stalled > PROGRESS_STALL_MESSAGE_LIMIT or cycle_detected or repeated_failure:
        logger.warning(
            "No analysis progress across %d messages; ending run to avoid an unproductive loop.",
            stalled,
        )
        stop_msg = AIMessage(
            content=(
                (
                    f"Repeated tool failures have prevented progress ({repeated_failure}). "
                    if repeated_failure
                    else "Repeated retries have removed and recreated analysis state without advancing "
                    "the analysis. "
                    if cycle_detected
                    else "I've gone many consecutive steps without producing new analysis results. "
                )
                + "I'm stopping here to avoid an unproductive loop. The work so far is saved in "
                "the analysis state — tell me how you'd like to continue and I'll pick it back up."
            )
        )
        return Command(update={"messages": [stop_msg], "analysis_data": analysis_data}, goto="__end__")

    # LangSmith config
    lconfig = dict(config) if config else {}
    lconfig["tags"] = [f"model:{model_name}", "workflow:react"]
    lconfig["project_name"] = "BehaveAgent"
    lconfig["metadata"] = {"active_skills": analysis_data.get("active_skills", [])}

    llm_start = time.perf_counter()
    try:
        response = llm.invoke(messages_for_llm, config=lconfig)
    except Exception as exc:
        llm_latency = time.perf_counter() - llm_start
        metrics = record_llm_call(
            analysis_data,
            model=model_name,
            latency_s=llm_latency,
            usage=None,
            error=str(exc),
        )
        call_records = metrics.get("llm", {}).get("call_records", [])
        call_index = call_records[-1].get("index", 1) if call_records else 1
        record_llm_trace(
            analysis_data,
            call_index=call_index,
            model=model_name,
            latency_s=llm_latency,
            sent_messages=messages_for_llm,
            usage=None,
            error=str(exc),
        )
        raise
    llm_latency = time.perf_counter() - llm_start
    raise_if_cancelled()
    usage = extract_usage_from_ai_message(response)
    merge_token_usage_into_analysis_data(analysis_data, usage)

    # Repair exact-doubled content from the LLM. Some models repeat large
    # structured responses when the prompt is heavy with schema content.
    _resp_content = getattr(response, "content", "")
    if isinstance(_resp_content, str) and not getattr(response, "tool_calls", None):
        _collapsed_content = _collapse_exact_repeated_text(_resp_content)
        if _collapsed_content != _resp_content:
            logger.warning(
                "[graph] Collapsed exact-doubled LLM content (len=%d -> %d). First 120 chars: %r",
                len(_resp_content),
                len(_collapsed_content),
                _resp_content[:120],
            )
            try:
                response.content = _collapsed_content
            except Exception:
                if hasattr(response, "model_copy"):
                    response = response.model_copy(update={"content": _collapsed_content})
                else:
                    response = AIMessage(content=_collapsed_content)

    metrics = record_llm_call(
        analysis_data,
        model=model_name,
        latency_s=llm_latency,
        usage=usage,
    )
    call_records = metrics.get("llm", {}).get("call_records", [])
    call_index = call_records[-1].get("index", 1) if call_records else 1
    record_llm_trace(
        analysis_data,
        call_index=call_index,
        model=model_name,
        latency_s=llm_latency,
        sent_messages=messages_for_llm,
        response=response,
        usage=usage,
    )

    # Check if the response text contains a dependency install request
    resp_text = message_content_text(getattr(response, "content", ""))
    dep_msg = _handle_dependency_request(resp_text, analysis_data)
    if dep_msg and not getattr(response, "tool_calls", None):
        msg = AIMessage(content=dep_msg)
        return Command(update={"messages": [msg], "analysis_data": analysis_data}, goto="__end__")

    if getattr(response, "tool_calls", None):
        analysis_data.pop("_empty_final_retries", None)
        return Command(update={"messages": [response], "analysis_data": analysis_data}, goto="tools")

    finalization_issues = _analysis_finalization_issues(analysis_data, messages)
    if finalization_issues:
        retries = int(analysis_data.get("_analysis_finalization_retries", 0) or 0)
        issue_lines = "\n".join(f"- {issue}" for issue in finalization_issues[:8])
        if retries < 1:
            analysis_data["_analysis_finalization_retries"] = retries + 1
            nudge = SystemMessage(
                additional_kwargs={"behaveagent_runtime_instruction": True},
                content=(
                    "The current analysis cannot be reported as complete yet:\n"
                    f"{issue_lines}\n"
                    "Resolve the existing QA/artifact state using the appropriate tool and "
                    "registered IDs. Reuse completed durable checkpoints; do not recompute "
                    "successful stages. If resolution is impossible, give a clearly incomplete/"
                    "blocked final answer instead of claiming success."
                ),
            )
            return Command(
                update={"messages": [nudge], "analysis_data": analysis_data},
                goto="agent",
            )
        analysis_data.pop("_analysis_finalization_retries", None)
        response = AIMessage(
            content=(
                "Analysis remains incomplete because required validation did not pass:\n"
                f"{issue_lines}"
                "\n\nCompleted checkpoints remain saved. Resolve the listed issues "
                "before treating this analysis as complete."
            )
        )
    else:
        analysis_data.pop("_analysis_finalization_retries", None)

    # A researcher's rule must be followed exactly: the latest published code for
    # every researcher definition in use has to pass its rule check.
    rule_issues: list[str] = []
    if not finalization_issues and "python_repl_tool" in _tool_names_since_last_user(messages):
        try:
            from core.rule_check import finalization_issues as rule_check_issues

            rule_issues = rule_check_issues(analysis_data)
        except Exception:
            logger.warning("Researcher rule check gate failed.", exc_info=True)
    if rule_issues:
        retries = int(analysis_data.get("_rule_check_retries", 0) or 0)
        issue_lines = "\n".join(f"- {issue}" for issue in rule_issues[:6])
        if retries < RULE_CHECK_NUDGES:
            analysis_data["_rule_check_retries"] = retries + 1
            nudge = SystemMessage(
                additional_kwargs={"behaveagent_runtime_instruction": True},
                content=(
                    "Not ready to report: a researcher's rule must be followed exactly in the primary result.\n"
                    f"{issue_lines}\n"
                    "Make every stated step exact, keep any other removal of frames, animals or time only as a "
                    "separate sensitivity result, rerun so the reported numbers come from that code, and publish "
                    "it with publish_method (it is checked again automatically). If the rule truly cannot be "
                    "applied, say so plainly in the report."
                ),
            )
            return Command(update={"messages": [nudge], "analysis_data": analysis_data}, goto="agent")
        analysis_data.pop("_rule_check_retries", None)
        if not _is_blank_final_content(getattr(response, "content", None)):
            from core.rule_check import unresolved_note

            text = message_content_text(getattr(response, "content", "")) + unresolved_note(rule_issues)
            try:
                response = response.model_copy(update={"content": text})
            except Exception:
                response = AIMessage(content=text)
    else:
        analysis_data.pop("_rule_check_retries", None)

    # Never end a turn on an empty reply: retry once with a nudge, then fall back.
    if _is_blank_final_content(getattr(response, "content", None)):
        retries = int(analysis_data.get("_empty_final_retries", 0) or 0)
        if retries < 1:
            analysis_data["_empty_final_retries"] = retries + 1
            nudge = SystemMessage(
                additional_kwargs={"behaveagent_runtime_instruction": True},
                content=(
                    "Your previous reply was empty. Give the user's final answer now as plain text: "
                    "what you found, any tool or analysis failures and why they happened, and concrete "
                    "next steps. Do not call tools."
                ),
            )
            return Command(update={"messages": [nudge], "analysis_data": analysis_data}, goto="agent")
        analysis_data.pop("_empty_final_retries", None)
        fallback = AIMessage(
            content=(
                "I wasn't able to produce a written summary this turn. Ask me to continue and I'll report "
                "what completed and what blocked the analysis."
            )
        )
        return Command(update={"messages": [fallback], "analysis_data": analysis_data}, goto="__end__")

    analysis_data.pop("_empty_final_retries", None)
    return Command(update={"messages": [response], "analysis_data": analysis_data}, goto="__end__")


def merge_tool_node_result(result):
    """Fold a ToolNode list result into one ``{"messages", "analysis_data"}`` update.

    ToolNode returns a list when any call in a parallel batch returns a
    ``Command``; calls that return plain text arrive as ``{"messages": [...]}``
    dicts in the same list. Both kinds are merged in call order, so every tool
    result reaches the runtime event stream, metrics and analysis-data merge.
    Lists with navigation (``goto``/``graph``) or non-dict updates are returned
    unchanged.
    """
    if not isinstance(result, list) or not result:
        return result
    updates = []
    for item in result:
        if isinstance(item, Command):
            if getattr(item, "goto", None) or getattr(item, "graph", None) is not None:
                return result
            update = getattr(item, "update", None) or {}
        else:
            update = item
        if not isinstance(update, dict):
            return result
        updates.append(update)
    merged_result = {"messages": [], "analysis_data": {}}
    for update in updates:
        messages_update = update.get("messages")
        if isinstance(messages_update, list):
            merged_result["messages"].extend(messages_update)
        elif messages_update is not None:
            merged_result["messages"].append(messages_update)
        if isinstance(update.get("analysis_data"), dict):
            deep_merge_inplace(merged_result["analysis_data"], update["analysis_data"])
    return merged_result


def execute_tool_calls(state: BehaveState, config: RunnableConfig | None = None):
    """Execute pending calls through BehaveAgent's canonical tool runtime."""
    raise_if_cancelled()
    analysis_data = state.get("analysis_data", {})
    compact_analysis_data_inplace(analysis_data)
    settings = dict(analysis_data.get("_settings") or {})
    current_tools = get_tools(settings)
    node = ToolNode(current_tools)
    tool_names = _pending_tool_names(state.get("messages", []))
    tool_start = time.perf_counter()
    try:
        guard = (
            discovery_gpu_slot(analysis_data) if discovery_gpu_tools_pending(tool_names) else nullcontext()
        )
        with guard:
            result = node.invoke(state, config)
    except Exception as exc:
        tool_latency = time.perf_counter() - tool_start
        metrics = record_tool_batch(
            analysis_data,
            tool_names=tool_names,
            latency_s=tool_latency,
            error=str(exc),
        )
        batch_records = metrics.get("tools", {}).get("batch_records", [])
        batch_index = batch_records[-1].get("index", 1) if batch_records else 1
        record_tool_batch_trace(
            analysis_data,
            batch_index=batch_index,
            tool_names=tool_names,
            latency_s=tool_latency,
            input_messages=state.get("messages", []),
            error=str(exc),
        )
        raise
    tool_latency = time.perf_counter() - tool_start

    result = merge_tool_node_result(result)

    if isinstance(result, dict) and "analysis_data" not in result:
        result["analysis_data"] = state.get("analysis_data", analysis_data)
    if isinstance(result, dict):
        returned_analysis_data = result.get("analysis_data")
        if isinstance(returned_analysis_data, dict) and returned_analysis_data is not analysis_data:
            deep_merge_inplace(analysis_data, returned_analysis_data)
        result["analysis_data"] = analysis_data

    metrics = record_tool_batch(
        analysis_data,
        tool_names=tool_names,
        latency_s=tool_latency,
    )
    batch_records = metrics.get("tools", {}).get("batch_records", [])
    batch_index = batch_records[-1].get("index", 1) if batch_records else 1
    result_messages = result.get("messages", []) if isinstance(result, dict) else result
    record_tool_batch_trace(
        analysis_data,
        batch_index=batch_index,
        tool_names=tool_names,
        latency_s=tool_latency,
        input_messages=state.get("messages", []),
        result_messages=result_messages,
    )

    # Scan tool outputs for MISSING_DEPENDENCY_REQUEST
    if isinstance(result, dict) and "messages" in result:
        for msg in result["messages"]:
            content = getattr(msg, "content", "") or ""
            if isinstance(content, str) and "MISSING_DEPENDENCY_REQUEST" in content:
                dep_msg = _handle_dependency_request(content, analysis_data)
                if dep_msg:
                    result.setdefault("analysis_data", {}).update(analysis_data)
    if isinstance(result, dict) and isinstance(result.get("analysis_data"), dict):
        try:
            compact_analysis_data_inplace(result["analysis_data"])
            context = state_store.memory(result["analysis_data"])
            context["artifacts"] = build_artifact_registry(result["analysis_data"])
            save_ledger(result["analysis_data"], context["artifacts"])
        except Exception:
            logger.warning(
                "Failed to refresh lightweight artifact registry after tool execution.", exc_info=True
            )
    return result


def _call_tools(state: BehaveState, config: RunnableConfig):
    """LangGraph node wrapper around the shared BehaveAgent tool runtime."""
    return execute_tool_calls(state, config)


def _pending_tool_names(messages: list) -> list[str]:
    for msg in reversed(messages or []):
        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            continue
        names = []
        for call in tool_calls:
            if isinstance(call, dict):
                name = call.get("name")
            else:
                name = getattr(call, "name", None)
            if name:
                names.append(str(name))
        if names:
            return names
    return []


def _get_last_user_text(messages: list) -> str | None:
    for msg in reversed(messages or []):
        if isinstance(msg, HumanMessage):
            content = getattr(msg, "content", None)
            if isinstance(content, str) and content.strip():
                return content.strip()
    return None


# Build graph

graph = StateGraph(BehaveState)
graph.add_edge(START, "agent")
graph.add_node("agent", _call_agent)
graph.add_node("tools", _call_tools)
graph.add_edge("tools", "agent")

graph_runnable = graph.compile()


# Public API


def invoke_our_graph(
    messages,
    context,
    model_choose,
    settings=None,
    callbacks=None,
    recursion_limit=400,
):
    from prompt import get_system_prompt

    if settings is not None:
        context["_settings"] = dict(settings)

    system_prompt_text = get_system_prompt(settings, context, messages=messages)
    system_msg = SystemMessage(content=system_prompt_text)

    # Always refresh the system prompt so prompt.py edits take effect mid-session
    if messages and isinstance(messages[0], SystemMessage):
        messages = [system_msg] + list(messages[1:])
    else:
        messages = [system_msg] + list(messages or [])

    config = {"recursion_limit": int(recursion_limit), "configurable": {"model": model_choose}}
    if callbacks:
        config["callbacks"] = callbacks
    raise_if_cancelled()
    return graph_runnable.invoke(
        {
            "messages": messages,
            "input_messages_len": [len(messages)],
            "analysis_data": context,
        },
        config=config,
    )


def stream_our_graph(
    messages,
    context,
    model_choose,
    settings=None,
    callbacks=None,
    recursion_limit=400,
):
    from prompt import get_system_prompt

    if settings is not None:
        context["_settings"] = dict(settings)

    system_prompt_text = get_system_prompt(settings, context, messages=messages)
    system_msg = SystemMessage(content=system_prompt_text)

    if messages and isinstance(messages[0], SystemMessage):
        messages = [system_msg] + list(messages[1:])
    else:
        messages = [system_msg] + list(messages or [])

    config = {"recursion_limit": int(recursion_limit), "configurable": {"model": model_choose}}
    if callbacks:
        config["callbacks"] = callbacks
    try:
        raise_if_cancelled()
        for event in graph_runnable.stream(
            {
                "messages": messages,
                "input_messages_len": [len(messages)],
                "analysis_data": context,
            },
            config=config,
            stream_mode="updates",
        ):
            raise_if_cancelled()
            yield event
    except ExecutionCancelled:
        logger.info("Graph execution cancelled by user.")
        raise
