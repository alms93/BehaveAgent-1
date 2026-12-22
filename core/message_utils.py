"""Prepare conversation context, extract text and usage, and clean messages for replay."""

import json
import logging
import re
from collections.abc import Mapping
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from core.context_budget import (
    CURRENT_REPL_CONTEXT_KEEP_LAST,
    MIDTURN_FOLD_BATCH,
    MIDTURN_FOLD_DIGEST_CHARS,
    MIDTURN_FOLD_KEEP_RECENT,
    MIDTURN_FOLD_MIN_MESSAGES,
    POINTING_CONTEXT_MAX_CHARS,
    SMALL_STDOUT_VERBATIM_LIMIT,
    TOOL_CONTEXT_CHARS,
    VISUAL_INSPECT_DESCRIPTIVE_CONTEXT_CHARS,
)

logger = logging.getLogger(__name__)

PYTHON_REPL_TOOL_NAME = "python_repl_tool"
VIDEO_SEARCH_TOOL_NAME = "video_search"
VISUAL_INSPECT_TOOL_NAME = "visual_inspect_tool"
PARADIGM_IDENTIFICATION_TOOL_NAME = "paradigm_identification"
POINTING_TOOL_NAME = "pointing_tool"
POINTING_TOOL_DETAILS_PREFIX = "POINTING_TOOL_DETAILS"
PARADIGM_CARD_PREFIX = "[paradigm-card]"
TRACKING_MODEL_DECISION_PREFIX = "[tracking-model-decision]"
VISUAL_INSPECT_UI_PREFIX = "[visual-inspect-ui]"
_CARD_TYPES = {
    PARADIGM_CARD_PREFIX: "paradigm_identification_card",
    TRACKING_MODEL_DECISION_PREFIX: "tracking_model_decision",
}


def split_ui_card(text: str, prefix: str) -> tuple[dict, str]:
    """Separate a tool's single-line JSON card from the visible reply."""
    if not isinstance(text, str) or prefix not in text:
        return {}, text
    lines = text.splitlines()
    visible = "\n".join(line for line in lines if not line.strip().startswith(prefix)).strip()
    for raw in lines:
        line = raw.strip()
        if not line.startswith(prefix):
            continue
        try:
            payload = json.loads(line[len(prefix) :].strip())
        except ValueError:
            break
        if isinstance(payload, dict) and payload.get("type") == _CARD_TYPES[prefix]:
            return payload, visible
    return {}, visible


def tool_status_payload(details: str) -> dict:
    """Distinguish live progress events from ordinary tool output."""
    if not details:
        return {}
    try:
        payload = json.loads(details)
    except (TypeError, ValueError):
        return {}
    if isinstance(payload, dict) and payload.get("type") in ("tracking_progress", "visual_inspect_status"):
        return payload
    return {}


def message_content_text(content: Any) -> str:
    """Return user-visible text without serializing provider control blocks."""
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, Mapping) and item.get("type") in {
            "text",
            "output_text",
        }:
            text = str(item.get("text") or "").strip()
        else:
            # Reasoning, function-call, image, and other provider-native
            # blocks are required for replay but are not assistant prose.
            text = ""
        if text:
            parts.append(text)
    return "\n".join(parts).strip()


def message_text(message: Any) -> str:
    return message_content_text(getattr(message, "content", ""))


def raw_message_text(message: Any, *, stringify_other: bool = False) -> str:
    """Read internal context, including untyped text blocks in saved conversations.

    Use message_text for display so provider control blocks stay hidden.
    """
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return str(content or "").strip() if stringify_other else ""
    parts = []
    for block in content:
        value = block.get("text") if isinstance(block, dict) else block
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    return "\n".join(parts)


def _jsonish_len(value: Any) -> int:
    try:
        return len(json.dumps(value, default=str))
    except Exception:
        return len(str(value or ""))


def _tool_call_name(call: Any) -> str | None:
    if isinstance(call, dict):
        name = call.get("name")
        if name:
            return str(name)
        function = call.get("function")
        if isinstance(function, dict) and function.get("name"):
            return str(function.get("name"))
        return None
    name = getattr(call, "name", None)
    return str(name) if name else None


def _query_chars_from_args(args: Any) -> int:
    payload = args
    if isinstance(args, str):
        try:
            payload = json.loads(args)
        except Exception:
            return len(args)
    if isinstance(payload, dict):
        query = payload.get("query")
        if isinstance(query, str):
            return len(query)
        if query is not None:
            return len(str(query))
    return _jsonish_len(args)


def _redacted_python_repl_args(args: Any, *, reason: str) -> dict[str, str]:
    original_chars = _query_chars_from_args(args)
    return {
        "query": (
            f"[python_repl_tool query omitted from {reason}; "
            f"original_query_chars={original_chars}. "
            "Full generated code is saved in python_repl logs/traces when available.]"
        )
    }


def _redact_tool_call_mapping(call: Any, *, reason: str) -> tuple[Any, bool]:
    if not isinstance(call, dict):
        return call, False
    if _tool_call_name(call) != PYTHON_REPL_TOOL_NAME:
        return call, False

    redacted = dict(call)
    changed = False
    if "args" in redacted:
        redacted["args"] = _redacted_python_repl_args(redacted.get("args"), reason=reason)
        changed = True

    function = redacted.get("function")
    if isinstance(function, dict):
        fn = dict(function)
        if "arguments" in fn:
            fn["arguments"] = json.dumps(
                _redacted_python_repl_args(fn.get("arguments"), reason=reason),
                sort_keys=True,
            )
            redacted["function"] = fn
            changed = True

    if not changed:
        redacted["args"] = _redacted_python_repl_args({}, reason=reason)
        changed = True
    return redacted, changed


def _redact_tool_call_list(tool_calls: Any, *, reason: str, preserve_ids=()) -> tuple[Any, bool]:
    if not isinstance(tool_calls, list):
        return tool_calls, False
    changed = False
    redacted_calls = []
    for call in tool_calls:
        if isinstance(call, dict) and call.get("id") in preserve_ids:
            redacted_calls.append(call)
            continue
        redacted, item_changed = _redact_tool_call_mapping(call, reason=reason)
        redacted_calls.append(redacted)
        changed = changed or item_changed
    return redacted_calls, changed


def redact_python_repl_tool_calls_payload(payload: Any, *, reason: str = "saved session") -> Any:
    """Return a payload copy with generated REPL code removed from tool calls."""
    if not isinstance(payload, dict):
        return payload

    redacted = dict(payload)
    tool_calls, changed = _redact_tool_call_list(redacted.get("tool_calls"), reason=reason)
    if changed:
        redacted["tool_calls"] = tool_calls

    additional = redacted.get("additional_kwargs")
    if isinstance(additional, dict):
        additional_copy = dict(additional)
        raw_calls, raw_changed = _redact_tool_call_list(additional_copy.get("tool_calls"), reason=reason)
        if raw_changed:
            additional_copy["tool_calls"] = raw_calls
            redacted["additional_kwargs"] = additional_copy
    return redacted


def clean_incomplete_tool_sequences(messages: Any) -> list[Any]:
    """Return a provider-safe copy of history after an interrupted tool batch.

    LangChain/OpenAI histories require every assistant tool-call batch to be
    followed immediately by a response for every call id. Cancellation can
    interrupt that batch halfway through. The durable history must retain that
    evidence for replay; only the copy prepared for the next model request is
    allowed to strip incomplete calls and their now-orphaned responses.
    """

    reconstructed = list(messages or [])
    cleaned: list[Any] = []
    index = 0
    while index < len(reconstructed):
        message = reconstructed[index]
        if not isinstance(message, AIMessage):
            # A ToolMessage is only valid as part of the immediately preceding
            # assistant tool-call batch, which is consumed in that AI branch.
            # Standalone tool responses poison the next provider request.
            if not isinstance(message, ToolMessage):
                cleaned.append(message)
            index += 1
            continue

        tool_calls = getattr(message, "tool_calls", None)
        invalid_tool_calls = getattr(message, "invalid_tool_calls", None) or []
        additional_kwargs = getattr(message, "additional_kwargs", {}) or {}
        raw_tool_calls = (
            additional_kwargs.get("tool_calls") if isinstance(additional_kwargs, Mapping) else None
        )
        malformed_tool_payload = bool(invalid_tool_calls) or (not tool_calls and bool(raw_tool_calls))
        if not tool_calls and not malformed_tool_payload:
            cleaned.append(message)
            index += 1
            continue

        if malformed_tool_payload:
            cursor = index + 1
            while cursor < len(reconstructed) and isinstance(reconstructed[cursor], ToolMessage):
                cursor += 1
            message_dict = message.model_dump() if hasattr(message, "model_dump") else message.dict()
            message_dict.pop("tool_calls", None)
            message_dict.pop("invalid_tool_calls", None)
            if isinstance(message_dict.get("additional_kwargs"), dict):
                message_dict["additional_kwargs"] = {
                    key: value
                    for key, value in message_dict["additional_kwargs"].items()
                    if key != "tool_calls"
                }
            cleaned.append(AIMessage(**message_dict))
            index = cursor
            continue

        tool_call_id_list: list[str] = []
        for tool_call in tool_calls:
            if isinstance(tool_call, dict):
                call_id = tool_call.get("id") or tool_call.get("tool_call_id")
            else:
                call_id = getattr(tool_call, "id", None) or getattr(tool_call, "tool_call_id", None)
            if call_id:
                tool_call_id_list.append(str(call_id))
        tool_call_ids = set(tool_call_id_list)
        calls_well_formed = len(tool_call_id_list) == len(tool_calls) and len(tool_call_ids) == len(
            tool_call_id_list
        )

        response_ids: list[str] = []
        response_batch: list[ToolMessage] = []
        cursor = index + 1
        while cursor < len(reconstructed):
            response = reconstructed[cursor]
            if not isinstance(response, ToolMessage):
                break
            response_id = getattr(response, "tool_call_id", None)
            if response_id:
                response_ids.append(str(response_id))
            response_batch.append(response)
            cursor += 1

        valid_response_ids = (
            calls_well_formed
            and len(response_ids) == len(response_batch) == len(tool_call_ids)
            and len(set(response_ids)) == len(response_ids)
            and set(response_ids) == tool_call_ids
        )
        if valid_response_ids:
            cleaned.append(message)
            cleaned.extend(response_batch)
            index = cursor
            continue

        message_dict = message.model_dump() if hasattr(message, "model_dump") else message.dict()
        message_dict.pop("tool_calls", None)
        if isinstance(message_dict.get("additional_kwargs"), dict):
            message_dict["additional_kwargs"] = {
                key: value for key, value in message_dict["additional_kwargs"].items() if key != "tool_calls"
            }
        cleaned.append(AIMessage(**message_dict))
        # None of the partial responses can remain after stripping the
        # assistant tool calls: each would otherwise be an orphan ToolMessage.
        index = cursor

    return cleaned


def _copy_message_with_updates(message: Any, updates: dict[str, Any]) -> Any:
    if not updates:
        return message
    if hasattr(message, "model_copy"):
        try:
            return message.model_copy(update=updates)
        except Exception:
            pass
    try:
        data = message.model_dump() if hasattr(message, "model_dump") else message.dict()
        data.update(updates)
        return message.__class__(**data)
    except Exception:
        return message


def _redact_python_repl_tool_calls_message(message: Any, *, reason: str, preserve_ids=()) -> Any:
    updates: dict[str, Any] = {}
    tool_calls, changed = _redact_tool_call_list(
        getattr(message, "tool_calls", None), reason=reason, preserve_ids=preserve_ids
    )
    if changed:
        updates["tool_calls"] = tool_calls

    additional = getattr(message, "additional_kwargs", None)
    if isinstance(additional, dict):
        additional_copy = dict(additional)
        raw_calls, raw_changed = _redact_tool_call_list(
            additional_copy.get("tool_calls"), reason=reason, preserve_ids=preserve_ids
        )
        if raw_changed:
            additional_copy["tool_calls"] = raw_calls
            updates["additional_kwargs"] = additional_copy
    return _copy_message_with_updates(message, updates)


def _redact_visual_inspect_tool_call_mapping(call: Any) -> tuple[Any, bool]:
    if not isinstance(call, dict):
        return call, False
    if _tool_call_name(call) != VISUAL_INSPECT_TOOL_NAME:
        return call, False

    redacted = dict(call)
    changed = False
    if "args" in redacted and redacted.get("args") != {}:
        redacted["args"] = {}
        changed = True

    function = redacted.get("function")
    if isinstance(function, dict):
        fn = dict(function)
        if fn.get("arguments") != "{}":
            fn["arguments"] = "{}"
            changed = True
        redacted["function"] = fn
    elif "args" not in redacted:
        redacted["args"] = {}
        changed = True
    return redacted, changed


def _redact_visual_inspect_tool_call_list(tool_calls: Any) -> tuple[Any, bool]:
    if not isinstance(tool_calls, list):
        return tool_calls, False
    changed = False
    redacted_calls = []
    for call in tool_calls:
        redacted, item_changed = _redact_visual_inspect_tool_call_mapping(call)
        redacted_calls.append(redacted)
        changed = changed or item_changed
    return redacted_calls, changed


def _redact_visual_inspect_tool_calls_message(message: Any) -> Any:
    updates: dict[str, Any] = {}
    tool_calls, changed = _redact_visual_inspect_tool_call_list(getattr(message, "tool_calls", None))
    if changed:
        updates["tool_calls"] = tool_calls

    additional = getattr(message, "additional_kwargs", None)
    if isinstance(additional, dict):
        additional_copy = dict(additional)
        raw_calls, raw_changed = _redact_visual_inspect_tool_call_list(additional_copy.get("tool_calls"))
        if raw_changed:
            additional_copy["tool_calls"] = raw_calls
            updates["additional_kwargs"] = additional_copy
    return _copy_message_with_updates(message, updates)


def clean_orphan_tool_messages(messages: list) -> list:
    """Remove ToolMessages whose matching AIMessage tool_call_id is absent."""
    valid_tool_call_ids = set()
    for msg in messages:
        if isinstance(msg, AIMessage):
            for tc in getattr(msg, "tool_calls", []) or []:
                tc_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                if tc_id:
                    valid_tool_call_ids.add(tc_id)

    cleaned = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            tool_call_id = getattr(msg, "tool_call_id", None)
            if tool_call_id and tool_call_id in valid_tool_call_ids:
                cleaned.append(msg)
        else:
            cleaned.append(msg)
    return cleaned


MIDTURN_FOLD_HEADER = (
    "[Earlier steps this turn, condensed — full results in published results and analysis state]"
)


def fold_current_turn_messages(messages: list) -> list:
    """Fold old whole-step batches of the current turn into digest AIMessages.

    A long tool-using turn accumulates one AIMessage+ToolMessages step per
    action and none of it ever leaves the payload. Once the current turn (the
    contiguous AI/Tool run after the last HumanMessage) exceeds
    MIDTURN_FOLD_MIN_MESSAGES, complete fixed batches of whole steps that lie
    entirely before the keep-recent tail are each replaced by one plain
    AIMessage digest derived only from that batch, so already-emitted digest
    bytes never change as the turn grows and no tool_call/ToolMessage pair is
    ever split.
    """
    items = list(messages or [])
    last_human = next(
        (index for index in range(len(items) - 1, -1, -1) if isinstance(items[index], HumanMessage)),
        None,
    )
    if last_human is None:
        return items
    start = last_human + 1
    end = start
    while end < len(items) and isinstance(items[end], (AIMessage, ToolMessage)):
        end += 1
    turn = items[start:end]
    if len(turn) <= MIDTURN_FOLD_MIN_MESSAGES:
        return items

    units = _turn_step_units(turn)
    boundary = len(turn) - MIDTURN_FOLD_KEEP_RECENT
    digests: list[AIMessage] = []
    unit_index = 0
    folded_messages = 0
    while unit_index < len(units):
        batch: list[list] = []
        batch_size = 0
        cursor = unit_index
        while cursor < len(units) and batch_size < MIDTURN_FOLD_BATCH:
            batch.append(units[cursor])
            batch_size += len(units[cursor])
            cursor += 1
        if batch_size < MIDTURN_FOLD_BATCH or folded_messages + batch_size > boundary:
            break
        digests.append(AIMessage(content=_midturn_batch_digest(batch)))
        unit_index = cursor
        folded_messages += batch_size
    if not digests:
        return items
    return items[:start] + digests + turn[folded_messages:] + items[end:]


def _turn_step_units(turn: list) -> list[list]:
    units: list[list] = []
    index = 0
    while index < len(turn):
        message = turn[index]
        has_calls = isinstance(message, AIMessage) and bool(
            getattr(message, "tool_calls", None) or getattr(message, "invalid_tool_calls", None)
        )
        unit = [message]
        index += 1
        if has_calls:
            while index < len(turn) and isinstance(turn[index], ToolMessage):
                unit.append(turn[index])
                index += 1
        units.append(unit)
    return units


def _midturn_repl_goal(message: Any) -> str:
    for call in getattr(message, "tool_calls", None) or []:
        if _tool_call_name(call) != PYTHON_REPL_TOOL_NAME:
            continue
        args = call.get("args") if isinstance(call, dict) else getattr(call, "args", None)
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                continue
        query = args.get("query") if isinstance(args, dict) else None
        if not isinstance(query, str):
            continue
        match = re.search(r"(?m)^\s*#\s*Goal:\s*(.+)$", query)
        if match:
            return " ".join(match.group(1).split())[:80]
    return ""


def _midturn_repl_detail(content: str) -> list[str]:
    raw = str(content or "")
    details: list[str] = []
    marker = "REPL_RESULT_MEMORY\n"
    marker_at = raw.rfind(marker)
    if marker_at >= 0:
        try:
            payload, _end = json.JSONDecoder().raw_decode(raw[marker_at + len(marker) :].lstrip())
        except (TypeError, ValueError, json.JSONDecodeError):
            return details
        if isinstance(payload, dict):
            for fact in _bounded_sequence(payload.get("stdout_facts"), 6):
                details.append(f"  {fact}")
            for line in _bounded_sequence(payload.get("stdout_tail"), 3):
                details.append(f"  {line}")
        return details
    if "REPL_ERROR_SUMMARY" in raw:
        for line in raw.splitlines():
            if line.startswith("Error: "):
                details.append(f"  {line}")
                break
    return details


def _midturn_visual_detail(content: str) -> list[str]:
    details: list[str] = []
    blocks = _visual_qa_context_blocks(content)
    if len(blocks) > 1:
        # Older active-turn digests must retain the same candidate associations
        # as recent tool messages, rather than keeping only the first verdict.
        for block in blocks:
            reason = block.get("reason") or "No REASON provided for this QA block."
            details.append(
                f"  {block['label']}: QA_STATUS: {block['status']}; "
                f"REASON: {_bounded_sentence_text(reason, max_chars=260)}"
            )
        return details
    qa_line = None
    goal_line = None
    for line in str(content or "").splitlines():
        stripped = line.strip()
        if qa_line is None and re.match(r"(?i)^QA_STATUS\s*:", stripped):
            qa_line = stripped
        elif goal_line is None and re.match(r"(?i)^\**\s*analysis goal\b", stripped):
            goal_line = stripped
        if qa_line is not None and goal_line is not None:
            break
    if qa_line:
        details.append(f"  {qa_line}")
    if goal_line:
        details.append(f"  {goal_line}")
    return details


def _midturn_unit_entry(unit: list) -> tuple[str, list[str]]:
    head = unit[0]
    tool_names = [
        name for name in (_tool_call_name(call) for call in getattr(head, "tool_calls", None) or []) if name
    ]
    if not tool_names:
        text = str(getattr(head, "content", "") or "").strip()
        details = [f"  {line}" for line in text.splitlines()] if text else []
        return "- assistant: -> note", details

    names = ", ".join(dict.fromkeys(tool_names))
    intent = _midturn_repl_goal(head)
    status = "success"
    details: list[str] = []
    for message in unit[1:]:
        if not isinstance(message, ToolMessage):
            continue
        content = str(getattr(message, "content", "") or "")
        if str(getattr(message, "status", "") or "").lower() == "error" or (
            "REPL_ERROR_SUMMARY" in content and "REPL_RESULT_MEMORY" not in content
        ):
            status = "error"
        if _is_python_repl_tool_message(message):
            details.extend(_midturn_repl_detail(content))
        elif _is_visual_inspect_tool_message(message):
            details.extend(_midturn_visual_detail(content))
    intent_part = f" {intent}" if intent else ""
    return f"- {names}:{intent_part} -> {status}", details


def _midturn_batch_digest(units: list[list]) -> str:
    entries = [_midturn_unit_entry(unit) for unit in units]

    def _render(detail_start: int) -> str:
        lines = [MIDTURN_FOLD_HEADER]
        for position, (line, details) in enumerate(entries):
            lines.append(line)
            if position >= detail_start:
                lines.extend(details)
        return "\n".join(lines)

    for detail_start in range(len(entries)):
        rendered = _render(detail_start)
        if len(rendered) <= MIDTURN_FOLD_DIGEST_CHARS:
            return rendered
    return _render(len(entries))


def prepare_messages_for_context(
    messages,
    *,
    tool_context_chars=TOOL_CONTEXT_CHARS,
    preserve_tool_call_arguments: bool = False,
    recent_repl_code_chars: int = 0,
):
    """Sanitize the selected active/recent prompt messages.

    Long-term selection is owned by :mod:`core.conversation_memory`. Completed
    historical turns arrive here without tool traces, so this function only
    protects the active tool protocol, strips UI payloads, and bounds current
    tool results. Human and visible assistant prose are never mechanically
    summarized or capped here.
    """
    recent_repl_tool_call_ids = _recent_tool_message_ids(
        messages,
        PYTHON_REPL_TOOL_NAME,
        keep_last=CURRENT_REPL_CONTEXT_KEEP_LAST,
    )
    # Preserve complete queries, newest first. Never retain half a program as
    # executable history. Zero retains the legacy aggressive-redaction mode.
    preserved_code_ids = set()
    remaining = max(0, recent_repl_code_chars)
    for message in reversed(messages or []):
        if isinstance(message, HumanMessage):
            break
        calls = getattr(message, "tool_calls", None) or getattr(message, "additional_kwargs", {}).get(
            "tool_calls", []
        )
        for call in reversed(calls):
            if not isinstance(call, dict) or _tool_call_name(call) != PYTHON_REPL_TOOL_NAME:
                continue
            call_id = call.get("id")
            if call_id not in recent_repl_tool_call_ids or call_id in preserved_code_ids:
                continue
            args = call.get("args", (call.get("function") or {}).get("arguments"))
            size = _query_chars_from_args(args)
            if size <= remaining:
                preserved_code_ids.add(call_id)
                remaining -= size
    prepared = []
    for msg in messages or []:
        if isinstance(msg, AIMessage) and not preserve_tool_call_arguments:
            msg = _redact_python_repl_tool_calls_message(
                msg, reason="model context", preserve_ids=preserved_code_ids
            )
            msg = _redact_visual_inspect_tool_calls_message(msg)

        content = getattr(msg, "content", None)
        if not isinstance(content, str):
            prepared.append(msg)
            continue

        if isinstance(msg, SystemMessage):
            prepared.append(msg)
            continue

        if isinstance(msg, ToolMessage):
            cleaned = _strip_hidden_ui_payloads(content)
            if _is_visual_inspect_tool_message(msg):
                cleaned = _visual_inspect_context_result(msg, cleaned)
                prepared.append(_copy_message_with_content(msg, cleaned))
                continue
            if _is_paradigm_identification_tool_message(msg):
                cleaned = _paradigm_context_receipt(msg, cleaned)
                prepared.append(_copy_message_with_content(msg, cleaned))
                continue
            if _is_python_repl_tool_message(msg) and _tool_message_id(msg) not in recent_repl_tool_call_ids:
                cleaned = _repl_context_omission(msg, cleaned)
                prepared.append(_copy_message_with_content(msg, cleaned))
                continue
            if _is_python_repl_result_memory(msg, cleaned):
                cleaned = _repl_result_memory_context(cleaned, max_chars=900)
                prepared.append(_copy_message_with_content(msg, cleaned))
                continue
            if _is_pointing_tool_message(msg):
                cleaned = _pointing_context_result(cleaned)
                prepared.append(_copy_message_with_content(msg, cleaned))
                continue
            if len(cleaned) > tool_context_chars:
                cleaned = _tool_context_summary(msg, cleaned, tool_context_chars)
            prepared.append(_copy_message_with_content(msg, cleaned))
            continue

        cleaned = _strip_hidden_ui_payloads(content)
        prepared.append(_copy_message_with_content(msg, cleaned))
    return prepared


def _copy_message_with_content(message: Any, content: str) -> Any:
    if getattr(message, "content", None) == content:
        return message
    return _copy_message_with_updates(message, {"content": content})


def _strip_hidden_ui_payloads(text: str) -> str:
    lines = []
    hidden_prefixes = (
        *_CARD_TYPES,
        "[analysis-plan-decision]",
        VISUAL_INSPECT_UI_PREFIX,
    )
    for line in str(text or "").splitlines():
        stripped = line.lstrip()
        if any(stripped.startswith(prefix) for prefix in hidden_prefixes):
            prefix = stripped.split("]", 1)[0] + "]"
            lines.append(f"{prefix} omitted from model context; UI-only payload retained in session.")
        else:
            lines.append(line)
    return "\n".join(lines).strip()


def _artifact_lines(message: Any, *, max_items: int = 12) -> list[str]:
    artifacts = getattr(message, "artifact", None) or []
    if isinstance(artifacts, str):
        artifacts = [artifacts]
    result = []
    for item in artifacts[:max_items]:
        if isinstance(item, str) and item:
            result.append(f"- {item}")
    if isinstance(artifacts, list) and len(artifacts) > max_items:
        result.append(f"- ...and {len(artifacts) - max_items} more artifact(s)")
    return result


def _tool_message_id(message: Any) -> str | None:
    tool_call_id = getattr(message, "tool_call_id", None)
    return str(tool_call_id) if tool_call_id else None


def _recent_tool_message_ids(messages: Any, tool_name: str, *, keep_last: int) -> set[str]:
    if keep_last <= 0:
        return set()
    ids: list[str] = []
    for msg in messages or []:
        if not isinstance(msg, ToolMessage):
            continue
        if getattr(msg, "name", None) != tool_name:
            continue
        tool_call_id = _tool_message_id(msg)
        if tool_call_id:
            ids.append(tool_call_id)
    return set(ids[-keep_last:])


def _is_visual_inspect_tool_message(message: Any) -> bool:
    return getattr(message, "name", None) == VISUAL_INSPECT_TOOL_NAME


def _is_paradigm_identification_tool_message(message: Any) -> bool:
    return getattr(message, "name", None) == PARADIGM_IDENTIFICATION_TOOL_NAME


def _is_pointing_tool_message(message: Any) -> bool:
    return getattr(message, "name", None) == POINTING_TOOL_NAME


def _pointing_context_result(text: str) -> str:
    """Keep a pointing result's summary and coordinate table readable in context.

    The generic >1.8k-char summarizer would strip the very coordinates a
    "return coordinates" request needs. Instead, drop the bulky UI-only
    POINTING_TOOL_DETAILS payload, dedupe repeated lines, and keep the rest
    (summary + per-frame coordinate table) up to a generous budget.
    """
    kept: list[str] = []
    seen: set[str] = set()
    for line in str(text or "").splitlines():
        if line.lstrip().startswith(POINTING_TOOL_DETAILS_PREFIX):
            continue
        marker = line.strip()
        if marker and marker in seen and marker.startswith("- "):
            continue
        seen.add(marker)
        kept.append(line)
    rendered = "\n".join(kept).strip()
    if len(rendered) <= POINTING_CONTEXT_MAX_CHARS:
        return rendered
    truncated = rendered[:POINTING_CONTEXT_MAX_CHARS].rstrip()
    return (
        truncated
        + "\n  - ...coordinate table truncated for context; the full per-frame coordinates are in the "
        "points JSON above (`frames[].returned_points[]` with `x_px`/`y_px` fields)."
    )


def _paradigm_context_receipt(message: ToolMessage, text: str) -> str:
    status = getattr(message, "status", None) or "unknown"
    lines = [
        "TOOL_RESULT",
        "tool=paradigm_identification",
        f"status={status}",
        "state_updated=analysis_context.paradigm_state,analysis_context.scene,analysis_context.video_scene",
    ]
    artifact = _saved_path_from_text(text)
    if artifact:
        lines.append(f"artifact={artifact}")
    lines.append(
        "note=Detailed paradigm report omitted from model context; use structured Agent Context or saved artifact."
    )
    return "\n".join(lines)


def _saved_path_from_text(text: str) -> str | None:
    match = re.search(r"Saved to:\s*`([^`]+)`", str(text or ""))
    if match:
        return match.group(1)
    match = re.search(r"Saved to:\s*(\S+)", str(text or ""))
    if match:
        return match.group(1).strip("`*")
    return None


def _visual_inspect_analysis_text(text: str) -> str:
    marker = re.search(r"(?im)^#+\s*analysis results\s*:?\s*$", text)
    if marker:
        text = text[marker.end() :]
    images_marker = re.search(r"(?im)^#+\s*images analyzed\s*:?\s*$", text)
    if images_marker:
        text = text[: images_marker.start()]
    return text.strip()


def _clean_visual_inspect_line(line: str) -> str:
    line = line.strip()
    line = re.sub(r"^[\-*]\s*", "", line)
    line = re.sub(r"^\d+[.)]\s*", "", line)
    line = line.strip("`*_ ")
    return " ".join(line.split())


def visual_inspect_qa_status(text: str) -> str:
    """Parse a visual-inspection verdict from VLM output.

    Returns PASS / PARTIAL / FAIL / UNCERTAIN, or UNKNOWN when the reply carries no
    verdict.  Shared with the pointing-QA gate so the contract has one definition:
    ``tools.interactive.visual_inspect.QA_RESPONSE_CONTRACT`` is what asks the model
    to emit it.  When several images are reported in one reply, the worst verdict
    wins — a run is only as good as its worst inspected frame.
    """
    severity = {"PASS": 0, "PARTIAL": 1, "UNCERTAIN": 2, "FAIL": 3}
    found = visual_inspect_qa_statuses(text)
    if not found:
        for line in str(text or "").splitlines():
            cleaned = _clean_visual_inspect_line(line)
            match = re.fullmatch(r"(PASS|PARTIAL|FAIL|UNCERTAIN)\b.*", cleaned, flags=re.IGNORECASE)
            if match:
                found.append(match.group(1).upper())
    if not found:
        return "UNKNOWN"
    return max(found, key=lambda status: severity.get(status, 0))


def visual_inspect_qa_statuses(text: str) -> list[str]:
    """Return structured QA_STATUS verdicts in image/report order."""
    return [
        match.upper()
        for match in re.findall(
            r"(?im)\bQA_STATUS\s*:\s*(PASS|PARTIAL|FAIL|UNCERTAIN)\b",
            text or "",
        )
    ]


def _visual_inspect_status(text: str, message: ToolMessage) -> str:
    if str(getattr(message, "status", "") or "").lower() == "error":
        return "ERROR"
    return visual_inspect_qa_status(text)


def visual_inspect_failure_mode(text: str) -> str:
    """The named failure mode from the QA contract, or "" when absent."""
    match = re.search(r"(?im)^\s*FAILURE_MODE\s*:\s*([A-Za-z_]+)", text or "")
    if not match:
        return ""
    mode = match.group(1).strip().lower()
    return "" if mode in {"none", "n/a"} else mode


def _short_visual_reason(text: str, status: str) -> str:
    # The contract puts the explanation on a REASON: line; prefer it over the
    # heuristics below, which predate the structured format and would otherwise
    # return the FAILURE_MODE line sitting immediately after the verdict.
    reason_match = re.search(r"(?im)^\s*REASON\s*:\s*(.+)$", text or "")
    if reason_match:
        reason = " ".join(reason_match.group(1).split())
        if reason:
            return _bounded_sentence_text(reason, max_chars=260)

    analysis = _visual_inspect_analysis_text(text)
    raw_lines = [_clean_visual_inspect_line(line) for line in analysis.splitlines()]
    lines = [
        line
        for line in raw_lines
        if line
        and not line.startswith("#")
        and not re.fullmatch(r"(PASS|PARTIAL|FAIL|UNCERTAIN)\b.*", line, flags=re.IGNORECASE)
        and not re.match(r"(?i)^QA_STATUS\s*:", line)
        and not re.match(r"(?i)^(failure_mode|evidence|would_change_verdict)\s*:", line)
        and not re.match(r"(?i)^(inspection type|images analyzed|analysis goal|prompt source)\s*:", line)
    ]

    issue_labels = (
        "issue",
        "issues",
        "likely_failure",
        "likely failure",
        "incorrect_or_uncertain_items",
        "incorrect or uncertain items",
        "concrete_correction",
        "concrete correction",
    )
    for index, line in enumerate(lines):
        lowered = line.lower().rstrip(":")
        if lowered in issue_labels:
            for candidate in lines[index + 1 :]:
                if candidate.lower().rstrip(":") not in issue_labels:
                    return _first_sentence(candidate)
        for label in issue_labels:
            prefix = f"{label}:"
            if line.lower().startswith(prefix) and len(line) > len(prefix):
                return _first_sentence(line[len(prefix) :].strip())

    if status in {"PARTIAL", "FAIL", "UNCERTAIN", "ERROR"}:
        negative_terms = (
            "misplaced",
            "wrong",
            "not ",
            "missing",
            "incorrect",
            "fail",
            "failed",
            "poor",
            "uncertain",
            "ambigu",
            "needs",
            "bad",
        )
        for line in lines:
            lowered = line.lower()
            if any(term in lowered for term in negative_terms):
                return _first_sentence(line)

    if lines:
        return _first_sentence(lines[0])
    return "No concise visual inspection reason was found."


def _first_sentence(text: str, max_chars: int = 260) -> str:
    text = " ".join(str(text or "").split())
    if not text:
        return "No concise visual inspection reason was found."
    match = re.search(r"^(.{1,260}?[.!?])(?:\s|$)", text)
    if match:
        return match.group(1).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def _bounded_sentence_text(text: str, *, max_chars: int) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars].rstrip()
    boundary = max(
        truncated.rfind(". "),
        truncated.rfind("! "),
        truncated.rfind("? "),
        truncated.rfind("; "),
    )
    if boundary >= max_chars * 0.55:
        truncated = truncated[: boundary + 1].rstrip()
    return truncated.rstrip(" ,;:") + "..."


def _preferred_visual_description_section(text: str) -> str:
    """Prefer final/overall sections when the VLM produced frame-by-frame prose."""
    headings = list(
        re.finditer(
            r"(?im)^#{1,6}\s*"
            r"(overall(?:\s+interpretation|\s+summary)?|final\s+summary|"
            r"setup\s+summary|concrete\s+description(?:\s+of\s+the\s+setup)?)"
            r"\b.*$",
            text,
        )
    )
    if not headings:
        return text
    start = headings[-1].end()
    next_heading = re.search(r"(?m)^#{1,6}\s+", text[start:])
    end = start + next_heading.start() if next_heading else len(text)
    section = text[start:end].strip()
    return section or text


def _visual_descriptive_candidate_lines(text: str) -> list[str]:
    skip_exact = {
        "analysis results",
        "overall interpretation",
        "overall summary",
        "final summary",
        "setup summary",
        "concrete description",
        "concrete description of the setup",
    }
    skip_prefixes = (
        "below i describe",
        "below is a description",
        "images analyzed",
        "image analyzed",
        "inspection type:",
        "analysis goal:",
        "prompt source:",
        "prompt note:",
    )
    lines: list[str] = []
    for raw_line in str(text or "").splitlines():
        raw = raw_line.strip()
        if not raw or raw.startswith(("---", "```")):
            continue
        if raw.startswith("#"):
            continue
        cleaned = _clean_visual_inspect_line(raw)
        if not cleaned:
            continue
        lowered = cleaned.lower().rstrip(":")
        if lowered in skip_exact:
            continue
        if any(lowered.startswith(prefix) for prefix in skip_prefixes):
            continue
        if re.fullmatch(r"(image|frame)\s+\d+\s*:?", lowered):
            continue
        if re.fullmatch(r"[\w.\- ]+\.(png|jpg|jpeg|mp4)", cleaned, flags=re.IGNORECASE):
            continue
        lines.append(cleaned)
    return lines


def _visual_inspect_descriptive_summary(text: str) -> str:
    analysis = _visual_inspect_analysis_text(text)
    preferred = _preferred_visual_description_section(analysis)
    lines = _visual_descriptive_candidate_lines(preferred)
    if not lines and preferred != analysis:
        lines = _visual_descriptive_candidate_lines(analysis)
    if not lines:
        return _short_visual_reason(text, "UNKNOWN")
    summary = " ".join(lines)
    return _bounded_sentence_text(
        summary,
        max_chars=VISUAL_INSPECT_DESCRIPTIVE_CONTEXT_CHARS,
    )


def visual_inspect_descriptive_summary_for_context(text: str) -> str:
    """Return a bounded semantic summary for non-QA visual inspection output."""
    status = _visual_inspect_status(
        str(text or ""),
        ToolMessage(content=str(text or ""), tool_call_id="visual-context", name=VISUAL_INSPECT_TOOL_NAME),
    )
    if status != "UNKNOWN":
        return ""
    return _visual_inspect_descriptive_summary(text)


def _visual_qa_context_blocks(text: str) -> list[dict[str, str]]:
    """Keep each structured verdict paired with its own label and explanation.

    Labels are taken from the response, never inferred from verdict order. A
    missing label or reason must not borrow information from another image.
    """
    analysis = _visual_inspect_analysis_text(text)
    lines = [line.strip().lstrip("#").strip().replace("**", "").strip("` ") for line in analysis.splitlines()]
    blocks: list[dict[str, str]] = []
    label = ""
    current: dict[str, str] | None = None
    for line in lines:
        if re.match(r"(?i)^(?:image|frame)\s+\d+\b", line):
            label = line
            current = None
            continue
        verdict = re.match(r"(?i)^QA_STATUS\s*:\s*(PASS|PARTIAL|FAIL|UNCERTAIN)\b", line)
        if verdict:
            current = {
                "label": label or f"Unlabelled QA block {len(blocks) + 1}",
                "status": verdict.group(1).upper(),
            }
            blocks.append(current)
            label = ""
            continue
        if current is not None:
            field = re.match(r"(?i)^(REASON|FAILURE_MODE)\s*:\s*(.*)", line)
            if field:
                current.setdefault(field.group(1).lower(), field.group(2))
    return blocks


def visual_inspect_summary_for_context(text: str) -> str:
    """Retain QA verdicts as well as descriptive evidence across user turns."""
    message = ToolMessage(content=text, tool_call_id="visual-context", name=VISUAL_INSPECT_TOOL_NAME)
    summary = _visual_inspect_context_result(message, text)
    if len(summary) > 1800:
        # Keep the aggregate verdict at the beginning and make omitted details
        # explicit: a partial digest must never imply full per-image coverage.
        summary = (
            summary[:1800].rsplit("\n", 1)[0]
            + "\n[Further QA details omitted; retrieve the stored inspection if needed.]"
        )
    return summary


def _visual_inspect_context_result(message: ToolMessage, text: str) -> str:
    status = _visual_inspect_status(text, message)
    blocks = _visual_qa_context_blocks(text)
    if status != "ERROR" and len(blocks) > 1:
        # An aggregate FAIL is useful for gating, but cannot describe each
        # independent candidate. Retain identities even for an all-PASS batch.
        lines = ["VISUAL_INSPECTION_RESULT", "mode=per_image_qa", f"aggregate_status={status}"]
        for block in blocks:
            lines.extend([f"image={block['label']}", f"status={block['status']}"])
            failure = block.get("failure_mode", "")
            if failure and failure.lower() not in {"none", "n/a"}:
                lines.append(f"failure_mode={_bounded_sentence_text(failure, max_chars=80)}")
            reason = block.get("reason") or "No REASON provided for this QA block."
            lines.append(f"reason={_bounded_sentence_text(reason, max_chars=260)}")
        return "\n".join(lines)
    if status == "UNKNOWN":
        summary = _visual_inspect_descriptive_summary(text)
        return "\n".join(
            [
                "VISUAL_INSPECTION_RESULT",
                "mode=descriptive",
                f"summary={summary}",
            ]
        )
    reason = _short_visual_reason(text, status)
    lines = ["VISUAL_INSPECTION_RESULT", f"status={status}"]
    failure_mode = visual_inspect_failure_mode(text)
    if failure_mode:
        lines.append(f"failure_mode={failure_mode}")
    lines.append(f"reason={reason}")
    return "\n".join(lines)


def _is_python_repl_result_memory(message: Any, text: str) -> bool:
    return _is_python_repl_tool_message(message) and str(text or "").lstrip().startswith("REPL_RESULT_MEMORY")


def _is_python_repl_tool_message(message: Any) -> bool:
    return getattr(message, "name", None) == PYTHON_REPL_TOOL_NAME


def _bounded_sequence(value: Any, max_items: int) -> list[Any]:
    if not isinstance(value, list):
        return []
    return value[:max_items]


def _repl_result_memory_context(text: str, *, max_chars: int = 1200) -> str:
    raw = str(text or "").strip()
    try:
        _, payload_text = raw.split("\n", 1)
        payload = json.loads(payload_text)
    except Exception:
        return raw
    if not isinstance(payload, dict):
        return raw

    # Budget structured fields before serialization; cutting rendered JSON can
    # destroy the very schema facts the next coding step needs.
    compact: dict[str, Any] = {"context_complete": False}
    prefix = "REPL_RESULT_MEMORY\n"

    def render(value):
        return prefix + json.dumps(value, separators=(",", ":"), default=str, ensure_ascii=False)

    def add(key, value):
        candidate = {**compact, key: value}
        if len(render(candidate)) > max_chars:
            return False
        compact[key] = value
        return True

    # Even if all extracted facts fit, they are not the full stdout.
    complete = (payload.get("stdout_chars") or 0) <= len(payload.get("stdout") or "")
    for key in ("status", "stdout_chars", "generated_plot_count"):
        if key in payload:
            complete = add(key, payload[key]) and complete

    # A basename can be resolved through the existing artifact registry even
    # when a long absolute path would consume the entire receipt.
    if payload.get("full_log"):
        complete = add("log_name", str(payload["full_log"]).rsplit("/", 1)[-1]) and complete

    def add_items(key, items):
        nonlocal complete
        for item in items:
            if not add(key, [*compact.get(key, []), item]):
                complete = False

    # Registration diagnostics take priority over potentially large stdout.
    # Full errors remain in the receipt; retain a bounded actionable preview.
    failures = [item for item in payload.get("registration_failures") or [] if isinstance(item, dict)]
    complete = complete and all(len(str(item.get("error", ""))) <= 600 for item in failures)
    add_items(
        "registration_failures",
        [
            {"artifact_id": item.get("artifact_id"), "error": str(item.get("error", ""))[:600]}
            for item in failures
        ],
    )
    if payload.get("next_action"):
        complete = add("next_action", payload["next_action"]) and complete
    add_items("derived_artifact_ids", payload.get("derived_artifact_ids") or [])
    published = payload.get("published_results") or []
    add_items(
        "published_result_ids",
        [item["id"] for item in published if isinstance(item, dict) and item.get("id")],
    )

    # Short stdout is already bounded at the execution boundary. Preserve that
    # existing allowance, without allowing large raw payloads to grow context.
    stdout = payload.get("stdout")
    if isinstance(stdout, str) and stdout.strip():
        if len(stdout) <= SMALL_STDOUT_VERBATIM_LIMIT or payload.get("stdout_verbatim_reason"):
            max_chars = max(max_chars, len(stdout) + 900)
        complete = add("stdout", stdout) and complete
    else:
        add_items("stdout_facts", payload.get("stdout_facts") or [])
        add_items("stdout_tail", payload.get("stdout_tail") or [])
    add_items("published_results", published)
    add_items("json_results", payload.get("json_results") or [])
    # Paths are useful but must not crowd out schema facts or result handles.
    add_items("artifacts", payload.get("artifacts") or [])
    compact["context_complete"] = complete
    return render(compact)


def _repl_context_omission(message: ToolMessage, text: str) -> str:
    status = getattr(message, "status", None) or "unknown"
    lines = [
        "REPL_CONTEXT_OMITTED",
        f"status={status}",
        f"tool_call_id={_tool_message_id(message) or 'unknown'}",
        f"chars={len(text)}",
    ]
    lines.append(
        "note=older python_repl_tool output from the active turn omitted; "
        "durable results remain in state/logs/traces/artifacts."
    )
    log_path = _repl_log_path_from_text(text)
    if log_path:
        lines.append(f"log={log_path.rsplit('/', 1)[-1]}")
    artifacts = _artifact_lines(message, max_items=2)
    if artifacts:
        lines.append("artifacts:")
        lines.extend(artifacts)
    return "\n".join(lines)


def _repl_log_path_from_text(text: str) -> str | None:
    raw = str(text or "")
    if raw.lstrip().startswith("REPL_RESULT_MEMORY"):
        try:
            _, payload_text = raw.strip().split("\n", 1)
            payload = json.loads(payload_text)
            if isinstance(payload, dict) and payload.get("full_log"):
                return str(payload.get("full_log"))
        except Exception:
            pass
    match = re.search(r"Full traceback/log:\s*(\S+)", raw)
    if match:
        return match.group(1)
    return None


def _salient_lines(text: str, *, max_lines: int = 12, max_chars: int = 1100) -> list[str]:
    picked = []
    keywords = (
        "REPL_ERROR_SUMMARY",
        "REPL_RESULT_MEMORY",
        "Error:",
        "Full traceback/log:",
        "Saved to:",
        "Generated ",
        "Paradigm:",
        "Overall confidence:",
        "Dataset:",
        "Feature order:",
        "Coordinate shape:",
        "model_id",
        "preview",
    )
    for line in str(text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(key in stripped for key in keywords):
            picked.append(stripped)
        if len(picked) >= max_lines:
            break
    if not picked:
        for line in str(text or "").splitlines():
            stripped = line.strip()
            if stripped:
                picked.append(stripped)
            if len(picked) >= max_lines:
                break
    joined = "\n".join(picked)
    if len(joined) > max_chars:
        joined = joined[:max_chars].rstrip() + "\n... summary shortened ..."
    return joined.splitlines()


def _tool_context_summary(message: ToolMessage, text: str, limit: int) -> str:
    tool_name = getattr(message, "name", None) or "tool"
    status = getattr(message, "status", None) or "unknown"
    lines = [
        "TOOL_CONTEXT_SUMMARY",
        f"tool={tool_name}",
        f"status={status}",
        f"original_chars={len(text)}",
        "note=Full tool output is retained in the session/UI; this compact summary is for model context.",
    ]
    artifacts = _artifact_lines(message)
    if artifacts:
        lines.append("artifacts:")
        lines.extend(artifacts)
    salient = _salient_lines(text, max_chars=max(400, limit - 500))
    if salient:
        lines.append("salient_output:")
        lines.extend(salient)
    return "\n".join(lines)


def summarize_context_messages(messages: list) -> dict[str, Any]:
    """Return lightweight diagnostics for the prompt message bundle."""
    rows = []
    total = 0
    by_type: dict[str, int] = {}
    for idx, msg in enumerate(messages or []):
        content = getattr(msg, "content", "")
        if not isinstance(content, str):
            try:
                content = json.dumps(content, default=str)
            except Exception:
                content = str(content)
        content_chars = len(content)
        tool_call_chars = _tool_call_chars(msg)
        n = content_chars + tool_call_chars
        total += n
        typ = str(getattr(msg, "type", msg.__class__.__name__))
        by_type[typ] = by_type.get(typ, 0) + n
        rows.append(
            {
                "index": idx,
                "type": typ,
                "name": getattr(msg, "name", None),
                "chars": n,
                "content_chars": content_chars,
                "tool_call_chars": tool_call_chars,
            }
        )
    rows.sort(key=lambda row: int(row.get("chars") or 0), reverse=True)
    return {
        "message_count": len(messages or []),
        "total_chars": total,
        "chars_by_type": by_type,
        "largest_messages": rows[:8],
    }


def _tool_call_chars(message: Any) -> int:
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        return _jsonish_len(tool_calls)
    additional = getattr(message, "additional_kwargs", None)
    if isinstance(additional, dict) and additional.get("tool_calls"):
        return _jsonish_len(additional.get("tool_calls"))
    return 0


# Token usage tracking


def _as_int_token(val: Any) -> int | None:
    if val is None:
        return None
    try:
        n = int(val)
        return n if n >= 0 else None
    except (TypeError, ValueError):
        return None


def extract_usage_from_ai_message(msg: Any) -> dict[str, int] | None:
    if msg is None:
        return None
    inp = out = tot = None
    um = getattr(msg, "usage_metadata", None)
    if isinstance(um, dict):
        inp = _as_int_token(um.get("input_tokens")) or _as_int_token(um.get("prompt_tokens"))
        out = _as_int_token(um.get("output_tokens")) or _as_int_token(um.get("completion_tokens"))
        tot = _as_int_token(um.get("total_tokens"))
    rm = getattr(msg, "response_metadata", None)
    if isinstance(rm, dict):
        tu = rm.get("token_usage")
        if isinstance(tu, dict):
            if inp is None:
                inp = _as_int_token(tu.get("prompt_tokens")) or _as_int_token(tu.get("input_tokens"))
            if out is None:
                out = _as_int_token(tu.get("completion_tokens")) or _as_int_token(tu.get("output_tokens"))
            if tot is None:
                tot = _as_int_token(tu.get("total_tokens"))
    if inp is None and out is None and tot is None:
        return None
    if tot is None and inp is not None and out is not None:
        tot = inp + out
    result: dict[str, int] = {}
    if inp is not None:
        result["input_tokens"] = inp
    if out is not None:
        result["output_tokens"] = out
    if tot is not None:
        result["total_tokens"] = tot
    if result and isinstance(um, dict):
        details = um.get("input_token_details")
        if isinstance(details, dict):
            for key, out_key in (
                ("cache_read", "cache_read_input_tokens"),
                ("cache_creation", "cache_creation_input_tokens"),
            ):
                value = _as_int_token(details.get(key))
                if value is not None:
                    result[out_key] = value
    if result and isinstance(rm, dict):
        raw = rm.get("usage")
        if isinstance(raw, dict):
            for key in ("cache_read_input_tokens", "cache_creation_input_tokens"):
                value = _as_int_token(raw.get(key))
                if value is not None:
                    result.setdefault(key, value)
    return result or None


def merge_token_usage_into_analysis_data(analysis_data: dict, usage: dict[str, int] | None) -> None:
    if not usage:
        return
    inp = usage.get("input_tokens")
    out = usage.get("output_tokens")
    tot = usage.get("total_tokens")
    if tot is None and inp is not None and out is not None:
        tot = inp + out
    last: dict[str, int] = {}
    if inp is not None:
        last["in"] = inp
    if out is not None:
        last["out"] = out
    if tot is not None:
        last["total"] = tot
    if not last:
        return
    store = analysis_data.setdefault("token_usage", {})
    store["last"] = last
    cum = store.setdefault("cumulative", {"in": 0, "out": 0, "total": 0, "n": 0})
    cum["n"] = int(cum.get("n", 0)) + 1
    if inp is not None:
        cum["in"] = int(cum.get("in", 0)) + inp
    if out is not None:
        cum["out"] = int(cum.get("out", 0)) + out
    if tot is not None:
        cum["total"] = int(cum.get("total", 0)) + tot


# JSON extraction


def extract_json_object(text: str) -> dict | None:
    if not isinstance(text, str):
        return None
    s = text.strip()
    if not s:
        return None

    fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", s, flags=re.IGNORECASE)
    if fenced:
        s = fenced.group(1).strip()

    try:
        return json.loads(s)
    except Exception:
        pass

    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None
