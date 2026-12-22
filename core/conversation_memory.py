"""Conversation-memory lifecycle and prompt-window selection.

The durable session transcript remains complete and immutable.  This module
owns the smaller representation sent back to the agent:

* a rolling semantic checkpoint for older completed runs;
* durable conversation-derived facts with run provenance;
* summarized runs not yet folded into that checkpoint;
* a bounded window of complete recent conversational turns;
* the active turn, including its intact tool-call/result protocol.

Historical tool traces are never replayed.  Completed recent turns contribute
only their original human and visible assistant prose; exact generated results
remain in ``analysis_context`` and the artifact/result registries.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

CONVERSATION_MEMORY_KEY = "conversation_memory"
MEMORY_VERSION = 1
MAX_RUN_DIGESTS = 40
MAX_FACTS = 100
MAX_CHECKPOINT_CHARS = 5000
MAX_UNCHECKPOINTED_SUMMARY_CHARS = 16000
MAX_FACT_CONTEXT_CHARS = 4000

RECENT_COMPLETED_TURN_MIN = 2
RECENT_COMPLETED_TURN_MAX = 5
RECENT_CONVERSATION_TOKEN_BUDGET = 4000


@dataclass(frozen=True)
class TurnSlice:
    start_index: int
    end_index: int
    messages: tuple[Any, ...]


@dataclass(frozen=True)
class ConversationWindow:
    messages: tuple[Any, ...]
    raw_start_index: int
    completed_turn_count: int
    total_turn_count: int
    estimated_tokens: int


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_conversation_memory(
    analysis_data: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return the canonical memory store, migrating the legacy run-log owner."""
    if not isinstance(analysis_data, dict):
        return {
            "version": MEMORY_VERSION,
            "run_log": [],
            "facts": [],
        }
    store = analysis_data.get(CONVERSATION_MEMORY_KEY)
    if not isinstance(store, dict):
        store = {}
        analysis_data[CONVERSATION_MEMORY_KEY] = store
    store["version"] = MEMORY_VERSION

    log = store.get("run_log")
    if not isinstance(log, list):
        log = []
        store["run_log"] = log

    learning = analysis_data.get("skill_learning")
    legacy_log = learning.get("run_log") if isinstance(learning, dict) else None
    if isinstance(legacy_log, list):
        known_ids = {
            str(item.get("run_id") or "") for item in log if isinstance(item, dict) and item.get("run_id")
        }
        for digest in legacy_log:
            if not isinstance(digest, dict):
                continue
            run_id = str(digest.get("run_id") or "")
            if run_id and run_id in known_ids:
                continue
            log.append(digest)
            if run_id:
                known_ids.add(run_id)
        learning.pop("run_log", None)
    known_ids = {
        str(item.get("run_id") or "") for item in log if isinstance(item, dict) and item.get("run_id")
    }
    for index, digest in enumerate(log, start=1):
        if not isinstance(digest, dict) or digest.get("run_id"):
            continue
        candidate = f"legacy_run_{index:06d}"
        while candidate in known_ids:
            candidate += "_migrated"
        digest["run_id"] = candidate
        known_ids.add(candidate)
    del log[:-MAX_RUN_DIGESTS]

    facts = store.get("facts")
    if not isinstance(facts, list):
        store["facts"] = []
    context = analysis_data.get("analysis_context")
    if isinstance(context, dict):
        context.pop("tool_output_summaries", None)
    return store


def read_conversation_memory(
    analysis_data: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    if not isinstance(analysis_data, Mapping):
        return {}
    store = analysis_data.get(CONVERSATION_MEMORY_KEY)
    if isinstance(store, Mapping):
        return store
    learning = analysis_data.get("skill_learning")
    legacy = learning.get("run_log") if isinstance(learning, Mapping) else None
    return {"run_log": legacy} if isinstance(legacy, list) else {}


def run_log(
    analysis_data: dict[str, Any],
) -> list[dict[str, Any]]:
    store = ensure_conversation_memory(analysis_data)
    log = store.setdefault("run_log", [])
    return log if isinstance(log, list) else []


def conversation_turns(messages: list[Any] | tuple[Any, ...]) -> list[TurnSlice]:
    """Split a transcript on human messages without splitting tool sequences."""
    items = list(messages or [])
    starts = [index for index, message in enumerate(items) if isinstance(message, HumanMessage)]
    turns: list[TurnSlice] = []
    for ordinal, start in enumerate(starts):
        end = starts[ordinal + 1] if ordinal + 1 < len(starts) else len(items)
        turns.append(
            TurnSlice(
                start_index=start,
                end_index=end,
                messages=tuple(items[start:end]),
            )
        )
    return turns


def _visible_completed_messages(turn: TurnSlice) -> list[Any]:
    visible: list[Any] = []
    for message in turn.messages:
        if isinstance(message, HumanMessage):
            visible.append(message)
            continue
        if not isinstance(message, AIMessage):
            continue
        if getattr(message, "tool_calls", None) or getattr(
            message,
            "invalid_tool_calls",
            None,
        ):
            continue
        content = getattr(message, "content", "")
        if isinstance(content, str) and content.strip():
            visible.append(message)
        elif isinstance(content, list) and content:
            visible.append(message)
    return visible


def _estimated_tokens(messages: list[Any]) -> int:
    try:
        from langchain_core.messages.utils import count_tokens_approximately

        return int(count_tokens_approximately(messages))
    except Exception:
        chars = 0
        for message in messages:
            content = getattr(message, "content", "")
            chars += len(content) if isinstance(content, str) else len(str(content))
        return max(1, chars // 4)


def _setting_int(
    settings: Mapping[str, Any] | None,
    key: str,
    default: int,
    *,
    minimum: int,
    maximum: int,
) -> int:
    try:
        value = int((settings or {}).get(key, default))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def select_conversation_window(
    messages: list[Any] | tuple[Any, ...],
    settings: Mapping[str, Any] | None = None,
) -> ConversationWindow:
    """Select recent turns, retaining runtime instructions only in the active turn."""
    items = [
        message
        for message in list(messages or [])
        if not isinstance(message, SystemMessage)
        or (message.additional_kwargs or {}).get("behaveagent_runtime_instruction")
    ]
    turns = conversation_turns(items)
    if not turns:
        return ConversationWindow(
            messages=tuple(items),
            raw_start_index=0,
            completed_turn_count=0,
            total_turn_count=0,
            estimated_tokens=_estimated_tokens(items),
        )

    minimum = _setting_int(
        settings,
        "context/recent_completed_turn_min",
        RECENT_COMPLETED_TURN_MIN,
        minimum=0,
        maximum=20,
    )
    maximum = _setting_int(
        settings,
        "context/recent_completed_turn_max",
        RECENT_COMPLETED_TURN_MAX,
        minimum=1,
        maximum=50,
    )
    minimum = min(minimum, maximum)
    budget = _setting_int(
        settings,
        "context/recent_conversation_token_budget",
        RECENT_CONVERSATION_TOKEN_BUDGET,
        minimum=500,
        maximum=100000,
    )

    active = turns[-1]
    active_messages = list(active.messages)
    selected: list[TurnSlice] = []
    selected_visible: list[Any] = []
    completed = turns[:-1]
    for turn in reversed(completed):
        if len(selected) >= maximum:
            break
        visible = _visible_completed_messages(turn)
        candidate = visible + selected_visible + active_messages
        if len(selected) < minimum or _estimated_tokens(candidate) <= budget:
            selected.append(turn)
            selected_visible = visible + selected_visible
            continue
        break
    selected.reverse()

    rendered: list[Any] = []
    for turn in selected:
        rendered.extend(_visible_completed_messages(turn))
    rendered.extend(active_messages)
    raw_start = selected[0].start_index if selected else active.start_index
    return ConversationWindow(
        messages=tuple(rendered),
        raw_start_index=raw_start,
        completed_turn_count=len(selected),
        total_turn_count=len(turns),
        estimated_tokens=_estimated_tokens(rendered),
    )


def checkpoint_candidates(
    analysis_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Runs summarized by an earlier batch but not yet folded forward."""
    candidates: list[dict[str, Any]] = []
    for digest in run_log(analysis_data):
        if digest.get("checkpointed"):
            continue
        status = str(digest.get("summary_status") or "")
        if status in {"summarized", "not_needed"} or (not status and digest.get("summary")):
            candidates.append(digest)
    return candidates


def current_checkpoint(
    analysis_data: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    store = read_conversation_memory(analysis_data)
    checkpoint = store.get("checkpoint")
    return checkpoint if isinstance(checkpoint, Mapping) else {}


def current_facts(
    analysis_data: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    store = read_conversation_memory(analysis_data)
    facts = store.get("facts")
    if not isinstance(facts, list):
        return []
    return [item for item in facts if isinstance(item, dict)]


def apply_checkpoint(
    analysis_data: dict[str, Any],
    *,
    summary: str,
    through_run_id: str,
    checkpointed_run_ids: list[str],
) -> int:
    text = " ".join(str(summary or "").split()).strip()
    run_id = str(through_run_id or "").strip()
    if not text or not run_id:
        return 0
    if len(text) > MAX_CHECKPOINT_CHARS:
        text = text[:MAX_CHECKPOINT_CHARS].rstrip() + "..."
    selected = {str(item or "").strip() for item in checkpointed_run_ids}
    changed = 0
    for digest in run_log(analysis_data):
        digest_id = str(digest.get("run_id") or "").strip()
        if digest_id in selected and not digest.get("checkpointed"):
            digest["checkpointed"] = True
            changed += 1
    store = ensure_conversation_memory(analysis_data)
    existing = store.get("checkpoint")
    same_checkpoint = (
        isinstance(existing, Mapping)
        and existing.get("summary") == text
        and existing.get("through_run_id") == run_id
    )
    if not same_checkpoint:
        store["checkpoint"] = {
            "summary": text,
            "through_run_id": run_id,
            "updated_at": _utc_now(),
        }
        changed += 1
    return changed


def upsert_facts(
    analysis_data: dict[str, Any],
    facts: list[Mapping[str, Any]],
) -> int:
    store = ensure_conversation_memory(analysis_data)
    records = store.setdefault("facts", [])
    if not isinstance(records, list):
        records = []
        store["facts"] = records
    by_key = {
        str(record.get("key") or "").strip().lower(): index
        for index, record in enumerate(records)
        if isinstance(record, dict) and record.get("key")
    }
    changed = 0
    for fact in facts:
        if not isinstance(fact, Mapping):
            continue
        key = " ".join(str(fact.get("key") or "").split()).strip()
        value = " ".join(str(fact.get("value") or "").split()).strip()
        category = str(fact.get("category") or "fact").strip().lower()
        source_run_id = str(fact.get("source_run_id") or "").strip()
        if not key or not value or not source_run_id:
            continue
        if category not in {"fact", "decision", "definition", "preference", "correction"}:
            category = "fact"
        record = {
            "key": key[:120],
            "value": value[:600],
            "category": category,
            "source_run_id": source_run_id,
            "updated_at": _utc_now(),
        }
        normalized = key.lower()
        index = by_key.get(normalized)
        if index is None:
            records.append(record)
            by_key[normalized] = len(records) - 1
            changed += 1
        elif (
            records[index].get("value") != record["value"]
            or records[index].get("source_run_id") != source_run_id
            or records[index].get("category") != category
        ):
            previous = records[index]
            if previous.get("value") != record["value"] or previous.get("source_run_id") != source_run_id:
                record["supersedes_value"] = previous.get("value")
                record["supersedes_source_run_id"] = previous.get("source_run_id")
            records.pop(index)
            records.append(record)
            by_key = {
                str(item.get("key") or "").strip().lower(): position
                for position, item in enumerate(records)
                if isinstance(item, dict) and item.get("key")
            }
            changed += 1
    del records[:-MAX_FACTS]
    return changed


def _bounded_lines(lines: list[str], char_budget: int) -> list[str]:
    kept: list[str] = []
    used = 0
    for line in lines:
        cost = len(line) + 1
        if used + cost > char_budget:
            break
        kept.append(line)
        used += cost
    return kept


def render_conversation_memory(
    analysis_data: dict[str, Any],
    *,
    raw_start_index: int,
    raw_completed_turn_count: int,
) -> str:
    """Render checkpoint, facts, and the summary bridge before recent raw turns."""
    store = ensure_conversation_memory(analysis_data)
    lines = [
        "## Conversation Memory",
        "This is durable semantic memory from turns older than the recent transcript. "
        "Exact experiment outputs and current state remain authoritative in Agent Context.",
    ]
    checkpoint = store.get("checkpoint")
    if isinstance(checkpoint, Mapping) and checkpoint.get("summary"):
        lines.extend(
            [
                "",
                "### Rolling checkpoint",
                str(checkpoint.get("summary")),
            ]
        )

    facts = current_facts(analysis_data)
    if facts:
        fact_lines = []
        for fact in reversed(facts):
            fact_lines.append(
                f"- [{fact.get('category') or 'fact'}] "
                f"{fact.get('key')}: {fact.get('value')} "
                f"(source `{fact.get('source_run_id')}`)"
            )
        rendered_facts = _bounded_lines(fact_lines, MAX_FACT_CONTEXT_CHARS)
        if rendered_facts:
            lines.extend(["", "### Durable conversation-derived facts", *rendered_facts])

    bridge: list[dict[str, Any]] = []
    log = run_log(analysis_data)
    indexed = any(
        isinstance(digest, dict) and digest.get("message_start_index") is not None for digest in log
    )
    for digest in log:
        if not isinstance(digest, dict) or digest.get("checkpointed"):
            continue
        summary = str(digest.get("summary") or "").strip()
        if not summary:
            continue
        if indexed:
            try:
                if int(digest.get("message_start_index")) >= int(raw_start_index):
                    continue
            except (TypeError, ValueError):
                pass
        bridge.append(digest)
    if not indexed and raw_completed_turn_count > 0:
        bridge = bridge[:-raw_completed_turn_count] or []

    summary_lines = [
        f'- asked: "{str(digest.get("request") or "")[:160]}" → {digest.get("summary")}' for digest in bridge
    ]
    rendered_summaries = _bounded_lines(
        summary_lines,
        MAX_UNCHECKPOINTED_SUMMARY_CHARS,
    )
    if rendered_summaries:
        lines.extend(
            [
                "",
                "### Completed turns not yet folded into the checkpoint",
                *rendered_summaries,
            ]
        )
    if len(lines) == 2:
        return ""
    lines.extend(
        [
            "",
            "The recent transcript follows separately. Its exact wording is newer and "
            "takes precedence if it conflicts with this older memory.",
        ]
    )
    return "\n".join(lines).strip()
