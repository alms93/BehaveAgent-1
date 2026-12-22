"""Batched semantic memory maintenance for shared interactive sessions.

Foreground turns append exact pending run digests.  Once enough pending turns
exist, :class:`core.session_runtime.SessionRuntime` invokes this module on a
daemon worker. One model call decides which turns deserve durable summaries,
extracts conversation-derived facts, and advances the rolling checkpoint.

This module is deliberately frontend-neutral and returns a narrow patch keyed
by stable run/tool IDs.  The session owner applies that patch under its lock, so
a concurrently completed foreground turn cannot be overwritten.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from core.context_budget import MAX_RUN_SUMMARY_CHARS
from core.conversation_memory import (
    MAX_CHECKPOINT_CHARS,
    apply_checkpoint,
    checkpoint_candidates,
    current_checkpoint,
    current_facts,
    ensure_conversation_memory,
    read_conversation_memory,
    run_log,
    upsert_facts,
)
from core.message_utils import extract_json_object

logger = logging.getLogger(__name__)

BACKGROUND_RUN_BATCH_SIZE = 5

MEMORY_BATCH_SYSTEM_PROMPT = """You maintain durable memory for a behavioral-analysis agent.

Review a batch of completed conversation turns. For every run, make a semantic
decision:
- "summarize" when the turn contains a durable finding, action, artifact,
  definition, decision, correction, preference, failure, or resolved choice.
- "not_needed" only when it is purely a greeting, thanks, repetition,
  acknowledgement, or transient status with no durable change.

Judge meaning in context, not keywords. A one-word answer can be important when
it resolves a pending choice. Never invent information.

Extract durable conversation-derived facts only when explicitly supported by
the supplied turns: user-confirmed experimental facts, corrections, definitions,
preferences, and decisions. Do not duplicate exact tool results that already
belong in structured experiment state. Reuse an existing fact key when a newer
turn corrects it.

When checkpoint_candidates are supplied, update the rolling checkpoint from
the previous checkpoint plus ALL candidates. Preserve still-relevant facts,
decisions, unresolved blockers, work completed, and current direction. Do not
include greetings, obsolete intermediate plans, paths, or verbose tool details.

Return one JSON object only:
{
  "runs": [
    {"run_id": "exact id", "decision": "summarize|not_needed", "summary": "1-3 short past-tense sentences, or empty"}
  ],
  "facts": [
    {"key": "stable concise key", "value": "durable value", "category": "fact|decision|definition|preference|correction", "source_run_id": "exact supplied run id"}
  ],
  "checkpoint": null or {
    "through_run_id": "exact final checkpoint candidate id",
    "summary": "updated cumulative checkpoint"
  }
}

Include every supplied run exactly once. Use no markdown or preamble. Keep run
summaries under 60 words and the rolling checkpoint under 700 words. When
checkpoint_candidates is empty, return null for checkpoint."""


@dataclass(frozen=True)
class MaintenanceSpec:
    """Non-persisted inference configuration captured from a completed turn."""

    model_name: str
    settings: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MaintenancePatch:
    """A race-safe semantic patch for canonical session state."""

    run_updates: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    facts: tuple[Mapping[str, str], ...] = ()
    checkpoint_summary: str = ""
    checkpoint_through_run_id: str = ""
    checkpointed_run_ids: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not (self.run_updates or self.facts or self.checkpoint_summary)


Completion = Callable[[str, str], str]


def _run_log(analysis_data: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if isinstance(analysis_data, dict):
        log = run_log(analysis_data)
    else:
        log = read_conversation_memory(analysis_data).get("run_log")
    if not isinstance(log, list):
        return []
    return [item for item in log if isinstance(item, dict)]


def pending_run_count(analysis_data: Mapping[str, Any] | None) -> int:
    """Count new-format digests awaiting semantic review."""
    return sum(
        1
        for digest in _run_log(analysis_data)
        if digest.get("summary_status") == "pending" and str(digest.get("run_id") or "").strip()
    )


def _pending_batch(
    analysis_data: Mapping[str, Any] | None,
    *,
    batch_size: int,
) -> list[dict[str, Any]]:
    pending = [
        digest
        for digest in _run_log(analysis_data)
        if digest.get("summary_status") == "pending" and str(digest.get("run_id") or "").strip()
    ]
    if len(pending) < batch_size:
        return []
    return pending[:batch_size]


def _prompt_payload(
    state: Mapping[str, Any],
    batch: list[dict[str, Any]],
) -> tuple[
    str,
    list[str],
    set[str],
]:
    analysis_data = state.get("analysis_data")
    data = analysis_data if isinstance(analysis_data, dict) else {}
    ensure_conversation_memory(data)
    runs = []
    for digest in batch:
        runs.append(
            {
                "run_id": str(digest.get("run_id") or ""),
                "request": str(digest.get("request") or ""),
                "tools": list(digest.get("tools") or []),
                "outcome": str(digest.get("outcome") or "unknown"),
                "paradigm": digest.get("paradigm"),
                "artifact_kinds": list(digest.get("artifact_kinds") or []),
                "assistant_report": str(digest.get("summary_source") or ""),
            }
        )
    foldable = checkpoint_candidates(data)
    checkpoint_run_ids = [
        str(digest.get("run_id") or "").strip()
        for digest in foldable
        if str(digest.get("run_id") or "").strip()
    ]
    checkpoint_entries = [
        {
            "run_id": str(digest.get("run_id") or ""),
            "request": str(digest.get("request") or ""),
            "decision": str(
                digest.get("summary_status") or ("summarized" if digest.get("summary") else "not_needed")
            ),
            "summary": str(digest.get("summary") or ""),
        }
        for digest in foldable
    ]
    payload = {
        "previous_checkpoint": dict(current_checkpoint(data)),
        "existing_facts": current_facts(data),
        "checkpoint_candidates": checkpoint_entries,
        "runs": runs,
    }
    fact_source_ids = {
        str(digest.get("run_id") or "").strip()
        for digest in [*foldable, *batch]
        if str(digest.get("run_id") or "").strip()
    }
    return (
        json.dumps(payload, ensure_ascii=False, default=str),
        checkpoint_run_ids,
        fact_source_ids,
    )


def _one_line(value: Any, *, limit: int) -> str:
    text = " ".join(str(value or "").split()).strip()
    if len(text) > limit:
        return text[:limit].rstrip() + "..."
    return text


def process_maintenance_batch(
    state: Mapping[str, Any],
    spec: MaintenanceSpec,
    *,
    completion: Completion | None = None,
    batch_size: int = BACKGROUND_RUN_BATCH_SIZE,
) -> MaintenancePatch | None:
    """Semantically process one full pending batch.

    ``None`` means there is not yet a full batch. Inference/parsing failures
    raise to the daemon owner, which leaves the batch pending for a later turn.
    """
    analysis_data = state.get("analysis_data")
    data = analysis_data if isinstance(analysis_data, Mapping) else {}
    batch = _pending_batch(data, batch_size=max(1, int(batch_size)))
    if not batch:
        return None
    (
        user_prompt,
        checkpoint_run_ids,
        fact_source_ids,
    ) = _prompt_payload(state, batch)
    if completion is None:
        from core.runtime_inference import runtime_text_completion

        def completion(system: str, user: str) -> str:
            return runtime_text_completion(
                system,
                user,
                model_name=spec.model_name,
                analysis_data=data,
                settings=spec.settings,
                temperature=0,
            )

    raw = completion(MEMORY_BATCH_SYSTEM_PROMPT, user_prompt)
    parsed = extract_json_object(str(raw or ""))
    if not isinstance(parsed, dict):
        raise ValueError("background memory response was not a JSON object")

    allowed_run_ids = {str(digest.get("run_id") or "") for digest in batch}
    run_updates: dict[str, dict[str, str]] = {}
    returned_run_ids: set[str] = set()
    runs = parsed.get("runs")
    if isinstance(runs, list):
        for item in runs:
            if not isinstance(item, dict):
                continue
            run_id = str(item.get("run_id") or "").strip()
            decision = str(item.get("decision") or "").strip().lower()
            if run_id not in allowed_run_ids or run_id in returned_run_ids:
                continue
            if decision == "not_needed":
                run_updates[run_id] = {"summary_status": "not_needed"}
                returned_run_ids.add(run_id)
            elif decision == "summarize":
                summary = _one_line(
                    item.get("summary"),
                    limit=MAX_RUN_SUMMARY_CHARS,
                )
                if summary:
                    run_updates[run_id] = {
                        "summary_status": "summarized",
                        "summary": summary,
                    }
                    returned_run_ids.add(run_id)
    if returned_run_ids != allowed_run_ids:
        missing = sorted(allowed_run_ids - returned_run_ids)
        raise ValueError("background memory response omitted run decision(s): " + ", ".join(missing))

    fact_updates: list[dict[str, str]] = []
    facts = parsed.get("facts")
    if isinstance(facts, list):
        seen_fact_keys: set[str] = set()
        for item in facts:
            if not isinstance(item, dict):
                continue
            key = " ".join(str(item.get("key") or "").split()).strip()
            value = " ".join(str(item.get("value") or "").split()).strip()
            category = str(item.get("category") or "fact").strip().lower()
            source_run_id = str(item.get("source_run_id") or "").strip()
            normalized = key.lower()
            if not key or not value or source_run_id not in fact_source_ids or normalized in seen_fact_keys:
                continue
            seen_fact_keys.add(normalized)
            fact_updates.append(
                {
                    "key": key,
                    "value": value,
                    "category": category,
                    "source_run_id": source_run_id,
                }
            )

    checkpoint_summary = ""
    checkpoint_through = ""
    checkpoint = parsed.get("checkpoint")
    if checkpoint_run_ids:
        if not isinstance(checkpoint, dict):
            raise ValueError("background memory response omitted the rolling checkpoint")
        checkpoint_through = str(checkpoint.get("through_run_id") or "").strip()
        if checkpoint_through != checkpoint_run_ids[-1]:
            raise ValueError("background checkpoint did not cover every candidate")
        checkpoint_summary = str(checkpoint.get("summary") or "").strip()
        if not checkpoint_summary:
            raise ValueError("background checkpoint summary was empty")
        if len(checkpoint_summary) > MAX_CHECKPOINT_CHARS:
            checkpoint_summary = checkpoint_summary[:MAX_CHECKPOINT_CHARS].rstrip() + "..."
    elif checkpoint not in (None, {}):
        raise ValueError("background memory returned a checkpoint without candidates")
    return MaintenancePatch(
        run_updates=run_updates,
        facts=tuple(fact_updates),
        checkpoint_summary=checkpoint_summary,
        checkpoint_through_run_id=checkpoint_through,
        checkpointed_run_ids=tuple(checkpoint_run_ids),
    )


def apply_maintenance_patch(
    analysis_data: dict[str, Any],
    patch: MaintenancePatch,
) -> int:
    """Apply a semantic patch exactly once and return the number of writes."""
    if not isinstance(analysis_data, dict) or not isinstance(patch, MaintenancePatch):
        return 0
    changed = 0
    updates = dict(patch.run_updates)
    ensure_conversation_memory(analysis_data)
    for digest in _run_log(analysis_data):
        run_id = str(digest.get("run_id") or "").strip()
        update = updates.get(run_id)
        if not isinstance(update, Mapping) or digest.get("summary_status") != "pending":
            continue
        status = str(update.get("summary_status") or "")
        if status not in {"summarized", "not_needed"}:
            continue
        summary = ""
        if status == "summarized":
            summary = _one_line(
                update.get("summary"),
                limit=MAX_RUN_SUMMARY_CHARS,
            )
            if not summary:
                continue
        digest["summary_status"] = status
        digest.pop("summary_source", None)
        if status == "summarized":
            digest["summary"] = summary
        else:
            digest.pop("summary", None)
        changed += 1
    changed += upsert_facts(
        analysis_data,
        list(patch.facts),
    )
    if patch.checkpoint_summary:
        changed += apply_checkpoint(
            analysis_data,
            summary=patch.checkpoint_summary,
            through_run_id=patch.checkpoint_through_run_id,
            checkpointed_run_ids=list(patch.checkpointed_run_ids),
        )
    return changed
