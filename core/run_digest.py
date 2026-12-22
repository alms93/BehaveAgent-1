"""Compact per-run digests: what each finished run asked for and did.

Raw traces are far too large to feed a model, so after each run we distill a
small digest (request, ordered tool sequence, paradigm, artifacts, outcome) and
accumulate them in the experiment's canonical conversation-memory run log.

Two consumers read those digests:

  * the skill reflector, over the last few runs, to spot reusable workflows;
  * conversation-memory maintenance, which semantically summarizes batches and
    folds older summaries into a rolling checkpoint.

The foreground runtime records only exact, mechanical fields.  Semantic
``summary`` text is added later by the shared session-maintenance worker in
batches, so saving a successful turn never waits for another model call.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from core import state_store
from core.conversation_memory import MAX_RUN_DIGESTS

# Temporary assistant prose retained only while a digest awaits background
# semantic review.  It is removed as soon as the worker summarizes the run or
# decides that no durable summary is needed.
SUMMARY_INPUT_CHAR_BUDGET = 4000


def _text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [item.get("text") if isinstance(item, dict) else item for item in content]
        return "\n".join(str(p).strip() for p in parts if p).strip()
    return str(content or "").strip()


def _is_error_tool(message: ToolMessage) -> bool:
    text = _text(message).lower()
    status = str(getattr(message, "status", "") or "").lower()
    return (
        status == "error"
        or "traceback" in text
        or "error executing code" in text
        or text.startswith("failed")
        or " failed" in text
    )


def _run_messages(state: dict, messages: list[Any], response: Any) -> list[Any]:
    try:
        start = int((state.get("input_messages_len") or [0])[0] or 0)
    except Exception:
        start = 0
    start = max(0, start)
    run = list(messages[start:])
    if response is not None and response not in run:
        run.append(response)
    return run


def _paradigm_label(analysis_data: dict) -> str | None:
    context = state_store.flatten_context((analysis_data or {}).get("analysis_context") or {})
    paradigm = context.get("paradigm")
    if isinstance(paradigm, dict):
        label = paradigm.get("label") or paradigm.get("paradigm_label")
        return str(label) if label else None
    return None


def _artifact_kinds(analysis_data: dict) -> list[str]:
    context = state_store.flatten_context((analysis_data or {}).get("analysis_context") or {})
    artifacts = context.get("artifacts")
    kinds: list[str] = []
    if isinstance(artifacts, list):
        for item in artifacts:
            if isinstance(item, dict):
                kind = str(item.get("kind") or "").strip()
                if kind and kind not in kinds:
                    kinds.append(kind)
    derived = context.get("derived_artifacts")
    if isinstance(derived, dict):
        for item in derived.values():
            if not isinstance(item, dict):
                continue
            kind = str(item.get("artifact_type") or "derived_artifact").strip()
            if kind and kind not in kinds:
                kinds.append(kind)
    return kinds[:12]


def build_run_digest(state: dict, messages: list[Any], response: Any) -> dict[str, Any]:
    """Return a compact digest of the run that just finished."""
    analysis_data = state.get("analysis_data", {}) if isinstance(state, dict) else {}
    run = _run_messages(state, messages, response)

    # The request that started this run sits just BEFORE the run slice: the user
    # message is already in the list when the graph is invoked, and
    # input_messages_len is taken after it is appended.  So scan the whole
    # conversation backwards rather than the slice, which never contains it.
    request = ""
    for msg in reversed(messages or []):
        if isinstance(msg, HumanMessage):
            text = _text(msg)
            if text:
                request = text
                break
    tools: list[str] = []
    had_error = False
    last_tool_error = False
    for msg in run:
        if isinstance(msg, ToolMessage):
            name = str(getattr(msg, "name", "") or "tool")
            tools.append(name)
            err = _is_error_tool(msg)
            had_error = had_error or err
            last_tool_error = err

    if not tools:
        outcome = "no_tools"
    elif last_tool_error:
        outcome = "error"
    elif had_error:
        outcome = "recovered"
    else:
        outcome = "success"

    final = _text(response) if isinstance(response, AIMessage) else ""
    metrics = analysis_data.get("run_metrics")
    run_id = str(metrics.get("run_id") if isinstance(metrics, dict) else "").strip()
    narrative = _assistant_narrative(run)
    return {
        "run_id": run_id,
        "message_start_index": state.get("turn_message_start_index"),
        "message_end_index": state.get("turn_message_end_index"),
        "request": request[:400],
        "tools": tools[:40],
        "n_steps": len(tools),
        "outcome": outcome,
        "paradigm": _paradigm_label(analysis_data),
        "artifact_kinds": _artifact_kinds(analysis_data),
        "final": final[:300],
        "summary_status": "pending",
        "summary_source": narrative,
    }


def _assistant_narrative(run: list[Any], *, char_budget: int = SUMMARY_INPUT_CHAR_BUDGET) -> str:
    """Assistant prose from this run, most recent first, within a char budget.

    The final message carries the run's own conclusions, so it is worth the most
    and is taken first; earlier ones fill whatever budget remains.
    """
    texts: list[str] = []
    used = 0
    for message in reversed(run):
        if not isinstance(message, AIMessage):
            continue
        text = _text(message)
        if not text:
            continue
        if used + len(text) > char_budget:
            remaining = char_budget - used
            if remaining > 200:
                texts.append(text[:remaining].rstrip() + "...")
            break
        texts.append(text)
        used += len(text)
    texts.reverse()
    return "\n\n".join(texts).strip()


def record_run_history(
    state: dict,
    messages: list[Any],
    response: Any,
) -> dict[str, Any]:
    """Record a pending mechanical digest for the run that just finished.

    Deliberately independent of the skill settings: the run log is now also the
    agent's own memory of earlier turns, so it is recorded on every successful
    run.  This function performs no inference.
    """
    analysis_data = state.get("analysis_data", {}) if isinstance(state, dict) else {}
    digest = build_run_digest(state, messages, response)
    if not str(digest.get("run_id") or "").strip():
        digest["run_id"] = f"run_local_{uuid4().hex}"
    record_run_digest(analysis_data, digest)
    return digest


def same_run(left: dict | None, right: dict | None) -> bool:
    """Whether two digests describe the same run.

    Compared on the mechanical fields only: ``summary`` is absent until it has
    been written, so including it would make a digest differ from itself.
    """
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    left_id = str(left.get("run_id") or "").strip()
    right_id = str(right.get("run_id") or "").strip()
    if left_id and right_id:
        return left_id == right_id
    return all(left.get(key) == right.get(key) for key in ("request", "tools", "n_steps", "outcome"))


def record_run_digest(analysis_data: dict, digest: dict, *, cap: int = MAX_RUN_DIGESTS) -> list[dict]:
    """Append a digest to the per-experiment run log (capped)."""
    from core.conversation_memory import run_log

    log = run_log(analysis_data)
    run_id = str(digest.get("run_id") or "").strip()
    if run_id:
        for index, recorded in enumerate(log):
            if isinstance(recorded, dict) and str(recorded.get("run_id") or "").strip() == run_id:
                log[index] = digest
                break
        else:
            log.append(digest)
    else:
        log.append(digest)
    if cap and cap > 0:
        del log[:-cap]
    return log


def recent_run_digests(analysis_data: dict, n: int) -> list[dict]:
    """Return the most recent ``n`` run digests."""
    from core.conversation_memory import read_conversation_memory

    store = read_conversation_memory(analysis_data)
    log = store.get("run_log")
    if not isinstance(log, list):
        return []
    return [d for d in log[-n:] if isinstance(d, dict)]


def format_run_digests(digests: list[dict]) -> str:
    """Render digests as a compact, model-readable list for reflection."""
    if not digests:
        return "No recent run digests."
    lines = ["Recent runs (most recent last):"]
    for i, d in enumerate(digests, start=1):
        tools = " -> ".join(d.get("tools") or []) or "none"
        bits = [f"{i}. request: {d.get('request') or '(none)'}"]
        if d.get("summary"):
            bits.append(f"   did: {d['summary']}")
        bits.append(f"   tools: {tools}")
        meta = [f"steps={d.get('n_steps', 0)}", f"outcome={d.get('outcome', '?')}"]
        if d.get("paradigm"):
            meta.append(f"paradigm={d['paradigm']}")
        if d.get("artifact_kinds"):
            meta.append("artifacts=" + ",".join(d["artifact_kinds"]))
        bits.append("   " + "; ".join(meta))
        lines.append("\n".join(bits))
    return "\n".join(lines)
