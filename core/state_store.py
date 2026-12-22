"""Read and update the live working state in analysis_context.

Tool records hold experiment results and review status. Pending actions
are managed in core.state_utils. The on-disk long_term_memory/artifacts.json
ledger mirrors the derived artifact registry for inspection between sessions.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from core.artifact_paths import has_experiment_root, ledger_path
from core.context_budget import MAX_REPL_RECORDS
from core.file_store import atomic_write_json

logger = logging.getLogger(__name__)


# Tools share a flat namespace. Only saved sessions split memory from review flags.
MEMORY_BUCKET = "memory"
GATES_BUCKET = "gates"

# Control flags that belong in the ``gates`` bucket on disk; everything else is
# memory.  (Workflow approvals proper live in the top-level ``pending_actions``.)
GATE_KEYS = {"pointing_visual_qa"}


def context(analysis_data: dict | None) -> dict:
    """Return the experiment's analysis context, creating it if absent."""
    if not isinstance(analysis_data, dict):
        return {}
    ctx = analysis_data.get("analysis_context")
    if not isinstance(ctx, dict):
        ctx = {}
        analysis_data["analysis_context"] = ctx
    return ctx


def read_context(analysis_data: dict | None) -> dict:
    """Return the live context without creating keys if it is absent."""
    if not isinstance(analysis_data, dict):
        return {}
    ctx = analysis_data.get("analysis_context")
    return ctx if isinstance(ctx, dict) else {}


def memory(analysis_data: dict | None) -> dict:
    """Writable view of the durable-results namespace (creates context)."""
    return context(analysis_data)


def read_memory(analysis_data: dict | None) -> dict:
    """Return the durable-results namespace without initializing it."""
    return read_context(analysis_data)


def cget(analysis_data: dict | None, key: str, default: Any = None) -> Any:
    """Read a single logical key from the context."""
    return read_context(analysis_data).get(key, default)


# Flat <-> nested transform (persistence boundary)


def nest_context(flat: dict | None) -> dict:
    """Group memory and gates for storage. Leave already nested data intact."""
    if not isinstance(flat, dict):
        return {}
    if set(flat) <= {MEMORY_BUCKET, GATES_BUCKET} and (
        isinstance(flat.get(MEMORY_BUCKET), dict) or isinstance(flat.get(GATES_BUCKET), dict)
    ):
        return flat  # already nested
    memory_bucket, gates_bucket = {}, {}
    for key, value in flat.items():
        (gates_bucket if key in GATE_KEYS else memory_bucket)[key] = value
    return {MEMORY_BUCKET: memory_bucket, GATES_BUCKET: gates_bucket}


def flatten_context(ctx: dict | None) -> dict:
    """Inverse of :func:`nest_context`: collapse buckets back to a flat namespace.

    Accepts already-flat input unchanged.  Used when loading a session.
    """
    if not isinstance(ctx, dict):
        return {}
    if not (isinstance(ctx.get(MEMORY_BUCKET), dict) or isinstance(ctx.get(GATES_BUCKET), dict)):
        return ctx  # already flat
    flat = {}
    for bucket_name in (MEMORY_BUCKET, GATES_BUCKET):
        bucket = ctx.get(bucket_name)
        if isinstance(bucket, dict):
            flat.update(bucket)
    # Preserve any stray top-level keys that were not in a bucket.
    for key, value in ctx.items():
        if key not in (MEMORY_BUCKET, GATES_BUCKET):
            flat[key] = value
    return flat


def append_record(
    analysis_data: dict | None,
    key: str,
    record: dict,
    *,
    cap: int = MAX_REPL_RECORDS,
) -> list:
    """Append ``record`` to a capped list registry (repl results/logs)."""
    ctx = context(analysis_data)
    records = ctx.get(key)
    if not isinstance(records, list):
        records = []
        ctx[key] = records
    records.append(record)
    if cap and cap > 0:
        del records[:-cap]
    return records


# Artifact ledger (durable manifest)


def save_ledger(analysis_data: dict | None, artifacts: list[dict] | None) -> str | None:
    """Write the artifact registry to ``long_term_memory/artifacts.json``.

    The manifest mirrors the live registry so the experiment's outputs are
    inspectable on disk.  No-op when no real experiment root is active.
    """
    if not has_experiment_root(analysis_data):
        return None
    try:
        path = ledger_path(analysis_data)
        payload = {"artifacts": list(artifacts or [])}
        atomic_write_json(path, payload, default=str, newline=False)
        return str(path)
    except Exception as exc:  # pragma: no cover - disk errors are non-fatal
        logger.warning("Could not write artifact ledger: %s", exc)
        return None


def load_ledger(analysis_data: dict | None) -> list[dict]:
    """Read the persisted artifact manifest, or [] when none exists."""
    if not has_experiment_root(analysis_data):
        return []
    try:
        path = ledger_path(analysis_data)
        if not path.exists():
            return []
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        artifacts = payload.get("artifacts") if isinstance(payload, dict) else payload
        return artifacts if isinstance(artifacts, list) else []
    except Exception as exc:  # pragma: no cover - corrupt/missing manifest is non-fatal
        logger.warning("Could not read artifact ledger: %s", exc)
        return []
