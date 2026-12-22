"""Append-only ledger of reuse and learning events.

Each event is one JSON line that records what an analysis reused, created,
fine-tuned or accepted from the persistent libraries (tracking models,
operational definitions, skills and protocols), and on whose authority: the
user, or the autonomous review policy. The ledger is evidence of how later
analyses build on earlier ones; the agent never reads it back. Writing is best
effort and never interrupts an analysis.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

LEDGER_FILENAME = "learning_ledger.jsonl"
REVIEW_POLICIES = ("ask", "autonomous")
_WRITE_LOCK = threading.Lock()


def _setting(analysis_data: dict | None, key: str, analysis_key: str, default: Any = None) -> Any:
    data = analysis_data if isinstance(analysis_data, dict) else {}
    settings = data.get("_settings")
    if settings is not None and hasattr(settings, "get"):
        try:
            value = settings.get(key, None)
        except Exception:
            value = None
        if value not in (None, ""):
            return value
    value = data.get(analysis_key)
    return default if value in (None, "") else value


def review_policy(analysis_data: dict | None) -> str:
    """Return the active review policy: ``ask`` (default) or ``autonomous``."""
    value = str(_setting(analysis_data, "review/policy", "review_policy", "ask") or "ask").strip().lower()
    return value if value in REVIEW_POLICIES else "ask"


def decision_authority(analysis_data: dict | None) -> str:
    """Who resolves a review decision under the active policy: ``user`` or ``policy``."""
    return "policy" if review_policy(analysis_data) == "autonomous" else "user"


def ledger_path(analysis_data: dict | None) -> Path | None:
    """Ledger file: the ``learning/ledger_path`` setting, else the experiment's long_term_memory."""
    explicit = str(_setting(analysis_data, "learning/ledger_path", "learning_ledger_path", "") or "").strip()
    if explicit:
        return Path(explicit).expanduser()
    try:
        from core.artifact_paths import experiment_ltm_dir

        return experiment_ltm_dir(analysis_data) / LEDGER_FILENAME
    except Exception:
        return None


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def record_learning_event(analysis_data: dict | None, event: str, **fields: Any) -> dict | None:
    """Append one event and return the written record, or ``None`` when nothing was written."""
    path = ledger_path(analysis_data)
    if path is None:
        return None
    data = analysis_data if isinstance(analysis_data, dict) else {}
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "event": str(event),
        "experiment_id": data.get("experiment_id"),
        "review_policy": review_policy(data),
        **_json_safe(fields),
    }
    try:
        line = json.dumps(record, sort_keys=True, ensure_ascii=False)
        with _WRITE_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
    except Exception as exc:
        logger.warning("learning ledger write failed: %s", exc)
        return None
    return record


def read_learning_events(path: str | os.PathLike[str]) -> list[dict]:
    """Read a ledger file; malformed lines are skipped."""
    events: list[dict] = []
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    events.append(item)
    except OSError:
        return []
    return events
