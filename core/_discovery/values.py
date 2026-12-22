"""Small, stateless conversions for Discovery values and identifiers."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _iso_elapsed_seconds(start: Any, end: Any) -> float:
    """Return a non-negative elapsed interval between persisted UTC timestamps."""

    try:
        started = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
        ended = datetime.fromisoformat(str(end).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return 0.0
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    if ended.tzinfo is None:
        ended = ended.replace(tzinfo=timezone.utc)
    return max(0.0, (ended - started).total_seconds())


def _run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"discovery-{stamp}-{uuid.uuid4().hex[:8]}"


def _clamp_int(value: Any, default: int, *, minimum: int, maximum: int | None = None) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError):
        result = int(default)
    result = max(minimum, result)
    if maximum is not None:
        result = min(maximum, result)
    return result


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def _list_of_dicts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value if isinstance(item, dict)]


def _scope_id(value: Any, *, fallback: str) -> str:
    text = _clean_text(value).lower().replace(" ", "_")
    text = "".join(char for char in text if char.isalnum() or char in {"_", "-", "/"})
    return text.strip("/_-") or fallback


def _merge_by_key(
    existing: list[dict[str, Any]], incoming: list[dict[str, Any]], key: str
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for item in existing + incoming:
        if not isinstance(item, dict):
            continue
        raw = _clean_text(item.get(key))
        if not raw:
            raw = f"{key}-{len(merged) + 1}"
        merged[raw.lower()] = dict(item)
    return list(merged.values())
