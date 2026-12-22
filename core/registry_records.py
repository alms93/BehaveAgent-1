"""Serialization shared by the geometry, tracking and derived artifact registries."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from core.file_store import atomic_write_json


def record_timestamp() -> str:
    """Match the local second-resolution timestamps used in saved records."""
    return datetime.now().isoformat(timespec="seconds")


def json_value(value: Any) -> Any:
    """Normalize record metadata, including tuples, paths and non-string keys."""
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def normalize_notes(value: str | list[Any] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    return [str(item) for item in value if str(item).strip()]


def save_record(path: Path, record: dict[str, Any]) -> None:
    """Publish the full record before updating its compact session pointer."""
    atomic_write_json(path, json_value(record), sort_keys=True, newline=False)


def load_record(value: dict[str, Any]) -> dict[str, Any]:
    """Return the disk record if available, otherwise a copy of the session pointer."""
    record_path = value.get("record_path")
    if record_path:
        try:
            loaded = json.loads(Path(str(record_path)).read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return loaded
        except (OSError, TypeError, ValueError):
            pass
    return dict(value)
