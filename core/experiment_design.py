"""Canonical, durable experimental-design state.

Experimental designs vary too much for a genotype- or assay-specific schema.
This module therefore owns a flexible JSON record while enforcing the two
properties the agent needs: one canonical state location and durable provenance.
The record may contain arbitrary experiment-appropriate fields; common examples
are assays, subjects, groups/conditions, experimental units, sample sizes,
pairing/repeated-measures structure, apparatus/setup, recording factors,
exclusions, mappings, and explicit unknowns.
"""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Mapping

from core import state_store
from core.artifact_paths import experiment_design_dir, has_experiment_root
from core.file_store import atomic_write_json

DESIGN_STATE_KEY = "experiment_design"
DESIGN_METADATA_KEY = "experiment_design_metadata"
DESIGN_SCHEMA_VERSION = 1


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _deep_merge(current: dict[str, Any], incoming: Mapping[str, Any]) -> dict[str, Any]:
    merged = deepcopy(current)
    for raw_key, raw_value in incoming.items():
        key = str(raw_key)
        value = _json_safe(raw_value)
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def get_experiment_design(analysis_data: dict[str, Any] | None) -> dict[str, Any]:
    """Return a detached copy of the canonical design, or an empty mapping.

    Live state is authoritative, but the design is also a durable experiment
    record.  Clean-state runners and repaired sessions can legitimately have a
    persisted design before it has been hydrated into ``analysis_context``;
    reading that record here keeps every consumer on the same canonical
    ownership path instead of making each frontend re-register it.
    """
    design = state_store.read_memory(analysis_data).get(DESIGN_STATE_KEY)
    if isinstance(design, dict) and design:
        return deepcopy(design)
    if not has_experiment_root(analysis_data):
        return {}
    path = experiment_design_dir(analysis_data) / "design.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    persisted = payload.get("design") if isinstance(payload, dict) else None
    return deepcopy(persisted) if isinstance(persisted, dict) else {}


def _write_design_record(
    analysis_data: dict[str, Any],
    design: dict[str, Any],
    metadata: dict[str, Any],
) -> str | None:
    if not has_experiment_root(analysis_data):
        return None
    path = experiment_design_dir(analysis_data) / "design.json"
    payload = {
        "schema_version": DESIGN_SCHEMA_VERSION,
        "experiment_id": analysis_data.get("experiment_id"),
        "design": _json_safe(design),
        "provenance": _json_safe(metadata),
    }
    atomic_write_json(path, payload, sort_keys=True, ensure_ascii=False, newline=False)
    return str(path)


def persist_experiment_design(analysis_data: dict[str, Any]) -> dict[str, Any]:
    """Persist an existing in-state design without changing its scientific fields."""
    context = state_store.memory(analysis_data)
    design = context.get(DESIGN_STATE_KEY)
    if not isinstance(design, dict) or not design:
        return {}
    metadata = context.get(DESIGN_METADATA_KEY)
    metadata = dict(metadata) if isinstance(metadata, dict) else {}
    metadata.setdefault("schema_version", DESIGN_SCHEMA_VERSION)
    metadata.setdefault("created_at", _now_iso())
    metadata.setdefault("updated_at", metadata["created_at"])
    path = _write_design_record(analysis_data, design, metadata)
    if path:
        metadata["record_path"] = path
    context[DESIGN_METADATA_KEY] = metadata
    return deepcopy(design)


def update_experiment_design(
    analysis_data: dict[str, Any],
    design: Mapping[str, Any] | None = None,
    *,
    replace: bool = False,
    source: str | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Merge experiment facts into the canonical design and persist them.

    The schema is intentionally extensible.  Use fields appropriate to the
    actual experiment and record unresolved but analysis-critical facts under
    ``unknowns``; never invent a group mapping, subject identity, pairing, or
    replicate structure.  ``replace=True`` is reserved for an intentional full
    replacement of the record.
    """
    incoming: dict[str, Any] = {}
    if design is not None:
        if not isinstance(design, Mapping):
            raise TypeError("experiment design must be a mapping")
        incoming.update({str(key): value for key, value in design.items()})
    incoming.update(fields)
    if not incoming:
        raise ValueError("No experiment-design fields were supplied.")

    context = state_store.memory(analysis_data)
    current = context.get(DESIGN_STATE_KEY)
    current = dict(current) if isinstance(current, dict) else {}
    normalized = _json_safe(incoming)
    updated = dict(normalized) if replace else _deep_merge(current, normalized)
    context[DESIGN_STATE_KEY] = updated

    now = _now_iso()
    metadata = context.get(DESIGN_METADATA_KEY)
    metadata = dict(metadata) if isinstance(metadata, dict) else {}
    metadata.setdefault("schema_version", DESIGN_SCHEMA_VERSION)
    metadata.setdefault("created_at", now)
    metadata["updated_at"] = now
    if source:
        sources = [str(item) for item in metadata.get("sources") or [] if str(item)]
        if str(source) not in sources:
            sources.append(str(source))
        metadata["sources"] = sources
    path = _write_design_record(analysis_data, updated, metadata)
    if path:
        metadata["record_path"] = path
    context[DESIGN_METADATA_KEY] = metadata
    return deepcopy(updated)


def experiment_design_context_lines(
    analysis_data: dict[str, Any] | None,
    *,
    char_budget: int = 6_000,
) -> list[str]:
    """Render the complete canonical design into a bounded prompt section."""
    design = get_experiment_design(analysis_data)
    if not design:
        return [
            "- No canonical experimental design is recorded. Before experiment-level pooling or "
            "biological interpretation, inspect the supplied metadata and record all applicable "
            "facts with `update_experiment_design(...)`; preserve unresolved facts under `unknowns` "
            "rather than guessing them."
        ]

    lines = [
        "- The following canonical design is authoritative for grouping, experimental units, "
        "pairing, and interpretation; do not replace its mappings with filename guesses."
    ]
    used = len(lines[0])
    omitted: list[str] = []
    for key, value in design.items():
        rendered = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        line = f"- `{key}`: {rendered}"
        if used + len(line) + 1 > char_budget:
            omitted.append(str(key))
            continue
        lines.append(line)
        used += len(line) + 1
    if omitted:
        lines.append(
            "- Additional design field(s) remain available through `get_experiment_design()`: "
            + ", ".join(f"`{key}`" for key in omitted)
            + "."
        )
    lines.append(
        "- When the user or a supplied manifest provides additional design facts, merge them with "
        "`update_experiment_design(...)` before downstream inference; never invent missing facts."
    )
    return lines


__all__ = [
    "DESIGN_METADATA_KEY",
    "DESIGN_SCHEMA_VERSION",
    "DESIGN_STATE_KEY",
    "experiment_design_context_lines",
    "get_experiment_design",
    "persist_experiment_design",
    "update_experiment_design",
]
