"""Accepted tracking dataset records for canonical raw/filtered selection."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from core import state_store
from core.artifact_paths import coordinates_dir, experiment_ltm_dir
from core.registry_records import json_value, load_record, normalize_notes, record_timestamp, save_record


def _slug(value: Any, default: str = "tracking_dataset") -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9_.-]+", "_", text).strip("._-")
    return text or default


def _record_id(video_name: str | None, coordinate_key: str | None, explicit: str | None = None) -> str:
    if explicit:
        return _slug(explicit)
    stem = Path(str(video_name or "tracking")).stem
    key = str(coordinate_key or "dataset")
    return _slug(f"{stem}_{key}")


def _compact_record(record: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "id",
        "status",
        "video",
        "video_path",
        "accepted_tracking_dataset_id",
        "coordinate_key",
        "path",
        "raw_path",
        "filtered_path",
        "metadata_path",
        "filter_summary_path",
        "filters_applied",
        "filter_parameters",
        "labels",
        "lineage",
        "notes",
        "record_path",
        "created_at",
        "updated_at",
    )
    return {key: json_value(record[key]) for key in keep if record.get(key) not in (None, {}, [], "")}


def store_accepted_tracking_dataset(
    analysis_data: dict[str, Any],
    *,
    video_name: str | None,
    video_path: str | None = None,
    accepted_tracking_dataset_id: str,
    coordinate_key: str,
    path: str,
    raw_path: str | None = None,
    filtered_path: str | None = None,
    metadata_path: str | None = None,
    filter_summary_path: str | None = None,
    filters_applied: list[Any] | None = None,
    filter_parameters: dict[str, Any] | None = None,
    labels: list[Any] | None = None,
    lineage: dict[str, Any] | None = None,
    status: str = "accepted",
    notes: str | list[Any] | None = None,
    record_id: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Store the canonical tracking coordinate choice for one video."""
    coordinate_path = Path(str(path)).expanduser()
    if not coordinate_path.is_file() or coordinate_path.stat().st_size <= 0:
        raise ValueError(f"Accepted tracking dataset requires a readable non-empty coordinate file: {path}")
    if str(status or "").strip().lower() != "accepted":
        raise ValueError(
            "Canonical tracking datasets must use status='accepted'; keep provisional "
            "or failed coordinates in tracking results instead."
        )
    rid = _record_id(video_name, coordinate_key, record_id)
    now = record_timestamp()
    record_path = coordinates_dir(analysis_data) / "accepted" / f"{rid}.json"
    record_path.parent.mkdir(parents=True, exist_ok=True)
    current = get_accepted_tracking_dataset(analysis_data, rid) or {}
    created_at = current.get("created_at") or now
    record = {
        "id": rid,
        "status": str(status or "accepted"),
        "video": str(video_name) if video_name else None,
        "video_path": str(video_path) if video_path else None,
        "accepted_tracking_dataset_id": str(accepted_tracking_dataset_id),
        "coordinate_key": str(coordinate_key),
        "path": str(path),
        "raw_path": str(raw_path) if raw_path else None,
        "filtered_path": str(filtered_path) if filtered_path else None,
        "metadata_path": str(metadata_path) if metadata_path else None,
        "filter_summary_path": str(filter_summary_path) if filter_summary_path else None,
        "filters_applied": [str(item) for item in (filters_applied or [])],
        "filter_parameters": json_value(filter_parameters or {}),
        "labels": [str(item) for item in (labels or [])],
        "lineage": json_value(lineage or {}),
        "notes": normalize_notes(notes),
        "record_path": str(record_path),
        "created_at": created_at,
        "updated_at": now,
    }
    if extra:
        record["extra"] = json_value(extra)

    save_record(record_path, record)
    context = state_store.memory(analysis_data)
    registry = context.setdefault("accepted_tracking_datasets", {})
    if not isinstance(registry, dict):
        registry = {}
        context["accepted_tracking_datasets"] = registry
    registry[rid] = _compact_record(record)
    return dict(record)


def list_accepted_tracking_datasets(analysis_data: dict[str, Any] | None) -> list[dict[str, Any]]:
    data = analysis_data if isinstance(analysis_data, dict) else {}
    context = state_store.read_memory(data)
    registry = context.get("accepted_tracking_datasets") if isinstance(context, dict) else {}
    values = list(registry.values()) if isinstance(registry, dict) else []
    known_ids = {str(value.get("id")) for value in values if isinstance(value, dict) and value.get("id")}
    try:
        accepted_dir = experiment_ltm_dir(data) / "coordinates" / "accepted"
    except ValueError:
        accepted_dir = None
    if accepted_dir is not None and accepted_dir.is_dir():
        for record_path in sorted(accepted_dir.glob("*.json")):
            if record_path.stem not in known_ids:
                values.append({"id": record_path.stem, "record_path": str(record_path)})
    records = [load_record(value) for value in values if isinstance(value, dict)]
    return sorted(records, key=lambda item: str(item.get("id") or ""))


def _matches_ref(record: dict[str, Any], ref: str) -> bool:
    query = str(ref or "").strip().lower()
    if not query:
        return True
    query_stem = Path(query).stem
    values = [
        record.get("id"),
        record.get("video"),
        record.get("video_path"),
        record.get("accepted_tracking_dataset_id"),
        record.get("coordinate_key"),
        record.get("path"),
    ]
    for value in values:
        text = str(value or "").lower()
        if not text:
            continue
        if query == text or query in text:
            return True
        if query_stem and query_stem == Path(text).stem:
            return True
    return False


def get_accepted_tracking_dataset(
    analysis_data: dict[str, Any] | None,
    ref: str | None = None,
) -> dict[str, Any] | None:
    records = list_accepted_tracking_datasets(analysis_data)
    if not records:
        return None
    if not ref:
        return records[-1]
    matches = [record for record in records if _matches_ref(record, str(ref))]
    if not matches:
        return None
    query = str(ref).strip().lower()
    query_stem = Path(query).stem

    def _matches_exactly(record: dict[str, Any]) -> bool:
        for value in (
            record.get("id"),
            record.get("video"),
            record.get("video_path"),
            record.get("accepted_tracking_dataset_id"),
        ):
            text = str(value or "").lower()
            if not text:
                continue
            if query == text or (query_stem and query_stem == Path(text).stem):
                return True
        return False

    exact = [record for record in matches if _matches_exactly(record)]
    if exact:
        return exact[0]
    distinct = sorted({str(record.get("video") or record.get("id") or "") for record in matches})
    if len(distinct) > 1:
        raise ValueError(
            f"Tracking dataset reference {ref!r} matches multiple datasets "
            f"({distinct[:8]}); pass the exact video name or dataset id."
        )
    return matches[0]
