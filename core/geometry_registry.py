"""Canonical accepted geometry records for reusable arena/zone references."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from core import state_store
from core.artifact_paths import geometry_dir, has_experiment_root, pointing_dir
from core.registry_records import json_value, load_record, normalize_notes, record_timestamp, save_record


def _slug(value: Any, default: str = "geometry") -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9_.-]+", "_", text).strip("._-")
    return text or default


def _point_pair(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        return [float(value[0]), float(value[1])]
    except (TypeError, ValueError):
        return None


def _normalize_points(points_px: dict[str, Any] | None) -> dict[str, list[float]]:
    if not isinstance(points_px, dict):
        return {}
    normalized: dict[str, list[float]] = {}
    for label, value in points_px.items():
        pair = _point_pair(value)
        if pair is not None:
            normalized[str(label)] = pair
    return normalized


def _normalize_bounds(
    bounds_px: dict[str, Any] | None, points_px: dict[str, list[float]]
) -> dict[str, int | float]:
    if isinstance(bounds_px, dict):
        out: dict[str, int | float] = {}
        for key in ("left", "right", "top", "bottom"):
            try:
                out[key] = _compact_number(bounds_px[key])
            except Exception:
                pass
        if set(out) == {"left", "right", "top", "bottom"}:
            return out
    if not points_px:
        return {}
    xs = [pair[0] for pair in points_px.values()]
    ys = [pair[1] for pair in points_px.values()]
    return {
        "left": _compact_number(min(xs)),
        "right": _compact_number(max(xs)),
        "top": _compact_number(min(ys)),
        "bottom": _compact_number(max(ys)),
    }


def _compact_number(value: Any) -> int | float:
    number = float(value)
    return int(number) if number.is_integer() else number


def _compact_record(record: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "id",
        "kind",
        "status",
        "scope",
        "video",
        "frame_index",
        "bounds_px",
        "points_px",
        "qa_status",
        "notes",
        "source_metadata_path",
        "source_overlay_path",
        "record_path",
        "created_at",
        "updated_at",
    )
    return {key: json_value(record[key]) for key in keep if record.get(key) not in (None, {}, [], "")}


def accept_geometry(
    analysis_data: dict[str, Any],
    geometry_id: str,
    *,
    kind: str = "arena_corners",
    video_path: str | None = None,
    frame_index: int | None = None,
    points_px: dict[str, Any] | None = None,
    bounds_px: dict[str, Any] | None = None,
    scope: dict[str, Any] | None = None,
    status: str = "accepted",
    qa_status: str | None = None,
    notes: str | list[Any] | None = None,
    source_metadata_path: str | None = None,
    source_overlay_path: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Store one canonical geometry record and expose a compact state pointer."""
    normalized_qa = str(qa_status or "").strip().upper().replace("-", "_")
    if normalized_qa not in {"PASS", "PARTIAL", "PARTIAL_USABLE", "VALIDATED"}:
        raise ValueError(
            "Accepted geometry requires an explicit visual-QA status of PASS, "
            "PARTIAL, PARTIAL_USABLE, or VALIDATED. Pending, uncertain, failed, "
            "or unreviewed pointing output cannot become canonical geometry."
        )
    gid = _slug(geometry_id)
    points = _normalize_points(points_px)
    bounds = _normalize_bounds(bounds_px, points)
    now = record_timestamp()
    record_path = geometry_dir(analysis_data) / f"{gid}.json"
    current = get_accepted_geometry(analysis_data, gid) or {}
    created_at = current.get("created_at") or now
    merged_scope = dict(scope or {})
    if video_path:
        merged_scope.setdefault("video", str(Path(video_path).name))
    record = {
        "id": gid,
        "kind": str(kind or "geometry"),
        "status": str(status or "accepted"),
        "scope": json_value(merged_scope),
        "video": str(Path(video_path).name) if video_path else None,
        "video_path": str(video_path) if video_path else None,
        "frame_index": int(frame_index) if frame_index is not None else None,
        "points_px": points,
        "bounds_px": bounds,
        "qa_status": str(qa_status),
        "notes": normalize_notes(notes),
        "source_metadata_path": str(source_metadata_path) if source_metadata_path else None,
        "source_overlay_path": str(source_overlay_path) if source_overlay_path else None,
        "record_path": str(record_path),
        "created_at": created_at,
        "updated_at": now,
    }
    if extra:
        record["extra"] = json_value(extra)

    save_record(record_path, record)
    context = state_store.memory(analysis_data)
    registry = context.setdefault("accepted_geometries", {})
    if not isinstance(registry, dict):
        registry = {}
        context["accepted_geometries"] = registry
    registry[gid] = _compact_record(record)
    return registry[gid]


def list_accepted_geometries(analysis_data: dict[str, Any] | None) -> list[dict[str, Any]]:
    context = state_store.read_memory(analysis_data)
    registry = context.get("accepted_geometries") if isinstance(context, dict) else {}
    if not isinstance(registry, dict):
        return []
    records = [load_record(value) for value in registry.values() if isinstance(value, dict)]
    return sorted(records, key=lambda item: str(item.get("id") or ""))


def get_accepted_geometry(
    analysis_data: dict[str, Any] | None, geometry_id: str | None = None
) -> dict[str, Any] | None:
    records = list_accepted_geometries(analysis_data)
    if not records:
        return None
    if not geometry_id:
        return records[-1]
    gid = _slug(geometry_id)
    for record in records:
        if str(record.get("id") or "") == gid:
            return record
    return None


def _row_label(item: Mapping[str, Any]) -> str:
    return str(item.get("label") or item.get("target") or item.get("name") or "").strip()


def _usable_status(value: Any) -> str | None:
    status = str(value or "").strip().upper().replace("-", "_")
    return status if status in {"PASS", "PARTIAL", "PARTIAL_USABLE", "VALIDATED"} else None


def _review_status(metadata: Mapping[str, Any], *, label: str, kind: str) -> str | None:
    manual = metadata.get("manual_review")
    manual = manual if isinstance(manual, Mapping) else {}
    manual_key = "point_labels" if kind == "point" else "mask_labels"
    manual_labels = {_slug(item) for item in manual.get(manual_key) or []}
    if bool(manual.get("reviewed")) and _slug(label) in manual_labels:
        return "PASS"
    if kind == "point":
        qa = metadata.get("point_qa")
        qa = qa if isinstance(qa, Mapping) else {}
        qa_labels = {_slug(item) for item in qa.get("labels") or []}
        if bool(qa.get("usable")) and (not qa_labels or _slug(label) in qa_labels):
            return _usable_status(qa.get("status"))
    else:
        qa = metadata.get("segmentation_qa")
        qa = qa if isinstance(qa, Mapping) else {}
        per_mask = qa.get("per_mask")
        per_mask = per_mask if isinstance(per_mask, Mapping) else {}
        for key, value in per_mask.items():
            if _slug(key) == _slug(label):
                return _usable_status(value)
    return None


def _metadata_video_path(metadata: Mapping[str, Any]) -> str | None:
    media = metadata.get("media")
    media = media if isinstance(media, Mapping) else {}
    request = metadata.get("request")
    request = request if isinstance(request, Mapping) else {}
    value = media.get("source_path") or request.get("resolved_media_path") or request.get("image_path")
    return str(value) if value else None


def _point_geometry_kind(rows: list[Mapping[str, Any]]) -> str:
    if len(rows) < 3:
        return "reviewed_point_set"
    texts = [
        f"{_row_label(item)} {item.get('description') or item.get('requested_description') or ''}".lower()
        for item in rows
    ]
    return "arena_corners" if all("corner" in text for text in texts) else "reviewed_point_set"


def _point_geometry_id(video_path: str | None, kind: str, labels: list[str]) -> str:
    video = Path(video_path).stem if video_path else "media"
    if kind == "arena_corners":
        suffix = "arena_corners"
    else:
        compact = "_".join(sorted(_slug(label) for label in labels))
        suffix = f"reviewed_points_{compact[:96]}"
    return f"{video}__{suffix}"


def promote_reviewed_pointing_metadata(
    analysis_data: dict[str, Any],
    metadata_path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Promote every terminal usable point/mask in one pointing run.

    Pointing QA is the acceptance transaction.  This adapter removes the old
    second-step behavior where reviewed outputs stayed buried in pointing
    metadata until an agent happened to call ``accept_geometry``.
    """
    if not has_experiment_root(analysis_data):
        return []
    path = Path(metadata_path).expanduser().resolve()
    payload: Mapping[str, Any]
    if isinstance(metadata, Mapping):
        payload = metadata
    else:
        if not path.is_file():
            return []
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(loaded, Mapping):
            return []
        payload = loaded

    video_path = _metadata_video_path(payload)
    media = payload.get("media")
    media = media if isinstance(media, Mapping) else {}
    frame_index = media.get("frame_index")
    artifacts = payload.get("artifacts")
    artifacts = artifacts if isinstance(artifacts, Mapping) else {}
    manual_review = payload.get("manual_review")
    manual_review = manual_review if isinstance(manual_review, Mapping) else {}
    promoted: list[dict[str, Any]] = []

    point_rows: list[Mapping[str, Any]] = []
    point_statuses: list[str] = []
    points: dict[str, list[float]] = {}
    descriptions: dict[str, str] = {}
    for item in payload.get("targets") or []:
        if not isinstance(item, Mapping):
            continue
        label = _row_label(item)
        status = _review_status(payload, label=label, kind="point")
        if not label or not status or bool(item.get("missing")):
            continue
        pair = _point_pair([item.get("x_px"), item.get("y_px")])
        if pair is None:
            continue
        point_rows.append(item)
        point_statuses.append(status)
        points[label] = pair
        description = item.get("description") or item.get("requested_description")
        if description:
            descriptions[label] = str(description)
    if points:
        kind = _point_geometry_kind(point_rows)
        labels = list(points)
        qa_status = "PARTIAL" if any(status.startswith("PARTIAL") for status in point_statuses) else "PASS"
        promoted.append(
            accept_geometry(
                analysis_data,
                _point_geometry_id(video_path, kind, labels),
                kind=kind,
                video_path=video_path,
                frame_index=int(frame_index) if frame_index is not None else None,
                points_px=points,
                scope={
                    "video": Path(video_path).name if video_path else None,
                    "labels": labels,
                    "descriptions": descriptions,
                    "source": "reviewed_pointing",
                },
                qa_status=qa_status,
                source_metadata_path=str(path),
                source_overlay_path=artifacts.get("points_overlay"),
                manual_review=bool(manual_review.get("reviewed")),
            )
        )

    for item in payload.get("segmentations") or []:
        if not isinstance(item, Mapping):
            continue
        label = _row_label(item)
        status = _review_status(payload, label=label, kind="mask")
        if not label or not status:
            continue
        item_artifacts = item.get("artifacts")
        item_artifacts = item_artifacts if isinstance(item_artifacts, Mapping) else {}
        bbox = item.get("bbox_xyxy")
        bounds = None
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            bounds = {
                "left": bbox[0],
                "top": bbox[1],
                "right": bbox[2],
                "bottom": bbox[3],
            }
        promoted.append(
            accept_geometry(
                analysis_data,
                f"{Path(video_path).stem if video_path else 'media'}__region__{label}",
                kind="region_mask",
                video_path=video_path,
                frame_index=int(frame_index) if frame_index is not None else None,
                bounds_px=bounds,
                scope={
                    "video": Path(video_path).name if video_path else None,
                    "labels": [label],
                    "description": item.get("description"),
                    "source": "reviewed_pointing",
                },
                qa_status=status,
                source_metadata_path=str(path),
                source_overlay_path=item_artifacts.get("segmentation_overlay"),
                mask_h5d=item_artifacts.get("segmentation_mask_h5d"),
                mask_png=item_artifacts.get("segmentation_mask_png"),
                centroid_px=item.get("centroid_px"),
                area_px=item.get("area_px"),
                manual_review=bool(manual_review.get("reviewed")),
            )
        )
    return promoted


def migrate_reviewed_pointing_geometries(
    analysis_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Promote usable legacy pointing metadata once when an experiment loads."""
    if not has_experiment_root(analysis_data):
        return []
    existing_sources = {
        str(Path(record["source_metadata_path"]).expanduser().resolve())
        for record in list_accepted_geometries(analysis_data)
        if record.get("source_metadata_path")
    }
    promoted: list[dict[str, Any]] = []
    for path in sorted(pointing_dir(analysis_data).glob("*_metadata.json")):
        resolved = str(path.resolve())
        if resolved in existing_sources:
            continue
        records = promote_reviewed_pointing_metadata(analysis_data, path)
        if records:
            promoted.extend(records)
            existing_sources.add(resolved)
    return promoted


__all__ = [
    "accept_geometry",
    "get_accepted_geometry",
    "list_accepted_geometries",
    "migrate_reviewed_pointing_geometries",
    "promote_reviewed_pointing_metadata",
]
