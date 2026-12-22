"""Transactional visual-QA handling for pointing-tool outputs."""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from core.file_store import atomic_write_json
from core.message_utils import (
    visual_inspect_qa_status,
    visual_inspect_qa_statuses,
)

logger = logging.getLogger(__name__)

_QA_SEVERITY = {
    "PASS": 0,
    "UNKNOWN": 1,
    "PARTIAL": 2,
    "UNCERTAIN": 3,
    "FAIL": 4,
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Replace pointing metadata atomically after a QA transaction."""
    atomic_write_json(path, payload, newline=False)


def _worst(statuses: list[str], default: str = "UNKNOWN") -> str:
    values = [str(status or "").upper() for status in statuses if status]
    return max(values, key=lambda status: _QA_SEVERITY.get(status, 1)) if values else default


def _label_key(value: Any) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower())
    return text.strip("_")


def _record_labels(record: dict) -> list[str]:
    return [_label_key(label) for label in record.get("labels") or [] if _label_key(label)]


def _gate_metadata_realpaths(gate: dict) -> set[str]:
    """All metadata files a gate owns (single ``metadata_path`` or per-video list)."""
    paths = [gate.get("metadata_path")]
    metadata_paths = gate.get("metadata_paths")
    if isinstance(metadata_paths, list):
        paths.extend(metadata_paths)
    return {os.path.realpath(str(path)) for path in paths if isinstance(path, str) and path}


def _record_paths(record: dict) -> set[str]:
    return {
        os.path.realpath(str(path)) for path in record.get("paths") or [] if isinstance(path, str) and path
    }


def _matching_mask_keys(
    context: dict,
    gate: dict,
    records: list[dict] | None = None,
) -> list[str]:
    masks = context.get("pointing_masks")
    if not isinstance(masks, dict):
        return []
    labels = {
        label
        for record in (records if records is not None else gate.get("mask_records") or [])
        if isinstance(record, dict)
        for label in _record_labels(record)
    }
    metadata_realpaths = _gate_metadata_realpaths(gate)
    if not labels and not metadata_realpaths:
        return []
    matches: list[str] = []
    for key, item in masks.items():
        if not isinstance(item, dict):
            continue
        item_metadata = str(item.get("metadata_path") or "")
        if metadata_realpaths and (
            not item_metadata or os.path.realpath(item_metadata) not in metadata_realpaths
        ):
            continue
        item_labels = {
            _label_key(key),
            _label_key(item.get("label")),
            _label_key(item.get("target")),
        }
        if labels and not labels.intersection(item_labels):
            continue
        matches.append(str(key))
    return matches


def _mark_masks(
    context: dict,
    gate: dict,
    records: list[dict] | None,
    *,
    status: str,
    usable: bool,
) -> None:
    masks = context.get("pointing_masks")
    if not isinstance(masks, dict):
        return
    for key in _matching_mask_keys(context, gate, records):
        if isinstance(masks.get(key), dict):
            masks[key] = {
                **masks[key],
                "qa_status": status.upper(),
                "usable": usable,
            }


def _matching_point_keys(context: dict, gate: dict) -> list[str]:
    points = context.get("pointing_points")
    if not isinstance(points, dict):
        return []
    labels = {_label_key(label) for label in gate.get("targets") or [] if _label_key(label)}
    metadata_realpaths = _gate_metadata_realpaths(gate)
    matches: list[str] = []
    for key, item in points.items():
        if not isinstance(item, dict):
            continue
        item_metadata = str(item.get("metadata_path") or "")
        if metadata_realpaths and (
            not item_metadata or os.path.realpath(item_metadata) not in metadata_realpaths
        ):
            continue
        item_labels = {
            _label_key(key),
            _label_key(item.get("label")),
            _label_key(item.get("requested_target")),
            _label_key(item.get("description")),
        }
        if labels and not labels.intersection(item_labels):
            continue
        matches.append(str(key))
    return matches


def _mark_points(
    context: dict,
    gate: dict,
    *,
    status: str,
    usable: bool,
) -> None:
    points = context.get("pointing_points")
    if isinstance(points, dict):
        for key in _matching_point_keys(context, gate):
            if isinstance(points.get(key), dict):
                points[key] = {
                    **points[key],
                    "qa_status": status.upper(),
                    "usable": bool(usable),
                }

    # Batch coordinates live in their existing canonical registry rather than
    # the single-frame point map. Promote/block the matching batch as one QA
    # transaction because its contact sheet is reviewed as one artifact.
    batches = context.get("pointing_frame_points")
    if isinstance(batches, dict):
        metadata_realpaths = _gate_metadata_realpaths(gate)
        for key, item in list(batches.items()):
            if not isinstance(item, dict):
                continue
            item_metadata = str(item.get("metadata_path") or "")
            if metadata_realpaths and (
                not item_metadata or os.path.realpath(item_metadata) not in metadata_realpaths
            ):
                continue
            batches[key] = {
                **item,
                "qa_status": status.upper(),
                "usable": bool(usable),
            }

    for metadata_path in sorted(_gate_metadata_realpaths(gate)):
        _persist_point_qa_in_metadata(
            metadata_path,
            labels={_label_key(label) for label in gate.get("targets") or [] if _label_key(label)},
            status=status,
            usable=usable,
        )


def _persist_point_qa_in_metadata(
    metadata_path: str | None,
    *,
    labels: set[str],
    status: str,
    usable: bool,
) -> None:
    """Persist accepted point state beside coordinates for cross-run reuse."""
    path = Path(str(metadata_path or ""))
    if not path.is_file():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(payload, dict):
        return

    def update_items(items: Any) -> None:
        if not isinstance(items, list):
            return
        for item in items:
            if not isinstance(item, dict):
                continue
            item_labels = {
                _label_key(item.get("label")),
                _label_key(item.get("name")),
                _label_key(item.get("description")),
                _label_key(item.get("requested_target")),
                _label_key(item.get("matched_requested_label")),
            }
            if labels and not labels.intersection(item_labels):
                continue
            item["qa_status"] = str(status).upper()
            item["usable"] = bool(usable)

    update_items(payload.get("targets"))
    update_items(payload.get("returned_points"))
    for frame in payload.get("frames") or []:
        if not isinstance(frame, dict):
            continue
        update_items(frame.get("targets"))
        update_items(frame.get("returned_points"))
    payload["point_qa"] = {
        "status": str(status).upper(),
        "usable": bool(usable),
        "labels": sorted(labels),
    }
    _atomic_write_json(path, payload)


def _finalize_points(
    context: dict,
    gate: dict,
    aggregate_verdict: str,
) -> dict[str, Any]:
    labels = [_label_key(label) for label in gate.get("targets") or [] if _label_key(label)]
    usable = aggregate_verdict in {"PASS", "PARTIAL"}
    _mark_points(
        context,
        gate,
        status=aggregate_verdict,
        usable=usable,
    )
    return {
        "retained_points": labels if usable else [],
        "limited_points": labels if aggregate_verdict == "PARTIAL" else [],
        "blocked_points": [] if usable else labels,
        "deleted_artifact_count": 0,
        "gate_updates": {
            "status": (
                "reviewed"
                if aggregate_verdict == "PASS"
                else "partial"
                if aggregate_verdict == "PARTIAL"
                else "fail"
                if aggregate_verdict == "FAIL"
                else "uncertain"
            ),
            "usable": usable,
            "point_qa_status": aggregate_verdict,
            "retained_point_labels": labels if usable else [],
            "limited_point_labels": (labels if aggregate_verdict == "PARTIAL" else []),
            "blocked_point_labels": [] if usable else labels,
        },
    }


def _delete_paths(paths: set[str]) -> tuple[list[str], set[str]]:
    deleted: list[str] = []
    realpaths: set[str] = set()
    for raw_path in sorted(paths):
        path = Path(raw_path)
        try:
            if path.is_file() or path.is_symlink():
                path.unlink()
                deleted.append(str(path))
            realpaths.add(os.path.realpath(str(path)))
        except OSError:
            logger.warning(
                "Could not delete failed pointing artifact: %s",
                path,
                exc_info=True,
            )
    return deleted, realpaths


def _nested_realpaths(value: Any) -> set[str]:
    paths: set[str] = set()
    if isinstance(value, str) and value:
        paths.add(os.path.realpath(value))
    elif isinstance(value, dict):
        for nested in value.values():
            paths.update(_nested_realpaths(nested))
    elif isinstance(value, list):
        for nested in value:
            paths.update(_nested_realpaths(nested))
    return paths


def _sanitize_metadata(
    metadata_path: str | None,
    *,
    per_mask: dict[str, str],
    deleted_realpaths: set[str],
    gate_status: str,
) -> None:
    path = Path(str(metadata_path or ""))
    if not path.is_file():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(payload, dict):
        return

    failed_labels = {label for label, status in per_mask.items() if status == "FAIL"}

    def keep(item: Any) -> bool:
        if not isinstance(item, dict):
            return False
        label = _label_key(item.get("label") or item.get("target"))
        return label not in failed_labels and not bool(_nested_realpaths(item) & deleted_realpaths)

    segmentations = [item for item in payload.get("segmentations") or [] if keep(item)]
    payload["segmentations"] = segmentations
    payload["segmentation"] = segmentations[0] if segmentations else {}

    artifacts = payload.get("artifacts")
    if isinstance(artifacts, dict):
        if isinstance(artifacts.get("segmentations"), list):
            artifacts["segmentations"] = [item for item in artifacts["segmentations"] if keep(item)]
        for key, value in list(artifacts.items()):
            if isinstance(value, str) and os.path.realpath(value) in deleted_realpaths:
                artifacts[key] = None
        first_artifacts = (
            segmentations[0].get("artifacts") if segmentations and isinstance(segmentations[0], dict) else {}
        )
        if isinstance(first_artifacts, dict):
            for key in (
                "segmentation_overlay",
                "segmentation_mask_png",
                "segmentation_mask_h5d",
            ):
                if not artifacts.get(key) and first_artifacts.get(key):
                    artifacts[key] = first_artifacts[key]

    payload["segmentation_qa"] = {
        "status": gate_status.upper(),
        "per_mask": dict(sorted(per_mask.items())),
        "generated_artifacts_deleted": bool(deleted_realpaths),
    }
    _atomic_write_json(path, payload)


def _empty_record_disposition(
    context: dict,
    gate: dict,
    aggregate_verdict: str,
) -> dict[str, Any]:
    labels = [_label_key(label) for label in gate.get("segmentation_targets") or [] if _label_key(label)]
    retained = aggregate_verdict in {"PASS", "PARTIAL"}
    limited = aggregate_verdict == "PARTIAL"
    status = aggregate_verdict if retained else "UNCERTAIN"
    _mark_masks(
        context,
        gate,
        None,
        status=status,
        usable=retained,
    )
    return {
        "retained_masks": labels if retained else [],
        "limited_masks": labels if limited else [],
        "deleted_masks": [],
        "unresolved_masks": [] if retained else labels,
        "deleted_artifact_count": 0,
        "gate_updates": {
            "status": (
                "reviewed"
                if aggregate_verdict == "PASS"
                else "partial"
                if aggregate_verdict == "PARTIAL"
                else "uncertain"
            ),
            "usable": retained,
            "mask_qa_results": {label: aggregate_verdict for label in labels},
            "retained_mask_labels": labels if retained else [],
            "limited_mask_labels": labels if limited else [],
            "deleted_mask_labels": [],
            "unresolved_mask_labels": [] if retained else labels,
            "generated_artifacts_deleted": False,
            "deleted_artifact_count": 0,
            "deleted_artifact_paths": [],
        },
    }


def _finalize_masks(
    context: dict,
    gate: dict,
    aggregate_verdict: str,
) -> dict[str, Any]:
    masks = context.get("pointing_masks")
    if not isinstance(masks, dict):
        masks = {}
        context["pointing_masks"] = masks
    records = [record for record in gate.get("mask_records") or [] if isinstance(record, dict)]
    if not records:
        return _empty_record_disposition(context, gate, aggregate_verdict)

    stored = gate.get("mask_qa_results")
    stored = dict(stored) if isinstance(stored, dict) else {}
    per_mask: dict[str, str] = {}
    retained: list[dict] = []
    limited: list[dict] = []
    failed: list[dict] = []
    unresolved: list[dict] = []
    for record in records:
        labels = _record_labels(record)
        statuses = [stored[label] for label in labels if label in stored]
        status = _worst(statuses) if statuses else "PASS" if aggregate_verdict == "PASS" else "UNCERTAIN"
        per_mask.update({label: status for label in labels})
        if status == "PASS":
            retained.append(record)
            _mark_masks(context, gate, [record], status="PASS", usable=True)
        elif status == "PARTIAL":
            retained.append(record)
            limited.append(record)
            _mark_masks(context, gate, [record], status="PARTIAL", usable=True)
        elif status == "FAIL":
            failed.append(record)
        else:
            unresolved.append(record)
            _mark_masks(context, gate, [record], status=status, usable=False)

    all_record_paths = {path for record in records for path in _record_paths(record)}
    paths_to_delete: set[str] = {
        str(path) for record in failed for path in record.get("paths") or [] if isinstance(path, str) and path
    }
    if failed:
        paths_to_delete.update(
            str(path)
            for path in gate.get("generated_mask_paths") or []
            if isinstance(path, str) and path and os.path.realpath(path) not in all_record_paths
        )

    failed_keys = {key for record in failed for key in _matching_mask_keys(context, gate, [record])}
    for key in failed_keys:
        item = masks.get(key)
        if isinstance(item, dict):
            paths_to_delete.update(
                str(item[field])
                for field in ("mask_h5d", "mask_png", "overlay")
                if isinstance(item.get(field), str) and item.get(field)
            )
        masks.pop(key, None)

    deleted_paths, deleted_realpaths = _delete_paths(paths_to_delete)
    artifacts = context.get("artifacts")
    if isinstance(artifacts, list):
        context["artifacts"] = [
            item
            for item in artifacts
            if not (
                isinstance(item, dict)
                and item.get("path")
                and os.path.realpath(str(item["path"])) in deleted_realpaths
            )
        ]
    if isinstance(context.get("pointing_results"), dict):
        context["pointing_results"]["mask_count"] = len(masks)

    retained_labels = sorted(label for record in retained for label in _record_labels(record))
    deleted_labels = sorted(label for record in failed for label in _record_labels(record))
    limited_labels = sorted(label for record in limited for label in _record_labels(record))
    unresolved_labels = sorted(label for record in unresolved for label in _record_labels(record))
    gate_status = (
        "uncertain"
        if unresolved_labels
        else "partial"
        if deleted_labels and retained_labels
        else "fail"
        if any(status == "FAIL" for status in per_mask.values())
        else "partial"
        if deleted_labels or limited_labels
        else "reviewed"
    )
    for metadata_path in sorted(_gate_metadata_realpaths(gate)):
        _sanitize_metadata(
            metadata_path,
            per_mask=per_mask,
            deleted_realpaths=deleted_realpaths,
            gate_status=gate_status,
        )

    return {
        "retained_masks": retained_labels,
        "limited_masks": limited_labels,
        "deleted_masks": deleted_labels,
        "unresolved_masks": unresolved_labels,
        "deleted_artifact_count": len(deleted_paths),
        "gate_updates": {
            "status": gate_status,
            "usable": bool(retained_labels) and not deleted_labels and not unresolved_labels,
            "mask_qa_results": per_mask,
            "retained_mask_labels": retained_labels,
            "limited_mask_labels": limited_labels,
            "deleted_mask_labels": deleted_labels,
            "unresolved_mask_labels": unresolved_labels,
            "generated_mask_paths": [
                str(path)
                for path in gate.get("generated_mask_paths") or []
                if isinstance(path, str)
                and path
                and os.path.realpath(path) not in deleted_realpaths
                and os.path.exists(path)
            ],
            "generated_artifacts_deleted": bool(deleted_paths),
            "deleted_artifact_count": len(deleted_paths),
            "deleted_artifact_paths": deleted_paths,
        },
    }


def _merge_point_qa_into_disposition(
    context: dict,
    gate: dict,
    disposition: dict[str, Any],
) -> None:
    """Keep point and mask usability independent for explicit `qa_mode=both`."""
    image_results = gate.get("image_qa_results")
    image_results = image_results if isinstance(image_results, dict) else {}
    mask_paths = {
        os.path.realpath(str(path))
        for path in gate.get("generated_mask_paths") or []
        if isinstance(path, str) and path
    }
    point_statuses = [status for path, status in image_results.items() if path not in mask_paths]
    point_status = _worst(point_statuses)
    point_labels = [_label_key(label) for label in gate.get("targets") or [] if _label_key(label)]
    points_usable = point_status in {"PASS", "PARTIAL"}
    _mark_points(
        context,
        gate,
        status=point_status,
        usable=points_usable,
    )
    retained_points = point_labels if points_usable else []
    limited_points = point_labels if point_status == "PARTIAL" else []
    blocked_points = [] if points_usable else point_labels

    disposition["retained_points"] = retained_points
    disposition["limited_points"] = limited_points
    disposition["blocked_points"] = blocked_points
    updates = disposition["gate_updates"]
    updates.update(
        {
            "point_qa_status": point_status,
            "retained_point_labels": retained_points,
            "limited_point_labels": limited_points,
            "blocked_point_labels": blocked_points,
        }
    )
    retained_any = bool(retained_points or disposition.get("retained_masks"))
    blocked_any = bool(
        blocked_points or disposition.get("deleted_masks") or disposition.get("unresolved_masks")
    )
    if retained_any and blocked_any:
        updates.update({"status": "partial", "usable": False})
    elif blocked_points:
        updates.update(
            {
                "status": (
                    "fail"
                    if point_status == "FAIL"
                    else "partial"
                    if point_status == "PARTIAL"
                    else "uncertain"
                ),
                "usable": False,
            }
        )
    elif limited_points:
        updates.update({"status": "partial", "usable": True})


def update_pointing_visual_qa_after_inspection(
    context: dict,
    *,
    analysis_data: dict | None = None,
    images_to_analyze: list[str],
    response_data: dict,
    prompt_source: str,
    analysis_goal: str,
    analysis_result: str,
) -> dict[str, Any] | None:
    """Apply a visual-inspection result to the pending pointing QA gate."""
    gate = context.get("pointing_visual_qa")
    if not isinstance(gate, dict) or gate.get("status") not in {"pending", "reviewed"}:
        return None

    pending_paths = {
        os.path.realpath(str(path)): str(path)
        for path in gate.get("image_paths") or []
        if isinstance(path, str) and path
    }
    inspected = []
    for path in images_to_analyze:
        real_path = os.path.realpath(str(path))
        if real_path in pending_paths and real_path not in inspected:
            inspected.append(real_path)
    if not pending_paths or not inspected:
        return None

    reviewed = {
        os.path.realpath(str(path))
        for path in gate.get("reviewed_image_paths") or []
        if isinstance(path, str) and path
    }
    reviewed.update(inspected)
    remaining = sorted(path for path in pending_paths if path not in reviewed)
    verdict = visual_inspect_qa_status(analysis_result)
    aggregate = _worst([str(gate.get("verdict") or "PASS").upper(), verdict])

    gate = dict(gate)
    gate["verdict"] = aggregate
    statuses = visual_inspect_qa_statuses(analysis_result)
    if len(statuses) == len(inspected):
        by_image = dict(zip(inspected, statuses))
        stored_images = gate.get("image_qa_results")
        stored_images = dict(stored_images) if isinstance(stored_images, dict) else {}
        stored_images.update(by_image)
        gate["image_qa_results"] = stored_images
        if gate.get("kind") in {"masks", "both"}:
            stored = gate.get("mask_qa_results")
            stored = dict(stored) if isinstance(stored, dict) else {}
            for record in gate.get("mask_records") or []:
                if not isinstance(record, dict):
                    continue
                direct = [status for path, status in by_image.items() if path in _record_paths(record)]
                if direct:
                    stored.update({label: _worst(direct) for label in _record_labels(record)})
            gate["mask_qa_results"] = stored

    gate.update(
        {
            "image_paths": [pending_paths[path] for path in remaining],
            "reviewed_image_paths": sorted(reviewed),
            "remaining_image_paths": remaining,
            "last_visual_inspection": {
                "timestamp": response_data["timestamp"],
                "image_paths": inspected,
                "prompt_source": prompt_source,
                "analysis_goal": analysis_goal,
                "verdict": verdict,
                "result_excerpt": analysis_result[:1200],
            },
        }
    )

    disposition = None
    if remaining:
        gate.update({"status": "pending", "usable": False})
    elif gate.get("kind") in {"masks", "both"}:
        disposition = _finalize_masks(context, gate, aggregate)
        if gate.get("kind") == "both":
            _merge_point_qa_into_disposition(context, gate, disposition)
        gate.update(disposition["gate_updates"])
    else:
        disposition = _finalize_points(context, gate, aggregate)
        gate.update(disposition["gate_updates"])

    context["pointing_visual_qa"] = gate
    if disposition and not remaining and isinstance(analysis_data, dict):
        try:
            from core.geometry_registry import promote_reviewed_pointing_metadata

            promoted = []
            for metadata_path in sorted(_gate_metadata_realpaths(gate)):
                promoted.extend(
                    promote_reviewed_pointing_metadata(
                        analysis_data,
                        metadata_path,
                    )
                )
            if promoted:
                disposition["accepted_geometry_ids"] = [
                    str(item.get("id")) for item in promoted if item.get("id")
                ]
        except Exception:
            logger.warning(
                "Failed to promote terminal pointing QA into accepted geometry.",
                exc_info=True,
            )
    return disposition
