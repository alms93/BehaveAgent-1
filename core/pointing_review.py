"""Create and apply manual reviews of pointing results.

The editor uses a polygon approximation of each binary mask. An approval
retains the original pixels unless a vertex changed. Corrections are matched
to the source image before the review can release downstream analysis.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

from core import state_store
from core.file_store import atomic_output_path
from core.geometry_registry import promote_reviewed_pointing_metadata
from core.mask_store import save_mask_h5d
from core.media_review import write_review_image
from tools.interactive.grounding_common import pixel_to_normalized_999
from tools.interactive.overlay_style import (
    MASK_PALETTE_BGR,
    MASK_QA_LAYOUT,
    draw_mask_overlay,
    draw_multi_mask_overlay,
    draw_points_overlay,
    mask_qa_panel,
    point_overlay_slots,
)
from tools.interactive.pointing_qa import (
    _atomic_write_json,
    _finalize_masks,
    _finalize_points,
    _label_key,
)

logger = logging.getLogger(__name__)


BUNDLE_VERSION = 1
BUNDLE_KIND = "pointing_review"
REVIEWED_POINTING_ROLE = "reviewed_pointing_path"


class PointingReviewError(RuntimeError):
    """Raised when a pointing review bundle or correction is invalid."""


def extract_mask_polygon(
    mask: np.ndarray,
    *,
    epsilon_fraction: float = 0.004,
    min_points: int = 3,
) -> list[list[float]]:
    """Return the largest mask contour as an editable pixel polygon.

    The polygon is simplified with ``approxPolyDP`` using a small
    perimeter-relative epsilon so it stays faithful to the mask while keeping a
    vertex count a person can drag.
    """
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    if mask_u8.ndim != 2 or not np.any(mask_u8):
        return []
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    epsilon = max(0.5, float(epsilon_fraction) * float(perimeter))
    approx = cv2.approxPolyDP(contour, epsilon, True)
    if len(approx) < int(min_points):
        approx = contour
    return [[float(point[0][0]), float(point[0][1])] for point in approx]


def rasterize_polygon_mask(
    points: Any,
    *,
    width: int,
    height: int,
) -> np.ndarray:
    """Fill a pixel polygon back into a binary mask at the source resolution."""
    width = int(width)
    height = int(height)
    if width <= 0 or height <= 0:
        raise PointingReviewError("Polygon rasterization needs a positive size.")
    mask = np.zeros((height, width), dtype=np.uint8)
    vertices = np.asarray(
        [[float(x), float(y)] for x, y in (points or [])],
        dtype=np.float64,
    )
    if vertices.ndim != 2 or vertices.shape[0] < 3:
        return mask
    cv2.fillPoly(
        mask,
        [np.round(vertices).astype(np.int32).reshape(-1, 1, 2)],
        1,
    )
    return mask


def _load_mask_array(item: Mapping[str, Any]) -> np.ndarray | None:
    artifacts = item.get("artifacts") if isinstance(item.get("artifacts"), Mapping) else {}
    png_path = artifacts.get("segmentation_mask_png") or item.get("mask_png")
    if isinstance(png_path, str) and os.path.isfile(png_path):
        mask = cv2.imread(png_path, cv2.IMREAD_GRAYSCALE)
        if mask is not None and mask.size:
            return (mask > 0).astype(np.uint8)
    h5d_path = artifacts.get("segmentation_mask_h5d") or item.get("mask_h5d")
    if isinstance(h5d_path, str) and os.path.isfile(h5d_path):
        try:
            from core.mask_store import open_mask_array

            with open_mask_array(h5d_path) as opened:
                return (np.asarray(opened) > 0).astype(np.uint8)
        except Exception:
            return None
    return None


def pointing_review_bundle_path(metadata_path: str) -> str:
    base = str(metadata_path)
    if base.endswith("_metadata.json"):
        return base[: -len("_metadata.json")] + "_review_bundle.json"
    return os.path.splitext(base)[0] + "_review_bundle.json"


def build_pointing_review_bundle(result: Mapping[str, Any]) -> tuple[dict, str]:
    """Write the manual-review bundle next to the pointing metadata.

    Returns ``(bundle, bundle_path)``.  The bundle carries everything the
    editor needs without reloading heavy artifacts: the source frame image,
    the requested targets, the returned points, and one editable polygon per
    segmentation mask.
    """
    metadata = result.get("metadata") if isinstance(result.get("metadata"), Mapping) else {}
    metadata_path = str(result.get("metadata_path") or "")
    if not metadata_path:
        raise PointingReviewError("Pointing result has no metadata_path.")
    artifacts = metadata.get("artifacts") if isinstance(metadata.get("artifacts"), Mapping) else {}
    media = metadata.get("media") if isinstance(metadata.get("media"), Mapping) else {}
    image_path = str(artifacts.get("source_image") or result.get("media_path") or "")
    image = cv2.imread(image_path, cv2.IMREAD_COLOR) if image_path else None
    if image is None:
        raise PointingReviewError(f"Could not read the pointing source frame: {image_path}")
    height, width = image.shape[:2]

    points: list[dict[str, Any]] = []
    for item in metadata.get("targets") or []:
        if not isinstance(item, Mapping):
            continue
        label = str(item.get("label") or "").strip()
        if not label:
            continue
        missing = bool(item.get("missing"))
        points.append(
            {
                "label": label,
                "description": item.get("description"),
                "x_px": None if missing else float(item.get("x_px")),
                "y_px": None if missing else float(item.get("y_px")),
                "missing": missing,
            }
        )

    polygons: list[dict[str, Any]] = []
    for item in metadata.get("segmentations") or []:
        if not isinstance(item, Mapping):
            continue
        label = str(item.get("label") or item.get("target") or "").strip()
        if not label:
            continue
        mask = _load_mask_array(item)
        polygon = extract_mask_polygon(mask) if mask is not None else []
        item_artifacts = item.get("artifacts") if isinstance(item.get("artifacts"), Mapping) else {}
        polygons.append(
            {
                "label": label,
                "target": item.get("target"),
                "points": polygon,
                "mask_png": item_artifacts.get("segmentation_mask_png"),
                "mask_h5d": item_artifacts.get("segmentation_mask_h5d"),
                "overlay": item_artifacts.get("segmentation_overlay"),
            }
        )

    bundle = {
        "version": BUNDLE_VERSION,
        "kind": BUNDLE_KIND,
        "image_path": image_path,
        "media_path": result.get("media_path"),
        "frame_index": media.get("frame_index"),
        "metadata_path": metadata_path,
        "image_width": int(width),
        "image_height": int(height),
        "requested_targets": [
            dict(spec)
            for spec in (metadata.get("request") or {}).get("targets") or []
            if isinstance(spec, Mapping)
        ],
        "points": points,
        "polygons": polygons,
        "combined_overlay": artifacts.get("segmentation_overlay"),
    }
    bundle_path = pointing_review_bundle_path(metadata_path)
    _atomic_write_json(Path(bundle_path), bundle)
    return bundle, bundle_path


def load_pointing_review_bundle(bundle_path: str | os.PathLike[str]) -> dict:
    path = Path(str(bundle_path or "")).expanduser()
    if not path.is_file():
        raise PointingReviewError(f"Pointing review bundle not found: {path}")
    try:
        bundle = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PointingReviewError(f"Could not read pointing review bundle {path}: {exc}") from exc
    if not isinstance(bundle, dict) or bundle.get("kind") != BUNDLE_KIND:
        raise PointingReviewError(f"File is not a pointing review bundle: {path}")
    image_path = str(bundle.get("image_path") or "")
    if not image_path or not os.path.isfile(image_path):
        raise PointingReviewError(f"Pointing review source frame is missing: {image_path}")
    return bundle


def build_pointing_review_request(
    bundle: Mapping[str, Any],
    bundle_path: str,
) -> dict:
    """Build the durable ``pointing_review`` pending-action payload."""
    display_name = os.path.basename(str(bundle.get("media_path") or "pointing"))
    return {
        "pointing_review_required": True,
        "mode": "pointing",
        "display_name": display_name,
        "review_bundle_path": str(bundle_path),
        "metadata_path": bundle.get("metadata_path"),
        "media_path": bundle.get("media_path"),
        "frame_index": bundle.get("frame_index"),
        "point_count": len(bundle.get("points") or []),
        "polygon_count": len(bundle.get("polygons") or []),
        "message": (
            "Pointing results are waiting for manual review. Confirm or correct "
            f"the points/masks for {display_name} before they become usable."
        ),
    }


def build_multi_pointing_review_request(
    bundle_items: list[tuple[Mapping[str, Any], str]],
) -> dict:
    """Build one ``pointing_review`` pending action covering many videos.

    ``bundle_items`` is a list of ``(bundle, bundle_path)`` pairs, one per
    video, as returned by :func:`build_pointing_review_bundle`. The single
    review pages between per-video entries in the editor.
    """
    if not bundle_items:
        raise PointingReviewError("Multi-video pointing review needs at least one bundle.")
    entries: list[dict[str, Any]] = []
    for bundle, bundle_path in bundle_items:
        entries.append(
            {
                "display_name": os.path.basename(str(bundle.get("media_path") or "pointing")),
                "review_bundle_path": str(bundle_path),
                "metadata_path": bundle.get("metadata_path"),
                "media_path": bundle.get("media_path"),
                "frame_index": bundle.get("frame_index"),
                "point_count": len(bundle.get("points") or []),
                "polygon_count": len(bundle.get("polygons") or []),
            }
        )
    return {
        "pointing_review_required": True,
        "mode": "pointing",
        "display_name": f"{len(entries)} videos",
        "entries": entries,
        "point_count": sum(int(entry["point_count"]) for entry in entries),
        "polygon_count": sum(int(entry["polygon_count"]) for entry in entries),
        "message": (
            f"Pointing results for {len(entries)} videos are waiting for one "
            "manual review. Confirm or correct the points/masks for each video "
            "(the editor pages between videos) before they become usable."
        ),
    }


def load_pointing_review_dialog_entries(
    review_request: Mapping[str, Any],
) -> list[dict]:
    """Load editor-ready entries for a single- or multi-video pointing review."""
    entries = review_request.get("entries")
    specs = entries if isinstance(entries, list) and entries else [review_request]
    loaded: list[dict] = []
    skipped: list[str] = []
    for spec in specs:
        if not isinstance(spec, Mapping):
            skipped.append("<invalid entry>")
            continue
        try:
            bundle = load_pointing_review_bundle(spec.get("review_bundle_path"))
        except PointingReviewError:
            skipped.append(str(spec.get("display_name") or spec.get("review_bundle_path") or "?"))
            continue
        loaded.append(
            {
                "display_name": (
                    spec.get("display_name")
                    or os.path.basename(str(bundle.get("media_path") or bundle.get("image_path") or ""))
                ),
                "image_path": bundle.get("image_path"),
                "points": bundle.get("points") or [],
                "polygons": bundle.get("polygons") or [],
            }
        )
    if not loaded:
        raise PointingReviewError(
            "No pointing review entry could be loaded"
            + (f" (skipped: {', '.join(skipped[:5])})" if skipped else ".")
        )
    if skipped:
        logger.warning(
            "Skipping %d unloadable pointing review entr%s: %s",
            len(skipped),
            "y" if len(skipped) == 1 else "ies",
            ", ".join(skipped[:10]),
        )
    return loaded


def _load_corrected_payload(corrected: Any) -> dict:
    if isinstance(corrected, Mapping):
        return dict(corrected)
    path = Path(str(corrected or "")).expanduser()
    if not path.is_file():
        raise PointingReviewError(f"Corrected pointing review file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PointingReviewError(f"Could not read corrected pointing review {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise PointingReviewError(f"Corrected pointing review is not a JSON object: {path}")
    return payload


def _update_point_rows(
    items: Any,
    label: str,
    *,
    x_px: float | None,
    y_px: float | None,
    missing: bool,
    width: int,
    height: int,
) -> None:
    if not isinstance(items, list):
        return
    key = _label_key(label)
    for item in items:
        if not isinstance(item, dict):
            continue
        match = _label_key(item.get("matched_requested_label"))
        item_labels = (
            {match}
            if match
            else {
                _label_key(item.get("label")),
                _label_key(item.get("requested_target")),
            }
        )
        if key not in item_labels:
            continue
        if missing or x_px is None or y_px is None:
            item["x_px"] = float("nan")
            item["y_px"] = float("nan")
            item["x_norm_999"] = -1.0
            item["y_norm_999"] = -1.0
            item["missing"] = True
        else:
            item["x_px"] = float(x_px)
            item["y_px"] = float(y_px)
            item["x_norm_999"] = pixel_to_normalized_999(float(x_px), width)
            item["y_norm_999"] = pixel_to_normalized_999(float(y_px), height)
            item["missing"] = False
        item["manually_reviewed"] = True


def _mask_geometry(mask: np.ndarray) -> dict[str, Any]:
    area = int(np.sum(mask > 0))
    geometry: dict[str, Any] = {
        "area_px": area,
        "bbox_xyxy": [None, None, None, None],
        "centroid_px": [None, None],
    }
    if area > 0:
        ys, xs = np.where(mask > 0)
        geometry["bbox_xyxy"] = [
            int(xs.min()),
            int(ys.min()),
            int(xs.max()),
            int(ys.max()),
        ]
        geometry["centroid_px"] = [float(xs.mean()), float(ys.mean())]
    return geometry


@dataclass
class _ReviewUpdate:
    """Keep only the values needed for the session after writing each video's images."""

    metadata_path: Path
    revision: int
    width: int
    height: int
    points: dict[str, tuple[float, float] | None]
    masks: dict[str, dict[str, Any]]


def _image_key(item: Mapping[str, Any]) -> str:
    path = item.get("image_path")
    return os.path.realpath(os.path.expanduser(str(path))) if path else ""


def _ordered_corrections(bundles: list[dict], payload: dict) -> list[dict]:
    """Match editor pages by frame, retaining positional input for older files."""
    pages = payload.get("entries")
    if not isinstance(pages, list) or len(pages) > len(bundles):
        raise PointingReviewError("Invalid entry list for a multi-video pointing review.")
    ordered: list[dict | None] = [None] * len(bundles)
    keys = [_image_key(bundle) for bundle in bundles]
    for position, page in enumerate(pages):
        index = position
        correction = _load_corrected_payload(page) if page is not None else {}
        key = _image_key(correction)
        if key and key != keys[index]:
            if keys.count(key) != 1:
                raise PointingReviewError("Correction does not identify a unique source frame.")
            index = keys.index(key)
        if ordered[index] is not None:
            raise PointingReviewError("Two corrections refer to the same source frame.")
        ordered[index] = correction
    return [correction or {} for correction in ordered]


def _labeled_rows(rows: list[dict]) -> dict[str, dict]:
    return {str(row["label"]): row for row in rows if isinstance(row, dict) and row.get("label")}


def _review_points(
    bundle: dict, correction: dict, metadata: dict, source: np.ndarray, stack: ExitStack
) -> dict[str, tuple[float, float] | None]:
    height, width = source.shape[:2]
    edits = _labeled_rows(correction.get("points") or [])
    points = {}
    # A dialog can use a union of all videos' labels. Only this frame's labels apply.
    for label, original in _labeled_rows(bundle.get("points") or []).items():
        item = edits.get(label, original)
        missing = bool(item.get("missing")) or item.get("x_px") is None
        x_px = None if missing else float(item["x_px"])
        y_px = None if missing else float(item["y_px"])
        points[label] = None if missing else (x_px, y_px)
        for key in ("targets", "returned_points"):
            _update_point_rows(
                metadata.get(key), label, x_px=x_px, y_px=y_px, missing=missing, width=width, height=height
            )

    overlay_path = (metadata.get("artifacts") or {}).get("points_overlay")
    if points and overlay_path:
        slots = point_overlay_slots(metadata.get("targets") or [], metadata.get("returned_points") or [])
        write_review_image(
            stack.enter_context(atomic_output_path(overlay_path)), draw_points_overlay(source, slots)
        )
    return points


def _review_mask(original: dict, edited: dict, width: int, height: int) -> np.ndarray | None:
    polygon = edited.get("points") or []
    # A simplified exterior cannot encode holes or disconnected regions.
    if polygon == (original.get("points") or []):
        mask = _load_mask_array(original)
        if mask is not None:
            if mask.shape != (height, width):
                raise PointingReviewError("Saved mask dimensions differ from the source image.")
            return mask
    if len(polygon) < 3:
        return None
    return rasterize_polygon_mask(polygon, width=width, height=height)


def _review_masks(
    bundle: dict, correction: dict, metadata: dict, source: np.ndarray, revision: int, stack: ExitStack
) -> dict[str, dict[str, Any]]:
    height, width = source.shape[:2]
    edits = _labeled_rows(correction.get("polygons") or [])
    masks = {}
    combined = []
    segments = list(metadata.get("segmentations") or [])
    if isinstance(metadata.get("segmentation"), dict):
        segments.append(metadata["segmentation"])
    for label, original in _labeled_rows(bundle.get("polygons") or []).items():
        item = edits.get(label, original)
        mask = _review_mask(original, item, width, height)
        if mask is None:
            continue

        geometry = _mask_geometry(mask)
        masks[label] = geometry
        combined.append({"mask": mask})
        panel = False
        for seg in segments:
            if isinstance(seg, dict) and _label_key(seg.get("label") or seg.get("target")) == _label_key(
                label
            ):
                seg.update(geometry, manually_reviewed=True, manual_review_revision=revision)
                if (seg.get("artifacts") or {}).get("segmentation_overlay_layout") == MASK_QA_LAYOUT:
                    panel = True

        mask_png = original.get("mask_png") or item.get("mask_png")
        mask_h5d = original.get("mask_h5d") or item.get("mask_h5d")
        overlay_path = original.get("overlay") or item.get("overlay")
        if mask_png:
            write_review_image(stack.enter_context(atomic_output_path(mask_png)), mask * 255)
        if mask_h5d:
            save_mask_h5d(
                stack.enter_context(atomic_output_path(mask_h5d)),
                masks=mask,
                attrs={"manually_reviewed": True, "manual_review_revision": revision},
            )
        if overlay_path:
            overlay = draw_mask_overlay(source, mask, MASK_PALETTE_BGR[0])
            if panel:
                overlay = mask_qa_panel(source, mask, overlay)
            write_review_image(stack.enter_context(atomic_output_path(overlay_path)), overlay)

    combined_path = bundle.get("combined_overlay")
    if combined and combined_path:
        write_review_image(
            stack.enter_context(atomic_output_path(combined_path)), draw_multi_mask_overlay(source, combined)
        )
    return masks


def _stage_review(bundle: dict, correction: dict, stack: ExitStack) -> _ReviewUpdate:
    if correction.get("image_path") and _image_key(correction) != _image_key(bundle):
        raise PointingReviewError("Correction is for a different source frame.")
    source = cv2.imread(bundle["image_path"], cv2.IMREAD_COLOR)
    if source is None:
        raise PointingReviewError(f"Could not decode pointing source frame: {bundle['image_path']}")
    height, width = source.shape[:2]
    for entry in (bundle, correction):
        if (
            int(entry.get("image_width") or width) != width
            or int(entry.get("image_height") or height) != height
        ):
            raise PointingReviewError("Pointing review dimensions differ from the source frame.")

    path = Path(bundle.get("metadata_path") or "")
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PointingReviewError(f"Could not load pointing metadata: {path}") from exc
    if not isinstance(metadata, dict) or not metadata:
        raise PointingReviewError(f"Invalid pointing metadata: {path}")

    previous = metadata.get("manual_review")
    revision = int(previous.get("revision") or 0) + 1 if isinstance(previous, dict) else 1
    points = _review_points(bundle, correction, metadata, source, stack)
    masks = _review_masks(bundle, correction, metadata, source, revision, stack)
    metadata["manual_review"] = {
        "reviewed": True,
        "method": "manual_review",
        "revision": revision,
        "timestamp": datetime.now().isoformat(),
        "point_labels": list(points),
        "mask_labels": list(masks),
    }
    metadata["manually_reviewed"] = True
    _atomic_write_json(stack.enter_context(atomic_output_path(path)), metadata)
    return _ReviewUpdate(path, revision, width, height, points, masks)


def apply_pointing_review_approval(
    analysis_data: dict,
    review_request: Mapping[str, Any],
    corrected: Any = None,
) -> dict[str, Any]:
    """Apply an approved review, or accept the original observations if no edits are supplied.

    Stage all frames before publishing files or promoting geometry, so a missing
    frame or failed encoder cannot commit an earlier page of the same review.
    """
    entries = (review_request or {}).get("entries")
    multi = isinstance(entries, list) and bool(entries)
    requests = entries if multi else [review_request]
    if not all(isinstance(item, Mapping) for item in requests):
        raise PointingReviewError("Invalid entry in pointing review.")
    bundles = [load_pointing_review_bundle(entry.get("review_bundle_path")) for entry in requests]
    payload = _load_corrected_payload(corrected) if corrected is not None else {}
    if multi:
        corrections = (
            _ordered_corrections(bundles, payload) if corrected is not None else [{} for _ in bundles]
        )
    else:
        corrections = [payload]
    with ExitStack() as stack:
        updates = [
            _stage_review(bundle, correction, stack)
            for bundle, correction in zip(bundles, corrections, strict=True)
        ]
    if multi:
        return _apply_pointing_review_entries(analysis_data, entries, updates)
    return _finish_review(analysis_data, updates[0])


def _matches_metadata(stored: dict, path: Path) -> bool:
    source = stored.get("metadata_path")
    return not source or os.path.realpath(source) == os.path.realpath(path)


def _finish_review(analysis_data: dict, update: _ReviewUpdate) -> dict[str, Any]:
    context = state_store.memory(analysis_data)
    metadata_path = update.metadata_path
    revision = update.revision
    updated_point_labels = list(update.points)
    updated_mask_labels = list(update.masks)
    points_store = context.get("pointing_points")
    points_store = dict(points_store) if isinstance(points_store, dict) else {}
    masks_store = context.get("pointing_masks")
    masks_store = dict(masks_store) if isinstance(masks_store, dict) else {}
    for label, pair in update.points.items():
        stored = points_store.get(label)
        if not isinstance(stored, dict) or not _matches_metadata(stored, metadata_path):
            continue
        updated = dict(stored)
        if pair is None:
            updated.update(x_px=None, y_px=None, xy_px=None, xy=None, missing=True)
            updated.pop("x_norm_999", None)
            updated.pop("y_norm_999", None)
        else:
            x_px, y_px = pair
            updated.update(
                x_px=x_px,
                y_px=y_px,
                xy_px=list(pair),
                xy=list(pair),
                x_norm_999=pixel_to_normalized_999(x_px, update.width),
                y_norm_999=pixel_to_normalized_999(y_px, update.height),
                missing=False,
            )
        points_store[label] = updated

    for label, geometry in update.masks.items():
        for key, stored in list(masks_store.items()):
            if not isinstance(stored, dict) or not _matches_metadata(stored, metadata_path):
                continue
            if _label_key(label) in {_label_key(key), _label_key(stored.get("label"))}:
                masks_store[key] = {**stored, **geometry}

    gate = context.get("pointing_visual_qa")
    if not isinstance(gate, dict):
        gate = {
            "status": "pending",
            "kind": "both" if updated_mask_labels else "points",
            "metadata_path": str(metadata_path),
            "targets": updated_point_labels,
            "segmentation_targets": updated_mask_labels,
            "mask_records": [],
        }
    gate = dict(gate)
    gate_kind = str(gate.get("kind") or "")

    context["pointing_points"] = points_store
    context["pointing_masks"] = masks_store
    disposition: dict[str, Any] = {}
    if gate_kind in {"masks", "both"} or updated_mask_labels:
        disposition = _finalize_masks(context, gate, "PASS")
        gate.update(disposition.get("gate_updates") or {})
    if gate_kind in {"points", "both", ""} or updated_point_labels:
        point_disposition = _finalize_points(context, gate, "PASS")
        gate.update(
            {
                key: value
                for key, value in (point_disposition.get("gate_updates") or {}).items()
                if key
                in {
                    "point_qa_status",
                    "retained_point_labels",
                    "limited_point_labels",
                    "blocked_point_labels",
                }
            }
        )
        disposition = disposition or point_disposition

    gate.update(
        {
            "status": "reviewed",
            "verdict": "PASS",
            "usable": True,
            "method": "manual_review",
            "image_paths": [],
            "remaining_image_paths": [],
            "manual_review": {
                "revision": revision,
                "point_labels": updated_point_labels,
                "mask_labels": updated_mask_labels,
            },
        }
    )
    context["pointing_visual_qa"] = gate

    promoted_geometries = promote_reviewed_pointing_metadata(
        analysis_data,
        metadata_path,
    )

    return {
        "points_updated": len(updated_point_labels),
        "masks_updated": len(updated_mask_labels),
        "point_labels": updated_point_labels,
        "mask_labels": updated_mask_labels,
        "revision": revision,
        "disposition": disposition,
        "accepted_geometry_ids": [str(item.get("id")) for item in promoted_geometries if item.get("id")],
    }


def _apply_pointing_review_entries(
    analysis_data: dict,
    entries: list[Mapping[str, Any]],
    updates: list[_ReviewUpdate],
) -> dict[str, Any]:
    context = state_store.memory(analysis_data)
    entry_summaries: list[dict[str, Any]] = []
    point_labels: list[str] = []
    mask_labels: list[str] = []
    metadata_paths: list[str] = []
    revision = max(update.revision for update in updates)
    total_points = 0
    total_masks = 0
    accepted_geometry_ids: list[str] = []
    for entry, update in zip(entries, updates, strict=True):
        context.pop("pointing_visual_qa", None)
        summary = _finish_review(analysis_data, update)
        total_points += int(summary.get("points_updated") or 0)
        total_masks += int(summary.get("masks_updated") or 0)
        for geometry_id in summary.get("accepted_geometry_ids") or []:
            if geometry_id not in accepted_geometry_ids:
                accepted_geometry_ids.append(str(geometry_id))
        for label in summary.get("point_labels") or []:
            if label not in point_labels:
                point_labels.append(label)
        for label in summary.get("mask_labels") or []:
            if label not in mask_labels:
                mask_labels.append(label)
        metadata_path = str(update.metadata_path)
        metadata_paths.append(metadata_path)
        entry_summaries.append(
            {
                "display_name": entry.get("display_name"),
                "metadata_path": metadata_path,
                "points_updated": summary.get("points_updated"),
                "masks_updated": summary.get("masks_updated"),
                "accepted_geometry_ids": summary.get("accepted_geometry_ids") or [],
            }
        )

    gate = context.get("pointing_visual_qa")
    gate = dict(gate) if isinstance(gate, dict) else {}
    gate.update(
        {
            "status": "reviewed",
            "verdict": "PASS",
            "usable": True,
            "method": "manual_review",
            "kind": "both" if mask_labels else "points",
            "image_paths": [],
            "remaining_image_paths": [],
            "metadata_paths": metadata_paths,
            "targets": point_labels,
            "segmentation_targets": mask_labels,
            "manual_review": {
                "revision": revision,
                "point_labels": point_labels,
                "mask_labels": mask_labels,
                "entries": entry_summaries,
            },
        }
    )
    context["pointing_visual_qa"] = gate

    return {
        "points_updated": total_points,
        "masks_updated": total_masks,
        "point_labels": point_labels,
        "mask_labels": mask_labels,
        "revision": revision,
        "entries": entry_summaries,
        "disposition": {},
        "accepted_geometry_ids": accepted_geometry_ids,
    }


__all__ = [
    "BUNDLE_KIND",
    "BUNDLE_VERSION",
    "REVIEWED_POINTING_ROLE",
    "PointingReviewError",
    "apply_pointing_review_approval",
    "build_multi_pointing_review_request",
    "build_pointing_review_bundle",
    "build_pointing_review_request",
    "extract_mask_polygon",
    "load_pointing_review_bundle",
    "load_pointing_review_dialog_entries",
    "pointing_review_bundle_path",
    "rasterize_polygon_mask",
]
