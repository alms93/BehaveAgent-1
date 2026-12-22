"""Resolve visual targets to points or masks and retain their source frame in experiment memory."""

from __future__ import annotations

import math
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.experiment_data import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, resolve_video_reference
from core.file_store import atomic_write_json
from core.mask_store import save_mask_h5d
from core.media_review import write_review_image
from core.state_utils import compact_pointing_mask_for_state, compact_pointing_point_for_state
from core.video_io import video_capture
from neurosam.checkpoint import checkpoint_path
from tools.interactive.grounding_common import normalize_feature_name as normalize_feature_name
from tools.interactive.grounding_common import (
    pixel_to_normalized_999 as _pixel_to_normalized_999,
)
from tools.interactive.grounding_common import sanitize_pointing_label as _sanitize_label
from tools.interactive.grounding_tool import GroundingTracking
from tools.interactive.overlay_style import MASK_PALETTE_BGR as MASK_PALETTE_BGR
from tools.interactive.overlay_style import MASK_QA_LAYOUT, mask_qa_panel, point_overlay_style
from tools.interactive.overlay_style import POINT_QA_PALETTE_RGB as POINT_QA_PALETTE_RGB
from tools.interactive.overlay_style import draw_mask_overlay as _draw_mask_overlay
from tools.interactive.overlay_style import draw_multi_mask_overlay as _draw_multi_mask_overlay
from tools.interactive.overlay_style import draw_points_overlay as _draw_points_overlay
from tools.interactive.overlay_style import point_overlay_slots as _point_overlay_slots
from tools.interactive.video_segment_tool import VideoSegmenter

_POINTING_LABEL_STOPWORDS = {"a", "an", "the"}
_POINTING_DIRECTION_ALIASES = {
    "upper": "top",
    "lower": "bottom",
    "middle": "center",
    "centre": "center",
}


def _pointing_label_tokens(text: Any) -> tuple[str, ...]:
    cleaned = re.sub(r"[^a-z0-9]+", " ", str(text or "").strip().lower())
    return tuple(token for token in cleaned.split() if token not in _POINTING_LABEL_STOPWORDS)


def _pointing_direction_signature(text: Any) -> tuple[str, ...]:
    tokens = {_POINTING_DIRECTION_ALIASES.get(token, token) for token in _pointing_label_tokens(text)}
    vertical = "top" if "top" in tokens else "bottom" if "bottom" in tokens else None
    horizontal = "left" if "left" in tokens else "right" if "right" in tokens else None
    if vertical and horizontal:
        return (vertical, horizontal)
    if "center" in tokens:
        return ("center",)
    return ()


def _same_pointing_media_frame(item: dict[str, Any], summary: dict[str, Any]) -> bool:
    media_path = summary.get("media_path")
    item_media_path = item.get("media_path")
    if not media_path or not item_media_path:
        return False
    if os.path.abspath(str(media_path)) != os.path.abspath(str(item_media_path)):
        return False
    media = summary.get("media") if isinstance(summary.get("media"), dict) else {}
    new_frame = media.get("frame_index")
    old_frame = item.get("frame_index")
    if new_frame is None or old_frame is None:
        return True
    try:
        return int(new_frame) == int(old_frame)
    except Exception:
        return str(new_frame) == str(old_frame)


def _should_supersede_pointing_point(
    old_label: str,
    old_item: dict[str, Any],
    new_label: str,
    summary: dict[str, Any],
) -> bool:
    if old_label == new_label:
        return False
    if not _same_pointing_media_frame(old_item, summary):
        return False
    old_signature = _pointing_direction_signature(old_label)
    new_signature = _pointing_direction_signature(new_label)
    return bool(old_signature and old_signature == new_signature)


def _archive_superseded_point(
    superseded_points: dict[str, Any],
    label: str,
    item: dict[str, Any],
    *,
    new_label: str,
    metadata_path: Any,
    reason: str,
) -> None:
    archived = dict(item)
    archived["label"] = archived.get("label") or label
    archived["active"] = False
    archived["superseded_by"] = new_label
    archived["superseded_by_metadata_path"] = metadata_path
    archived["superseded_reason"] = reason
    archived["superseded_at"] = datetime.now().isoformat()
    superseded_points[label] = archived


def _pointing_label_match(requested: Any, returned: Any) -> dict[str, Any] | None:
    requested_label = _sanitize_label(str(requested or ""))
    returned_label = _sanitize_label(str(returned or ""))
    if requested_label == returned_label:
        return {"method": "exact", "score": 1.0}

    requested_tokens = _pointing_label_tokens(requested_label)
    returned_tokens = _pointing_label_tokens(returned_label)
    if requested_tokens and requested_tokens == returned_tokens:
        return {"method": "token_exact", "score": 0.98}

    if requested_tokens and returned_tokens:
        requested_set = set(requested_tokens)
        returned_set = set(returned_tokens)
        overlap = len(requested_set & returned_set) / max(len(requested_set), len(returned_set))
        if overlap >= 0.86:
            return {"method": "token_overlap", "score": round(float(overlap), 3)}

    ratio = SequenceMatcher(None, requested_label, returned_label).ratio()
    if ratio >= 0.92:
        return {"method": "string_similarity", "score": round(float(ratio), 3)}
    return None


def _select_pointing_label_match(
    requested: Any,
    frame_points: list[tuple[Any, Any]],
    used_indices: set[int],
) -> tuple[int, Any, Any, dict[str, Any]] | None:
    candidates: list[tuple[float, int, Any, Any, dict[str, Any]]] = []
    for idx, (label, point) in enumerate(frame_points):
        if idx in used_indices:
            continue
        match = _pointing_label_match(requested, label)
        if not match:
            continue
        candidates.append((float(match["score"]), idx, label, point, match))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    if len(candidates) > 1 and candidates[0][0] < 0.999 and candidates[0][0] - candidates[1][0] < 0.1:
        return None
    _, idx, label, point, match = candidates[0]
    return idx, label, point, match


def _normalize_target_list(*values: Any) -> list[str]:
    """Normalize target strings/lists while preserving explicit multi-target intent."""
    out: list[str] = []

    def _add_one(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, (list, tuple)):
            for sub in item:
                _add_one(sub)
            return
        text = " ".join(str(item or "").strip().split())
        if not text:
            return
        pieces = re.split(r"\s*(?:;|\n)\s*", text)
        if len(pieces) == 1 and "," in text:
            pieces = [p.strip() for p in text.split(",")]
        if len(pieces) == 1 and re.search(r"\s+(?:and|&)\s+", text, flags=re.IGNORECASE):
            maybe = re.split(r"\s+(?:and|&)\s+", text, flags=re.IGNORECASE)
            if len(maybe) > 1 and all(len(p.strip().split()) >= 2 for p in maybe):
                pieces = maybe
        for piece in pieces:
            clean = " ".join(str(piece or "").strip().split())
            if clean:
                out.append(clean)

    for value in values:
        _add_one(value)

    deduped: list[str] = []
    seen: set[str] = set()
    for item in out:
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _normalize_target_specs(*values: Any) -> list[dict[str, str]]:
    """Normalize legacy strings or ``{name, description}`` target requests."""
    specs: list[dict[str, str]] = []

    def add(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                add(item)
            return
        if isinstance(value, dict):
            raw_name = value.get("name") or value.get("id") or value.get("label")
            raw_description = (
                value.get("description") or value.get("phrase") or value.get("target") or raw_name
            )
            name = _sanitize_label(str(raw_name or raw_description or ""))
            description = _normalize_visual_description(raw_description)
            if description:
                specs.append({"name": name, "description": description})
            return
        for description in _normalize_target_list(value):
            specs.append(
                {
                    "name": _sanitize_label(description),
                    "description": _normalize_visual_description(description),
                }
            )

    for value in values:
        add(value)

    deduped: list[dict[str, str]] = []
    seen: set[str] = set()
    for spec in specs:
        if spec["name"] in seen:
            continue
        seen.add(spec["name"])
        deduped.append(spec)
    return deduped


_ROLE_ONLY_TARGET_KEYS = {
    "baseline",
    "control",
    "distractor",
    "familiar",
    "novel",
    "reference",
    "sample",
    "target",
    "test",
}

_GENERIC_VISUAL_TARGET_RE = re.compile(
    r"^(?:the\s+)?(?:upper\s+|lower\s+|top\s+|bottom\s+)?"
    r"(?:left|right|center|central|middle)\s+"
    r"(?:object|item|fixture|region|roi|port|thing)$",
    flags=re.IGNORECASE,
)


def _normalize_visual_description(value: Any) -> str:
    """Make underspecified spatial targets stable across grounding stages.

    The orchestrator still owns the scientific ID.  This normalizer only turns
    a generic phrase such as ``left object`` into an explicit visual-location
    instruction; it never invents color, shape, or material properties.
    """
    description = " ".join(str(value or "").strip().split())
    if not description or not _GENERIC_VISUAL_TARGET_RE.fullmatch(description):
        return description
    return (
        f"{description}; the complete physical target at that location, kept "
        "consistent using its visible color, shape, texture, and nearby "
        "apparatus landmarks"
    )


def _validated_segmentation_specs(
    segmentation_specs: list[dict[str, str]],
    target_specs: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Reject semantic roles unless a same-ID literal point target defines them."""
    point_by_name = {
        str(spec.get("name") or ""): spec
        for spec in target_specs
        if isinstance(spec, dict) and spec.get("name")
    }
    validated: list[dict[str, str]] = []
    for spec in segmentation_specs:
        current = dict(spec)
        description_key = _sanitize_label(current.get("description") or "")
        if description_key in _ROLE_ONLY_TARGET_KEYS:
            matching_point = point_by_name.get(str(current.get("name") or ""))
            matching_description = (
                str(matching_point.get("description") or "").strip()
                if isinstance(matching_point, dict)
                else ""
            )
            if matching_description and _sanitize_label(matching_description) not in _ROLE_ONLY_TARGET_KEYS:
                current["description"] = matching_description
            else:
                raise RuntimeError(
                    f"Segmentation target `{current.get('description')}` is an "
                    "experimental role, not a visible description. Supply "
                    "`{name, description}` with a literal location/appearance "
                    "description for the physical target."
                )
        validated.append(current)
    return validated


def summarize_pointing_result_for_state(result: dict[str, Any]) -> dict[str, Any]:
    """Build a lightweight, REPL-friendly pointing summary with explicit mask paths."""
    result = result or {}
    metadata = result.get("metadata") or {}
    artifacts = metadata.get("artifacts") or {}
    media = metadata.get("media") or {}
    segment_artifacts = artifacts.get("segmentations") or []

    points: list[dict[str, Any]] = []
    for item in metadata.get("targets") or []:
        if not isinstance(item, dict):
            continue
        points.append(
            {
                "label": item.get("label"),
                "description": item.get("description"),
                "x_px": item.get("x_px"),
                "y_px": item.get("y_px"),
                "x_norm_999": item.get("x_norm_999"),
                "y_norm_999": item.get("y_norm_999"),
                "missing": bool(item.get("missing")),
                "source": item.get("source"),
                "requested_target": item.get("requested_target"),
                "returned_label": item.get("returned_label"),
                "label_match": item.get("label_match"),
            }
        )
    for item in metadata.get("returned_points") or []:
        if not isinstance(item, dict) or item.get("matched_requested_label"):
            continue
        points.append(
            {
                "label": item.get("label"),
                "description": item.get("description"),
                "x_px": item.get("x_px"),
                "y_px": item.get("y_px"),
                "x_norm_999": item.get("x_norm_999"),
                "y_norm_999": item.get("y_norm_999"),
                "missing": bool(item.get("missing")),
                "source": item.get("source"),
                "requested_target": item.get("requested_target"),
                "returned_label": item.get("returned_label"),
                "label_match": item.get("label_match"),
                "matched_requested_label": item.get("matched_requested_label"),
            }
        )

    segmentations: list[dict[str, Any]] = []
    raw_segmentations = metadata.get("segmentations") or []
    if not raw_segmentations and metadata.get("segmentation"):
        raw_segmentations = [metadata.get("segmentation")]
    for idx, item in enumerate(raw_segmentations):
        if not isinstance(item, dict):
            continue
        item_artifacts = item.get("artifacts") or {}
        if not item_artifacts and idx < len(segment_artifacts) and isinstance(segment_artifacts[idx], dict):
            item_artifacts = segment_artifacts[idx]
        target = item.get("target") or item.get("label") or f"segmentation_{idx + 1}"
        label = item.get("label") or _sanitize_label(target)
        segmentations.append(
            {
                "target": target,
                "label": label,
                "area_px": item.get("area_px"),
                "bbox_xyxy": item.get("bbox_xyxy"),
                "centroid_px": item.get("centroid_px"),
                "iou": item.get("iou"),
                "mask_h5d": item_artifacts.get("segmentation_mask_h5d"),
                "mask_png": item_artifacts.get("segmentation_mask_png"),
                "overlay": item_artifacts.get("segmentation_overlay"),
                "seed_points": item.get("seed_points") or [],
                "negative_points": item.get("negative_points") or [],
                "quality_warning": item.get("quality_warning"),
                "sam_selection": item.get("sam_selection") or {},
            }
        )

    return {
        "media_path": result.get("media_path"),
        "metadata_path": result.get("metadata_path"),
        "request": metadata.get("request") or {},
        "media": media,
        "points": points,
        "returned_points": metadata.get("returned_points") or [],
        "segmentations": segmentations,
        "artifacts": {
            "source_image": artifacts.get("source_image"),
            "points_overlay": artifacts.get("points_overlay"),
            "segmentation_prompt_overlay": artifacts.get("segmentation_prompt_overlay"),
            "segmentation_overlay": artifacts.get("segmentation_overlay"),
            "metadata": result.get("metadata_path"),
        },
    }


def merge_pointing_summary_store(
    existing: dict[str, Any] | None,
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Merge a pointing summary into canonical current-session state."""
    store = existing if isinstance(existing, dict) else {}

    pointing_masks = store.get("pointing_masks")
    if not isinstance(pointing_masks, dict):
        pointing_masks = {}
    else:
        pointing_masks = dict(pointing_masks)
    pointing_points = store.get("pointing_points")
    if not isinstance(pointing_points, dict):
        pointing_points = {}
    else:
        pointing_points = dict(pointing_points)
    superseded_points = store.get("pointing_points_superseded")
    if not isinstance(superseded_points, dict):
        superseded_points = {}
    else:
        superseded_points = dict(superseded_points)

    explicit_supersedes = {
        _sanitize_label(label)
        for label in (summary.get("supersedes_labels") or [])
        if str(label or "").strip()
    }
    for item in summary.get("points") or []:
        if not isinstance(item, dict):
            continue
        label = _sanitize_label(item.get("label") or "")
        compact_item = compact_pointing_point_for_state(
            {
                **item,
                "qa_status": item.get("qa_status") or "PENDING",
                "usable": bool(item.get("usable", False)),
            },
            metadata_path=summary.get("metadata_path"),
            media_path=summary.get("media_path"),
            frame_index=(summary.get("media") or {}).get("frame_index")
            if isinstance(summary.get("media"), dict)
            else None,
        )
        if label and compact_item:
            item_supersedes = {
                _sanitize_label(old_label)
                for old_label in (item.get("supersedes_labels") or [])
                if str(old_label or "").strip()
            }
            labels_to_supersede = set(explicit_supersedes | item_supersedes)
            for old_label, old_item in list(pointing_points.items()):
                if not isinstance(old_item, dict):
                    continue
                if old_label in labels_to_supersede:
                    _archive_superseded_point(
                        superseded_points,
                        old_label,
                        old_item,
                        new_label=label,
                        metadata_path=summary.get("metadata_path"),
                        reason="explicit_replacement",
                    )
                    pointing_points.pop(old_label, None)
                    continue
                if _should_supersede_pointing_point(old_label, old_item, label, summary):
                    _archive_superseded_point(
                        superseded_points,
                        old_label,
                        old_item,
                        new_label=label,
                        metadata_path=summary.get("metadata_path"),
                        reason="same_frame_direction_correction",
                    )
                    pointing_points.pop(old_label, None)
            pointing_points[label] = compact_item
    for item in summary.get("segmentations") or []:
        if not isinstance(item, dict):
            continue
        label = _sanitize_label(item.get("label") or item.get("target") or "")
        target_label = _sanitize_label(item.get("target") or label)
        compact_item = compact_pointing_mask_for_state(
            {
                **item,
                "qa_status": item.get("qa_status") or "PENDING",
                "usable": bool(item.get("usable", False)),
            },
            metadata_path=summary.get("metadata_path"),
            media_path=summary.get("media_path"),
            frame_index=(summary.get("media") or {}).get("frame_index")
            if isinstance(summary.get("media"), dict)
            else None,
        )
        if label and compact_item:
            pointing_masks[label] = compact_item
        if target_label and compact_item:
            pointing_masks[target_label] = compact_item

    pointing_results = {
        "metadata_path": summary.get("metadata_path"),
        "latest_metadata_path": summary.get("metadata_path"),
        "latest_media_path": summary.get("media_path"),
        "latest_frame_index": (summary.get("media") or {}).get("frame_index")
        if isinstance(summary.get("media"), dict)
        else None,
        "point_count": len(pointing_points),
        "mask_count": len(pointing_masks),
        "superseded_point_count": len(superseded_points),
        "history_stored_in_metadata_files": True,
    }
    return {
        "pointing_results": pointing_results,
        "pointing_points": pointing_points,
        "pointing_points_superseded": superseded_points,
        "pointing_masks": pointing_masks,
    }


def _segmentation_points_for_overlay(
    segmentation_target: str,
    segmentation: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if not segmentation:
        return []
    items: list[dict[str, Any]] = []
    base_label = _sanitize_label(segmentation_target or "segmentation")
    for idx, point in enumerate(segmentation.get("seed_points") or []):
        if point is None or len(point) != 2:
            continue
        items.append(
            {
                "label": f"{base_label}_seed_{idx + 1}",
                "description": segmentation_target,
                "x_px": float(point[0]),
                "y_px": float(point[1]),
                "missing": False,
            }
        )
    negative_points = segmentation.get("negative_points") or []
    if not negative_points and segmentation.get("negative_point") is not None:
        negative_points = [segmentation.get("negative_point")]
    for idx, neg_point in enumerate(negative_points):
        if neg_point is None or len(neg_point) != 2:
            continue
        items.append(
            {
                "label": f"{base_label}_negative_{idx + 1}",
                "description": segmentation_target,
                "x_px": float(neg_point[0]),
                "y_px": float(neg_point[1]),
                "missing": False,
            }
        )
    return items


def _point_hits_mask(mask: np.ndarray, point: list[int] | tuple[int, int], radius: int = 2) -> bool:
    if point is None or len(point) != 2:
        return False
    arr = np.asarray(mask) > 0
    if arr.ndim != 2 or arr.size == 0:
        return False
    h, w = arr.shape
    x = int(round(float(point[0])))
    y = int(round(float(point[1])))
    if x < 0 or y < 0 or x >= w or y >= h:
        return False
    x1 = max(0, x - radius)
    x2 = min(w, x + radius + 1)
    y1 = max(0, y - radius)
    y2 = min(h, y + radius + 1)
    return bool(np.any(arr[y1:y2, x1:x2]))


def _hit_fraction(mask: np.ndarray, points: list[list[int]] | None) -> float:
    valid = [pt for pt in (points or []) if pt is not None and len(pt) == 2]
    if not valid:
        return 0.0
    hits = sum(1 for pt in valid if _point_hits_mask(mask, pt))
    return float(hits) / float(len(valid))


def _component_mask_containing_points(
    mask: np.ndarray, positive_points: list[list[int]] | None
) -> np.ndarray:
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    if mask_u8.ndim != 2 or not np.any(mask_u8):
        return mask_u8
    if not positive_points:
        return mask_u8

    num_labels, labels = cv2.connectedComponents(mask_u8, connectivity=8)
    if num_labels <= 2:
        return mask_u8

    keep_labels: set[int] = set()
    h, w = labels.shape
    for pt in positive_points:
        if pt is None or len(pt) != 2:
            continue
        x = int(round(float(pt[0])))
        y = int(round(float(pt[1])))
        if x < 0 or y < 0 or x >= w or y >= h:
            continue
        x1 = max(0, x - 2)
        x2 = min(w, x + 3)
        y1 = max(0, y - 2)
        y2 = min(h, y + 3)
        nearby = labels[y1:y2, x1:x2]
        values, counts = np.unique(nearby[nearby > 0], return_counts=True)
        if len(values):
            keep_labels.add(int(values[int(np.argmax(counts))]))

    if not keep_labels:
        return mask_u8
    return np.isin(labels, list(keep_labels)).astype(np.uint8)


def _bbox_area_fraction(mask: np.ndarray) -> float:
    arr = np.asarray(mask) > 0
    if arr.ndim != 2 or not np.any(arr):
        return 0.0
    h, w = arr.shape
    ys, xs = np.where(arr)
    bbox_area = float((int(xs.max()) - int(xs.min()) + 1) * (int(ys.max()) - int(ys.min()) + 1))
    return bbox_area / float(max(1, h * w))


def _score_mask_candidate(
    mask: np.ndarray,
    iou: float | None,
    positive_points: list[list[int]],
    negative_points: list[list[int]] | None,
) -> tuple[float, dict[str, Any], np.ndarray]:
    cleaned = _component_mask_containing_points(mask, positive_points)
    h, w = cleaned.shape[:2]
    area_px = int(np.sum(cleaned > 0))
    area_fraction = float(area_px) / float(max(1, h * w))
    positive_hit_fraction = _hit_fraction(cleaned, positive_points)
    negative_hit_fraction = _hit_fraction(cleaned, negative_points)
    bbox_fraction = _bbox_area_fraction(cleaned)
    score = (
        10.0 * positive_hit_fraction
        - 8.0 * negative_hit_fraction
        + 0.25 * float(iou or 0.0)
        - 0.5 * area_fraction
        - 0.25 * bbox_fraction
    )
    if positive_hit_fraction <= 0.0:
        score -= 10.0
    if area_fraction > 0.35:
        score -= 4.0 * (area_fraction - 0.35)
    if bbox_fraction > 0.55:
        score -= 2.0 * (bbox_fraction - 0.55)
    stats = {
        "score": float(score),
        "iou": float(iou) if iou is not None else None,
        "area_px": area_px,
        "area_fraction": area_fraction,
        "bbox_area_fraction": bbox_fraction,
        "positive_hit_fraction": positive_hit_fraction,
        "negative_hit_fraction": negative_hit_fraction,
    }
    return float(score), stats, cleaned


def _sam_mask_candidates(
    predictor: Any,
    positive_points: list[list[int]],
    negative_points: list[list[int]] | None,
) -> list[dict[str, Any]]:
    point_coords = list(positive_points or [])
    point_labels = [1] * len(point_coords)
    for neg_point in negative_points or []:
        if neg_point is None or len(neg_point) != 2:
            continue
        point_coords.append(neg_point)
        point_labels.append(0)

    candidate_items: list[dict[str, Any]] = []
    prompt_coords = np.asarray(point_coords, dtype=np.float32)
    prompt_labels = np.asarray(point_labels, dtype=np.int32)
    for mode_name, multimask in (("multimask", True), ("singlemask", False)):
        masks, ious, _ = predictor.predict(
            point_coords=prompt_coords,
            point_labels=prompt_labels,
            multimask_output=multimask,
            normalize_coords=True,
        )
        if masks is None or len(masks) == 0:
            continue
        for cand_idx, cand_mask in enumerate(masks):
            iou = float(ious[cand_idx]) if len(ious) > cand_idx else None
            score, stats, cleaned_mask = _score_mask_candidate(
                np.asarray(cand_mask > 0, dtype=np.uint8),
                iou,
                positive_points,
                negative_points,
            )
            candidate_items.append(
                {
                    "source": mode_name,
                    "candidate_index": int(cand_idx),
                    "mask": cleaned_mask,
                    "score": score,
                    "stats": stats,
                }
            )
    return candidate_items


def _selected_sam_candidate_metadata(
    candidate_items: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    best = max(candidate_items, key=lambda item: float(item["score"]))
    candidate_meta: list[dict[str, Any]] = []
    for item in candidate_items:
        meta = dict(item["stats"])
        meta["source"] = item["source"]
        meta["candidate_index"] = item["candidate_index"]
        meta["selected"] = item is best
        candidate_meta.append(meta)
    return best, candidate_meta


def _segmentation_result_from_candidate(
    *,
    segmentation_target: str,
    best: dict[str, Any],
    candidate_meta: list[dict[str, Any]],
    positive_points: list[list[int]],
    negative_points: list[list[int]] | None,
    raw_message: str,
) -> dict[str, Any]:
    mask = np.asarray(best["mask"] > 0, dtype=np.uint8)
    area = int(mask.sum())
    bbox = [None, None, None, None]
    centroid = [None, None]
    if area > 0:
        ys, xs = np.where(mask > 0)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        centroid = [float(xs.mean()), float(ys.mean())]
    selected_stats = dict(best["stats"])
    quality_warning = None
    if selected_stats.get("positive_hit_fraction", 0.0) < 1.0:
        quality_warning = "Selected mask does not cover all positive prompt points."
    if selected_stats.get("negative_hit_fraction", 0.0) > 0.0:
        quality_warning = "Selected mask overlaps one or more negative prompt points."
    return {
        "target": segmentation_target,
        "label": _sanitize_label(segmentation_target),
        "mask": mask,
        "area_px": area,
        "bbox_xyxy": bbox,
        "centroid_px": centroid,
        "iou": selected_stats.get("iou"),
        "sam_selection": selected_stats,
        "sam_candidates": candidate_meta,
        "quality_warning": quality_warning,
        "seed_points": positive_points,
        "negative_point": negative_points[0] if negative_points else None,
        "negative_points": negative_points or [],
        "seed_message": raw_message,
    }


class PointingTool:
    """Static-image pointing and segmentation helper."""

    def __init__(
        self,
        grounding_backend: str = "gemini",
        use_superresolution_for_grounding: bool = False,
        grounding_superresolution_scale: int = 4,
        checkpoint: str | None = None,
    ):
        self.grounding_backend = str(grounding_backend or "gemini").strip().lower()
        if self.grounding_backend == "molmo_video":
            self.grounding_backend = "molmo"
        self.use_superresolution_for_grounding = bool(use_superresolution_for_grounding)
        self.grounding_superresolution_scale = 2 if int(grounding_superresolution_scale) == 2 else 4
        self.checkpoint = str(checkpoint_path(checkpoint))
        self._grounder: GroundingTracking | None = None
        self._image_predictor = None
        self._paintpoint_grounder = None
        self._init_lock = threading.Lock()
        self._sam_lock = threading.Lock()

    def _grounding_helper(self) -> GroundingTracking:
        if self._grounder is None:
            with self._init_lock:
                if self._grounder is None:
                    self._grounder = GroundingTracking(
                        grounding_backend=self.grounding_backend,
                        use_superresolution_for_grounding=self.use_superresolution_for_grounding,
                        grounding_superresolution_scale=self.grounding_superresolution_scale,
                    )
        return self._grounder

    def _resolve_media_path(self, image_path: str, analysis_data: dict) -> str:
        candidate = Path(str(image_path or "")).expanduser()
        query = str(image_path or "").strip()
        if not query:
            raise RuntimeError("No image path provided.")

        # Videos must always pass through the canonical experiment resolver.
        # Checking ``candidate.exists()`` first allowed any rendered overlay to
        # bypass source-video identity checks.
        if candidate.suffix.lower() in VIDEO_EXTENSIONS:
            try:
                return resolve_video_reference(analysis_data, query)
            except (FileNotFoundError, ValueError) as exc:
                raise RuntimeError(str(exc)) from exc
        if candidate.exists():
            return str(candidate.resolve())

        roots = []
        for key in ("experiment_root", "working_directory", "data_dir"):
            value = analysis_data.get(key)
            if value:
                roots.append(Path(value).expanduser())
        video_folder = analysis_data.get("video_metadata", {}).get("videos_folder")
        if video_folder:
            roots.append(Path(video_folder).expanduser())
        for root in roots:
            if not root.exists():
                continue
            direct = root / query
            if direct.exists():
                return str(direct.resolve())
            base = os.path.basename(query).lower()
            for subpath in root.rglob("*"):
                if subpath.name.lower() == base:
                    return str(subpath.resolve())
        raise RuntimeError(f"Could not resolve media path: {image_path}")

    def _load_image_or_frame(
        self, media_path: str, frame_index: int = 0
    ) -> tuple[np.ndarray, dict[str, Any]]:
        resolved = Path(media_path).expanduser().resolve()
        suffix = resolved.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            image = cv2.imread(str(resolved), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Could not load image: {resolved}")
            return image, {
                "source_type": "image",
                "source_path": str(resolved),
                "frame_index": None,
                "derived_frame_path": None,
            }
        if suffix in VIDEO_EXTENSIONS:
            with video_capture(str(resolved)) as cap:
                if not cap.isOpened():
                    raise RuntimeError(f"Could not open video: {resolved}")
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                frame_index = max(0, min(int(frame_index or 0), max(total_frames - 1, 0)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"Could not extract frame {frame_index} from {resolved}")
            return frame, {
                "source_type": "video_frame",
                "source_path": str(resolved),
                "frame_index": frame_index,
                "derived_frame_path": None,
            }
        raise RuntimeError(f"Unsupported media type: {resolved.suffix}")

    def _prepare_output_dir(self, analysis_data: dict, source_path: str) -> Path:
        from core.artifact_paths import pointing_dir

        if analysis_data.get("experiment_root") or analysis_data.get("experiment_id"):
            out_dir = pointing_dir(analysis_data)
        else:
            ltm_dir = analysis_data.get("long_term_memory_dir")
            if ltm_dir:
                out_dir = Path(ltm_dir).expanduser().resolve() / "pointing"
            else:
                out_dir = Path.cwd() / "tmp" / "pointing"
            out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / Path(source_path).stem

    @staticmethod
    def _point_from_grounding_label(
        label: Any,
        point: Any,
        *,
        width: int,
        height: int,
        source: str,
        requested_target: str | None = None,
    ) -> dict[str, Any]:
        label_text = str(label or "point")
        try:
            x_px = float(point[0])
            y_px = float(point[1])
        except Exception:
            x_px = float("nan")
            y_px = float("nan")
        missing = bool(np.isnan(x_px) or np.isnan(y_px))
        return {
            "label": _sanitize_label(label_text),
            "description": label_text,
            "x_px": x_px,
            "y_px": y_px,
            "x_norm_999": -1.0 if missing else _pixel_to_normalized_999(x_px, width),
            "y_norm_999": -1.0 if missing else _pixel_to_normalized_999(y_px, height),
            "missing": missing,
            "source": source,
            "requested_target": requested_target,
        }

    def _points_from_grounding_frame(
        self,
        frame_points: list[tuple[Any, Any]],
        target_specs: list[dict[str, str]],
        *,
        width: int,
        height: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        returned_points = [
            self._point_from_grounding_label(
                label,
                point,
                width=width,
                height=height,
                source="returned",
            )
            for label, point in frame_points
        ]
        items: list[dict[str, Any]] = []
        used_returned_indices: set[int] = set()
        for spec in target_specs:
            normalized_label = spec["name"]
            description = spec["description"]
            match = _select_pointing_label_match(
                normalized_label,
                frame_points,
                used_returned_indices,
            )
            if match is None:
                items.append(
                    {
                        "label": normalized_label,
                        "description": description,
                        "x_px": float("nan"),
                        "y_px": float("nan"),
                        "x_norm_999": -1.0,
                        "y_norm_999": -1.0,
                        "missing": True,
                        "source": "requested_target",
                        "requested_target": normalized_label,
                        "requested_description": description,
                    }
                )
                continue
            returned_idx, returned_label, point, label_match = match
            used_returned_indices.add(returned_idx)
            matched = self._point_from_grounding_label(
                normalized_label,
                point,
                width=width,
                height=height,
                source="requested_target",
                requested_target=normalized_label,
            )
            matched["description"] = description
            matched["requested_description"] = description
            matched["returned_label"] = str(returned_label)
            matched["label_match"] = label_match
            if 0 <= returned_idx < len(returned_points):
                returned_points[returned_idx]["matched_requested_label"] = normalized_label
                returned_points[returned_idx]["matched_requested_target"] = normalized_label
                returned_points[returned_idx]["matched_requested_description"] = description
            items.append(matched)
        return items, returned_points

    def _ground_points(
        self,
        image_bgr: np.ndarray,
        target_specs: list[dict[str, str]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        target_specs = _normalize_target_specs(target_specs)
        grounder = self._grounding_helper()
        feature_tuples = [(spec["name"], spec["description"]) for spec in target_specs]
        frame_points = grounder._ground_standard_frames([image_bgr], feature_tuples)[0]
        height, width = image_bgr.shape[:2]
        return self._points_from_grounding_frame(
            frame_points,
            target_specs,
            width=width,
            height=height,
        )

    def _ground_points_batch(
        self,
        image_frames: list[np.ndarray],
        target_specs: list[dict[str, str]],
        *,
        stage_output_dir: Path | None = None,
    ) -> list[tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
        target_specs = _normalize_target_specs(target_specs)
        grounder = self._grounding_helper()
        if self.grounding_backend == "paintpoint" and stage_output_dir is not None:
            grounder._ensure_backend_ready()
            grounder.paintpoint_grounder.set_stage_output_dir(stage_output_dir)
        feature_tuples = [(spec["name"], spec["description"]) for spec in target_specs]
        points_by_frame = grounder._ground_standard_frames(image_frames, feature_tuples)
        results: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
        for image_bgr, frame_points in zip(image_frames, points_by_frame):
            height, width = image_bgr.shape[:2]
            results.append(
                self._points_from_grounding_frame(
                    list(frame_points or []),
                    target_specs,
                    width=width,
                    height=height,
                )
            )
        return results

    def _paintpoint_hybrid_outputs(
        self,
        image_bgr: np.ndarray,
        target_specs: list[dict[str, str]],
        segmentation_specs: list[dict[str, str]],
        *,
        stage_output_dir: Path,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Resolve PaintPoint points and masks through one paired grounding pipeline."""
        target_specs = _normalize_target_specs(target_specs)
        segmentation_specs = _normalize_target_specs(segmentation_specs)
        if self._paintpoint_grounder is None:
            from tools.interactive.paintpoint_grounder import PaintPointGrounder

            self._paintpoint_grounder = PaintPointGrounder()
        self._paintpoint_grounder.set_stage_output_dir(stage_output_dir)

        segmentation_keys = {spec["name"] for spec in segmentation_specs}
        requests: list[dict[str, Any]] = []
        request_index_by_key: dict[str, int] = {}
        point_spec_by_key = {spec["name"]: spec for spec in target_specs}
        segmentation_spec_by_key = {spec["name"]: spec for spec in segmentation_specs}
        ordered_keys = list(
            dict.fromkeys(
                [spec["name"] for spec in target_specs] + [spec["name"] for spec in segmentation_specs]
            )
        )
        for key in ordered_keys:
            # A full-target request already yields the associated point needed to
            # identify its mask component. Reuse that paired annotation when the
            # caller requests both outputs for the same semantic target.
            point_spec = point_spec_by_key.get(key)
            segmentation_spec = segmentation_spec_by_key.get(key)
            spec = segmentation_spec or point_spec
            point_description = (
                point_spec["description"]
                if point_spec is not None
                else f"a representative interior point of {segmentation_spec['description']}"
            )
            request_index_by_key[key] = len(requests)
            requests.append(
                {
                    "spec": spec,
                    "target_name": key,
                    "point_description": point_description,
                    "region_description": (
                        segmentation_spec["description"]
                        if segmentation_spec is not None
                        else point_description
                    ),
                    "region_mode": ("full_target" if key in segmentation_keys else "landmark"),
                }
            )

        annotations_by_frame = self._paintpoint_grounder.ground_hybrid_annotations_batch(
            [image_bgr],
            [request["point_description"] for request in requests],
            target_names=[request["target_name"] for request in requests],
            region_modes=[request["region_mode"] for request in requests],
            region_targets=[request["region_description"] for request in requests],
            input_layout="single_image",
        )
        annotations = annotations_by_frame[0] if annotations_by_frame else []

        missing_requests: list[dict[str, Any]] = []
        for index, request in enumerate(requests):
            annotation = annotations[index] if index < len(annotations) else None
            missing = (
                not isinstance(annotation, dict)
                or not bool(annotation.get("valid", False))
                or not isinstance(annotation.get("region"), dict)
            )
            missing = missing or annotation.get("point") is None
            if missing:
                missing_requests.append(request)
        if missing_requests:
            missing = "; ".join(
                f"`{request['spec']['name']}` paired mask/point ({request['spec']['description']})"
                for request in missing_requests
            )
            raise RuntimeError(
                "PaintPoint grounding did not return a valid requested output for "
                f"{len(missing_requests)} target request(s): {missing}. "
                "Review the saved coarse/refinement stage artifacts for each named target."
            )

        frame_points: list[tuple[str, Any]] = []
        for spec in target_specs:
            key = spec["name"]
            idx = request_index_by_key[key]
            annotation = annotations[idx] if idx < len(annotations) else None
            point = annotation.get("point") if isinstance(annotation, dict) else None
            frame_points.append((key, point if point is not None else [np.nan, np.nan]))
        height, width = image_bgr.shape[:2]
        point_results, returned_points = self._points_from_grounding_frame(
            frame_points,
            target_specs,
            width=width,
            height=height,
        )

        segmentations: list[dict[str, Any]] = []
        for spec in segmentation_specs:
            key = spec["name"]
            idx = request_index_by_key[key]
            annotation = annotations[idx] if idx < len(annotations) else None
            region = annotation.get("region") if isinstance(annotation, dict) else None
            mask = region.get("mask") if isinstance(region, dict) else None
            mask = (np.asarray(mask) > 0).astype(np.uint8) if mask is not None else None
            if mask is None or mask.ndim != 2 or mask.shape != (height, width) or not np.any(mask):
                raise RuntimeError(f"PaintPoint grounding returned no valid mask for: {spec['description']}")
            best = {
                "mask": mask,
                "stats": {
                    "source": "paintpoint_paired_mask",
                    "positive_hit_fraction": 1.0,
                    "negative_hit_fraction": 0.0,
                    "iou": None,
                },
            }
            candidate_meta = [
                {
                    "source": "paintpoint_paired_mask",
                    "candidate_index": 0,
                    "selected": True,
                    "bbox_xyxy": region.get("bbox"),
                    "area_px": int(mask.sum()),
                    "region_mode": annotation.get("region_mode"),
                }
            ]
            segmentations.append(
                _segmentation_result_from_candidate(
                    segmentation_target=key,
                    best=best,
                    candidate_meta=candidate_meta,
                    positive_points=[],
                    negative_points=[],
                    raw_message="native PaintPoint paired mask-plus-association-point grounding",
                )
            )
            segmentations[-1]["description"] = spec["description"]
        return point_results, returned_points, segmentations

    @staticmethod
    def _batch_points_by_frame(frame_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        points_by_frame: dict[str, dict[str, Any]] = {}
        for record in frame_records:
            frame_key = str(record.get("frame_index"))
            points_by_frame[frame_key] = {
                str(item.get("label")): {
                    key: item.get(key)
                    for key in (
                        "label",
                        "description",
                        "x_px",
                        "y_px",
                        "x_norm_999",
                        "y_norm_999",
                        "missing",
                        "source",
                        "requested_target",
                        "returned_label",
                        "label_match",
                    )
                    if item.get(key) is not None
                }
                for item in record.get("targets") or []
                if isinstance(item, dict) and item.get("label")
            }
        return points_by_frame

    @staticmethod
    def _batch_static_stability(
        frame_records: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Measure scale-relative stability for targets that should be static."""
        static_terms = re.compile(
            r"\b(corner|boundary|arena|chamber|apparatus|wall|roi|port|fixture|"
            r"left object|right object)\b",
            flags=re.IGNORECASE,
        )
        grouped: dict[str, list[tuple[float, float, float]]] = {}
        for record in frame_records:
            image = record.get("_image_bgr")
            if not isinstance(image, np.ndarray) or image.ndim < 2:
                continue
            diagonal = max(1.0, math.hypot(image.shape[1], image.shape[0]))
            for item in record.get("targets") or []:
                if not isinstance(item, dict) or item.get("missing"):
                    continue
                description = str(
                    item.get("description") or item.get("requested_target") or item.get("label") or ""
                )
                if not static_terms.search(description):
                    continue
                try:
                    value = (float(item["x_px"]), float(item["y_px"]), diagonal)
                except (KeyError, TypeError, ValueError):
                    continue
                grouped.setdefault(str(item.get("label") or description), []).append(value)

        diagnostics: list[dict[str, Any]] = []
        for label, values in sorted(grouped.items()):
            if len(values) < 2:
                continue
            points = np.asarray([[x, y] for x, y, _diag in values], dtype=np.float32)
            center = np.nanmedian(points, axis=0)
            normalized = [
                float(np.linalg.norm(point - center) / max(1.0, values[idx][2]))
                for idx, point in enumerate(points)
            ]
            max_deviation = max(normalized, default=0.0)
            diagnostics.append(
                {
                    "label": label,
                    "frame_count": len(values),
                    "max_deviation_over_frame_diagonal": max_deviation,
                    "status": "consistent" if max_deviation <= 0.10 else "needs_qa",
                }
            )
        return diagnostics

    @staticmethod
    def _draw_batch_contact_sheet(frame_records: list[dict[str, Any]]) -> np.ndarray | None:
        prepared: list[tuple[np.ndarray, list[dict[str, Any]], Any]] = []
        for record in frame_records:
            image_bgr = record.get("_image_bgr")
            if not isinstance(image_bgr, np.ndarray):
                continue
            display_points = _point_overlay_slots(
                list(record.get("targets") or []),
                list(record.get("returned_points") or []),
            )
            prepared.append((image_bgr, display_points, record.get("frame_index")))
        if not prepared:
            return None

        height = max(item[0].shape[0] for item in prepared)
        width = max(item[0].shape[1] for item in prepared)
        overlays: list[np.ndarray] = []
        for image_bgr, display_points, frame_index in prepared:
            src_h, src_w = image_bgr.shape[:2]
            if (src_h, src_w) != (height, width):
                sx = width / max(src_w, 1)
                sy = height / max(src_h, 1)
                render_image = cv2.resize(image_bgr, (width, height), interpolation=cv2.INTER_AREA)
                render_points = [
                    {
                        **item,
                        "x_px": float(item["x_px"]) * sx,
                        "y_px": float(item["y_px"]) * sy,
                    }
                    for item in display_points
                    if item.get("x_px") is not None and item.get("y_px") is not None
                ]
            else:
                render_image = image_bgr
                render_points = display_points
            overlay = (
                _draw_points_overlay(render_image, render_points) if render_points else render_image.copy()
            )
            style = point_overlay_style(overlay)
            cv2.putText(
                overlay,
                f"frame {frame_index}",
                (style.label_offset, style.label_offset + style.text_outline_thickness),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(style.font_scale, 0.42),
                (255, 255, 255),
                style.text_outline_thickness + 1,
                cv2.LINE_AA,
            )
            cv2.putText(
                overlay,
                f"frame {frame_index}",
                (style.label_offset, style.label_offset + style.text_outline_thickness),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(style.font_scale, 0.42),
                (0, 0, 0),
                style.text_thickness,
                cv2.LINE_AA,
            )
            overlays.append(overlay)
        if not overlays:
            return None

        cols = min(4, len(overlays))
        rows = (len(overlays) + cols - 1) // cols
        sheet = np.zeros((rows * height, cols * width, 3), dtype=np.uint8)
        for idx, overlay in enumerate(overlays):
            row = idx // cols
            col = idx % cols
            sheet[row * height : (row + 1) * height, col * width : (col + 1) * width] = overlay
        return sheet

    def _run_batch_frames(
        self,
        *,
        analysis_data: dict,
        image_path: str,
        targets: list[Any] | None,
        segmentation_target: Any | None,
        segmentation_targets: list[Any] | None,
        frame_indices: list[int],
    ) -> dict[str, Any]:
        target_specs = _normalize_target_specs(targets)
        segmentation_specs = _normalize_target_specs(segmentation_targets, segmentation_target)
        if not target_specs:
            raise RuntimeError("Batch pointing requires point targets.")
        if segmentation_specs:
            raise RuntimeError(
                "Batch pointing currently supports point targets only; call single-frame pointing for segmentation."
            )
        if not frame_indices:
            raise RuntimeError("Batch pointing requires at least one frame index.")

        media_path = self._resolve_media_path(image_path, analysis_data)
        image_frames: list[np.ndarray] = []
        media_infos: list[dict[str, Any]] = []
        for frame_index in frame_indices:
            image_bgr, media_info = self._load_image_or_frame(media_path, frame_index=frame_index)
            image_frames.append(image_bgr)
            media_infos.append(media_info)

        source_root = self._prepare_output_dir(analysis_data, media_infos[0]["source_path"])
        source_root.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        artifact_prefix = source_root.parent / f"{source_root.name}_{stamp}_batch"
        paintpoint_stage_dir = (
            artifact_prefix.with_name(artifact_prefix.name + "_paintpoint_stages")
            if self.grounding_backend == "paintpoint"
            else None
        )

        grounded_frames = self._ground_points_batch(
            image_frames,
            target_specs,
            stage_output_dir=paintpoint_stage_dir,
        )
        frame_records: list[dict[str, Any]] = []
        for frame_index, image_bgr, media_info, grounded in zip(
            frame_indices, image_frames, media_infos, grounded_frames
        ):
            point_results, returned_points = grounded
            frame_records.append(
                {
                    "frame_index": int(frame_index),
                    "media": media_info,
                    "targets": point_results,
                    "returned_points": returned_points,
                    "_image_bgr": image_bgr,
                }
            )

        contact_sheet_path = None
        contact_sheet = self._draw_batch_contact_sheet(frame_records)
        artifacts: list[str] = []
        if contact_sheet is not None:
            contact_sheet_path = str(
                artifact_prefix.with_name(artifact_prefix.name + "_points_contact_sheet.png")
            )
            write_review_image(contact_sheet_path, contact_sheet)
            artifacts.append(contact_sheet_path)

        points_path = str(artifact_prefix.with_name(artifact_prefix.name + "_points.json"))
        frame_records_for_json = [
            {k: v for k, v in record.items() if k != "_image_bgr"} for record in frame_records
        ]
        stability = self._batch_static_stability(frame_records)
        points_payload = {
            "image_path": image_path,
            "resolved_media_path": media_path,
            "frame_indices": [int(item) for item in frame_indices],
            "targets": target_specs,
            "points_by_frame": self._batch_points_by_frame(frame_records_for_json),
            "frames": frame_records_for_json,
            "static_target_stability": stability,
        }
        atomic_write_json(points_path, points_payload, newline=False)
        artifacts.append(points_path)

        metadata = {
            "batch": True,
            "batch_id": Path(points_path).stem,
            "request": {
                "image_path": image_path,
                "resolved_media_path": media_path,
                "frame_indices": [int(item) for item in frame_indices],
                "targets": target_specs,
                "segmentation_target": segmentation_target,
                "segmentation_targets": segmentation_specs,
            },
            "media": {
                "source_type": media_infos[0].get("source_type"),
                "source_path": media_infos[0].get("source_path"),
                "frame_indices": [info.get("frame_index") for info in media_infos],
            },
            "grounding_backend": self.grounding_backend,
            "frames": frame_records_for_json,
            "static_target_stability": stability,
            "artifacts": {
                "points_json": points_path,
                "points_overlay": contact_sheet_path,
                "contact_sheet_overlay": contact_sheet_path,
                "paintpoint_stages": (
                    str(paintpoint_stage_dir) if paintpoint_stage_dir is not None else None
                ),
            },
        }
        metadata_path = str(artifact_prefix.with_name(artifact_prefix.name + "_metadata.json"))
        atomic_write_json(metadata_path, metadata, newline=False)
        artifacts.append(metadata_path)

        return {
            "batch": True,
            "media_path": media_path,
            "metadata": metadata,
            "metadata_path": metadata_path,
            "points_path": points_path,
            "artifacts": artifacts,
        }

    def _segmentation_seed_points(
        self,
        image_bgr: np.ndarray,
        segmentation_target: str,
    ) -> tuple[list[list[int]], list[int] | None, str]:
        segmenter = VideoSegmenter(
            grounding_backend=self.grounding_backend,
            use_superresolution_for_grounding=self.use_superresolution_for_grounding,
            grounding_superresolution_scale=self.grounding_superresolution_scale,
            checkpoint=self.checkpoint,
        )
        return segmenter.resolve_seed_points(image_bgr, segmentation_target)

    def _ensure_image_predictor(self):
        with self._init_lock:
            if self._image_predictor is not None:
                return self._image_predictor
            from neurosam.session import build_image_predictor

            self._image_predictor = build_image_predictor(self.checkpoint)
            return self._image_predictor

    def _segment_image(
        self,
        image_bgr: np.ndarray,
        segmentation_target: str,
        *,
        target_label: str | None = None,
        positive_points: list[list[int]] | None = None,
        negative_points: list[list[int]] | None = None,
        raw_message: str = "",
    ) -> dict[str, Any]:
        if positive_points is None:
            pos_points, neg_point, raw_message = self._segmentation_seed_points(
                image_bgr, segmentation_target
            )
            negative_points = [neg_point] if neg_point is not None else []
        else:
            pos_points = positive_points
            negative_points = list(negative_points or [])
        predictor = self._ensure_image_predictor()
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        with self._sam_lock:
            predictor.set_image(image_rgb)
            candidate_items = _sam_mask_candidates(predictor, pos_points, negative_points)
        if not candidate_items:
            raise RuntimeError(f"NeuroSAM image segmentation returned no masks for: {segmentation_target}")

        best, candidate_meta = _selected_sam_candidate_metadata(candidate_items)
        result = _segmentation_result_from_candidate(
            segmentation_target=target_label or segmentation_target,
            best=best,
            candidate_meta=candidate_meta,
            positive_points=pos_points,
            negative_points=negative_points,
            raw_message=raw_message,
        )
        result["description"] = segmentation_target
        return result

    def _segment_image_targets(
        self,
        image_bgr: np.ndarray,
        segmentation_specs: list[dict[str, str]],
        grounded_points: dict[str, list[list[int]]] | None = None,
    ) -> list[dict[str, Any]]:
        segmentation_specs = _normalize_target_specs(segmentation_specs)
        if not segmentation_specs:
            return []
        grounded_points = grounded_points or {}
        seed_records: list[dict[str, Any]] = []
        for spec in segmentation_specs:
            target_key = spec["name"]
            target = spec["description"]
            pos_points = grounded_points.get(target_key) or []
            if pos_points:
                neg_point = None
                raw_message = f"Reused the matching grounded point for segmentation target: {target}"
                seed_source = "matching_point"
            else:
                if target_key in _ROLE_ONLY_TARGET_KEYS:
                    raise RuntimeError(
                        f"Segmentation target `{target}` is an experimental role, not a visible "
                        "description. Include the same label in `targets` so its grounded point "
                        "can seed the mask, or use a literal visual phrase such as "
                        "`left white square object`."
                    )
                pos_points, neg_point, raw_message = self._segmentation_seed_points(
                    image_bgr,
                    target,
                )
                seed_source = f"{self.grounding_backend}_seed_fallback"
            seed_records.append(
                {
                    "target_label": target_key,
                    "target": target,
                    "pos_points": pos_points,
                    "neg_point": neg_point,
                    "raw_message": raw_message,
                    "seed_source": seed_source,
                }
            )

        segmentations: list[dict[str, Any]] = []
        for idx, record in enumerate(seed_records):
            negative_points: list[list[int]] = []
            if record.get("neg_point") is not None:
                negative_points.append(record["neg_point"])
            for other_idx, other in enumerate(seed_records):
                if other_idx == idx:
                    continue
                negative_points.extend(other.get("pos_points") or [])
            segmentation = self._segment_image(
                image_bgr,
                record["target"],
                target_label=record["target_label"],
                positive_points=record["pos_points"],
                negative_points=negative_points[:12],
                raw_message=record.get("raw_message", ""),
            )
            segmentation["seed_source"] = record.get("seed_source")
            segmentations.append(segmentation)
        return segmentations

    @staticmethod
    def _matching_segmentation_points(
        segmentation_specs: list[dict[str, str]],
        point_results: list[dict[str, Any]],
    ) -> dict[str, list[list[int]]]:
        """Return reliable same-call points keyed by segmentation target.

        Pointing and segmentation used to ground the same named target twice.
        Besides wasting a VLM call, the second grounding could reinterpret a
        semantic role such as ``familiar`` and move the mask to another object.
        The requested point is already expressed in pixel coordinates and is a
        better SAM prompt, so use it whenever the labels match exactly.
        """
        wanted = {spec["name"] for spec in _normalize_target_specs(segmentation_specs)}
        matched: dict[str, list[list[int]]] = {}
        for item in point_results:
            if not isinstance(item, dict) or item.get("missing"):
                continue
            requested = _sanitize_label(
                item.get("requested_target") or item.get("description") or item.get("label") or ""
            )
            if requested not in wanted:
                continue
            try:
                x_px = int(round(float(item["x_px"])))
                y_px = int(round(float(item["y_px"])))
            except (KeyError, TypeError, ValueError):
                continue
            matched[requested] = [[x_px, y_px]]
        return matched

    @staticmethod
    def _reject_conflicting_multi_masks(
        segmentations: list[dict[str, Any]],
    ) -> None:
        """Reject obvious multi-object grounding collapse before costly VLM QA."""
        if len(segmentations) < 2:
            return
        conflicts: list[str] = []
        for item in segmentations:
            selection = item.get("sam_selection")
            selection = selection if isinstance(selection, dict) else {}
            negative_hits = float(selection.get("negative_hit_fraction") or 0.0)
            if negative_hits >= 0.5:
                conflicts.append(f"`{item.get('target')}` mask covers exclusion points ({negative_hits:.0%})")
        for left_idx, left in enumerate(segmentations):
            left_mask = np.asarray(left.get("mask")) > 0
            if left_mask.ndim != 2:
                continue
            for right in segmentations[left_idx + 1 :]:
                right_mask = np.asarray(right.get("mask")) > 0
                if right_mask.shape != left_mask.shape:
                    continue
                union = int(np.logical_or(left_mask, right_mask).sum())
                overlap = float(np.logical_and(left_mask, right_mask).sum()) / float(union) if union else 0.0
                if overlap >= 0.5:
                    conflicts.append(
                        f"`{left.get('target')}` and `{right.get('target')}` masks overlap by {overlap:.0%}"
                    )
        if conflicts:
            raise RuntimeError(
                "Multi-object segmentation grounding collapsed onto conflicting "
                "content; no mask artifacts were saved. "
                + "; ".join(conflicts)
                + ". Retry with matching point targets or more literal visual descriptions."
            )

    def run(
        self,
        analysis_data: dict,
        image_path: str,
        targets: list[Any] | None = None,
        segmentation_target: Any | None = None,
        segmentation_targets: list[Any] | None = None,
        frame_index: int = 0,
        frame_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        if frame_indices is not None:
            return self._run_batch_frames(
                analysis_data=analysis_data,
                image_path=image_path,
                targets=targets,
                segmentation_target=segmentation_target,
                segmentation_targets=segmentation_targets,
                frame_indices=[int(item) for item in frame_indices],
            )

        target_specs = _normalize_target_specs(targets)
        segmentation_specs = _validated_segmentation_specs(
            _normalize_target_specs(segmentation_targets, segmentation_target),
            target_specs,
        )
        if not target_specs and not segmentation_specs:
            raise RuntimeError("Provide targets to point at and/or a segmentation_target.")

        media_path = self._resolve_media_path(image_path, analysis_data)
        image_bgr, media_info = self._load_image_or_frame(media_path, frame_index=frame_index)
        source_root = self._prepare_output_dir(analysis_data, media_info["source_path"])
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        artifact_prefix = source_root.parent / f"{source_root.name}_{stamp}"
        paintpoint_stage_dir = (
            artifact_prefix.with_name(artifact_prefix.name + "_paintpoint_stages")
            if self.grounding_backend == "paintpoint"
            else None
        )

        point_results: list[dict[str, Any]] = []
        returned_points: list[dict[str, Any]] = []
        segmentations: list[dict[str, Any]] = []
        if self.grounding_backend == "paintpoint":
            point_results, returned_points, segmentations = self._paintpoint_hybrid_outputs(
                image_bgr,
                target_specs,
                segmentation_specs,
                stage_output_dir=paintpoint_stage_dir,
            )
        else:
            if target_specs:
                point_results, returned_points = self._ground_points(
                    image_bgr,
                    target_specs,
                )
            if segmentation_specs:
                matching_points = self._matching_segmentation_points(
                    segmentation_specs,
                    point_results,
                )
                if matching_points:
                    segmentations = self._segment_image_targets(
                        image_bgr,
                        segmentation_specs,
                        grounded_points=matching_points,
                    )
                else:
                    segmentations = self._segment_image_targets(
                        image_bgr,
                        segmentation_specs,
                    )
        if segmentations:
            self._reject_conflicting_multi_masks(segmentations)
        segmentation = segmentations[0] if segmentations else None

        artifacts: list[str] = []
        base_image_path = str(artifact_prefix.with_name(artifact_prefix.name + "_source.png"))
        write_review_image(base_image_path, image_bgr)
        artifacts.append(base_image_path)

        points_overlay_path = None
        display_points = _point_overlay_slots(point_results, returned_points)
        if any(not item.get("missing") for item in display_points):
            points_overlay = _draw_points_overlay(image_bgr, display_points)
            points_overlay_path = str(artifact_prefix.with_name(artifact_prefix.name + "_points_overlay.png"))
            write_review_image(points_overlay_path, points_overlay)
            artifacts.append(points_overlay_path)

        segmentation_prompt_overlay_path = None
        segmentation_prompt_points: list[dict[str, Any]] = []
        for item in segmentations:
            segmentation_prompt_points.extend(
                _segmentation_points_for_overlay(
                    item.get("target") or "",
                    item,
                )
            )
        if segmentation_prompt_points:
            segmentation_prompt_overlay = _draw_points_overlay(
                image_bgr,
                segmentation_prompt_points,
            )
            segmentation_prompt_overlay = _draw_multi_mask_overlay(
                segmentation_prompt_overlay,
                segmentations,
            )
            segmentation_prompt_overlay_path = str(
                artifact_prefix.with_name(artifact_prefix.name + "_segmentation_prompt_overlay.png")
            )
            write_review_image(
                segmentation_prompt_overlay_path,
                segmentation_prompt_overlay,
            )
            artifacts.append(segmentation_prompt_overlay_path)

        segmentation_overlay_path = None
        segmentation_mask_path = None
        segmentation_h5d_path = None
        if segmentations:
            segmentation_overlay = _draw_multi_mask_overlay(image_bgr, segmentations)
            segmentation_overlay_path = str(
                artifact_prefix.with_name(artifact_prefix.name + "_segmentation_overlay.png")
            )
            write_review_image(segmentation_overlay_path, segmentation_overlay)
            artifacts.append(segmentation_overlay_path)
            for item in segmentations:
                safe_label = _sanitize_label(item.get("target") or item.get("label") or "segmentation")
                mask_path = str(artifact_prefix.with_name(artifact_prefix.name + f"_{safe_label}_mask.png"))
                h5d_path = str(artifact_prefix.with_name(artifact_prefix.name + f"_{safe_label}_mask.h5d"))
                overlay_path = str(
                    artifact_prefix.with_name(
                        artifact_prefix.name + f"_{safe_label}_segmentation_overlay.png"
                    )
                )
                write_review_image(mask_path, item["mask"] * 255)
                save_mask_h5d(h5d_path, masks=item["mask"].astype(np.uint8))
                write_review_image(
                    overlay_path,
                    mask_qa_panel(image_bgr, item["mask"], _draw_mask_overlay(image_bgr, item["mask"])),
                )
                item["artifacts"] = {
                    "segmentation_overlay": overlay_path,
                    "segmentation_overlay_layout": MASK_QA_LAYOUT,
                    "segmentation_mask_png": mask_path,
                    "segmentation_mask_h5d": h5d_path,
                }
                artifacts.extend([overlay_path, mask_path, h5d_path])
            if segmentation is not None:
                first_artifacts = segmentation.get("artifacts") or {}
                segmentation_mask_path = first_artifacts.get("segmentation_mask_png")
                segmentation_h5d_path = first_artifacts.get("segmentation_mask_h5d")

        segmentations_meta = [{k: v for k, v in item.items() if k != "mask"} for item in segmentations]

        metadata = {
            "request": {
                "image_path": image_path,
                "resolved_media_path": media_path,
                "frame_index": frame_index,
                "targets": target_specs,
                "segmentation_target": segmentation_target,
                "segmentation_targets": segmentation_specs,
            },
            "media": media_info,
            "grounding_backend": self.grounding_backend,
            "targets": point_results,
            "returned_points": returned_points,
            "segmentation_target": segmentation_target,
            "segmentation_targets": segmentation_specs,
            "segmentations": segmentations_meta,
            "segmentation": {k: v for k, v in (segmentation or {}).items() if k not in {"mask"}},
            "artifacts": {
                "source_image": base_image_path,
                "points_overlay": points_overlay_path,
                "segmentation_prompt_overlay": (segmentation_prompt_overlay_path),
                "segmentation_overlay": segmentation_overlay_path,
                "segmentation_mask_png": segmentation_mask_path,
                "segmentation_mask_h5d": segmentation_h5d_path,
                "paintpoint_stages": (
                    str(paintpoint_stage_dir) if paintpoint_stage_dir is not None else None
                ),
                "segmentations": [item.get("artifacts", {}) for item in segmentations_meta],
            },
        }
        metadata_path = str(artifact_prefix.with_name(artifact_prefix.name + "_metadata.json"))
        atomic_write_json(metadata_path, metadata, newline=False)
        artifacts.append(metadata_path)

        return {
            "media_path": media_path,
            "metadata": metadata,
            "metadata_path": metadata_path,
            "artifacts": artifacts,
        }

    def run_videos(
        self,
        analysis_data: dict,
        video_paths: list[str],
        targets: list[Any] | None = None,
        segmentation_target: Any | None = None,
        segmentation_targets: list[Any] | None = None,
        frame_index: int = 0,
        max_workers: int = 6,
    ) -> dict[str, Any]:
        """Ground the same targets on one representative frame of many videos.

        Runs the single-frame pipeline per video, concurrently for remote-API
        backends (local GPU backends serialize on one worker). Partial failures
        are returned instead of raised so successful videos remain stored.
        """
        paths = [str(path) for path in (video_paths or []) if str(path or "").strip()]
        if not paths:
            raise RuntimeError("video_paths requires at least one video path.")
        workers = min(max(1, int(max_workers)), len(paths))
        if self.grounding_backend not in {"seedvl", "gemini", "manual"}:
            workers = 1

        def _run_one(path: str) -> dict[str, Any]:
            return self.run(
                analysis_data=analysis_data,
                image_path=path,
                targets=targets,
                segmentation_target=segmentation_target,
                segmentation_targets=segmentation_targets,
                frame_index=frame_index,
            )

        outcomes: list[dict[str, Any] | None] = [None] * len(paths)
        errors: list[str | None] = [None] * len(paths)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_one, path): index for index, path in enumerate(paths)}
            for future, index in futures.items():
                try:
                    outcomes[index] = future.result()
                except Exception as exc:
                    errors[index] = str(exc)

        video_results = [
            {"video_path": paths[index], "result": outcome}
            for index, outcome in enumerate(outcomes)
            if outcome is not None
        ]
        failures = [
            {"video_path": paths[index], "error": error}
            for index, error in enumerate(errors)
            if error is not None
        ]
        return {
            "multi_video": True,
            "video_paths": paths,
            "video_results": video_results,
            "failures": failures,
        }
