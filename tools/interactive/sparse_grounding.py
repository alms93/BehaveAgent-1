"""Prepare clips and mask-derived crops for sparse keypoint grounding."""

from __future__ import annotations

import math
import os
import re
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm

from core.mask_geometry import (
    link_anchor_identities,
    mask_bbox_xyxy,
    mask_centroid_xy,
    mask_hsv_histogram,
    mask_iou,
)
from core.tracking_progress import tracking_diagnostic, tracking_diagnostics_enabled
from core.tracking_schema import tracking_object_unordered_keypoint_groups
from core.video_io import video_capture
from tools.interactive.grounding_tool import GroundingTracking, normalize_feature_name
from tools.interactive.manual_examples import (
    _expand_paintpoint_entries_for_manual_examples,
    _paintpoint_manual_examples_for_object_crops,
)
from tools.interactive.overlay_style import point_overlay_style
from tools.interactive.tracking_state import _emit_tracking_ui_event
from tools.interactive.video_segment_tool import VideoSegmenter

_SAME_CLIP_IOU_THRESHOLD = float(os.environ.get("SPARSE_SEG_OVERLAP_IOU", "0.3"))


def _build_roi_prompt(
    landmark_features: list[dict],
    use_normalized_coords: bool = True,
) -> str:
    """Build a keypoint grounding prompt for an already-segmented ROI crop."""
    coord_hint = "Use relative normalized coordinates from 0 to 999. " if use_normalized_coords else ""
    header = (
        "Point to the requested keypoints on the subject in this cropped image. "
        "For each feature listed below, output ONLY in the format "
        '<point label="feature_name">x y</point>. '
        f"{coord_hint}"
        "ALWAYS include the label attribute. "
        "If a feature is not visible, use -1 -1 for its coordinates. Features:"
    )
    lines = [header]
    for f in landmark_features:
        name = re.sub(
            r"[^a-z0-9]+", "_", (f.get("name") or f.get("original_name") or "feature").lower()
        ).strip("_")
        desc = f.get("description") or f.get("original_name") or name
        lines.append(f'<point label="{name}">x y</point>  # {desc}')
    return "\n".join(lines)


def _extract_centered_clip(video_path: str, center_frame_idx: int, clip_half: int = 4) -> tuple[list, int]:
    """Extract a short clip of frames centered on center_frame_idx from a video.

    Returns (frames_bgr_list, anchor_offset_in_clip).
    """
    with video_capture(video_path) as cap:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start = max(0, center_frame_idx - clip_half)
        end = min(total, center_frame_idx + clip_half)
        anchor_offset = center_frame_idx - start

        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frames = []
        for _ in range(end - start):
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
    if not 0 <= anchor_offset < len(frames):
        return [], 0
    return frames, anchor_offset


def _adaptive_mask_context_margin(
    frame_shape: tuple[int, int],
    bbox_xyxy: tuple[int, int, int, int],
) -> int:
    h, w = int(frame_shape[0]), int(frame_shape[1])
    x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
    bbox_w = max(1, int(x2) - int(x1) + 1)
    bbox_h = max(1, int(y2) - int(y1) + 1)
    base = int(math.ceil(max(bbox_w, bbox_h) * 0.10))
    return max(0, min(max(h, w), int(base)))


def _roi_object_from_mask(
    anchor_frame: np.ndarray,
    mask: np.ndarray,
    *,
    anchor_frame_idx: int,
    margin: Optional[int] = None,
    roi_render_mode: str = "masked_white",
) -> dict | None:
    """Build the same ROI object shape as VideoSegmenter.segment_frames without NeuroSAM."""
    frame = np.asarray(anchor_frame)
    if frame.ndim != 3:
        return None
    height, width = frame.shape[:2]
    try:
        mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    except (TypeError, ValueError):
        return None
    if mask_u8.ndim != 2 or not mask_u8.size:
        return None
    if mask_u8.shape != (height, width):
        mask_u8 = cv2.resize(mask_u8, (width, height), interpolation=cv2.INTER_NEAREST)
    if not np.any(mask_u8):
        return None

    ys, xs = np.where(mask_u8 > 0)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    context_margin = (
        _adaptive_mask_context_margin((height, width), (x1, y1, x2, y2))
        if margin is None
        else max(0, int(margin))
    )
    crop_x1 = max(0, x1 - context_margin)
    crop_y1 = max(0, y1 - context_margin)
    crop_x2 = min(width, x2 + context_margin + 1)
    crop_y2 = min(height, y2 + context_margin + 1)
    crop_w = max(1, crop_x2 - crop_x1)
    crop_h = max(1, crop_y2 - crop_y1)

    src_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
    src_mask = mask_u8[crop_y1:crop_y2, crop_x1:crop_x2]
    roi_mode = str(roi_render_mode or "masked_white").strip().lower()
    roi_frame = np.full((crop_h, crop_w, 3), 255, dtype=np.uint8)
    if roi_mode in {"raw", "raw_bbox", "raw_context"}:
        roi_frame[:] = src_crop
    elif roi_mode == "context_red_outline":
        roi_frame[:] = src_crop
        contours, _ = cv2.findContours(src_mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(roi_frame, contours, -1, (0, 0, 255), 1)
    else:
        mask_bool = src_mask > 0
        roi_frame[mask_bool] = src_crop[mask_bool]

    return {
        "crop": roi_frame,
        "mask": mask_u8,
        "transform": {
            "frame_index": int(anchor_frame_idx),
            "roi_offset_x": 0,
            "roi_offset_y": 0,
            "crop_x1": int(crop_x1),
            "crop_y1": int(crop_y1),
            "crop_x2": int(crop_x2),
            "crop_y2": int(crop_y2),
            "missing": False,
        },
    }


def _paintpoint_sparse_clip_infos(
    tracker: GroundingTracking,
    segmentation_frames: list[np.ndarray],
    segmentation_idxs: list[int],
    phrase_to_objs: dict[str, list[dict]],
    *,
    roi_render_mode: str = "masked_white",
    stage_output_root: str | None = None,
    use_direct_bbox: bool = True,
) -> tuple[list[dict], int, int]:
    """Native PaintPoint object localization for sparse training anchors."""
    from tools.interactive.paintpoint_grounder import PaintPointGrounder

    grounder = getattr(tracker, "paintpoint_grounder", None)
    if grounder is None:
        grounder = PaintPointGrounder()
        try:
            tracker.paintpoint_grounder = grounder
        except Exception:
            pass
    ensure_loaded = getattr(grounder, "_ensure_loaded", None)
    if callable(ensure_loaded):
        ensure_loaded()

    objects_by_phrase: dict[str, list[list[dict]]] = {}
    partial_frames = 0
    partial_missing = 0
    direct_bbox = bool(use_direct_bbox)
    for phrase, objs in phrase_to_objs.items():
        expected = max(1, len(objs))
        if stage_output_root and hasattr(grounder, "set_stage_output_dir"):
            object_stage_name = "_".join(
                PaintPointGrounder._safe_stage_part(obj.get("name") or phrase, fallback="object")
                for obj in objs
            ) or PaintPointGrounder._safe_stage_part(phrase, fallback="object")
            grounder.set_stage_output_dir(os.path.join(stage_output_root, object_stage_name))
        method_name = "detect_object_bboxes_batch" if direct_bbox else "segment_objects_batch"
        method = getattr(grounder, method_name, None)
        if not callable(method):
            raise RuntimeError(f"PaintPoint grounder does not support {method_name}.")
        mode_label = "direct Gemini bbox localization" if direct_bbox else "native silhouette segmentation"
        tracking_diagnostic(
            f'[sparse seg][PaintPoint] {mode_label} (phrase="{phrase}", expected {expected} instance(s))'
        )
        objects_by_phrase[phrase] = method(
            segmentation_frames,
            phrase,
            expected_count=expected,
        )

    clip_infos: list[dict] = []
    for anchor_idx, raw_frame_idx in enumerate(segmentation_idxs):
        anchor_frame = segmentation_frames[anchor_idx]
        seg_objects: dict[int, dict] = {}
        phrase_tags: list[str] = []
        local_id = 0
        for phrase, objs in phrase_to_objs.items():
            expected = len(objs)
            per_frame = objects_by_phrase.get(phrase) or []
            detected = per_frame[anchor_idx] if anchor_idx < len(per_frame) else None
            accepted = 0
            for obj in list(detected or [])[:expected]:
                mask = obj.get("mask") if isinstance(obj, dict) else None
                roi_obj = _roi_object_from_mask(
                    anchor_frame,
                    mask,
                    anchor_frame_idx=0,
                    roi_render_mode=roi_render_mode,
                )
                if roi_obj is None:
                    continue
                seg_objects[local_id] = roi_obj
                phrase_tags.append(phrase)
                local_id += 1
                accepted += 1
            if accepted < expected:
                partial_frames += 1
                partial_missing += expected - accepted
        if seg_objects:
            clip_infos.append(
                {
                    "anchor_idx": anchor_idx,
                    "raw_frame_idx": int(raw_frame_idx),
                    "clip_frames": [anchor_frame],
                    "anchor_offset": 0,
                    "pos_groups": [],
                    "neg_point": None,
                    "phrase_tags": phrase_tags,
                    "native_seg_objects": seg_objects,
                }
            )
    return clip_infos, partial_frames, partial_missing


def _seeded_sparse_clip_infos(
    segmenter: VideoSegmenter,
    video_path: str,
    segmentation_frames: list[np.ndarray],
    segmentation_idxs: list[int],
    phrase_to_objs: dict[str, list[dict]],
) -> tuple[list[dict], int, int]:
    """Group seed points by instance and extract short clips for NeuroSAM."""
    clip_infos = []
    partial_seed_frames = 0
    partial_seed_missing_points = 0
    seeds_per_object = max(1, int(os.environ.get("SEEDVL_SEEDS_PER_OBJECT", "2")))
    seed_results_by_phrase: dict[str, list] = {}
    for phrase, objs in phrase_to_objs.items():
        n = len(objs)
        # The response can group several seeds only for a single subject.
        k_for_phrase = seeds_per_object if n == 1 else 1
        tracking_diagnostic(
            f'[sparse seg] Seed grounding (phrase="{phrase}", expected {n} instance(s), '
            f"{k_for_phrase} seed(s) per instance)"
        )
        seed_results_by_phrase[phrase] = segmenter.resolve_seed_points_batch(
            segmentation_frames,
            phrase,
            expected_count=n,
            seeds_per_object=k_for_phrase,
        )
    _emit_tracking_ui_event(
        "initial_grounding",
        grounding_stage="locating_targets",
        current=len(segmentation_frames),
        total=len(segmentation_frames),
        anchor_count=len(segmentation_frames),
        skippable=False,
    )

    for anchor_idx, raw_frame_idx in enumerate(segmentation_idxs):
        combined_groups: list[list[list[int]]] = []
        combined_neg: list[int] | None = None
        phrase_tags: list[str] = []
        for phrase, objs in phrase_to_objs.items():
            seeds = seed_results_by_phrase[phrase]
            seed = seeds[anchor_idx] if seeds is not None and anchor_idx < len(seeds) else None
            if seed is None:
                partial_seed_frames += 1
                partial_seed_missing_points += len(objs)
                continue
            pos_pts, neg_pt = seed
            n_expected = len(objs)
            if len(pos_pts) < n_expected:
                partial_seed_frames += 1
                partial_seed_missing_points += n_expected - len(pos_pts)
            if not pos_pts:
                continue
            if n_expected == 1:
                combined_groups.append(list(pos_pts[:seeds_per_object]))
                phrase_tags.append(phrase)
            else:
                for pt in pos_pts[:n_expected]:
                    combined_groups.append([pt])
                    phrase_tags.append(phrase)
            if combined_neg is None and neg_pt is not None:
                combined_neg = neg_pt
        if not combined_groups:
            continue

        clip_frames, anchor_offset = _extract_centered_clip(video_path, raw_frame_idx, clip_half=4)
        if not clip_frames:
            continue

        clip_infos.append(
            {
                "anchor_idx": anchor_idx,
                "raw_frame_idx": raw_frame_idx,
                "clip_frames": clip_frames,
                "anchor_offset": anchor_offset,
                "pos_groups": combined_groups,
                "neg_point": combined_neg,
                "phrase_tags": phrase_tags,
            }
        )
    return clip_infos, partial_seed_frames, partial_seed_missing_points


def _mask_records(seg_objects: dict, anchor_frame: np.ndarray, phrase_tags: list[str]) -> list[dict]:
    """Keep valid masks paired with their seed phrase and appearance features."""
    masks_meta = []
    for oid in sorted(seg_objects):
        mask = seg_objects[oid].get("mask")
        centroid = mask_centroid_xy(mask)
        if centroid is None:
            continue
        if oid >= len(phrase_tags):
            continue
        hsv = mask_hsv_histogram(anchor_frame, mask)
        area = int((np.asarray(mask) > 0).sum())
        masks_meta.append(
            {
                "local_id": oid,
                "mask": mask,
                "centroid": centroid,
                "hsv": hsv,
                "area": area,
                "phrase": phrase_tags[oid],
            }
        )
    return masks_meta


def _overlap_pairs(masks_meta: list[dict], hard_overlap_iou: float) -> list[dict] | None:
    """Keep contact between subjects. Reject frames with duplicate masks of the same subject."""
    overlaps = []
    for ai, first in enumerate(masks_meta):
        for bi in range(ai + 1, len(masks_meta)):
            second = masks_meta[bi]
            if first["phrase"] != second["phrase"]:
                continue
            iou = mask_iou(first["mask"], second["mask"])
            if iou >= hard_overlap_iou:
                return None
            if iou > _SAME_CLIP_IOU_THRESHOLD:
                overlaps.append({"a": ai, "b": bi, "iou": float(iou)})
    return overlaps


def _segment_anchor_clips(
    clip_infos: list[dict],
    segmenter: VideoSegmenter | None,
    roi_render_mode: str,
    *,
    use_native_paintpoint: bool,
) -> list[dict]:
    """Convert native PaintPoint masks or NeuroSAM clips to a common anchor record."""
    clip_data: list[dict] = []
    overlap_kept = 0
    overlap_duplicate_skipped = 0
    hard_overlap_iou = float(os.environ.get("SPARSE_SEG_DUPLICATE_MASK_IOU", "0.85"))

    _emit_tracking_ui_event(
        "initial_grounding",
        grounding_stage="segmenting_anchors",
        current=0,
        total=len(clip_infos),
        anchor_count=len(clip_infos),
        skippable=False,
    )
    for clip_index, info in enumerate(
        tqdm(
            clip_infos,
            desc=(
                "sparse segmentation (PaintPoint)"
                if use_native_paintpoint
                else "sparse segmentation (mini-clips)"
            ),
            disable=not tracking_diagnostics_enabled(),
        ),
        start=1,
    ):
        _emit_tracking_ui_event(
            "initial_grounding",
            grounding_stage="segmenting_anchors",
            current=clip_index,
            total=len(clip_infos),
            anchor_count=len(clip_infos),
            skippable=False,
        )
        if use_native_paintpoint:
            seg_result = {
                "success": True,
                "objects": info.get("native_seg_objects") or {},
            }
        else:
            seg_result = segmenter.segment_frames(
                info["clip_frames"],
                anchor_frame_idx=info["anchor_offset"],
                roi_render_mode=roi_render_mode,
                seed_pos_groups=info["pos_groups"],
                seed_neg_point=info["neg_point"],
                return_masks_by_frame=False,
            )
        if not seg_result.get("success"):
            continue

        seg_objects = seg_result.get("objects", {})
        if not seg_objects:
            continue

        raw_fidx = info["raw_frame_idx"]
        anchor_frame = info["clip_frames"][info["anchor_offset"]]
        phrase_tags = info["phrase_tags"]

        masks_meta = _mask_records(seg_objects, anchor_frame, phrase_tags)
        if not masks_meta:
            continue

        overlap_pairs = _overlap_pairs(masks_meta, hard_overlap_iou)
        if overlap_pairs is None:
            overlap_duplicate_skipped += 1
            continue
        if overlap_pairs:
            overlap_kept += 1

        clip_data.append(
            {
                "raw_frame_idx": raw_fidx,
                "anchor_frame": anchor_frame,
                "seg_objects": seg_objects,
                "pos_groups": info["pos_groups"],
                "neg_point": info["neg_point"],
                "masks_meta": masks_meta,
                "same_phrase_overlap_pairs": overlap_pairs,
            }
        )

    if overlap_kept or overlap_duplicate_skipped:
        tracking_diagnostic(
            "[sparse seg] Contact/overlap anchors: "
            f"kept {overlap_kept} frame(s) with same-phrase IoU > {_SAME_CLIP_IOU_THRESHOLD}; "
            f"skipped {overlap_duplicate_skipped} near-duplicate frame(s) with IoU >= {hard_overlap_iou}."
        )
    return clip_data


def _link_anchor_objects(
    clip_data: list[dict],
    phrase_to_objs: dict[str, list[dict]],
    frame_shape: tuple[int, int],
    fps: float,
) -> tuple[list[list[int | None]], dict[int, dict | None]]:
    """Link identities only within a phrase and assign instance names in first-seen order."""
    scene_h, scene_w = frame_shape
    fps_safe = max(float(fps or 30.0), 1.0)
    diag = math.sqrt(scene_w * scene_w + scene_h * scene_h)
    max_velocity = diag / fps_safe

    global_assignments: list[list[int | None]] = [[None] * len(c["masks_meta"]) for c in clip_data]
    next_offset = 0

    for phrase in phrase_to_objs:
        records = []
        records_index_map: list[tuple[int, list[int]]] = []
        for clip_idx, clip in enumerate(clip_data):
            sub_masks = []
            sub_index = []
            for mi, m in enumerate(clip["masks_meta"]):
                if m["phrase"] == phrase:
                    sub_masks.append(m)
                    sub_index.append(mi)
            if sub_masks:
                records.append({"raw_frame_idx": clip["raw_frame_idx"], "masks": sub_masks})
                records_index_map.append((clip_idx, sub_index))
        if not records:
            continue
        sub_assignments = link_anchor_identities(
            records,
            scene_w,
            scene_h,
            appearance_weight=0.3,
            max_velocity_px_per_frame=max_velocity,
        )
        max_local = max((gid for ids in sub_assignments for gid in ids), default=-1)
        for (clip_idx, sub_index), sa in zip(records_index_map, sub_assignments):
            for sub_pos, gid in zip(sub_index, sa):
                global_assignments[clip_idx][sub_pos] = next_offset + gid
        next_offset += max_local + 1

    gid_to_phrase: dict[int, str] = {}
    gid_first_seen: dict[int, int] = {}
    for clip, gids in zip(clip_data, global_assignments):
        for m, gid in zip(clip["masks_meta"], gids):
            if gid is None:
                continue
            gid_to_phrase[gid] = m["phrase"]
            if gid not in gid_first_seen:
                gid_first_seen[gid] = clip["raw_frame_idx"]

    gid_to_obj: dict[int, dict | None] = {}
    for phrase, objs_in_phrase in phrase_to_objs.items():
        phrase_gids = sorted(
            [g for g, p in gid_to_phrase.items() if p == phrase],
            key=lambda g: gid_first_seen[g],
        )
        for i, gid in enumerate(phrase_gids):
            gid_to_obj[gid] = objs_in_phrase[i] if i < len(objs_in_phrase) else None

    n_global = sum(1 for v in gid_to_obj.values() if v is not None)
    tracking_diagnostic(
        f"[sparse seg] Linked {n_global} global instance(s) across {len(clip_data)} anchor frames"
    )
    _emit_tracking_ui_event(
        "initial_grounding",
        grounding_stage="linking_anchors",
        current=len(clip_data),
        total=len(clip_data),
        instances=n_global,
        skippable=False,
    )
    return global_assignments, gid_to_obj


def _write_anchor_overlay(
    clip: dict,
    gids: list[int | None],
    gid_to_obj: dict[int, dict | None],
    debug_dir: str,
) -> None:
    colors = [
        (0, 255, 0),
        (0, 0, 255),
        (255, 0, 0),
        (0, 255, 255),
        (255, 0, 255),
        (255, 255, 0),
        (128, 0, 128),
        (0, 165, 255),
    ]
    raw_fidx = clip["raw_frame_idx"]
    anchor_frame = clip["anchor_frame"]
    masks_meta = clip["masks_meta"]
    pos_points = [pt for group in clip["pos_groups"] for pt in group]
    neg_point = clip["neg_point"]

    overlay = anchor_frame.copy()
    point_style = point_overlay_style(overlay)
    for j, m in enumerate(masks_meta):
        gid = gids[j]
        if gid is None:
            continue
        obj_def = gid_to_obj.get(gid)
        if obj_def is None:
            continue
        mask = m["mask"]
        color = colors[gid % len(colors)]
        mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
        mask_colored = np.zeros_like(overlay)
        for c in range(3):
            mask_colored[..., c] = np.where(mask_u8, color[c], 0)
        cv2.addWeighted(mask_colored, 0.4, overlay, 1.0, 0, overlay)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 2)
        cx, cy = m["centroid"]
        bbox = mask_bbox_xyxy(mask)
        if bbox is not None:
            cv2.rectangle(
                overlay,
                (int(round(bbox[0])), int(round(bbox[1]))),
                (int(round(bbox[2])), int(round(bbox[3]))),
                color,
                1,
            )
        cv2.putText(
            overlay,
            obj_def["name"],
            (int(cx), int(cy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            point_style.font_scale,
            color,
            point_style.text_outline_thickness,
        )
    for pt in pos_points:
        cv2.circle(overlay, (int(pt[0]), int(pt[1])), point_style.ring_radius, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(
            overlay,
            (int(pt[0]), int(pt[1])),
            point_style.ring_radius,
            (0, 0, 0),
            point_style.line_thickness,
            cv2.LINE_AA,
        )
    if neg_point:
        cv2.circle(
            overlay,
            (int(neg_point[0]), int(neg_point[1])),
            point_style.ring_radius,
            (0, 0, 255),
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            overlay,
            (int(neg_point[0]), int(neg_point[1])),
            point_style.ring_radius,
            (0, 0, 0),
            point_style.line_thickness,
            cv2.LINE_AA,
        )
    cv2.imwrite(os.path.join(debug_dir, f"frame_{raw_fidx:06d}_overlay.jpg"), overlay)


def _collect_anchor_crops(
    tracker: GroundingTracking,
    clip_data: list[dict],
    phrase_to_objs: dict[str, list[dict]],
    frame_shape: tuple[int, int],
    fps: float,
    debug_dir: str,
) -> dict[str, list[dict]]:
    """Index crops by instance, retaining each transform back to the source frame."""
    global_assignments, gid_to_obj = _link_anchor_objects(clip_data, phrase_to_objs, frame_shape, fps)
    objects_by_name: dict[str, list[dict]] = {}
    use_gemini_context_crops = False
    if str(getattr(tracker, "grounding_backend", "")).strip().lower() == "gemini":
        from tools.interactive.gemini_pointing import (
            context_crop_from_mask,
            gemini_crop_mode,
        )

        pointer = getattr(tracker, "gemini_pointer", None)
        use_gemini_context_crops = (getattr(pointer, "crop_mode", None) or gemini_crop_mode()) == "context"

    for clip, gids in zip(clip_data, global_assignments):
        raw_fidx = clip["raw_frame_idx"]
        anchor_frame = clip["anchor_frame"]
        seg_objects = clip["seg_objects"]
        masks_meta = clip["masks_meta"]
        _write_anchor_overlay(clip, gids, gid_to_obj, debug_dir)
        for m, gid in zip(masks_meta, gids):
            obj_def = gid_to_obj.get(gid)
            if obj_def is None:
                continue
            name = obj_def["name"]
            obj_data = seg_objects[m["local_id"]]
            crop = obj_data["crop"]
            transform = obj_data["transform"]
            if use_gemini_context_crops and m.get("mask") is not None:
                context_crop = context_crop_from_mask(anchor_frame, m.get("mask"))
                if context_crop is not None:
                    crop, (cx1, cy1, cx2, cy2) = context_crop
                    transform = dict(transform or {})
                    transform.update(
                        {
                            "roi_offset_x": 0,
                            "roi_offset_y": 0,
                            "crop_x1": cx1,
                            "crop_y1": cy1,
                            "crop_x2": cx2,
                            "crop_y2": cy2,
                            "missing": False,
                            "crop_mode": "context",
                        }
                    )
            bbox = mask_bbox_xyxy(m.get("mask"))
            cv2.imwrite(
                os.path.join(debug_dir, f"frame_{raw_fidx:06d}_{name}_crop.jpg"),
                crop,
            )
            objects_by_name.setdefault(name, []).append(
                {
                    "crop": crop,
                    "transform": transform,
                    "raw_frame_idx": raw_fidx,
                    "bbox": bbox,
                    "mask": m.get("mask"),
                }
            )
    return objects_by_name


def _map_crop_points(
    entries: list[dict],
    points_list: list,
    label_order: list[str],
    total_frames: int,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Project sparse crop detections into full-length arrays indexed by video frame."""
    anchor_coords = np.full((total_frames, len(label_order) * 2), np.nan, dtype=np.float32)
    object_boxes = np.full((total_frames, 4), np.nan, dtype=np.float32)
    object_masks_by_frame: dict[int, np.ndarray] = {}
    for entry_idx, entry in enumerate(entries):
        raw_fidx = entry["raw_frame_idx"]
        bbox = entry.get("bbox")
        if bbox is not None and len(bbox) == 4:
            object_boxes[raw_fidx] = np.asarray(bbox, dtype=np.float32)
        mask = entry.get("mask")
        if mask is not None:
            mask_arr = (np.asarray(mask) > 0).astype(np.uint8)
            if mask_arr.ndim == 2 and mask_arr.any():
                object_masks_by_frame[int(raw_fidx)] = mask
        transform = entry["transform"]
        if entry_idx >= len(points_list):
            continue
        pts = points_list[entry_idx]
        pts_dict = {}
        for label, (x, y) in pts:
            pts_dict[normalize_feature_name(label)] = (x, y)
        for lbl_idx, lbl in enumerate(label_order):
            key = normalize_feature_name(lbl)
            if key in pts_dict:
                roi_x, roi_y = pts_dict[key]
                raw_pt = VideoSegmenter.map_roi_point_to_raw([roi_x, roi_y], transform)
                anchor_coords[raw_fidx, lbl_idx * 2] = raw_pt[0]
                anchor_coords[raw_fidx, lbl_idx * 2 + 1] = raw_pt[1]
    return anchor_coords, object_boxes, object_masks_by_frame


def _ground_instance_crops(
    tracker: GroundingTracking,
    tracking_objects: list[dict],
    objects_by_name: dict[str, list[dict]],
    frames_by_index: dict[int, np.ndarray],
    total_frames: int,
    paintpoint_stage_root: str,
    *,
    manual_backend: bool,
    use_native_paintpoint: bool,
) -> dict[str, dict]:
    """Ground each named instance and restore temporary model inputs between instances."""
    per_object_anchors: dict[str, dict] = {}
    for obj_def in tracking_objects:
        name = obj_def["name"]
        if name not in objects_by_name and not manual_backend:
            tracking_diagnostic(f"[sparse seg] Instance '{name}' had no segmented anchors; skipping")
            continue
        entries = objects_by_name.get(name, [])
        keypoints = obj_def["keypoints"]
        feature_tuples = [
            (kp.get("name", "feature"), kp.get("description") or f"Point to the {kp.get('name', 'feature')}")
            for kp in keypoints
        ]
        roi_prompt = _build_roi_prompt(
            keypoints,
            use_normalized_coords=getattr(tracker, "grounding_backend", "gemini")
            not in {"molmo", "paintpoint", "gemini"},
        )

        kp_names = [kp.get("name", "feature") for kp in keypoints]
        unordered_keypoint_groups = tracking_object_unordered_keypoint_groups(obj_def)
        original_paintpoint_examples = getattr(tracker, "paintpoint_manual_examples", None)
        has_manual_examples = (
            use_native_paintpoint
            and bool(getattr(tracker, "paintpoint_use_manual_examples", False))
            and original_paintpoint_examples
        )
        if has_manual_examples:
            entries = _expand_paintpoint_entries_for_manual_examples(
                list(original_paintpoint_examples),
                entries,
                frames_by_index,
                point_labels=kp_names,
                object_name=name,
            )
        crops = [e["crop"] for e in entries]
        tracking_diagnostic(f"[sparse seg] Grounding {len(crops)} crops for '{name}' ({kp_names})")
        _emit_tracking_ui_event(
            "initial_grounding",
            grounding_stage="grounding_keypoints",
            current=0,
            total=len(crops),
            object=name,
            keypoint_count=len(kp_names),
            skippable=False,
        )
        if use_native_paintpoint:
            grounder = getattr(tracker, "paintpoint_grounder", None)
            if grounder is not None and hasattr(grounder, "set_stage_output_dir"):
                safe_name = grounder._safe_stage_part(name, fallback="object")
                grounder.set_stage_output_dir(os.path.join(paintpoint_stage_root, safe_name))
        original_refinement_frames = getattr(tracker, "paintpoint_refinement_frames_bgr", None)
        original_refinement_origins = getattr(tracker, "paintpoint_refinement_origins_xy", None)
        if has_manual_examples:
            tracker.paintpoint_manual_examples = _paintpoint_manual_examples_for_object_crops(
                list(original_paintpoint_examples),
                entries,
                point_labels=kp_names,
                object_name=name,
            )
        if use_native_paintpoint:
            tracker.paintpoint_refinement_frames_bgr = [
                frames_by_index.get(int(entry.get("raw_frame_idx", 0) or 0)) for entry in entries
            ]
            tracker.paintpoint_refinement_origins_xy = [
                [
                    float((entry.get("transform") or {}).get("crop_x1", 0)),
                    float((entry.get("transform") or {}).get("crop_y1", 0)),
                ]
                for entry in entries
            ]
        original_gemini_segmented = getattr(tracker, "gemini_segmented_crops", False)
        original_gemini_subject = getattr(tracker, "gemini_subject", None)
        tracker.gemini_segmented_crops = True
        tracker.gemini_subject = obj_def["phrase"]
        try:
            points_list = (
                tracker._ground_standard_frames(
                    crops,
                    feature_tuples,
                    prompt=roi_prompt,
                    unordered_groups=unordered_keypoint_groups,
                )
                if crops
                else []
            )
        finally:
            tracker.gemini_segmented_crops = original_gemini_segmented
            tracker.gemini_subject = original_gemini_subject
            if original_paintpoint_examples is not None:
                tracker.paintpoint_manual_examples = original_paintpoint_examples
            tracker.paintpoint_refinement_frames_bgr = original_refinement_frames
            tracker.paintpoint_refinement_origins_xy = original_refinement_origins
        _emit_tracking_ui_event(
            "initial_grounding",
            grounding_stage="grounding_keypoints",
            current=len(crops),
            total=len(crops),
            object=name,
            keypoint_count=len(kp_names),
            skippable=False,
        )

        label_order = list(kp_names)
        prefixed_labels = [f"{name}_{lbl}" for lbl in label_order]

        anchor_coords, object_boxes, object_masks_by_frame = _map_crop_points(
            entries, points_list, label_order, total_frames
        )
        per_object_anchors[name] = {
            "label_order": prefixed_labels,
            "anchor_coords": anchor_coords,
            "object_boxes": object_boxes,
            "object_masks_by_frame": object_masks_by_frame,
            "phrase": obj_def["phrase"],
            "unordered_keypoint_groups": unordered_keypoint_groups,
        }
    return per_object_anchors
