"""Presentation/formatting helpers for the pointing_tool response.

Pure functions that shape a pointing run's result into the agent-facing
ToolMessage text, the QA prompt, and the structured details payload. No state,
no I/O — formatting only.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

from tools.interactive.overlay_style import MASK_QA_LAYOUT


def _pointing_visual_qa_prompt(
    *,
    qa_kind: str,
    point_labels: list[str],
    segmentation_labels: list[str],
    image_roles: list[str] | None = None,
) -> str:
    point_text = (
        "\n".join(f"P{index} = {label}" for index, label in enumerate(point_labels, start=1))
        if point_labels
        else "none"
    )
    mask_text = ", ".join(segmentation_labels) if segmentation_labels else "none"
    header = (
        "You are QA-reviewing a BehaveAgent pointing_tool overlay. "
        "Judge whether the output is semantically fit for its intended downstream quantitative analysis.\n\n"
        f"Requested point-marker mapping:\n{point_text}\n"
        f"Requested static masks/shapes: {mask_text}\n\n"
    )
    if image_roles:
        header += (
            "Artifact layout (the image order is authoritative):\n"
            + "\n".join(f"- Image {index}: {role}" for index, role in enumerate(image_roles, start=1))
            + "\n\nReturn one QA_STATUS verdict per image in this same order. "
            "Do not merge or transfer a defect from one artifact to another.\n\n"
        )
    if qa_kind == "points":
        return (
            header + "This is a clean requested-point overlay. Check only the saturated colored "
            "point markers and their compact P1/P2/... IDs. Judge each marker against the "
            "mapped landmark, corner, edge, center, or object. PASS harmless localization "
            "imprecision that would not materially affect the intended use; do not require "
            "pixel-perfect placement or infer a pixel threshold from marker size. Use PARTIAL "
            "when the point remains usable with a material but non-blocking caveat. FAIL only "
            "a missing, swapped, wrong-target, or materially biased point that is unusable for "
            "the intended analysis. For thick boundaries or walls, identify the requested "
            "physical surface rather than assuming the outermost visible rim is correct. "
            "Do not require or evaluate masks."
        )
    if qa_kind == "masks":
        return (
            header + "For source/mask/overlay panels, the three aligned views are one candidate: "
            "left is the unannotated source, middle is the binary mask (white selects pixels), "
            "and right is its magenta overlay. Return ONE verdict for the entire image, not "
            "one verdict per subpanel. Use the binary view to distinguish an absent mask from "
            "a colored overlay that is hard to see. A completely black mask is absent. "
            "These are clean segmentation-mask overlays. Check only whether every requested "
            "mask selects its named object, zone, or body part at the requested semantic scope. "
            "Minor contour roughness, small holes, or modest harmless spill should PASS; do not "
            "require pixel-perfect boundaries. FAIL only absent, wrong-target, substantially "
            "wrong-scope, merged-target, or substantially contaminated masks. A correct target "
            "with a material but non-blocking limitation is PARTIAL and remains usable with a "
            "caveat. Point prompts are internal grounding "
            "details and are not requested outputs; do not require or evaluate them. "
            "Use the authoritative image role above to determine what each image should contain. "
            "In a single-mask overlay, only the explicitly named target should be colored; all "
            "other requested targets being uncolored is expected and must not be reported as an "
            "absent or swapped mask."
        )
    return (
        header + "The images contain separate clean requested-point and segmentation-mask overlays. "
        "Evaluate each artifact according to its type and use the P1/P2/... mapping for requested "
        "points. For both points and masks, PASS minor visible imprecision that would not materially "
        "affect the intended analysis; do not require pixel-perfect placement or boundaries. Use "
        "PARTIAL for an output that remains usable with a material caveat, and reserve FAIL for a "
        "blocking semantic or localization error. Do not treat segmentation prompt seeds or "
        "exclusion points as requested landmarks."
    )


def _pointing_missing_warning_lines(
    point_count: int,
    missing_count: int,
    segmentation_succeeded: bool = False,
) -> list[str]:
    """Loud, actionable header when the grounder returned nothing usable.

    Without this the tool returns a metadata blob full of NaNs that reads like a
    success, and the agent re-reads it in the REPL instead of switching tactics.
    """
    if point_count <= 0 or missing_count < point_count:
        return []
    lines = [
        f"POINTING_FOUND_NO_POINTS: the grounder returned 0 of {point_count} requested point(s) on this media.",
        "  Do NOT retry the same target phrases or re-read this metadata in the REPL — those coordinates do not exist.",
        "  Try, in order: (1) for pose/orientation/heading over time use `tracking_and_pose_estimation` with explicit keypoints;",
        "  (2) crop or zoom to the subject, or pick a clearer frame, then re-run pointing;",
        "  (3) use simpler, more visually literal target phrases.",
    ]
    if segmentation_succeeded:
        lines.append(
            "  A region mask DID succeed — complete its required visual QA first; after a "
            "PASS or PARTIAL disposition, derive points with `load_pointing_mask(label)` + "
            "`mask_to_bbox`/centroid in the REPL instead of re-grounding."
        )
    return lines


def _format_batch_coordinate_table(frames: list, *, max_frames: int = 40) -> tuple[list[str], int]:
    """Render a compact per-frame pixel-coordinate table for a pointing batch.

    Returns (lines, omitted_frame_count). The agent can relay these directly
    instead of re-opening the points JSON, which is the whole point of a
    "return pixel coordinates" request.
    """
    if not isinstance(frames, list) or not frames:
        return [], 0
    ordered = sorted(
        (f for f in frames if isinstance(f, dict)),
        key=lambda f: f.get("frame_index", 0),
    )
    lines: list[str] = []
    for frame in ordered[:max_frames]:
        parts = []
        for pt in frame.get("returned_points") or []:
            if not isinstance(pt, dict):
                continue
            label = pt.get("label") or pt.get("requested_target") or "point"
            if pt.get("missing"):
                parts.append(f"{label}=missing")
                continue
            x, y = pt.get("x_px"), pt.get("y_px")
            if x is None or y is None:
                parts.append(f"{label}=missing")
            else:
                parts.append(f"{label}=({int(round(float(x)))}, {int(round(float(y)))})")
        lines.append(f"  - frame {frame.get('frame_index')}: " + " ".join(parts))
    omitted = max(0, len(ordered) - max_frames)
    return lines, omitted


def _pointing_qa_plan(
    artifacts_meta: dict,
    *,
    point_labels: list[str],
    segmentation_labels: list[str],
    qa_mode: str = "auto",
) -> dict:
    """Build a typed QA plan from clean output artifacts.

    Segmentation prompt seeds/negative points are deliberately excluded. They
    are implementation diagnostics, not requested point outputs.
    """
    point_paths: list[str] = []
    combined_mask_entry: tuple[str, str] | None = None
    individual_mask_entries: list[tuple[str, str]] = []

    def add(paths: list[str], path: object) -> None:
        if isinstance(path, str) and path and path not in paths:
            paths.append(path)

    add(point_paths, artifacts_meta.get("points_overlay"))
    combined_path = artifacts_meta.get("segmentation_overlay")
    if isinstance(combined_path, str) and combined_path:
        combined_mask_entry = (
            combined_path,
            "combined-mask overlay containing all requested masks "
            f"({', '.join(segmentation_labels) if segmentation_labels else 'requested targets'}); "
            f"file `{os.path.basename(combined_path)}`",
        )
    for index, item_artifacts in enumerate(artifacts_meta.get("segmentations") or []):
        if isinstance(item_artifacts, dict):
            path = item_artifacts.get("segmentation_overlay")
            if not isinstance(path, str) or not path:
                continue
            label = segmentation_labels[index] if index < len(segmentation_labels) else f"mask {index + 1}"
            if path not in {entry[0] for entry in individual_mask_entries}:
                layout = item_artifacts.get("segmentation_overlay_layout")
                role = (
                    f"source/mask/overlay QA panel for `{label}` only; aligned source, "
                    "white-on-black mask, and magenta overlay; one verdict for this candidate"
                    if layout == MASK_QA_LAYOUT
                    else f"single-mask overlay for `{label}` only; other targets must remain uncolored"
                )
                individual_mask_entries.append(
                    (
                        path,
                        f"{role}; file `{os.path.basename(path)}`",
                    )
                )
    # Per-target overlays are the authoritative QA evidence because every image
    # has exactly one semantic target. The combined overlay remains a generated
    # artifact, but is only the QA fallback when no individual overlays exist.
    # This prevents a redundant overview from keeping an otherwise complete
    # per-mask review transaction pending.
    mask_entries = (
        individual_mask_entries
        if individual_mask_entries
        else [combined_mask_entry]
        if combined_mask_entry is not None
        else []
    )
    mask_paths = [path for path, _role in mask_entries]

    requested_mode = str(qa_mode or "auto").strip().lower().replace("-", "_")
    if requested_mode not in {"auto", "points", "masks", "both"}:
        raise ValueError("qa_mode must be one of: auto, points, masks, both.")
    if requested_mode == "auto":
        # Mask requests commonly also pass the same targets for grounding.
        # Those points are intermediate inputs, so masks take precedence.
        kind = "masks" if mask_paths else "points"
    else:
        kind = requested_mode

    if kind == "points" and not point_paths:
        kind = "masks" if mask_paths else "points"
    elif kind == "masks" and not mask_paths:
        kind = "points" if point_paths else "masks"
    elif kind == "both" and not (point_paths and mask_paths):
        kind = "masks" if mask_paths else "points"

    if kind == "points":
        image_paths = point_paths
        image_roles = [f"requested-point overlay; file `{os.path.basename(path)}`" for path in point_paths]
        analysis_goal = "qa_pointing_landmarks"
        active_point_labels = point_labels
        active_segmentation_labels: list[str] = []
    elif kind == "masks":
        image_paths = mask_paths
        image_roles = [role for _path, role in mask_entries]
        analysis_goal = "qa_segmentation_masks"
        active_point_labels = []
        active_segmentation_labels = segmentation_labels
    else:
        image_paths = point_paths + [path for path in mask_paths if path not in point_paths]
        image_roles = [
            f"requested-point overlay; file `{os.path.basename(path)}`" for path in point_paths
        ] + [role for path, role in mask_entries if path not in point_paths]
        analysis_goal = "qa_pointing_outputs"
        active_point_labels = point_labels
        active_segmentation_labels = segmentation_labels

    return {
        "kind": kind,
        "analysis_goal": analysis_goal,
        "image_paths": image_paths,
        "point_labels": list(active_point_labels),
        "segmentation_labels": list(active_segmentation_labels),
        "image_roles": image_roles,
        "custom_prompt": _pointing_visual_qa_prompt(
            qa_kind=kind,
            point_labels=list(active_point_labels),
            segmentation_labels=list(active_segmentation_labels),
            image_roles=image_roles,
        ),
    }


def _pointing_tool_details_payload(
    *,
    image_path: str,
    frame_index: int,
    targets: Optional[List[str]],
    segmentation_target: Optional[str],
    segmentation_targets: Optional[List[str]],
    backend: str,
    result: dict,
    metadata: dict,
) -> dict:
    artifacts_meta = metadata.get("artifacts") if isinstance(metadata, dict) else {}
    media = metadata.get("media") if isinstance(metadata, dict) else {}
    target_rows = metadata.get("targets") if isinstance(metadata, dict) else []
    returned_rows = metadata.get("returned_points") if isinstance(metadata, dict) else []
    segmentations = metadata.get("segmentations") if isinstance(metadata, dict) else []

    def _point_row(item: dict) -> dict:
        return {
            key: item.get(key)
            for key in (
                "label",
                "description",
                "requested_target",
                "returned_label",
                "label_match",
                "x_px",
                "y_px",
                "x_norm_999",
                "y_norm_999",
                "missing",
                "source",
                "matched_requested_label",
            )
            if item.get(key) is not None
        }

    def _segmentation_row(item: dict) -> dict:
        artifacts = item.get("artifacts") or {}
        row = {
            key: item.get(key)
            for key in ("target", "label", "area_px", "bbox_xyxy", "centroid_px", "iou", "quality_warning")
            if item.get(key) is not None
        }
        row["qa_artifacts"] = {
            key: value
            for key, value in artifacts.items()
            if key == "segmentation_overlay" and isinstance(value, str) and value
        }
        loader_label = str(row.get("label") or row.get("target") or "mask")
        row["qa_status"] = "PENDING"
        row["analysis_access"] = {
            "available_after": "PASS_OR_PARTIAL_VISUAL_QA",
            "loader": f"load_pointing_mask({json.dumps(loader_label)})",
            "raw_storage_is_not_an_analysis_input": True,
        }
        return row

    return {
        "request": {
            "image_path": image_path,
            "resolved_media_path": result.get("media_path"),
            "source_type": media.get("source_type"),
            "frame_index": media.get("frame_index", frame_index),
            "targets": list(targets or []),
            "segmentation_target": segmentation_target,
            "segmentation_targets": list(segmentation_targets or []),
        },
        "backend": metadata.get("grounding_backend", backend) if isinstance(metadata, dict) else backend,
        "metadata_path": result.get("metadata_path"),
        "artifacts": {
            key: value
            for key, value in (artifacts_meta or {}).items()
            if key in {"source_image", "points_overlay", "segmentation_overlay"}
            and isinstance(value, str)
            and value
        },
        "points": [_point_row(item) for item in list(target_rows or [])[:24] if isinstance(item, dict)],
        "returned_points": [
            _point_row(item) for item in list(returned_rows or [])[:24] if isinstance(item, dict)
        ],
        "segmentations": [
            _segmentation_row(item) for item in list(segmentations or [])[:12] if isinstance(item, dict)
        ],
    }


def _pointing_segmentation_label(item: dict) -> str | None:
    label = item.get("target") or item.get("label")
    return str(label) if label else None


def _append_pointing_mask_details(
    lines: list[str],
    item: dict,
    *,
    indent: str,
    label: str,
) -> None:
    lines.append(f"{indent}- area_px: {item.get('area_px')}")
    lines.append(f"{indent}- bbox_xyxy: {item.get('bbox_xyxy')}")
    lines.append(f"{indent}- centroid_px: {item.get('centroid_px')}")
    if item.get("iou") is not None:
        lines.append(f"{indent}- mask_iou: {item.get('iou'):.3f}")
    selection = item.get("sam_selection") or {}
    if selection:
        lines.append(
            f"{indent}- prompt_score: "
            f"pos={selection.get('positive_hit_fraction', 0.0):.2f}, "
            f"neg={selection.get('negative_hit_fraction', 0.0):.2f}, "
            f"area={selection.get('area_fraction', 0.0):.3f}"
        )
    if item.get("quality_warning"):
        lines.append(f"{indent}- warning: {item.get('quality_warning')}")
    artifacts = item.get("artifacts") or {}
    mask_h5d = artifacts.get("segmentation_mask_h5d")
    overlay_path = artifacts.get("segmentation_overlay")
    if mask_h5d:
        lines.append(
            f"{indent}- analysis_access: blocked until required visual QA returns "
            "PASS or PARTIAL; do not open the raw mask file directly"
        )
        lines.append(
            f"{indent}- after_qa_python_access: `load_pointing_mask({json.dumps(str(label))})['mask']`"
        )
        lines.append(
            f"{indent}- after_qa_polygon_access: "
            f"`mask_to_polygon(load_pointing_mask({json.dumps(str(label))})['mask'])` "
            "(returns [[x, y], ...]); bbox_xyxy above is already provided."
        )
    if overlay_path:
        lines.append(f"{indent}- overlay: `{overlay_path}`")


def _append_pointing_segmentation_lines(
    lines: list[str],
    *,
    segmentations: list[dict],
    fallback_segmentation: dict,
    fallback_target: str | None,
) -> None:
    if segmentations:
        lines.append(f"- Static masks: {len(segmentations)}")
        max_masks_to_show = 6
        for item in segmentations[:max_masks_to_show]:
            target = item.get("target") or item.get("label") or "segmentation"
            lines.append(f"  - `{target}`:")
            _append_pointing_mask_details(
                lines,
                item,
                indent="    ",
                label=str(item.get("label") or target),
            )
        if len(segmentations) > max_masks_to_show:
            lines.append(f"  - ...and {len(segmentations) - max_masks_to_show} more mask(s)")
        return

    if fallback_target:
        lines.append(f"- Segmentation target: `{fallback_target}`")
        if fallback_segmentation:
            _append_pointing_mask_details(
                lines,
                fallback_segmentation,
                indent="  ",
                label=str(fallback_segmentation.get("label") or fallback_target),
            )


def format_pointing_disposition(public_disposition: dict) -> str:
    """Explain which masks and points remain available after inspection."""
    retained = public_disposition.get("retained_masks") or []
    limited = public_disposition.get("limited_masks") or []
    deleted = public_disposition.get("deleted_masks") or []
    unresolved = public_disposition.get("unresolved_masks") or []
    retained_points = public_disposition.get("retained_points") or []
    limited_points = public_disposition.get("limited_points") or []
    blocked_points = public_disposition.get("blocked_points") or []
    disposition_lines = ["", "### Pointing Artifact Disposition:"]
    limited_set = set(limited)
    fully_retained = [label for label in retained if label not in limited_set]
    if fully_retained:
        disposition_lines.append(
            "- Retained usable mask(s): " + ", ".join(f"`{label}`" for label in fully_retained)
        )
    if limited:
        disposition_lines.append(
            "- Retained usable mask(s) with a QA limitation: "
            + ", ".join(f"`{label}`" for label in limited)
            + ". Use with the stated visual-inspection caveat."
        )
    if deleted:
        disposition_lines.append("- Deleted failed mask(s): " + ", ".join(f"`{label}`" for label in deleted))
    if unresolved:
        disposition_lines.append(
            "- Preserved but blocked pending clearer QA: " + ", ".join(f"`{label}`" for label in unresolved)
        )
    limited_point_set = set(limited_points)
    fully_retained_points = [label for label in retained_points if label not in limited_point_set]
    if fully_retained_points:
        disposition_lines.append(
            "- Retained usable point(s): " + ", ".join(f"`{label}`" for label in fully_retained_points)
        )
    if limited_points:
        disposition_lines.append(
            "- Retained usable point(s) with a QA limitation: "
            + ", ".join(f"`{label}`" for label in limited_points)
            + ". Use with the stated visual-inspection caveat."
        )
    if blocked_points:
        disposition_lines.append(
            "- Blocked point(s) pending corrected grounding/QA: "
            + ", ".join(f"`{label}`" for label in blocked_points)
        )
    deleted_count = int(public_disposition.get("deleted_artifact_count") or 0)
    if deleted_count:
        disposition_lines.append(f"- Removed generated file(s): {deleted_count}")
    if deleted:
        disposition_lines.append(
            "- Next step: rerun pointing only for the deleted mask(s); "
            "passing masks remain available to analysis loaders."
        )
    if unresolved:
        disposition_lines.append(
            "- Next step: inspect each unresolved mask overlay separately before downstream use."
        )
    if blocked_points:
        disposition_lines.append(
            "- Next step: rerun or correct only the blocked point landmarks; passing masks remain available."
        )
    return "\n".join(disposition_lines) + "\n"
