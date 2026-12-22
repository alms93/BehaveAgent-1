"""Publish pointing results, visual checks and pending reviews to the session."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException
from langgraph.types import Command

from core import state_store
from core.message_utils import POINTING_TOOL_DETAILS_PREFIX, POINTING_TOOL_NAME
from core.runtime_settings import optional_tool_enabled
from core.state_utils import compact_analysis_data_inplace, set_pending_action
from tools.interactive.corner_geometry import (
    _corner_input_from_pointing,
    _multi_video_corner_qa,
)
from tools.interactive.pointing_presentation import (
    _append_pointing_segmentation_lines,
    _format_batch_coordinate_table,
    _pointing_missing_warning_lines,
    _pointing_qa_plan,
    _pointing_segmentation_label,
    _pointing_tool_details_payload,
)
from tools.interactive.pointing_tool import (
    merge_pointing_summary_store,
    summarize_pointing_result_for_state,
)
from tools.interactive.segmentation_results import _pointing_mask_qa_records


def _pointing_command(
    tool_call_id: str,
    analysis_data: dict,
    lines: list[str],
    details: dict,
    artifacts: list,
) -> Command:
    """Send a readable summary and the structured payload used by the desktop client."""
    lines.append(f"{POINTING_TOOL_DETAILS_PREFIX} {json.dumps(details, ensure_ascii=True)}")
    return Command(
        update={
            "messages": [
                ToolMessage(
                    content="\n".join(lines),
                    tool_call_id=tool_call_id,
                    name=POINTING_TOOL_NAME,
                    artifact=artifacts,
                )
            ],
            "analysis_data": analysis_data,
        }
    )


def _copy_pointing_store(context: dict) -> dict:
    return {
        key: dict(context.get(key) or {})
        for key in ("pointing_points", "pointing_points_superseded", "pointing_masks")
    }


def _publish_pointing_store(context: dict, store: dict) -> None:
    for key in ("pointing_results", "pointing_points", "pointing_points_superseded", "pointing_masks"):
        context[key] = store.get(key, {})


def multi_video_pointing_command(
    *,
    state: Dict,
    tool_call_id: str,
    analysis_data: dict,
    outcome: dict,
    backend: str,
    video_paths: List[str],
    targets: Optional[List[str | Dict[str, str]]],
    segmentation_target: Optional[str | Dict[str, str]],
    segmentation_targets: Optional[List[str | Dict[str, str]]],
    frame_index: int,
    qa_mode: str,
) -> Command:
    """Combine the successful videos and preserve diagnostics for failed ones."""
    video_results = outcome.get("video_results") or []
    failures = outcome.get("failures") or []
    if not video_results:
        details = "; ".join(
            f"`{os.path.basename(str(item.get('video_path')))}`: {item.get('error')}" for item in failures
        )
        raise ToolException(f"Multi-video pointing failed for all {len(failures)} video(s): {details}")

    review_enabled = bool(analysis_data.get("review_anchors_before_tracking", False))
    analysis_context = state_store.memory(analysis_data)
    pointing_store = _copy_pointing_store(analysis_context)

    per_video_rows: list[dict] = []
    qa_image_paths: list[str] = []
    qa_image_roles: list[str] = []
    combined_mask_records: list[dict] = []
    combined_mask_cleanup: list[str] = []
    metadata_paths: list[str] = []
    media_paths: list[str] = []
    union_point_labels: dict[str, None] = {}
    union_seg_labels: dict[str, None] = {}
    review_bundles: list[tuple[dict, str]] = []
    artifacts_all: list = []
    qa_kind = qa_goal = qa_prompt = None
    total_points = total_missing = total_masks = 0
    video_overlays: dict[str, list[str]] = {}
    corner_inputs: list[dict] = []
    for item in video_results:
        result = item["result"]
        pointing_store = merge_pointing_summary_store(
            pointing_store, summarize_pointing_result_for_state(result)
        )
        metadata = result.get("metadata") or {}
        target_rows = [row for row in metadata.get("targets") or [] if isinstance(row, dict)]
        segmentations = [row for row in metadata.get("segmentations") or [] if isinstance(row, dict)]
        point_labels = [
            str(row.get("requested_target") or row.get("description") or row.get("label"))
            for row in target_rows
            if row.get("requested_target") or row.get("description") or row.get("label")
        ]
        segmentation_labels = [
            label for row in segmentations for label in [_pointing_segmentation_label(row)] if label
        ]
        qa_plan = _pointing_qa_plan(
            metadata.get("artifacts") or {},
            point_labels=point_labels,
            segmentation_labels=segmentation_labels,
            qa_mode=qa_mode,
        )
        video_name = os.path.basename(str(result.get("media_path") or item.get("video_path")))
        video_overlays[video_name] = list(qa_plan["image_paths"])
        corner_inputs.append(_corner_input_from_pointing(video_name, metadata, target_rows))
        for path, role in zip(qa_plan["image_paths"], qa_plan["image_roles"]):
            qa_image_paths.append(path)
            qa_image_roles.append(f"`{video_name}` — {role}")
        mask_records, mask_cleanup = _pointing_mask_qa_records(metadata)
        combined_mask_records.extend(mask_records)
        combined_mask_cleanup.extend(mask_cleanup)
        metadata_paths.append(str(result.get("metadata_path")))
        media_paths.append(str(result.get("media_path")))
        union_point_labels.update(dict.fromkeys(qa_plan["point_labels"]))
        union_seg_labels.update(dict.fromkeys(qa_plan["segmentation_labels"]))
        qa_kind = qa_kind or qa_plan["kind"]
        qa_goal = qa_goal or qa_plan["analysis_goal"]
        qa_prompt = qa_prompt or qa_plan["custom_prompt"]
        missing = sum(1 for row in target_rows if row.get("missing"))
        total_points += len(target_rows)
        total_missing += missing
        total_masks += len(segmentations)
        artifacts_all.extend(result.get("artifacts") or [])
        per_video_rows.append(
            {
                "video_path": item.get("video_path"),
                "video_name": video_name,
                "metadata_path": result.get("metadata_path"),
                "point_count": len(target_rows),
                "missing_count": missing,
                "mask_count": len(segmentations),
            }
        )
        if review_enabled and (target_rows or segmentations):
            from core.pointing_review import build_pointing_review_bundle

            review_bundles.append(build_pointing_review_bundle(result))

    _publish_pointing_store(analysis_context, pointing_store)
    corner_qa = _multi_video_corner_qa(corner_inputs, video_overlays, metadata_paths)
    if corner_qa is not None:
        analysis_context["pointing_corner_check"] = corner_qa["checks"]
        if qa_image_paths:
            qa_image_paths = list(corner_qa["image_paths"])
            qa_image_roles = list(corner_qa["image_roles"])
            qa_prompt = (qa_prompt or "") + (
                "\nCorner contact sheets: each row is one video and each tile is a zoomed crop "
                "around one requested corner (tl, tr, br, bl); the red cross is the pointed "
                "location. Judge whether every cross sits on the requested corner."
            )

    visual_inspect_enabled = optional_tool_enabled(analysis_data.get("_settings"), "visual_inspect_tool")
    if qa_image_paths:
        analysis_context["pointing_visual_qa"] = {
            "status": "pending",
            "kind": qa_kind,
            "analysis_goal": qa_goal,
            "image_paths": qa_image_paths,
            "metadata_path": metadata_paths[0],
            "metadata_paths": metadata_paths,
            "media_path": media_paths[0],
            "media_paths": media_paths,
            "frame_index": frame_index,
            "targets": list(union_point_labels),
            "segmentation_targets": list(union_seg_labels),
            "image_roles": qa_image_roles,
            "mask_records": combined_mask_records,
            "generated_mask_paths": combined_mask_cleanup,
            "custom_prompt": (qa_prompt or "")
            + (
                f"\nThese overlays come from {len(video_results)} videos of one "
                "identical setup. Judge every video's overlay independently and "
                "return one QA_STATUS line per image."
            ),
        }
    else:
        analysis_context.pop("pointing_visual_qa", None)

    manual_review_request = None
    if review_enabled and review_bundles:
        from core.pointing_review import build_multi_pointing_review_request

        manual_review_request = build_multi_pointing_review_request(review_bundles)
        set_pending_action(analysis_data, "pointing_review", manual_review_request)

    compact_analysis_data_inplace(analysis_data)
    state["analysis_data"] = analysis_data

    lines = [
        f"Multi-video pointing complete: {len(video_results)}/{len(video_paths)} "
        f"video(s) grounded on frame {frame_index}.",
        f"- Backend: `{backend}`",
    ]
    missing_warning = _pointing_missing_warning_lines(total_points, total_missing, total_masks > 0)
    if missing_warning:
        lines[1:1] = missing_warning
    if corner_qa is not None:
        flagged = {name: res for name, res in corner_qa["checks"].items() if res["status"] == "FLAG"}
        lines.append(
            f"- Corner shape check: {len(corner_qa['checks']) - len(flagged)} OK, {len(flagged)} flagged; "
            f"visual QA uses {len(corner_qa['sheets'])} corner contact sheet(s)"
            + (" plus the full overlays of flagged videos." if flagged else ".")
        )
        for name, res in list(flagged.items())[:12]:
            lines.append(f"  - `{name}`: {'; '.join(res['issues'])}")
    lines.append("- Per-video results:")
    for row in per_video_rows:
        mask_part = f", {row['mask_count']} mask(s)" if row["mask_count"] else ""
        lines.append(
            f"  - `{row['video_name']}`: "
            f"{row['point_count'] - row['missing_count']}/{row['point_count']} points"
            f"{mask_part} -> `{row['metadata_path']}`"
        )
    for item in failures:
        lines.append(f"  - `{os.path.basename(str(item.get('video_path')))}`: FAILED — {item.get('error')}")
    lines.append(
        f"- Totals: {total_points - total_missing}/{total_points} points grounded, "
        f"{total_masks} mask(s), {len(failures)} failed video(s)"
    )
    if manual_review_request is not None:
        lines.append("- Manual review: required before downstream analysis")
        lines.append(
            "  - One review covers every video; the editor pages between "
            "videos with Prev/Next (GUI opens it automatically; CLI: `/reviews`)."
        )
        if total_masks:
            lines.append(
                "  - analysis_access: masks remain intentionally unavailable to "
                "`load_pointing_mask(...)` until the manual review is approved; "
                "do not bypass the gate by reading raw HDF5 files"
            )
        lines.append(
            "  - next_step: stop here and wait for the user's review decision; "
            "do NOT run `visual_inspect_tool` on these outputs."
        )
    elif qa_image_paths:
        lines.append("- Visual QA: required before downstream analysis")
        for index, path in enumerate(qa_image_paths[:6]):
            role = qa_image_roles[index] if index < len(qa_image_roles) else "QA overlay"
            lines.append(f"  - qa_overlay ({role}): `{path}`")
        if len(qa_image_paths) > 6:
            lines.append(
                f"  - ...and {len(qa_image_paths) - 6} more overlay path(s) in "
                "`analysis_data['analysis_context']['pointing_visual_qa']['image_paths']`"
            )
        if total_masks:
            lines.append(
                "  - analysis_access: masks remain intentionally unavailable to "
                "`load_pointing_mask(...)` until this QA returns PASS or PARTIAL; "
                "do not bypass the gate by reading raw HDF5 files"
            )
        if visual_inspect_enabled:
            lines.append(
                '  - next_step: call `visual_inspect_tool` ONCE with `inspection_type="images"` '
                "and ALL of these overlay paths together in a single `image_paths` list "
                "(do not run per-video inspections), "
                f"`analysis_goal={json.dumps(qa_goal)}`, and "
                "`custom_prompt=analysis_data['analysis_context']['pointing_visual_qa']['custom_prompt']`."
            )
        else:
            lines.append(
                "  - warning: `visual_inspect_tool` is disabled, so these points/masks are not visually QA'd yet."
            )
    pointing_details = {
        "multi_video": True,
        "request": {
            "video_paths": [str(path) for path in video_paths],
            "frame_index": frame_index,
            "targets": targets,
            "segmentation_target": segmentation_target,
            "segmentation_targets": segmentation_targets,
        },
        "backend": backend,
        "videos": per_video_rows,
        "failed_videos": failures,
        "point_count": total_points,
        "missing_count": total_missing,
        "mask_count": total_masks,
    }
    return _pointing_command(tool_call_id, analysis_data, lines, pointing_details, artifacts_all)


def batch_pointing_command(
    *,
    state: dict,
    tool_call_id: str,
    analysis_data: dict,
    result: dict,
    backend: str,
    image_path: str,
    targets: list | None,
    qa_mode: str,
) -> Command:
    """Record a frame batch without overwriting the latest single-frame points."""
    analysis_context = state_store.memory(analysis_data)
    metadata = result.get("metadata", {}) if isinstance(result.get("metadata"), dict) else {}
    request = metadata.get("request") if isinstance(metadata.get("request"), dict) else {}
    artifacts_meta = metadata.get("artifacts") if isinstance(metadata.get("artifacts"), dict) else {}
    frames = metadata.get("frames") if isinstance(metadata.get("frames"), list) else []
    static_stability = (
        metadata.get("static_target_stability")
        if isinstance(metadata.get("static_target_stability"), list)
        else []
    )
    batch_id = str(metadata.get("batch_id") or Path(str(result.get("points_path") or "pointing_batch")).stem)
    requested_frame_indices = [int(item) for item in (request.get("frame_indices") or [])]
    target_rows = [
        item
        for frame in frames
        if isinstance(frame, dict)
        for item in (frame.get("targets") or [])
        if isinstance(item, dict)
    ]
    point_count = len(target_rows)
    missing_count = sum(1 for item in target_rows if item.get("missing"))

    frame_point_store = analysis_context.get("pointing_frame_points")
    if not isinstance(frame_point_store, dict):
        frame_point_store = {}
    else:
        frame_point_store = dict(frame_point_store)
    frame_point_store[batch_id] = {
        "id": batch_id,
        "media_path": result.get("media_path"),
        "metadata_path": result.get("metadata_path"),
        "coordinates_path": result.get("points_path"),
        "frame_indices": requested_frame_indices,
        "targets": list(request.get("targets") or targets or []),
        "frame_count": len(requested_frame_indices),
        "point_count": point_count,
        "missing_count": missing_count,
        "static_target_stability": static_stability,
        "qa_status": "PENDING",
        "usable": False,
        "artifacts": {
            key: value for key, value in artifacts_meta.items() if isinstance(value, str) and value
        },
    }
    analysis_context["pointing_frame_points"] = frame_point_store
    pointing_results = analysis_context.get("pointing_results")
    if not isinstance(pointing_results, dict):
        pointing_results = {}
    pointing_results = dict(pointing_results)
    pointing_results.update(
        {
            "latest_batch_id": batch_id,
            "latest_metadata_path": result.get("metadata_path"),
            "latest_frame_indices": requested_frame_indices,
            "history_stored_in_metadata_files": True,
        }
    )
    analysis_context["pointing_results"] = pointing_results

    qa_plan = _pointing_qa_plan(
        artifacts_meta,
        point_labels=[
            str(item.get("name") or item.get("id") or item.get("label"))
            if isinstance(item, dict)
            else str(item)
            for item in (request.get("targets") or targets or [])
        ],
        segmentation_labels=[],
        qa_mode=qa_mode,
    )
    qa_overlay_paths = qa_plan["image_paths"]
    visual_inspect_enabled = optional_tool_enabled(analysis_data.get("_settings"), "visual_inspect_tool")
    if qa_overlay_paths:
        point_labels = list(qa_plan["point_labels"])
        analysis_context["pointing_visual_qa"] = {
            "status": "pending",
            "kind": qa_plan["kind"],
            "analysis_goal": qa_plan["analysis_goal"],
            "image_paths": qa_overlay_paths,
            "metadata_path": result.get("metadata_path"),
            "media_path": result.get("media_path"),
            "frame_indices": requested_frame_indices,
            "targets": point_labels,
            "segmentation_targets": [],
            "image_roles": qa_plan["image_roles"],
            "custom_prompt": qa_plan["custom_prompt"]
            + (
                "\nDeterministic cross-frame stability flagged these nominally "
                "static targets for careful identity review: "
                + ", ".join(
                    str(item.get("label"))
                    for item in static_stability
                    if isinstance(item, dict) and item.get("status") == "needs_qa"
                )
                if any(
                    isinstance(item, dict) and item.get("status") == "needs_qa" for item in static_stability
                )
                else ""
            ),
        }
    else:
        analysis_context.pop("pointing_visual_qa", None)

    compact_analysis_data_inplace(analysis_data)
    state["analysis_data"] = analysis_data

    lines = [
        f"Pointing batch complete for `{os.path.basename(str(result.get('media_path') or image_path))}`.",
        f"- Backend: `{metadata.get('grounding_backend', backend)}`",
        f"- Frames: {len(requested_frame_indices)}",
        f"- Targets: {len(request.get('targets') or targets or [])}",
        f"- Points: {point_count} total, {missing_count} missing",
        f"- Coordinates: `{result.get('points_path')}`",
        f"- Metadata: `{result.get('metadata_path')}`",
    ]
    unstable_static = [
        item for item in static_stability if isinstance(item, dict) and item.get("status") == "needs_qa"
    ]
    if unstable_static:
        lines.insert(
            1,
            "- Warning: static landmark positions varied across sampled frames; "
            "the contact-sheet QA must resolve target consistency.",
        )
    _batch_missing_warning = _pointing_missing_warning_lines(point_count, missing_count, False)
    if _batch_missing_warning:
        lines[1:1] = _batch_missing_warning
    coord_lines, coord_omitted = _format_batch_coordinate_table(
        (result.get("metadata") or {}).get("frames") or []
    )
    if coord_lines:
        lines.append("- Pixel coordinates per frame (x, y):")
        lines.extend(coord_lines)
        if coord_omitted:
            lines.append(
                f"  - ...{coord_omitted} more frame(s) in the points JSON; read it in "
                "`python_repl_tool` (`frames[].returned_points[]` with `x_px`/`y_px` fields)."
            )
    if qa_overlay_paths:
        lines.append("- Visual QA: required before downstream analysis")
        for index, path in enumerate(qa_overlay_paths[:3]):
            role = qa_plan["image_roles"][index] if index < len(qa_plan["image_roles"]) else "QA overlay"
            lines.append(f"  - qa_overlay ({role}): `{path}`")
        if visual_inspect_enabled:
            lines.append(
                '  - next_step: call `visual_inspect_tool` with `inspection_type="images"`, '
                "the contact-sheet overlay path, "
                f"`analysis_goal={json.dumps(qa_plan['analysis_goal'])}`, and "
                "`custom_prompt=analysis_data['analysis_context']['pointing_visual_qa']['custom_prompt']`."
            )
        else:
            lines.append(
                "  - warning: `visual_inspect_tool` is disabled, so these points are not visually QA'd yet."
            )
    pointing_details = {
        "batch": True,
        "request": {
            "image_path": image_path,
            "resolved_media_path": result.get("media_path"),
            "frame_indices": requested_frame_indices,
            "targets": list(request.get("targets") or targets or []),
        },
        "backend": metadata.get("grounding_backend", backend),
        "metadata_path": result.get("metadata_path"),
        "points_path": result.get("points_path"),
        "frame_count": len(requested_frame_indices),
        "point_count": point_count,
        "missing_count": missing_count,
        "static_target_stability": static_stability,
        "artifacts": {
            key: value for key, value in artifacts_meta.items() if isinstance(value, str) and value
        },
    }
    return _pointing_command(
        tool_call_id, analysis_data, lines, pointing_details, result.get("artifacts", [])
    )


def single_pointing_command(
    *,
    state: dict,
    tool_call_id: str,
    analysis_data: dict,
    result: dict,
    backend: str,
    image_path: str,
    targets: list | None,
    qa_mode: str,
    frame_index: int,
    segmentation_target: str | dict | None,
    segmentation_targets: list | None,
) -> Command:
    """Merge one result into the active experiment and prepare any requested review."""
    pointing_summary = summarize_pointing_result_for_state(result)
    analysis_context = state_store.memory(analysis_data)
    pointing_store = merge_pointing_summary_store(_copy_pointing_store(analysis_context), pointing_summary)
    _publish_pointing_store(analysis_context, pointing_store)
    compact_analysis_data_inplace(analysis_data)
    state["analysis_data"] = analysis_data

    metadata = result.get("metadata", {})
    media = metadata.get("media", {})
    target_rows = metadata.get("targets") or []
    returned_rows = metadata.get("returned_points") or []
    seg = metadata.get("segmentation") or {}
    segmentations = metadata.get("segmentations") or []
    artifacts_meta = metadata.get("artifacts") or {}

    visual_inspect_enabled = optional_tool_enabled(analysis_data.get("_settings"), "visual_inspect_tool")
    point_labels = [
        str(item.get("requested_target") or item.get("description") or item.get("label"))
        for item in target_rows
        if isinstance(item, dict)
        and (item.get("requested_target") or item.get("description") or item.get("label"))
    ]
    segmentation_labels = [
        label
        for item in segmentations
        if isinstance(item, dict)
        for label in [_pointing_segmentation_label(item)]
        if label
    ]
    qa_plan = _pointing_qa_plan(
        artifacts_meta,
        point_labels=point_labels,
        segmentation_labels=segmentation_labels,
        qa_mode=qa_mode,
    )
    qa_overlay_paths = qa_plan["image_paths"]
    if qa_overlay_paths:
        mask_records, mask_cleanup_paths = _pointing_mask_qa_records(metadata)
        analysis_context["pointing_visual_qa"] = {
            "status": "pending",
            "kind": qa_plan["kind"],
            "analysis_goal": qa_plan["analysis_goal"],
            "image_paths": qa_overlay_paths,
            "metadata_path": result.get("metadata_path"),
            "media_path": result.get("media_path"),
            "frame_index": media.get("frame_index", frame_index),
            "targets": qa_plan["point_labels"],
            "segmentation_targets": qa_plan["segmentation_labels"],
            "image_roles": qa_plan["image_roles"],
            "mask_records": mask_records,
            "generated_mask_paths": mask_cleanup_paths,
            "custom_prompt": qa_plan["custom_prompt"],
        }
    else:
        analysis_context.pop("pointing_visual_qa", None)

    manual_review_request = None
    if bool(analysis_data.get("review_anchors_before_tracking", False)) and (target_rows or segmentations):
        from core.pointing_review import (
            build_pointing_review_bundle,
            build_pointing_review_request,
        )

        review_bundle, review_bundle_path = build_pointing_review_bundle(result)
        manual_review_request = build_pointing_review_request(review_bundle, review_bundle_path)
        set_pending_action(analysis_data, "pointing_review", manual_review_request)

    lines = [
        f"Pointing complete for `{os.path.basename(result['media_path'])}`.",
        f"- Backend: `{metadata.get('grounding_backend', backend)}`",
    ]
    total_points = len([it for it in target_rows if isinstance(it, dict)])
    missing_points = sum(1 for it in target_rows if isinstance(it, dict) and it.get("missing"))
    has_segmentation = any(
        isinstance(s, dict)
        and (s.get("mask_h5d") or s.get("area_px") or (s.get("artifacts") or {}).get("segmentation_mask_h5d"))
        for s in segmentations
    )
    missing_warning = _pointing_missing_warning_lines(total_points, missing_points, has_segmentation)
    if missing_warning:
        lines[1:1] = missing_warning
    if media.get("source_type") == "video_frame":
        lines.append(f"- Frame index: {media.get('frame_index', 0)}")
    if target_rows:
        lines.append(f"- Points: {len(target_rows)}")
        max_points_to_show = 12
        for item in target_rows[:max_points_to_show]:
            if item.get("missing"):
                lines.append(f"  - `{item['label']}`: missing")
            else:
                lines.append(
                    f"  - `{item['label']}`: "
                    f"px=({item['x_px']:.1f}, {item['y_px']:.1f}), "
                    f"norm999=({item['x_norm_999']:.1f}, {item['y_norm_999']:.1f})"
                )
        if len(target_rows) > max_points_to_show:
            lines.append(f"  - ...and {len(target_rows) - max_points_to_show} more point(s)")
    valid_returned_rows = [
        item for item in returned_rows if isinstance(item, dict) and not item.get("missing")
    ]
    if valid_returned_rows:
        lines.append(f"- Returned grounded points stored: {len(valid_returned_rows)}")
        max_returned_to_show = 12
        for item in valid_returned_rows[:max_returned_to_show]:
            lines.append(
                f"  - `{item.get('label')}`: "
                f"px=({float(item['x_px']):.1f}, {float(item['y_px']):.1f}), "
                f"norm999=({float(item['x_norm_999']):.1f}, {float(item['y_norm_999']):.1f})"
            )
        if len(valid_returned_rows) > max_returned_to_show:
            lines.append(
                f"  - ...and {len(valid_returned_rows) - max_returned_to_show} more returned point(s)"
            )
    _append_pointing_segmentation_lines(
        lines,
        segmentations=segmentations,
        fallback_segmentation=seg,
        fallback_target=segmentation_target,
    )
    if manual_review_request is not None:
        lines.append("- Manual review: required before downstream analysis")
        lines.append(
            "  - The user must confirm or correct these points/masks in the "
            "review editor before they become usable (GUI opens it "
            "automatically; CLI: `/reviews`)."
        )
        if segmentations:
            lines.append(
                "  - analysis_access: masks remain intentionally unavailable to "
                "`load_pointing_mask(...)` until the manual review is approved; "
                "do not bypass the gate by reading raw HDF5 files"
            )
        lines.append(
            "  - next_step: stop here and wait for the user's review decision; "
            "do NOT run `visual_inspect_tool` on these outputs."
        )
    elif qa_overlay_paths:
        lines.append("- Visual QA: required before downstream analysis")
        for index, path in enumerate(qa_overlay_paths[:6]):
            role = qa_plan["image_roles"][index] if index < len(qa_plan["image_roles"]) else "QA overlay"
            lines.append(f"  - qa_overlay ({role}): `{path}`")
        if segmentations:
            lines.append(
                "  - analysis_access: masks remain intentionally unavailable to "
                "`load_pointing_mask(...)` until this QA returns PASS or PARTIAL; "
                "do not bypass the gate by reading raw HDF5 files"
            )
        if visual_inspect_enabled:
            lines.append(
                '  - next_step: call `visual_inspect_tool` with `inspection_type="images"`, '
                "these overlay image paths, "
                f"`analysis_goal={json.dumps(qa_plan['analysis_goal'])}`, and "
                "`custom_prompt=analysis_data['analysis_context']['pointing_visual_qa']['custom_prompt']`."
            )
        else:
            lines.append(
                "  - warning: `visual_inspect_tool` is disabled, so these points/masks are not visually QA'd yet."
            )
    lines.append(f"- Metadata: `{result.get('metadata_path')}`")
    pointing_details = _pointing_tool_details_payload(
        image_path=image_path,
        frame_index=frame_index,
        targets=targets,
        segmentation_target=segmentation_target,
        segmentation_targets=segmentation_targets,
        backend=backend,
        result=result,
        metadata=metadata,
    )
    return _pointing_command(
        tool_call_id, analysis_data, lines, pointing_details, result.get("artifacts", [])
    )
