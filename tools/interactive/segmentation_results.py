"""Record mask metadata, visual QA inputs and derived video artifacts."""

import logging
import os
import shutil
from datetime import datetime
from typing import Any

import numpy as np

from core import state_store
from core.file_store import atomic_write_json
from tools.interactive.grounding_tool import normalize_feature_name
from tools.interactive.video_selection import _get_long_term_memory_dir

logger = logging.getLogger(__name__)


def _pointing_mask_qa_records(metadata: dict) -> tuple[list[dict[str, Any]], list[str]]:
    """Describe exactly which generated mask outputs a QA gate owns."""
    if not isinstance(metadata, dict):
        return [], []
    artifacts = metadata.get("artifacts")
    artifacts = artifacts if isinstance(artifacts, dict) else {}
    cleanup_paths: list[str] = []

    def add_path(value: Any) -> None:
        if isinstance(value, str) and value and value not in cleanup_paths:
            cleanup_paths.append(value)

    add_path(artifacts.get("segmentation_prompt_overlay"))
    add_path(artifacts.get("segmentation_overlay"))

    records: list[dict[str, Any]] = []
    for item in metadata.get("segmentations") or []:
        if not isinstance(item, dict):
            continue
        item_artifacts = item.get("artifacts")
        item_artifacts = item_artifacts if isinstance(item_artifacts, dict) else {}
        paths: list[str] = []
        for key in (
            "segmentation_mask_h5d",
            "segmentation_mask_png",
            "segmentation_overlay",
        ):
            path = item_artifacts.get(key)
            if isinstance(path, str) and path:
                paths.append(path)
                add_path(path)
        labels = {
            normalize_feature_name(str(value))
            for value in (item.get("label"), item.get("target"))
            if str(value or "").strip()
        }
        records.append(
            {
                "labels": sorted(labels),
                "paths": paths,
            }
        )
    return records, cleanup_paths


def _ensure_segmentation_state(analysis_data: dict) -> dict:
    """Ensure segmentation_state exists and return it."""
    if "segmentation_state" not in analysis_data:
        analysis_data["segmentation_state"] = {
            "processed_videos": [],
            "current_video": None,
            "next_video": None,
            "next_video_path": None,
            "segmentation_status": {},
            "segmentation_results": {},
        }
    state = analysis_data["segmentation_state"]
    state.setdefault("segmentation_results", {})
    return state


def _localize_segmentation_artifacts(seg_output: dict, analysis_data: dict, video_path: str) -> dict:
    """Copy segmentation mask artifacts into the experiment workspace and rewrite paths."""
    try:
        state_memory = seg_output.setdefault("state_memory", {})
        video_name = state_memory.get("video_name") or os.path.splitext(os.path.basename(video_path))[0]
        if not video_name:
            return seg_output
        target_masks_dir = os.path.join(_get_long_term_memory_dir(analysis_data), "masks", video_name)
        os.makedirs(target_masks_dir, exist_ok=True)

        mask_data = seg_output.get("mask_data") or {}
        updated = dict(mask_data)
        for key, src in mask_data.items():
            if not src or not os.path.exists(src):
                continue
            dst = os.path.join(target_masks_dir, os.path.basename(src))
            if os.path.abspath(src) != os.path.abspath(dst):
                shutil.copy2(src, dst)
            updated[key] = dst
        seg_output["mask_data"] = updated
        state_memory["mask_data_path"] = target_masks_dir
    except Exception as e:
        logger.warning(f"Failed to localize segmentation artifacts: {e}")
    return seg_output


def _record_segmentation_derived_artifacts(
    analysis_data: dict,
    *,
    source_video_path: str,
    seg_output: dict,
) -> None:
    """Record segmentation-rendered videos as derived artifacts, not source videos."""
    if not isinstance(analysis_data, dict) or not isinstance(seg_output, dict):
        return
    source_resolved = os.path.abspath(os.path.expanduser(str(source_video_path)))
    source_name = os.path.basename(source_resolved)
    context = state_store.memory(analysis_data)
    derived = context.setdefault("derived_videos", {})
    records = list(derived.get(source_name) or [])

    generated_paths: set[str] = set()

    def _add(kind: str, path: Any, *, label: str | None = None, extra: dict | None = None) -> None:
        if not isinstance(path, str) or not path:
            return
        resolved = os.path.abspath(os.path.expanduser(path))
        generated_paths.add(resolved)
        record = {
            "kind": kind,
            "path": resolved,
            "source_video": source_resolved,
            "source_video_name": source_name,
            "created_by": "NEUROSAM",
            "analysis_source": False,
        }
        if label:
            record["label"] = label
        if extra:
            record.update({key: value for key, value in extra.items() if value is not None})
        if not any(
            isinstance(existing, dict)
            and existing.get("kind") == kind
            and os.path.abspath(os.path.expanduser(str(existing.get("path") or ""))) == resolved
            for existing in records
        ):
            records.append(record)

    _add("segmentation_overlay", seg_output.get("segmented_video"))
    _add("mask_video", seg_output.get("mask_video"))
    roi_data = seg_output.get("roi_data") if isinstance(seg_output.get("roi_data"), dict) else {}
    roi_transforms = roi_data.get("transforms") if isinstance(roi_data, dict) else None
    roi_videos = roi_data.get("videos") if isinstance(roi_data, dict) else None
    if isinstance(roi_videos, dict):
        for label, path in roi_videos.items():
            _add("roi_video", path, label=str(label), extra={"transforms": roi_transforms})

    derived[source_name] = records

    if generated_paths:
        for key in ("active_video_path", "video_path"):
            current = analysis_data.get(key)
            if isinstance(current, str) and os.path.abspath(os.path.expanduser(current)) in generated_paths:
                analysis_data[key] = source_resolved
        video_metadata = analysis_data.get("video_metadata")
        if isinstance(video_metadata, dict):
            if (
                isinstance(video_metadata.get("path"), str)
                and os.path.abspath(os.path.expanduser(video_metadata["path"])) in generated_paths
            ):
                video_metadata["path"] = source_resolved
                video_metadata["name"] = os.path.splitext(source_name)[0]
            videos = video_metadata.get("videos")
            if isinstance(videos, dict):
                for video_name, info in list(videos.items()):
                    path = info.get("path") if isinstance(info, dict) else None
                    path_key = os.path.abspath(os.path.expanduser(str(path))) if path else ""
                    if path_key in generated_paths:
                        videos.pop(video_name, None)
                video_metadata["total_videos"] = len(videos)


def _create_mask_metadata(seg_output: dict, video_path: str, masks_base_dir: str | None = None):
    """Write metadata.json for segmentation results."""
    try:
        video_name = (
            seg_output.get("state_memory", {}).get("video_name")
            or os.path.splitext(os.path.basename(video_path))[0]
        )
        if not video_name:
            return
        if not masks_base_dir:
            raise ValueError("No experiment mask directory was provided.")
        video_mask_dir = os.path.join(masks_base_dir, video_name)
        os.makedirs(video_mask_dir, exist_ok=True)

        mask_data_info = seg_output.get("mask_data", {})
        files_info = {}
        data_shapes = {}
        for key in ("areas", "centroids", "bboxes", "masks"):
            if mask_data_info.get(key) is not None:
                fpath = os.path.join(video_mask_dir, f"segmentation_{key}.npy")
                files_info[key] = fpath
                try:
                    data_shapes[key] = str(np.load(fpath, mmap_mode="r").shape)
                except Exception:
                    data_shapes[key] = "Shape unavailable"
        if seg_output.get("segmented_video"):
            files_info["segmented_video_overlay"] = seg_output["segmented_video"]

        metadata_content = {
            "video_name": video_name,
            "segmentation_type": "object_segmentation",
            "model_used": seg_output.get("model_used", "SAM2_via_VideoSegmenter"),
            "user_description": seg_output.get("user_description", "N/A"),
            "points_used_for_segmentation": seg_output.get("points_used", []),
            "frames_processed": seg_output.get("frames_processed", "N/A"),
            "timestamp": datetime.now().isoformat(),
            "files": files_info,
            "data_shapes": data_shapes,
        }
        atomic_write_json(os.path.join(video_mask_dir, "metadata.json"), metadata_content, newline=False)
    except Exception as e:
        logger.warning(f"Error creating mask metadata: {e}")
