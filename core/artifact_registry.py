"""Index experiment files and durable tracking, pointing, segmentation and derived results."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from core import state_store
from core.derived_artifact_registry import (
    list_derived_artifacts as list_derived_artifact_records,
)
from core.experiment_data import (
    ARRAY_DATA_EXTENSIONS,
    DOCUMENT_EXTENSIONS,
    IMAGE_EXTENSIONS,
    SCIENTIFIC_BINARY_EXTENSIONS,
    TEXT_DATA_EXTENSIONS,
    VIDEO_EXTENSIONS,
    data_file_kind,
)
from core.mask_store import H5_MASK_EXTENSIONS, describe_array_file
from core.state_utils import pointing_mask_is_usable
from core.tracking_dataset_registry import (
    list_accepted_tracking_datasets as list_accepted_tracking_dataset_records,
)
from core.tracking_schema import (
    preferred_coordinate_path,
    safe_abs_path,
    tracking_confidence_metadata,
    tracking_result_has_coordinates,
)

TRACKING_COORDINATE_KEYS = {"raw", "filtered"}


def _shape_dtype_for_path(path: str | None) -> tuple[list[int] | None, str | None]:
    if not path or not os.path.exists(path):
        return None, None
    suffix = Path(path).suffix.lower()
    try:
        if suffix in {".npy", ".npz", *H5_MASK_EXTENSIONS}:
            desc = describe_array_file(path)
            if "shape" in desc:
                return desc.get("shape"), desc.get("dtype")
            datasets = desc.get("datasets") or {}
            if "masks" in datasets:
                masks_desc = datasets["masks"]
                return masks_desc.get("shape"), masks_desc.get("dtype")
            files = desc.get("files") or {}
            return [len(files)], desc.get("format")
        if suffix in IMAGE_EXTENSIONS:
            try:
                from PIL import Image

                with Image.open(path) as img:
                    width, height = img.size
                    return [height, width], str(img.mode)
            except Exception:
                return None, "image"
    except Exception:
        return None, None
    return None, None


def _file_size(path: str | None) -> int | None:
    if not path or not os.path.exists(path):
        return None
    try:
        return int(os.path.getsize(path))
    except OSError:
        return None


def _artifact_id(kind: str, label: str, key: str | None = None) -> str:
    safe_label = str(label or "artifact").replace(os.sep, "_").replace(" ", "_")
    safe_key = str(key or "").replace(os.sep, "_").replace(" ", "_")
    return f"{kind}:{safe_label}:{safe_key}".rstrip(":")


def _append_artifact(
    artifacts: list[dict[str, Any]],
    seen: set[tuple[str, str, str]],
    *,
    kind: str,
    path: Any,
    label: str,
    key: str | None = None,
    source_video: str | None = None,
    source_frame: int | None = None,
    created_by: str | None = None,
    metadata_path: str | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    abs_path = safe_abs_path(path)
    if not abs_path:
        return
    dedupe_key = (kind, abs_path, str(key or ""))
    if dedupe_key in seen:
        return
    seen.add(dedupe_key)
    shape, dtype = _shape_dtype_for_path(abs_path)
    item = {
        "id": _artifact_id(kind, label, key),
        "kind": kind,
        "label": str(label or key or kind),
        "key": key,
        "path": abs_path,
        "exists": bool(os.path.exists(abs_path)),
        "shape": shape,
        "dtype": dtype,
        "size_bytes": _file_size(abs_path),
        "source_video": source_video,
        "source_frame": source_frame,
        "created_by": created_by,
        "metadata_path": safe_abs_path(metadata_path),
    }
    if extra:
        item.update({k: v for k, v in extra.items() if v is not None})
    artifacts.append(item)


def _iter_experiment_data_files(data: dict[str, Any], context: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    def add_path(path: Any, extra: dict[str, Any] | None = None) -> None:
        safe_path = safe_abs_path(path)
        if not safe_path or safe_path in seen_paths or not os.path.isfile(safe_path):
            return
        suffix = Path(safe_path).suffix.lower()
        if suffix not in {
            *DOCUMENT_EXTENSIONS,
            *TEXT_DATA_EXTENSIONS,
            *IMAGE_EXTENSIONS,
            *ARRAY_DATA_EXTENSIONS,
            *SCIENTIFIC_BINARY_EXTENSIONS,
        }:
            return
        seen_paths.add(safe_path)
        payload = dict(extra or {})
        payload.setdefault("path", safe_path)
        payload.setdefault("name", os.path.basename(safe_path))
        payload.setdefault("suffix", suffix)
        payload.setdefault("kind", data_file_kind(safe_path))
        items.append(payload)

    raw_files = context.get("data_files")
    if isinstance(raw_files, dict):
        raw_files = raw_files.values()
    for item in raw_files or []:
        if isinstance(item, dict):
            add_path(item.get("path"), item)
        else:
            add_path(item)

    data_dir = safe_abs_path(data.get("data_dir"))
    if data_dir and os.path.isdir(data_dir):
        for child in sorted(Path(data_dir).iterdir()):
            if child.is_file():
                add_path(str(child))
    return items


def _iter_tracking_results(analysis_data: dict[str, Any]) -> list[dict[str, Any]]:
    tracking_state = analysis_data.get("tracking_state") or {}
    source = tracking_state.get("tracking_results")
    results: list[dict[str, Any]] = []
    if isinstance(source, dict):
        for item in source.values():
            if tracking_result_has_coordinates(item):
                results.append(item)
    return results


def _iter_segmentation_results(
    analysis_data: dict[str, Any], context: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return canonical per-video segmentation records plus legacy latest state.

    ``segmentation_state.segmentation_results`` owns multi-video temporal mask
    tracks.  The old conversational ``segmentation_results`` record represented
    only the latest video and is read solely for backward compatibility.
    """
    results: list[dict[str, Any]] = []
    seen_masks: set[str] = set()

    def add(item: Any, *, video_name: str | None = None) -> None:
        if not isinstance(item, dict):
            return
        mask_data = item.get("mask_data")
        if not isinstance(mask_data, dict) or not mask_data.get("masks"):
            return
        mask_path = safe_abs_path(mask_data.get("masks"))
        if not mask_path or mask_path in seen_masks:
            return
        record = dict(item)
        if video_name and not record.get("video_name"):
            record["video_name"] = video_name
        seen_masks.add(mask_path)
        results.append(record)

    segmentation_state = analysis_data.get("segmentation_state")
    by_video = (
        segmentation_state.get("segmentation_results") if isinstance(segmentation_state, dict) else None
    )
    if isinstance(by_video, dict):
        for video_name, item in by_video.items():
            add(item, video_name=str(video_name))

    add(context.get("segmentation_results"))
    return results


def _tracking_lineage(dataset_info: dict[str, Any]) -> dict[str, Any]:
    dense = dataset_info.get("dense_tracking")
    dense = dense if isinstance(dense, dict) else {}
    return {
        key: value
        for key, value in {
            "tracking_mode": dataset_info.get("tracking_mode"),
            "method": dense.get("method"),
            "reused_model": dense.get("reused_model"),
            "model_card_id": dense.get("model_card_id"),
            "model_card_path": dense.get("model_card_path"),
            "bundle_dir": dense.get("bundle_dir"),
        }.items()
        if value not in (None, "", [], {})
    }


def _tracking_metadata_info_for_path(metadata_path: Any, coordinate_path: Any) -> dict[str, Any]:
    meta_path = safe_abs_path(metadata_path)
    coord_path = safe_abs_path(coordinate_path)
    if not meta_path or not coord_path or not os.path.exists(meta_path):
        return {}
    try:
        with open(meta_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    except Exception:
        return {}
    datasets = metadata.get("datasets") if isinstance(metadata, dict) else None
    if not isinstance(datasets, dict):
        return {}
    for dataset_info in datasets.values():
        if not isinstance(dataset_info, dict):
            continue
        coordinate_paths = dataset_info.get("coordinate_paths")
        if not isinstance(coordinate_paths, dict):
            continue
        normalized = {
            str(key): path for key, value in coordinate_paths.items() if (path := safe_abs_path(value))
        }
        if coord_path not in set(normalized.values()):
            continue
        return {
            "coordinate_paths": normalized,
            "confidence_path": None,
            "confidence_labels": None,
            "interpolated_mask_path": None,
            **tracking_confidence_metadata(dataset_info),
            "filter_summary_path": dataset_info.get("filter_summary_path"),
            "filter_source_path": dataset_info.get("filter_source_path"),
            "filters_applied": dataset_info.get("filters_applied"),
            "filter_parameters": dataset_info.get("filter_parameters"),
            "labels": dataset_info.get("labels") or [],
            "lineage": _tracking_lineage(dataset_info),
        }
    return {}


def _find_video_for_base(
    analysis_data: dict[str, Any], video_base: str | None
) -> tuple[str | None, str | None]:
    if not video_base:
        return None, None
    video_metadata = analysis_data.get("video_metadata") or {}
    videos = video_metadata.get("videos") or {}

    def entry_for(name: Any, item: Any) -> tuple[str, str | None]:
        path = (item.get("path") or item.get("video_path")) if isinstance(item, dict) else None
        if not path:
            folder = video_metadata.get("videos_folder")
            path = os.path.join(str(folder), str(name)) if folder else None
        return str(name), safe_abs_path(path) or path

    if isinstance(videos, dict):
        for name, item in videos.items():
            if Path(str(name)).stem == video_base:
                return entry_for(name, item)
        from core.experiment_data import match_video_reference

        names = {str(name): item for name, item in videos.items()}
        try:
            matched = match_video_reference(video_base, list(names))
        except (FileNotFoundError, ValueError):
            matched = None
        if matched is not None:
            return entry_for(matched, names[matched])

    folder = safe_abs_path(video_metadata.get("videos_folder"))
    if folder and os.path.isdir(folder):
        for suffix in VIDEO_EXTENSIONS:
            candidate = os.path.join(folder, f"{video_base}{suffix}")
            if os.path.exists(candidate):
                return os.path.basename(candidate), candidate
    return video_base, None


def _iter_coordinate_metadata_results(analysis_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Discover completed tracking datasets from canonical metadata files."""
    ltm_dir = safe_abs_path(analysis_data.get("long_term_memory_dir"))
    if not ltm_dir:
        exp_root = safe_abs_path(analysis_data.get("experiment_root"))
        if exp_root:
            ltm_dir = str(Path(exp_root) / "long_term_memory")
    if not ltm_dir:
        return []
    coordinate_root = Path(ltm_dir) / "coordinates"
    if not coordinate_root.is_dir():
        return []

    results: list[dict[str, Any]] = []
    for metadata_path in sorted(coordinate_root.glob("*/metadata.json")):
        folder = metadata_path.parent
        try:
            with metadata_path.open("r", encoding="utf-8") as handle:
                metadata = json.load(handle)
        except Exception:
            continue
        datasets = metadata.get("datasets") if isinstance(metadata, dict) else None
        if not isinstance(datasets, dict):
            continue
        for metadata_id, dataset_info in sorted(datasets.items()):
            if not isinstance(dataset_info, dict):
                continue
            coordinate_paths = dataset_info.get("coordinate_paths")
            if not isinstance(coordinate_paths, dict):
                continue
            primary_path = preferred_coordinate_path(coordinate_paths, preferred="raw")
            if not primary_path or not os.path.exists(primary_path):
                continue
            video_base = str(dataset_info.get("video_base") or folder.name)
            video_name, video_path = _find_video_for_base(analysis_data, video_base)
            labels = dataset_info.get("labels") or []
            if not isinstance(labels, list):
                labels = list(labels) if labels else []
            metric_paths = {
                str(key): path
                for key, value in (dataset_info.get("metric_paths") or {}).items()
                if (path := safe_abs_path(value)) and os.path.exists(path)
            }

            results.append(
                {
                    "id": str(dataset_info.get("id") or metadata_id),
                    "video_name": video_name or video_base,
                    "video_path": video_path,
                    "labels": labels,
                    "coordinate_paths": {
                        str(key): path
                        for key, value in coordinate_paths.items()
                        if (path := safe_abs_path(value)) and os.path.exists(path)
                    },
                    "metadata_path": str(metadata_path),
                    "metric_paths": metric_paths,
                    "fps": dataset_info.get("fps"),
                    "total_frames": dataset_info.get("n_frames") or dataset_info.get("total_frames"),
                    "duration_seconds": dataset_info.get("duration_seconds"),
                    "tracking_mode": dataset_info.get("tracking_mode"),
                    "filter_summary_path": dataset_info.get("filter_summary_path"),
                    "filter_source_path": dataset_info.get("filter_source_path"),
                    "filters_applied": dataset_info.get("filters_applied"),
                    "filter_parameters": dataset_info.get("filter_parameters"),
                    "filter_summary": dataset_info.get("filter_summary"),
                    "lineage": _tracking_lineage(dataset_info),
                    **tracking_confidence_metadata(dataset_info),
                    "discovered_from": "long_term_memory_coordinates",
                }
            )
    return results


def _disambiguate_artifacts(artifacts: list[dict], data: dict) -> None:
    """Keep accepted IDs tied to their files and distinguish same-named siblings.

    Video name and data type alone cannot identify two raw tracks for one clip.
    Derive the suffix from the file, independent of metadata or session order.
    """
    counts = Counter(item["id"].lower() for item in artifacts)
    reserved = {}
    if any(item["kind"] == "tracking_coordinates" for item in artifacts):
        reserved = {
            str(record["accepted_tracking_dataset_id"]).lower(): safe_abs_path(record["path"])
            for record in list_accepted_tracking_dataset_records(data)
            if record.get("accepted_tracking_dataset_id") and record.get("path")
        }

    root = safe_abs_path(data.get("experiment_root"))
    saved_paths = set(reserved.values())
    for item in artifacts:
        key = item["id"].lower()
        path = item["path"]
        if reserved.get(key) == path:
            continue
        collision = counts[key] > 1 or key in reserved
        if not collision and path not in saved_paths:
            continue
        relative = os.path.relpath(path, root) if root else path
        suffix = hashlib.sha256(os.fsencode(relative)).hexdigest()[:12]
        distinct = f"{item['id']}@{suffix}"
        if collision or reserved.get(distinct.lower()) == path:
            item["id"] = distinct


def build_artifact_registry(analysis_data: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return a lightweight artifact registry derived from current analysis_data."""
    data = analysis_data if isinstance(analysis_data, dict) else {}
    context = state_store.read_memory(data)
    artifacts: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    for result in [*_iter_tracking_results(data), *_iter_coordinate_metadata_results(data)]:
        video_name = result.get("video_name") or os.path.basename(str(result.get("video_path") or ""))
        labels = result.get("labels") or []
        fps = result.get("fps")
        total_frames = result.get("total_frames")
        coordinate_paths = result.get("coordinate_paths")
        if not isinstance(coordinate_paths, dict):
            coordinate_paths = {}
        for key, path in coordinate_paths.items():
            if key == "active":
                continue
            kind = "tracking_coordinates" if key in TRACKING_COORDINATE_KEYS else "tracking_aux"
            _append_artifact(
                artifacts,
                seen,
                kind=kind,
                path=path,
                label=video_name or "tracking",
                key=str(key),
                source_video=result.get("video_path") or video_name,
                created_by="tracking_and_pose_estimation",
                metadata_path=result.get("metadata_path"),
                extra={
                    "labels": list(labels) if isinstance(labels, list) else labels,
                    "fps": fps,
                    "total_frames": total_frames,
                    "tracking_mode": result.get("tracking_mode"),
                    "duration_seconds": result.get("duration_seconds"),
                    "video_name": video_name,
                    "video_path": result.get("video_path"),
                    "coordinate_paths": {
                        str(path_key): str(path_value)
                        for path_key, path_value in coordinate_paths.items()
                        if path_key in TRACKING_COORDINATE_KEYS and path_value
                    },
                    "raw_path": coordinate_paths.get("raw"),
                    "filtered_path": coordinate_paths.get("filtered"),
                    **tracking_confidence_metadata(result),
                    **{
                        key: result[key]
                        for key in ("confidence_path", "confidence_labels", "interpolated_mask_path")
                        if key in result
                    },
                    "filter_summary_path": result.get("filter_summary_path"),
                    "filter_source_path": result.get("filter_source_path"),
                    "filters_applied": result.get("filters_applied"),
                    "filter_parameters": result.get("filter_parameters"),
                    "lineage": result.get("lineage"),
                    "discovered_from": result.get("discovered_from"),
                },
            )
        metric_paths = result.get("metric_paths")
        if not isinstance(metric_paths, dict):
            metric_paths = {}
        for key, path in metric_paths.items():
            if not isinstance(path, (str, os.PathLike)):
                continue
            _append_artifact(
                artifacts,
                seen,
                kind="tracking_metric",
                path=path,
                label=video_name or "tracking_metric",
                key=str(key),
                source_video=result.get("video_path") or video_name,
                created_by="tracking_and_pose_estimation",
                metadata_path=result.get("metadata_path"),
                extra={
                    "metric": str(key),
                    "video_name": video_name,
                    "video_path": result.get("video_path"),
                    "discovered_from": result.get("discovered_from"),
                },
            )

    for label, item in (context.get("pointing_masks") or {}).items():
        if not pointing_mask_is_usable(item):
            continue
        pointing_results = context.get("pointing_results") or {}
        pointing_metadata_path = (
            pointing_results.get("metadata_path") if isinstance(pointing_results, dict) else None
        )
        for key, kind in (
            ("mask_h5d", "pointing_mask"),
            ("mask_png", "pointing_mask_image"),
            ("overlay", "pointing_overlay"),
        ):
            _append_artifact(
                artifacts,
                seen,
                kind=kind,
                path=item.get(key),
                label=str(label),
                key=key,
                source_frame=item.get("frame_index"),
                created_by="pointing_tool",
                metadata_path=pointing_metadata_path,
                extra={
                    "target": item.get("target"),
                    "area_px": item.get("area_px"),
                    "bbox_xyxy": item.get("bbox_xyxy"),
                    "centroid_px": item.get("centroid_px"),
                },
            )

    for seg_results in _iter_segmentation_results(data, context):
        mask_data = seg_results.get("mask_data")
        video_name = (
            (
                (seg_results.get("state_memory") or {}).get("video_name")
                if isinstance(seg_results, dict)
                else None
            )
            or seg_results.get("video_name")
            or "segmentation"
        )
        for key, path in mask_data.items():
            _append_artifact(
                artifacts,
                seen,
                kind="video_segmentation_data",
                path=path,
                label=str(video_name),
                key=str(key),
                source_video=seg_results.get("video_path") or video_name,
                created_by=seg_results.get("created_by") or "segment_tracked_objects",
                metadata_path=seg_results.get("metadata_path"),
                extra={
                    "representation": seg_results.get("representation"),
                    "object_labels": seg_results.get("object_labels"),
                    "fps": seg_results.get("fps"),
                    "total_frames": seg_results.get("frames_processed") or seg_results.get("total_frames"),
                    "video_name": video_name,
                    "video_path": seg_results.get("video_path"),
                    "provenance": seg_results.get("provenance"),
                },
            )

    for item in _iter_experiment_data_files(data, context):
        path = item.get("path")
        label = item.get("name") or os.path.basename(str(path or "data_file"))
        _append_artifact(
            artifacts,
            seen,
            kind=str(item.get("kind") or data_file_kind(path)),
            path=path,
            label=str(label),
            key=str(item.get("suffix") or Path(str(path or "")).suffix.lower()).lstrip(".") or "file",
            created_by=item.get("created_by") or "add_data",
            extra={
                "name": label,
                "suffix": item.get("suffix"),
                "size_bytes": item.get("size_bytes"),
                "description": item.get("description"),
            },
        )

    for item in context.get("python_repl_results") or []:
        if isinstance(item, dict) and item.get("result_path"):
            _append_artifact(
                artifacts,
                seen,
                kind="structured_data",
                path=item["result_path"],
                label=str(item["id"]),
                key=str(item.get("revision", "")),
                created_by="publish_result",
            )

    for idx, item in enumerate(context.get("python_repl_logs") or []):
        if not isinstance(item, dict):
            continue
        _append_artifact(
            artifacts,
            seen,
            kind="python_repl_log",
            path=item.get("path"),
            label=f"python_repl_{idx + 1}",
            key=item.get("status") or "log",
            created_by="python_repl_tool",
            extra={
                "status": item.get("status"),
                "chars": item.get("chars"),
                "created_at": item.get("created_at"),
            },
        )

    for record in list_derived_artifact_records(data):
        artifact_id = str(record.get("id") or "derived_artifact")
        paths = record.get("paths") if isinstance(record.get("paths"), dict) else {}
        for key, path in paths.items():
            _append_artifact(
                artifacts,
                seen,
                kind="derived_artifact",
                path=path,
                label=artifact_id,
                key=str(key),
                created_by=record.get("created_by") or "python_repl_tool",
                metadata_path=record.get("record_path"),
                extra={
                    "derived_artifact_id": artifact_id,
                    "artifact_type": record.get("artifact_type"),
                    "status": record.get("status"),
                    "scope": record.get("scope"),
                    "depends_on": record.get("depends_on"),
                    "parameters": record.get("parameters"),
                    "qa_status": record.get("qa_status"),
                    "revision": record.get("revision"),
                },
            )

    _disambiguate_artifacts(artifacts, data)
    return artifacts
