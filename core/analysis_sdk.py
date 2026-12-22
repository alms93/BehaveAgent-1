"""Lightweight analysis-data registry and REPL helper API.

The agent state should contain small pointers and summaries, not large arrays.
This module turns the current ``analysis_data`` shape into a stable manifest
and exposes safe loader helpers for Python REPL analysis code.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from core import state_store
from core.analysis_figures import AnalysisFiguresMixin
from core.artifact_registry import TRACKING_COORDINATE_KEYS as TRACKING_COORDINATE_KEYS
from core.artifact_registry import (
    _artifact_id,
    _tracking_metadata_info_for_path,
)
from core.artifact_registry import _find_video_for_base as _find_video_for_base
from core.artifact_registry import build_artifact_registry as build_artifact_registry
from core.context_budget import (
    MAX_REPL_RECORDS as MAX_REPL_RESULT_RECORDS,  # noqa: F401 - public compatibility alias
)
from core.coordinate_filters import apply_filters_to_tracking_dataset
from core.coordinate_filters import (
    save_filtered_tracking_dataset as save_filtered_tracking_dataset_record,
)
from core.derived_artifact_registry import (
    find_compatible_derived_artifact as find_compatible_derived_artifact_record,
)
from core.derived_artifact_registry import (
    get_derived_artifact as get_derived_artifact_record,
)
from core.derived_artifact_registry import (
    list_derived_artifacts as list_derived_artifact_records,
)
from core.derived_artifact_registry import (
    register_derived_artifact as register_derived_artifact_record,
)
from core.experiment_data import (
    DOCUMENT_EXTENSIONS,
    IMAGE_EXTENSIONS,
    TEXT_DATA_EXTENSIONS,
    resolve_video_reference,
)
from core.experiment_design import get_experiment_design as get_experiment_design_record
from core.experiment_design import (
    update_experiment_design as update_experiment_design_record,
)
from core.geometry_registry import accept_geometry as accept_geometry_record
from core.geometry_registry import get_accepted_geometry as get_accepted_geometry_record
from core.geometry_registry import (
    list_accepted_geometries as list_accepted_geometry_records,
)
from core.mask_store import H5_MASK_EXTENSIONS, describe_array_file, open_mask_array
from core.published_results import load_payload, save_payload
from core.state_utils import pointing_mask_is_usable, pointing_point_is_usable
from core.tracking_dataset_registry import (
    get_accepted_tracking_dataset as get_accepted_tracking_dataset_record,
)
from core.tracking_dataset_registry import (
    list_accepted_tracking_datasets as list_accepted_tracking_dataset_records,
)
from core.tracking_dataset_registry import store_accepted_tracking_dataset
from core.tracking_schema import (
    load_tracking_confidence,
    load_tracking_interpolated_mask,
    safe_abs_path,
)

_TRACKING_DATASET_REF_UNSET = object()


def _memory_safe_value(value: Any, *, depth: int = 0) -> Any:
    """Return a compact JSON-safe value for REPL result memory."""
    if depth > 4:
        return {"type": type(value).__name__, "summary": "max_depth_reached"}
    if value is None or isinstance(value, (bool, int, float, str)):
        text = value if isinstance(value, str) else None
        if text is not None and len(text) > 800:
            return text[:800].rstrip() + "... [truncated]"
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        summary: dict[str, Any] = {
            "type": "ndarray",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
        if value.size and np.issubdtype(value.dtype, np.number):
            finite = value[np.isfinite(value)] if np.issubdtype(value.dtype, np.floating) else value
            if finite.size:
                summary.update(
                    {
                        "min": float(finite.min()),
                        "max": float(finite.max()),
                        "mean": float(finite.mean()),
                    }
                )
        return summary
    try:
        import pandas as pd
    except Exception:
        pd = None
    if pd is not None and isinstance(value, pd.DataFrame):
        try:
            head = json.loads(value.head(5).to_json(orient="records", date_format="iso"))
        except Exception:
            head = []
        return {
            "type": "dataframe",
            "shape": [int(value.shape[0]), int(value.shape[1])],
            "columns": [str(col) for col in value.columns[:50]],
            "dtypes": {str(col): str(dtype) for col, dtype in value.dtypes.items()},
            "head": head,
        }
    if pd is not None and isinstance(value, pd.Series):
        try:
            head = json.loads(value.head(10).to_json(orient="values", date_format="iso"))
        except Exception:
            head = []
        return {
            "type": "series",
            "shape": [int(value.shape[0])],
            "name": str(value.name) if value.name is not None else None,
            "dtype": str(value.dtype),
            "head": head,
        }
    if isinstance(value, Mapping):
        return {
            str(key): _memory_safe_value(child, depth=depth + 1) for key, child in list(value.items())[:80]
        }
    if isinstance(value, (list, tuple, set)):
        seq = list(value)
        return {
            "type": type(value).__name__,
            "count": len(seq),
            "items": [_memory_safe_value(item, depth=depth + 1) for item in seq[:30]],
        }
    return {"type": type(value).__name__, "repr": str(value)[:500]}


def _pointing_label_key(label: Any) -> str:
    cleaned = "".join(char.lower() if char.isalnum() else " " for char in str(label or "").strip())
    tokens = [token for token in cleaned.split() if token not in {"a", "an", "the"}]
    return "_".join(tokens)


def _resolve_tracking_label_value(labels_value: Any, label: str) -> str:
    if isinstance(labels_value, (str, bytes)) or not isinstance(labels_value, (list, tuple, np.ndarray)):
        raise TypeError("Expected a tracking label sequence.")

    labels = [str(candidate) for candidate in labels_value]
    requested = str(label)
    if requested in labels:
        return requested

    requested_key = _pointing_label_key(requested)
    exact_normalized = [candidate for candidate in labels if _pointing_label_key(candidate) == requested_key]
    if len(exact_normalized) == 1:
        return exact_normalized[0]
    if len(exact_normalized) > 1:
        raise ValueError(f"Tracking label {label!r} is ambiguous. Matches: {exact_normalized}")

    suffix = f"_{requested_key}"
    suffix_matches = [
        candidate for candidate in labels if requested_key and _pointing_label_key(candidate).endswith(suffix)
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    if len(suffix_matches) > 1:
        raise ValueError(f"Tracking label {label!r} is ambiguous. Matches: {suffix_matches}")
    # Spelling differences between studies (centre/center, tail_base/tailbase).
    from core.name_aliases import resolve_name

    aliased = resolve_name(requested, labels)
    if aliased is not None:
        return aliased
    raise KeyError(f"No tracking label matched {label!r}. Available: {labels}")


class TrackingLabelIndices(dict[str, int]):
    """Exact label indices with ambiguity-safe semantic lookup.

    ``indices['nose']`` resolves to ``mouse1_nose`` when that suffix is unique,
    while the same lookup raises when multiple animals expose a nose label.
    Exact stored labels always remain available as ordinary dictionary keys.
    """

    def __init__(self, labels: list[str]):
        self.labels = [str(label) for label in labels]
        super().__init__((label, index) for index, label in enumerate(self.labels))

    def __missing__(self, key: str) -> int:
        resolved = _resolve_tracking_label_value(self.labels, str(key))
        return dict.__getitem__(self, resolved)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default


def _point_xy_from_item(item: dict[str, Any]) -> list[float] | None:
    for key in ("xy_px", "point_px", "point", "xy"):
        value = item.get(key)
        if isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 2:
            try:
                return [float(value[0]), float(value[1])]
            except Exception:
                pass
    try:
        return [float(item["x_px"]), float(item["y_px"])]
    except Exception:
        return None


def _normalize_pointing_metadata_point(
    item: Any,
    *,
    run_index: int | None = None,
    metadata_path: str | None = None,
    media_path: str | None = None,
    media: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    label = str(item.get("label") or item.get("name") or item.get("target") or "").strip()
    if not label or bool(item.get("missing")):
        return None
    xy = _point_xy_from_item(item)
    if xy is None:
        return None
    media = media if isinstance(media, dict) else {}
    return {
        "label": label,
        "label_key": _pointing_label_key(label),
        "xy_px": xy,
        "xy": xy,
        "x_px": xy[0],
        "y_px": xy[1],
        "x_norm_999": item.get("x_norm_999"),
        "y_norm_999": item.get("y_norm_999"),
        "description": item.get("description"),
        "source": item.get("source"),
        "requested_target": item.get("requested_target"),
        "returned_label": item.get("returned_label"),
        "label_match": item.get("label_match"),
        "matched_requested_label": item.get("matched_requested_label"),
        "qa_status": item.get("qa_status"),
        "usable": item.get("usable"),
        "run_index": run_index,
        "metadata_path": metadata_path,
        "media_path": media_path,
        "frame_index": media.get("frame_index"),
    }


def _pointing_search_dirs(analysis_data: dict[str, Any]) -> list[Path]:
    dirs: list[Path] = []

    def add_dir(path: Any) -> None:
        safe = safe_abs_path(path)
        if not safe:
            return
        candidate = Path(safe)
        if candidate.is_dir() and candidate not in dirs:
            dirs.append(candidate)

    # Older experiments stored pointing files directly under the experiment root.
    exp_root = safe_abs_path(analysis_data.get("experiment_root"))
    if exp_root:
        add_dir(Path(exp_root) / "long_term_memory" / "pointing")
        add_dir(Path(exp_root) / "pointing")
    ltm_dir = safe_abs_path(analysis_data.get("long_term_memory_dir"))
    if ltm_dir:
        add_dir(Path(ltm_dir) / "pointing")
        add_dir(Path(ltm_dir).parent / "pointing")

    context = state_store.read_memory(analysis_data)
    pointing_results = context.get("pointing_results") or {}
    if isinstance(pointing_results, dict):
        for key in ("metadata_path", "latest_metadata_path"):
            metadata_path = safe_abs_path(pointing_results.get(key))
            if metadata_path:
                add_dir(Path(metadata_path).parent)
    pointing_qa = context.get("pointing_visual_qa") or {}
    if isinstance(pointing_qa, dict):
        metadata_path = safe_abs_path(pointing_qa.get("metadata_path"))
        if metadata_path:
            add_dir(Path(metadata_path).parent)
    return dirs


def _iter_pointing_metadata_paths(analysis_data: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()

    def add_path(path: Any) -> None:
        safe = safe_abs_path(path)
        if not safe or safe in seen or not os.path.isfile(safe):
            return
        if not safe.endswith("_metadata.json"):
            return
        seen.add(safe)
        paths.append(safe)

    context = state_store.read_memory(analysis_data)
    pointing_results = context.get("pointing_results") or {}
    if isinstance(pointing_results, dict):
        for key in ("metadata_path", "latest_metadata_path"):
            add_path(pointing_results.get(key))
    pointing_qa = context.get("pointing_visual_qa") or {}
    if isinstance(pointing_qa, dict):
        add_path(pointing_qa.get("metadata_path"))

    for folder in _pointing_search_dirs(analysis_data):
        if folder.is_dir():
            for path in sorted(folder.glob("*_metadata.json")):
                add_path(path)
    return sorted(paths)


def _parse_pointing_metadata_file(
    metadata_path: str, analysis_data: dict[str, Any], run_index: int
) -> dict[str, Any] | None:
    try:
        with open(metadata_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    except Exception:
        return None
    if not isinstance(metadata, dict):
        return None

    media = metadata.get("media") if isinstance(metadata.get("media"), dict) else {}
    artifacts = metadata.get("artifacts") if isinstance(metadata.get("artifacts"), dict) else {}
    media_path = safe_abs_path(artifacts.get("source_image") or media.get("derived_frame_path"))
    source_video = safe_abs_path(media.get("source_path"))
    if not source_video and media.get("source_path"):
        source_video = str(media.get("source_path"))
    video_name = os.path.basename(str(source_video)) if source_video else None

    pointing_points: dict[str, dict[str, Any]] = {}
    points: list[dict[str, Any]] = []
    for key in ("targets", "returned_points", "points"):
        items = metadata.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            point = _normalize_pointing_metadata_point(
                item,
                run_index=run_index,
                metadata_path=metadata_path,
                media_path=media_path,
                media=media,
            )
            if not point:
                continue
            points.append(point)
            pointing_points[point["label_key"] or point["label"]] = point

    return {
        "id": _artifact_id("pointing_run", video_name or Path(metadata_path).stem, str(run_index)),
        "run_index": run_index,
        "metadata_path": metadata_path,
        "media_path": media_path,
        "source_video": source_video,
        "video_name": video_name,
        "frame_index": media.get("frame_index"),
        "grounding_backend": metadata.get("grounding_backend"),
        "points": list(pointing_points.values()) if pointing_points else points,
        "pointing_points": pointing_points,
        "artifacts": {
            "source_image": safe_abs_path(artifacts.get("source_image")),
            "points_overlay": safe_abs_path(artifacts.get("points_overlay")),
            "segmentation_overlay": safe_abs_path(artifacts.get("segmentation_overlay")),
        },
    }


def _pointing_run_matches_video(run: dict[str, Any], video_ref: str | None) -> bool:
    if not video_ref:
        return True
    query = str(video_ref).strip()
    if not query:
        return True
    query_base = os.path.basename(query)
    query_stem = Path(query_base).stem.lower()
    query_abs = safe_abs_path(query)
    candidates = [
        run.get("source_video"),
        run.get("video_name"),
        run.get("metadata_path"),
    ]
    for value in candidates:
        if not value:
            continue
        text = str(value)
        if query_abs and safe_abs_path(text) == query_abs:
            return True
        base = os.path.basename(text)
        stem = Path(base).stem.lower()
        if query_base and base.lower() == query_base.lower():
            return True
        if query_stem and (stem == query_stem or stem.startswith(query_stem + "_")):
            return True
    return False


def _is_tracking_artifact_id(query: str) -> bool:
    """A complete ID must never fall back to a partial match for another track."""
    return re.fullmatch(r"tracking_coordinates:.+:(?:raw|filtered)(?:@[0-9a-f]{12})?", query) is not None


class SavedCode(SimpleNamespace):
    """Names defined by a saved file, as ``code.name`` or ``code["name"]``."""

    def __getitem__(self, name: str) -> Any:
        return getattr(self, name)


class AnalysisSDK(AnalysisFiguresMixin):
    """Stable helper API injected into python_repl_tool."""

    def __init__(self, analysis_data: dict[str, Any] | None):
        self.analysis_data = analysis_data if isinstance(analysis_data, dict) else {}
        self.artifacts = build_artifact_registry(self.analysis_data)

    def publish_result(
        self,
        title: str | None = None,
        positional_data: Any = None,
        *,
        data: Any = None,
        facts: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
        artifacts: list[Any] | dict[str, Any] | None = None,
        notes: str | list[str] | None = None,
        table: Any = None,
        result_id: str | None = None,
        depends_on: dict[str, Any] | list[Any] | None = None,
        parameters: dict[str, Any] | None = None,
        status: str = "completed",
        qa_status: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Persist complete JSON-safe results; keep only a preview in agent memory.

        get_published_result reads the full payload. Arrays become lists and
        pandas tables retain all values in split (columns/index/data) form.
        """
        if positional_data is not None and data is None:
            data = positional_data
        if title is not None and not isinstance(title, str) and data is None:
            data = title
            title = None
        # A plot saved under a bare name is written to the plots folder. Record that file.
        from core.repl import actual_plot_paths

        artifacts = actual_plot_paths(artifacts)
        data = actual_plot_paths(data)
        facts = actual_plot_paths(facts)
        context = state_store.memory(self.analysis_data)
        records = context.setdefault("python_repl_results", [])
        if not isinstance(records, list):
            records = []
            context["python_repl_results"] = records

        normalized_artifacts: list[Any]
        if artifacts is None:
            normalized_artifacts = []
        elif isinstance(artifacts, dict):
            normalized_artifacts = [{"label": str(key), "path": value} for key, value in artifacts.items()]
        elif isinstance(artifacts, (str, os.PathLike)):
            normalized_artifacts = [str(artifacts)]
        else:
            normalized_artifacts = [
                str(item) if isinstance(item, os.PathLike) else item for item in artifacts
            ]

        normalized_notes: list[str]
        if notes is None:
            normalized_notes = []
        elif isinstance(notes, str):
            normalized_notes = [notes]
        else:
            normalized_notes = [str(item) for item in notes]

        stable_id = None
        if result_id:
            stable_id = "_".join(
                piece
                for piece in re.split(
                    r"[^a-zA-Z0-9_.-]+",
                    str(result_id).strip().lower(),
                )
                if piece
            )
        record_id = stable_id or f"repl_result_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        existing = next(
            (
                item
                for item in reversed(records)
                if isinstance(item, dict) and str(item.get("id") or "") == record_id
            ),
            {},
        )
        record = {
            "id": record_id,
            "created_at": existing.get("created_at") or datetime.now().isoformat(timespec="seconds"),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "revision": int(existing.get("revision") or 0) + 1,
            "title": str(title or "Python REPL result"),
            "status": str(status or "completed"),
            "depends_on": _memory_safe_value(depends_on or {}),
            "parameters": _memory_safe_value(parameters or {}),
            "qa_status": str(qa_status) if qa_status else None,
            "facts": _memory_safe_value(facts or {}),
            "metrics": _memory_safe_value(metrics or {}),
            "artifacts": _memory_safe_value(normalized_artifacts),
            "notes": normalized_notes[:20],
        }
        if data is not None:
            record["data"] = _memory_safe_value(data)
        if table is not None:
            record["table"] = _memory_safe_value(table)
        if extra:
            record["extra"] = _memory_safe_value(extra)

        full = {
            **record,
            "facts": facts or {},
            "metrics": metrics or {},
            "artifacts": normalized_artifacts,
            "notes": normalized_notes,
            "depends_on": depends_on or {},
            "parameters": parameters or {},
        }
        for key, value in (("data", data), ("table", table), ("extra", extra or None)):
            if value is not None:
                full[key] = value
        record.update(save_payload(self.analysis_data, full))
        record["preview"] = True
        records.append(record)
        self.artifacts = build_artifact_registry(self.analysis_data)
        # No front-trim here: python_repl_tool tracks newly published records by
        # their absolute start index, and trimming mid-run would shift that index
        # so just-published results vanish from the tool response. The 50-record
        # cap is enforced by compact_analysis_data_inplace after the run instead.
        return record

    def remember_result(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Alias for publish_result; use whichever reads better in analysis code."""
        return self.publish_result(*args, **kwargs)

    def list_published_results(self) -> list[dict[str, Any]]:
        """Return compact durable results published by earlier REPL stages."""
        records = state_store.read_memory(self.analysis_data).get("python_repl_results")
        return [dict(item) for item in records or [] if isinstance(item, dict)]

    def get_published_result(self, ref: str | None = None) -> dict[str, Any] | None:
        records = self.list_published_results()
        if not records:
            return None
        if not ref:
            return load_payload(self.analysis_data, records[-1])
        query = str(ref).strip().lower()
        exact = [item for item in records if str(item.get("id") or "").lower() == query]
        matches = exact or [item for item in records if query in str(item.get("title") or "").lower()]
        if not matches:
            return None
        if len(matches) > 1 and not exact:
            distinct_ids = {str(item.get("id") or "") for item in matches}
            if len(distinct_ids) > 1:
                raise ValueError(
                    f"Published result reference {ref!r} is ambiguous: {sorted(distinct_ids)[:12]}"
                )
        return load_payload(self.analysis_data, matches[-1])

    def accept_geometry(self, geometry_id: str, **kwargs: Any) -> dict[str, Any]:
        """Promote validated arena/zone geometry into canonical reusable state."""
        return accept_geometry_record(self.analysis_data, geometry_id, **kwargs)

    def publish_geometry(self, geometry_id: str, **kwargs: Any) -> dict[str, Any]:
        """Alias for accept_geometry."""
        return self.accept_geometry(geometry_id, **kwargs)

    def list_accepted_geometries(self) -> list[dict[str, Any]]:
        from core.name_aliases import with_alias_points

        return [with_alias_points(record) for record in list_accepted_geometry_records(self.analysis_data)]

    def get_accepted_geometry(self, geometry_id: str | None = None) -> dict[str, Any] | None:
        """An accepted geometry record; its point names also resolve by alias
        (``corner_top_left`` finds ``corner_tl``), so saved methods work across studies."""
        from core.name_aliases import with_alias_points

        return with_alias_points(get_accepted_geometry_record(self.analysis_data, geometry_id))

    def get_experiment_design(self) -> dict[str, Any]:
        """Return the canonical experimental design and its explicit unknowns."""
        return get_experiment_design_record(self.analysis_data)

    def update_experiment_design(
        self,
        design: Mapping[str, Any] | None = None,
        *,
        replace: bool = False,
        source: str | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """Persist experiment design facts without assuming a fixed assay schema."""
        return update_experiment_design_record(
            self.analysis_data,
            design,
            replace=replace,
            source=source,
            **fields,
        )

    def accept_tracking_dataset(
        self,
        ref: str | dict[str, Any] | None = None,
        *,
        video: str | os.PathLike | None = None,
        coordinate_key: str | None = None,
        status: str = "accepted",
        notes: str | list[Any] | None = None,
        record_id: str | None = None,
    ) -> dict[str, Any]:
        """Promote one raw/filtered tracking coordinate dataset into canonical state."""
        candidates = self._matching_tracking_dataset_entries(
            ref=ref, video=video, coordinate_key=coordinate_key
        )
        if not candidates:
            raise KeyError("No tracking coordinate dataset matched the requested acceptance criteria.")
        if len(candidates) > 1:
            preferred = self._preferred_tracking_entries(candidates)
            if len(preferred) == 1:
                candidates = preferred
        if len(candidates) > 1:
            raise ValueError(
                f"Tracking dataset acceptance is ambiguous. Matches: {[c.get('id') for c in candidates[:12]]}"
            )
        entry = candidates[0]
        return store_accepted_tracking_dataset(
            self.analysis_data,
            video_name=entry.get("video_name"),
            video_path=entry.get("video_path"),
            accepted_tracking_dataset_id=str(entry.get("id")),
            coordinate_key=str(entry.get("coordinate_key")),
            path=str(entry.get("path")),
            raw_path=entry.get("raw_path"),
            filtered_path=entry.get("filtered_path"),
            metadata_path=entry.get("metadata_path"),
            filter_summary_path=entry.get("filter_summary_path"),
            filters_applied=entry.get("filters_applied") or [],
            filter_parameters=entry.get("filter_parameters") or {},
            labels=entry.get("labels") or [],
            lineage=entry.get("lineage") or {},
            status=status,
            notes=notes,
            record_id=record_id,
        )

    def list_accepted_tracking_datasets(self) -> list[dict[str, Any]]:
        return list_accepted_tracking_dataset_records(self.analysis_data)

    def get_accepted_tracking_dataset(
        self,
        video: str | None = None,
        *,
        ref: str | None = None,
    ) -> dict[str, Any] | None:
        return get_accepted_tracking_dataset_record(self.analysis_data, ref if ref is not None else video)

    def register_derived_artifact(
        self,
        artifact_id: str | dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Register reusable files by ID or manifest dictionary.

        Input paths may be a list or mapping; returned manifest['paths'] is always
        a name-to-file mapping. Use its .values() to iterate filenames.
        """
        from core.repl import actual_plot_paths

        if isinstance(artifact_id, dict) and "paths" in artifact_id:
            artifact_id = {**artifact_id, "paths": actual_plot_paths(artifact_id["paths"])}
        if "paths" in kwargs:
            kwargs["paths"] = actual_plot_paths(kwargs["paths"])
        return register_derived_artifact_record(self.analysis_data, artifact_id, **kwargs)

    def list_derived_artifacts(self) -> list[dict[str, Any]]:
        return list_derived_artifact_records(self.analysis_data)

    def save_analysis_method(
        self,
        method_id: str,
        source: str,
        *,
        entry_point: str = "analyze",
        input_artifact_ids: list[str] | None = None,
        parameters: dict[str, Any] | None = None,
        definition_hash: str = "",
    ) -> dict[str, Any]:
        """Save inspectable Python source through the existing artifact registry.

        The source is syntax-checked, never executed here. Content-addressed
        files let workers reuse an estimator without overwriting prior code.
        Callers must still verify its scientific suitability for their task.
        """
        import ast
        import hashlib
        import tempfile

        from core.artifact_paths import memory_dir

        tree = ast.parse(source)
        compile(tree, "<analysis-method>", "exec")
        if not any(isinstance(node, ast.FunctionDef) and node.name == entry_point for node in tree.body):
            raise ValueError(f"Analysis method must define the function {entry_point!r}")
        name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(method_id)).strip("._-")
        if not name:
            raise ValueError("A non-empty analysis method ID is required")
        metadata = dict(parameters or {})
        if definition_hash:
            if metadata.get("definition_hash") not in (None, "", definition_hash):
                raise ValueError("Conflicting definition_hash declarations")
            metadata["definition_hash"] = definition_hash
        dependencies = list(dict.fromkeys(input_artifact_ids or []))
        identity = json.dumps([source, entry_point, metadata, sorted(dependencies)], sort_keys=True)
        digest = hashlib.sha256(identity.encode()).hexdigest()
        artifact_id = f"{name}__{digest[:16]}"
        directory = memory_dir(self.analysis_data, "derived", "methods")
        path = directory / f"{artifact_id}.py"
        directory.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".method-", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(source)
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return self.register_derived_artifact(
            artifact_id,
            title=f"Reusable analysis method: {name}",
            artifact_type="analysis_method",
            paths={"method": str(path)},
            parameters=metadata,
            depends_on={"input_artifacts": dependencies},
            entry_point=entry_point,
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            notes="Syntax checked only; scientific suitability must be verified by the consuming analysis.",
        )

    def find_methods(self, query: str = "", limit: int = 3) -> list[dict[str, Any]]:
        """Up to 3 shared library methods that may fit this study (cards, no code)."""
        from core.method_library import find_methods

        return find_methods(self.analysis_data, query, limit=limit)

    def load_method(self, method_id: str, version: Any = None) -> Any:
        """Load a shared library method; call the result like its entry function.

        The version is pinned for this experiment. Check its output on one video
        and record the check with validate_method() before using it for
        reported numbers.
        """
        from core.method_library import load_method

        return load_method(self.analysis_data, method_id, version)

    def load_saved_code(self, reference: Any) -> Any:
        """Run a ``.py`` file saved in this experiment and return its names as attributes.

        ``reference`` is a path or the ID of an artifact that holds one ``.py``
        file. The file gets the same helpers and the same checks as a REPL call.
        """
        from core.artifact_paths import experiment_root
        from core.repl import python_repl

        root = experiment_root(self.analysis_data).resolve()
        text = os.fspath(reference) if isinstance(reference, (str, os.PathLike)) else ""
        path = os.path.join(root, os.path.expanduser(text)) if text.lower().endswith(".py") else ""
        if not path or not os.path.isfile(path):
            manifest = reference if isinstance(reference, dict) else self.get_derived_artifact(text)
            values = (manifest or {}).get("paths") or {}
            values = values.values() if isinstance(values, dict) else values
            sources = [str(item) for item in values if str(item).lower().endswith(".py")]
            if len(sources) != 1:
                raise ValueError(
                    f"No single saved .py file for {text or type(reference).__name__!r}. Pass its path"
                    + (f", for example {sources[0]!r}." if sources else " or an artifact ID that has one.")
                )
            path = os.path.join(root, sources[0])
        resolved = Path(path).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("load_saved_code only runs files inside the experiment folder.")
        source = resolved.read_text(encoding="utf-8")
        python_repl._validate_code(source)
        namespace = dict(python_repl.globals)
        namespace.update({"__name__": resolved.stem, "__file__": str(resolved)})
        before = dict(namespace)
        exec(compile(source, str(resolved), "exec"), namespace)
        return SavedCode(
            **{
                name: value
                for name, value in namespace.items()
                if not name.startswith("__") and (name not in before or before[name] is not value)
            }
        )

    def _saved_function_source(self, function: Any) -> str | None:
        """Text of the experiment file that ``load_saved_code`` took ``function`` from."""
        from core.artifact_paths import experiment_root

        filename = str(getattr(getattr(function, "__code__", None), "co_filename", "") or "")
        path = Path(filename)
        if not filename.endswith(".py") or not path.is_file():
            return None
        if not path.resolve().is_relative_to(experiment_root(self.analysis_data).resolve()):
            return None
        return path.read_text(encoding="utf-8")

    def validate_method(self, method_id: str, passed: bool, evidence: str) -> dict[str, Any]:
        """Record whether a loaded library method gave trustworthy output here."""
        from core.method_library import validate_method

        return validate_method(self.analysis_data, method_id, passed, evidence)

    def publish_method(
        self,
        method_id: str,
        source: str | None = None,
        *,
        function: Any = None,
        title: str,
        computes: str,
        inputs: str,
        outputs: str = "",
        entry_point: str | None = None,
        parameters: dict[str, Any] | None = None,
        definition_ids: Any = None,
        adapted_from: str = "",
        change_reason: str = "",
        allow_similar: bool = False,
    ) -> dict[str, Any]:
        """Publish the code that produced reported numbers to the shared method library.

        Pass ``function=`` a top-level function defined in this same REPL call or
        returned by ``load_saved_code`` (its imports, constants and helper functions
        are taken with it), or the full ``source`` text. Experiment-specific paths and values must be
        arguments. The definitions this experiment uses are recorded with their
        versions unless ``definition_ids`` names them.
        """
        from core import method_library
        from core.repl import python_repl

        entry = (
            entry_point
            or (getattr(function, "__name__", None) if function is not None else None)
            or method_library.main_function(source)
        )
        if source is None and function is not None:
            code = self._saved_function_source(function) or getattr(python_repl, "current_code", "")
            source = method_library.source_from_cell(code or "", entry)
        if not source:
            raise ValueError("Pass function=<a top-level function defined in this call> or source='...'.")
        result = method_library.publish_method(
            self.analysis_data,
            method_id,
            source,
            title=title,
            computes=computes,
            inputs=inputs,
            outputs=outputs,
            entry_point=entry,
            parameters=parameters,
            definition_ids=definition_ids,
            adapted_from=adapted_from,
            change_reason=change_reason,
            allow_similar=allow_similar,
        )
        if result.get("error"):
            # A refusal is shown in the call's output even when the return value is not printed.
            print(f"publish_method: {result['outcome']}: {result['error']}")
        else:
            # Code linked to a researcher's (binding) definition is checked against
            # that rule after this REPL call; the result is shown in the tool output.
            try:
                from core.rule_check import queue_checks

                card = method_library.get_method(
                    self.analysis_data, str((result.get("method") or {}).get("id") or method_id)
                )
                if card and queue_checks(self.analysis_data, card=card, source=source):
                    print(
                        "publish_method: queued a check against the researcher's rule (result follows this call)."
                    )
            except Exception:  # the check must never break publishing
                pass
        return result

    def get_derived_artifact(self, ref: str | None = None) -> dict[str, Any] | None:
        """Return a manifest with paths as a name-to-file mapping, or None.

        Use manifest['paths'].values() for filenames, even if registration used a list.
        """
        return get_derived_artifact_record(self.analysis_data, ref)

    def find_compatible_derived_artifact(self, **kwargs: Any) -> dict[str, Any] | None:
        """Find an exact dependency/parameter-compatible reusable artifact."""
        return find_compatible_derived_artifact_record(self.analysis_data, **kwargs)

    def save_filtered_tracking_dataset(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        saved = save_filtered_tracking_dataset_record(*args, **kwargs)
        result = args[0] if args else None
        source_video = getattr(result, "source_video", None)
        try:
            AnalysisSDK(self.analysis_data).accept_tracking_dataset(
                video=str(source_video or ""),
                coordinate_key="filtered",
                notes="Auto-accepted latest filtered tracking dataset.",
            )
        except Exception:
            pass
        return saved

    def list_artifacts(self, kind: str | None = None, label: str | None = None) -> list[dict[str, Any]]:
        items = list(self.artifacts)
        if kind:
            items = [a for a in items if str(a.get("kind")) == str(kind)]
        if label:
            low = str(label).lower()
            label_key = _pointing_label_key(label)
            items = [
                a
                for a in items
                if low in str(a.get("label", "")).lower()
                or low in str(a.get("id", "")).lower()
                or low in str(a.get("key", "")).lower()
                or any(
                    label_key
                    and (
                        label_key == _pointing_label_key(a.get(field))
                        or label_key in _pointing_label_key(a.get(field))
                    )
                    for field in ("label", "id", "key")
                )
            ]
        return items

    def list_data(self) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        for artifact in self.artifacts:
            kind = str(artifact.get("kind") or "unknown")
            by_kind[kind] = by_kind.get(kind, 0) + 1
        pointing_points = self.list_pointing_points()
        pointing_runs = self.list_pointing_runs()
        accepted_geometries = self.list_accepted_geometries()
        accepted_tracking_datasets = self.list_accepted_tracking_datasets()
        derived_artifacts = self.list_derived_artifacts()
        published_results = self.list_published_results()
        return {
            "active_video": self.analysis_data.get("active_video_path")
            or self.analysis_data.get("video_path"),
            "artifact_count": len(self.artifacts),
            "artifact_counts_by_kind": by_kind,
            "tracking_datasets": self.list_tracking_datasets(),
            "segmentation_masks": self.list_segmentation_masks(),
            "experiment_files": self.list_experiment_files(),
            "pointing_masks": sorted(
                str(label)
                for label, item in (state_store.cget(self.analysis_data, "pointing_masks") or {}).items()
                if pointing_mask_is_usable(item)
            ),
            "pointing_points": [p.get("label") for p in pointing_points],
            "pointing_runs": [
                {
                    "video_name": run.get("video_name"),
                    "metadata_path": run.get("metadata_path"),
                    "point_labels": sorted((run.get("pointing_points") or {}).keys()),
                }
                for run in pointing_runs
            ],
            "accepted_geometries": [item.get("id") for item in accepted_geometries],
            "accepted_tracking_datasets": [item.get("id") for item in accepted_tracking_datasets],
            "derived_artifacts": [item.get("id") for item in derived_artifacts],
            "published_results": [item.get("id") for item in published_results],
        }

    def list_tracking_models(self, scope: str = "shared") -> list[dict[str, Any]]:
        """List compact shared-library cards or explicit experiment snapshots."""
        normalized_scope = str(scope or "shared").strip().lower().replace("-", "_")
        if normalized_scope in {"shared", "global", "library"}:
            from tools.interactive.tracking_model_library import list_model_cards

            cards = list_model_cards(self.analysis_data)
            inventory_scope = "shared"
        elif normalized_scope in {"experiment", "local", "snapshot", "snapshots"}:
            long_term_memory_dir = self.analysis_data.get("long_term_memory_dir")
            if not long_term_memory_dir:
                experiment_root = self.analysis_data.get("experiment_root")
                long_term_memory_dir = (
                    str(Path(str(experiment_root)) / "long_term_memory") if experiment_root else None
                )
            cards = []
            model_inputs = (
                Path(str(long_term_memory_dir)).expanduser() / "model_inputs"
                if long_term_memory_dir
                else None
            )
            if model_inputs is not None and model_inputs.is_dir():
                for card_path in sorted(model_inputs.glob("*/model_card.json")):
                    try:
                        card = json.loads(card_path.read_text(encoding="utf-8"))
                    except (OSError, UnicodeError, json.JSONDecodeError):
                        continue
                    if not isinstance(card, dict):
                        continue
                    card = dict(card)
                    card["card_path"] = str(card_path.resolve())
                    cards.append(card)
            inventory_scope = "experiment_snapshot"
        else:
            raise ValueError(
                "scope must be 'shared' or 'experiment'. "
                "Shared is the complete reusable model library; experiment is "
                "limited to snapshots copied into the active experiment."
            )

        compact: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for card in cards:
            if not isinstance(card, dict):
                continue
            model_id = str(card.get("id") or "").strip()
            if not model_id or model_id in seen_ids:
                continue
            seen_ids.add(model_id)
            schema = card.get("tracking_schema")
            if not isinstance(schema, dict):
                schema = {}
            source_paths = [str(path) for path in (card.get("source_videos") or []) if str(path).strip()]
            compact.append(
                {
                    "id": model_id,
                    "display_name": str(card.get("display_name") or card.get("title") or model_id),
                    "description": str(card.get("description") or ""),
                    "enabled": bool(card.get("enabled", True)),
                    "status": str(card.get("status") or ""),
                    "scope": str(card.get("scope") or ""),
                    "inventory_scope": inventory_scope,
                    "created_at": str(card.get("created_at") or ""),
                    "object_count": int(schema.get("object_count") or 0),
                    "object_names": [str(name) for name in (schema.get("object_names") or [])],
                    "keypoint_names": [str(name) for name in (schema.get("keypoint_names") or [])],
                    "source_video_count": len(source_paths),
                    "source_videos": [
                        {
                            "video_name": Path(path).name,
                            "video_path": path,
                        }
                        for path in source_paths
                    ],
                    "card_path": str(card.get("card_path") or ""),
                }
            )
        compact.sort(
            key=lambda item: (item["created_at"], item["id"]),
            reverse=True,
        )
        return compact

    def resolve_artifact(
        self, artifact_id_or_label: str | None = None, kind: str | None = None
    ) -> dict[str, Any]:
        matches = self.list_artifacts(kind=kind)
        if artifact_id_or_label:
            query = str(artifact_id_or_label).lower()
            exact = [
                a
                for a in matches
                if query
                in {
                    str(a.get("id", "")).lower(),
                    str(a.get("label", "")).lower(),
                    str(a.get("key", "")).lower(),
                }
            ]
            if _is_tracking_artifact_id(query):
                matches = [item for item in matches if str(item.get("id", "")).lower() == query]
            elif exact:
                matches = exact
            else:
                matches = [
                    a
                    for a in matches
                    if query in str(a.get("id", "")).lower()
                    or query in str(a.get("label", "")).lower()
                    or query in str(a.get("path", "")).lower()
                ]
        if not matches:
            raise KeyError(
                f"No artifact matched {artifact_id_or_label!r} kind={kind!r}. Available: {[a.get('id') for a in self.artifacts[:20]]}"
            )
        if len(matches) > 1:
            ids = [str(a.get("id")) for a in matches[:12]]
            raise ValueError(f"Artifact reference is ambiguous. Matches: {ids}")
        return dict(matches[0])

    def describe_array(self, path_or_artifact: Any) -> dict[str, Any]:
        path = self._path_from_any(path_or_artifact)
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"Array path does not exist: {path}")
        suffix = Path(path).suffix.lower()
        if suffix in {".npy", ".npz", *H5_MASK_EXTENSIONS}:
            return {"path": path, **describe_array_file(path)}
        raise ValueError(f"Unsupported array file format: {path}")

    def load_artifact(
        self, artifact_id_or_label: str | None = None, kind: str | None = None, mmap_mode: str | None = None
    ) -> Any:
        artifact = self.resolve_artifact(artifact_id_or_label, kind=kind)
        path = artifact.get("path")
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"Artifact path does not exist: {path}")
        suffix = Path(path).suffix.lower()
        if suffix in {".npy", ".npz"}:
            return np.load(path, mmap_mode=mmap_mode)
        if suffix in H5_MASK_EXTENSIONS:
            return open_mask_array(path, mmap_mode=mmap_mode)
        if suffix in {*DOCUMENT_EXTENSIONS, *TEXT_DATA_EXTENSIONS}:
            return self.load_experiment_file_text(
                str(artifact.get("id") or artifact_id_or_label or artifact.get("label"))
            )
        if suffix in IMAGE_EXTENSIONS:
            return self.safe_imread(path)
        raise ValueError(f"No default loader for artifact {artifact.get('id')} at {path}")

    def list_experiment_files(self) -> list[dict[str, Any]]:
        items = [
            a
            for a in self.artifacts
            if a.get("kind")
            in {
                "document",
                "table_data",
                "structured_data",
                "array_data",
                "scientific_binary",
                "image",
                "data_file",
            }
        ]
        return [
            {
                "id": item.get("id"),
                "label": item.get("label"),
                "kind": item.get("kind"),
                "path": item.get("path"),
                "suffix": item.get("suffix") or Path(str(item.get("path") or "")).suffix.lower(),
                "size_bytes": item.get("size_bytes"),
            }
            for item in items
        ]

    def load_experiment_file_text(
        self,
        file_id_or_label: str | None = None,
        *,
        max_chars: int | None = 60000,
        start: int = 0,
    ) -> dict[str, Any]:
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise ValueError("start must be a nonnegative character offset.")
        readable_kinds = {"document", "table_data", "structured_data"}
        files = [item for item in self.list_experiment_files() if item.get("kind") in readable_kinds]
        if file_id_or_label:
            query = str(file_id_or_label).lower()
            files = [
                item
                for item in files
                if query in str(item.get("id", "")).lower()
                or query in str(item.get("label", "")).lower()
                or query in str(item.get("path", "")).lower()
            ]
        if not files:
            raise KeyError(
                "No readable experiment files are available. Use Add data to add a PDF, text, markdown, "
                "CSV/TSV, JSON/YAML, or XML file, or inspect list_data()['experiment_files']."
            )
        if len(files) > 1 and not file_id_or_label:
            active_data = safe_abs_path(self.analysis_data.get("active_data_path"))
            if active_data:
                active_matches = [item for item in files if safe_abs_path(item.get("path")) == active_data]
                if len(active_matches) == 1:
                    files = active_matches
        if len(files) > 1 and not file_id_or_label:
            raise ValueError(
                f"Multiple readable experiment files are available; pass one id/label. Available: {[item.get('label') for item in files[:12]]}"
            )
        if len(files) > 1:
            exact = [
                item
                for item in files
                if str(item.get("id", "")).lower() == str(file_id_or_label).lower()
                or str(item.get("label", "")).lower() == str(file_id_or_label).lower()
            ]
            files = exact or files
        if len(files) > 1:
            raise ValueError(
                f"Experiment file reference is ambiguous. Matches: {[item.get('label') for item in files[:12]]}"
            )

        artifact = self.resolve_artifact(str(files[0]["id"]))
        path = str(artifact.get("path") or "")
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"Experiment file path does not exist: {path}")
        suffix = Path(path).suffix.lower()
        page_count: int | None = None
        if suffix == ".pdf":
            try:
                from PyPDF2 import PdfReader
            except Exception as exc:
                raise ImportError("PyPDF2 is required to read PDFs. Install requirements first.") from exc
            reader = PdfReader(path)
            page_count = len(reader.pages)
            parts: list[str] = []
            for idx, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    parts.append(f"\n\n--- page {idx + 1} ---\n{text}")
            text = "".join(parts).strip()
        elif suffix in {*DOCUMENT_EXTENSIONS, *TEXT_DATA_EXTENSIONS}:
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                text = handle.read()
        else:
            raise ValueError(f"Unsupported text-readable experiment file format: {path}")

        full_chars = len(text)
        if start > full_chars:
            raise ValueError(f"start exceeds the file length ({full_chars} characters).")
        text = text[start:]
        truncated = False
        if max_chars is not None and max_chars > 0 and len(text) > int(max_chars):
            text = text[: int(max_chars)]
            truncated = True
        return {
            "id": artifact.get("id"),
            "label": artifact.get("label"),
            "path": path,
            "suffix": suffix,
            "text": text,
            "chars": len(text),
            "full_chars": full_chars,
            "start": start,
            "next_start": start + len(text) if start + len(text) < full_chars else None,
            "truncated": truncated,
            "page_count": page_count,
            "artifact": artifact,
        }

    @staticmethod
    def _tracking_video_key(entry: dict[str, Any]) -> str:
        return str(
            entry.get("video_name")
            or os.path.basename(str(entry.get("video_path") or entry.get("path") or "tracking"))
        )

    @staticmethod
    def _entry_matches_video(entry: dict[str, Any], query: str | os.PathLike | None) -> bool:
        query_text = str(query or "").strip()
        if not query_text:
            return True
        query_base = os.path.basename(query_text)
        query_stem = Path(query_base).stem.lower()
        query_abs = safe_abs_path(query_text)
        for value in (entry.get("video_name"), entry.get("video_path"), entry.get("path")):
            if not value:
                continue
            text = str(value)
            if query_abs and safe_abs_path(text) == query_abs:
                return True
            base = os.path.basename(text)
            stem = Path(base).stem.lower()
            if query_base and base.lower() == query_base.lower():
                return True
            if query_stem and stem == query_stem:
                return True
        return False

    def _matching_tracking_dataset_entries(
        self,
        ref: str | dict[str, Any] | None = None,
        *,
        video: str | os.PathLike | None = None,
        coordinate_key: str | None = None,
    ) -> list[dict[str, Any]]:
        candidates = self.list_tracking_datasets()
        dataset_ref: Any = ref
        if isinstance(ref, dict):
            if ref.get("accepted_tracking_dataset_id") and ref.get("path"):
                path = safe_abs_path(ref["path"])
                candidates = [entry for entry in candidates if entry.get("path") == path]
            dataset_ref = (
                ref.get("accepted_tracking_dataset_id")
                or ref.get("id")
                or ref.get("path")
                or ref.get("video_name")
                or ref.get("coordinate_key")
            )
        if dataset_ref:
            query = str(dataset_ref).lower()
            candidates = [
                c
                for c in candidates
                if query in str(c.get("id", "")).lower()
                or query in str(c.get("video_name", "")).lower()
                or query in str(c.get("coordinate_key", "")).lower()
                or query in str(c.get("path", "")).lower()
            ]
            exact = [c for c in candidates if str(c.get("id", "")).lower() == query]
            if exact or _is_tracking_artifact_id(query):
                candidates = exact
        if video:
            candidates = [c for c in candidates if self._entry_matches_video(c, video)]
        if coordinate_key:
            key = str(coordinate_key).strip().lower()
            candidates = [c for c in candidates if str(c.get("coordinate_key") or "").lower() == key]
        return candidates

    def _preferred_tracking_entries(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        accepted_by_video = {
            str(record.get("video") or ""): str(record.get("accepted_tracking_dataset_id") or "")
            for record in self.list_accepted_tracking_datasets()
            if record.get("accepted_tracking_dataset_id")
        }
        grouped: dict[str, list[dict[str, Any]]] = {}
        for entry in candidates:
            grouped.setdefault(self._tracking_video_key(entry), []).append(entry)

        selected: list[dict[str, Any]] = []
        for video_key, entries in grouped.items():
            accepted_id = accepted_by_video.get(video_key)
            if accepted_id:
                accepted = [entry for entry in entries if str(entry.get("id") or "") == accepted_id]
                if accepted:
                    selected.append(dict(accepted[0]))
                    continue
            preferred = [entry for entry in entries if entry.get("coordinate_key") == "filtered"] or entries
            if len(preferred) > 1:
                ids = [entry["id"] for entry in preferred]
                raise ValueError(
                    f"Tracking dataset reference is ambiguous for {video_key}. Choose one ID from {ids}."
                )
            selected.append(dict(preferred[0]))
        return selected

    def list_tracking_datasets(self) -> list[dict[str, Any]]:
        items = [
            a
            for a in self.artifacts
            if a.get("kind") == "tracking_coordinates" and a.get("key") in TRACKING_COORDINATE_KEYS
        ]
        accepted_ids = {
            str(record.get("accepted_tracking_dataset_id") or "")
            for record in self.list_accepted_tracking_datasets()
        }
        entries: list[dict[str, Any]] = []
        for item in items:
            metadata_info = _tracking_metadata_info_for_path(item.get("metadata_path"), item.get("path"))
            coordinate_paths = item.get("coordinate_paths") or metadata_info.get("coordinate_paths") or {}
            if not isinstance(coordinate_paths, dict):
                coordinate_paths = {}
            entries.append(
                {
                    "id": item.get("id"),
                    "video_name": item.get("video_name") or item.get("label"),
                    "video_path": item.get("video_path") or item.get("source_video"),
                    "coordinate_key": item.get("key"),
                    "path": item.get("path"),
                    "raw_path": item.get("raw_path") or coordinate_paths.get("raw"),
                    "filtered_path": item.get("filtered_path") or coordinate_paths.get("filtered"),
                    "shape": item.get("shape"),
                    "labels": item.get("labels"),
                    "fps": item.get("fps"),
                    "metadata_path": item.get("metadata_path"),
                    "confidence_path": metadata_info.get("confidence_path", item.get("confidence_path")),
                    "filter_summary_path": item.get("filter_summary_path")
                    or metadata_info.get("filter_summary_path"),
                    "filter_source_path": item.get("filter_source_path")
                    or metadata_info.get("filter_source_path"),
                    "filters_applied": item.get("filters_applied") or metadata_info.get("filters_applied"),
                    "filter_parameters": item.get("filter_parameters")
                    or metadata_info.get("filter_parameters"),
                    "lineage": item.get("lineage") or metadata_info.get("lineage") or {},
                    "is_accepted": str(item.get("id") or "") in accepted_ids,
                }
            )
        return entries

    def select_tracking_datasets(
        self,
        video: str | os.PathLike | list[Any] | tuple[Any, ...] | None = None,
        *,
        video_names: str | os.PathLike | list[Any] | tuple[Any, ...] | None = None,
    ) -> list[dict[str, Any]]:
        """Return one canonical tracking coordinate dataset per video."""
        if video_names is None:
            video_names = video
        candidates = self.list_tracking_datasets()

        if video_names is None:
            requested: list[str] = []
        elif isinstance(video_names, (str, os.PathLike)):
            requested = [str(video_names)]
        else:
            requested = [str(name) for name in video_names if name is not None]

        scoped: list[dict[str, Any]] = []
        seen_scoped: set[tuple[Any, Any, Any]] = set()
        if requested:
            for query in requested:
                for entry in candidates:
                    if not self._entry_matches_video(entry, query):
                        continue
                    key = (entry.get("video_name"), entry.get("path"), entry.get("coordinate_key"))
                    if key not in seen_scoped:
                        seen_scoped.add(key)
                        scoped.append(entry)
        else:
            scoped = candidates

        if not scoped:
            raise KeyError(
                "No tracking coordinate datasets matched the requested video. "
                "Inspect list_tracking_datasets() for available entries."
            )

        return self._preferred_tracking_entries(scoped)

    def list_segmentation_masks(self) -> list[dict[str, Any]]:
        items = [
            a
            for a in self.artifacts
            if a.get("kind") == "video_segmentation_data" and a.get("key") == "masks"
        ]
        return [
            {
                "id": item.get("id"),
                "label": item.get("label"),
                "path": item.get("path"),
                "shape": item.get("shape"),
                "dtype": item.get("dtype"),
                "source_video": item.get("source_video"),
                "size_bytes": item.get("size_bytes"),
                "representation": item.get("representation"),
                "object_labels": item.get("object_labels") or [],
                "fps": item.get("fps"),
                "total_frames": item.get("total_frames"),
                "provenance": item.get("provenance"),
            }
            for item in items
        ]

    def load_segmentation_masks(self, dataset_id: str | None = None):
        candidates = self.list_segmentation_masks()
        if dataset_id:
            query = str(dataset_id).lower()
            candidates = [
                c
                for c in candidates
                if query in str(c.get("id", "")).lower()
                or query in str(c.get("label", "")).lower()
                or query in str(c.get("path", "")).lower()
            ]
        if not candidates:
            raise KeyError(
                "No video segmentation mask dataset is available. Run segmentation first or call browse_mask_data()."
            )
        if len(candidates) > 1 and not dataset_id:
            raise ValueError(
                f"Multiple segmentation mask datasets are available; pass one id. Available: {[c.get('id') for c in candidates[:12]]}"
            )
        if len(candidates) > 1:
            exact = [c for c in candidates if str(c.get("id", "")).lower() == str(dataset_id).lower()]
            candidates = exact or candidates
        if len(candidates) > 1:
            raise ValueError(
                f"Segmentation mask reference is ambiguous. Matches: {[c.get('id') for c in candidates[:12]]}"
            )
        artifact = self.resolve_artifact(candidates[0]["id"], kind="video_segmentation_data")
        if artifact.get("key") != "masks":
            raise ValueError(f"Resolved artifact is not a mask dataset: {artifact.get('id')}")
        return open_mask_array(str(artifact["path"]))

    def load_segmentation_mask_frame(
        self,
        frame_index: int,
        object_index: int = 0,
        dataset_id: str | None = None,
    ) -> dict[str, Any]:
        """Return a dictionary with a 2D numeric array in ``result['mask']``.

        Other fields describe the selected frame, object, shape, and area.
        Pass only the mask field to array operations or mask geometry helpers.
        """
        masks = self.load_segmentation_masks(dataset_id)
        try:
            shape = tuple(getattr(masks, "shape", ()))
            if len(shape) != 4:
                raise ValueError(
                    f"Expected segmentation masks with shape (frames, objects, height, width), got {shape}."
                )
            frame_idx = max(0, min(int(frame_index), shape[0] - 1))
            obj_idx = max(0, min(int(object_index), shape[1] - 1))
            mask = np.asarray(masks[frame_idx, obj_idx], dtype=np.uint8)
        finally:
            if hasattr(masks, "close"):
                masks.close()
        return {
            "mask": mask,
            "frame_index": frame_idx,
            "object_index": obj_idx,
            "shape": list(mask.shape),
            "area_px": int((mask > 0).sum()),
        }

    def load_tracking_dataset(
        self,
        ref: str | dict[str, Any] | None | object = _TRACKING_DATASET_REF_UNSET,
        *,
        video: str | os.PathLike | None = None,
        coordinate_key: str | None = None,
        include_interpolated_mask: bool = False,
    ) -> dict[str, Any]:
        """Return a dictionary containing tracking arrays and their metadata.

        Select ``result['coords_3d']`` for (frames, labels, 2) coordinates or
        ``result['coords_flat']`` for the flat 2D representation. Read labels,
        label_indices, and fps by key; do not tuple-unpack the dictionary or
        apply array operations to it directly.

        ``confidence`` is a numeric (frames, labels) array aligned to coords_3d,
        or None if the tracker did not produce it. ``confidence_path`` records
        its source. These are tracker scores before downstream filters.
        NaNs indicate unknown confidence. Invalid declared arrays raise an error.

        Set ``include_interpolated_mask=True`` to request ``interpolated_mask``
        and its source path. True marks missing or repaired points at tracking
        time. A None mask means this provenance is unavailable.
        """
        ref_was_omitted = ref is _TRACKING_DATASET_REF_UNSET
        if not ref_was_omitted and ref is None:
            raise ValueError(
                "Tracking dataset reference resolved to None. "
                "Inspect get_accepted_tracking_dataset(video) before loading; "
                "do not silently substitute another video's dataset."
            )
        if ref_was_omitted:
            ref = None
        accepted_record = None
        if ref_was_omitted and coordinate_key is None:
            accepted_record = self.get_accepted_tracking_dataset(str(video)) if video else None
            if accepted_record is None and video is None:
                active_video = self.analysis_data.get("active_video_path") or self.analysis_data.get(
                    "video_path"
                )
                accepted_record = (
                    self.get_accepted_tracking_dataset(str(active_video)) if active_video else None
                )
            if accepted_record is None and len(self.list_accepted_tracking_datasets()) == 1:
                accepted_record = self.list_accepted_tracking_datasets()[0]
            if accepted_record is not None:
                ref = accepted_record

        candidates = self._matching_tracking_dataset_entries(
            ref=ref, video=video, coordinate_key=coordinate_key
        )
        if not candidates and accepted_record is not None:
            raise KeyError(
                "Accepted tracking dataset no longer matches an available coordinate artifact. "
                "Inspect list_tracking_datasets() and accept a current dataset."
            )
        if not candidates and ref is None:
            candidates = self.select_tracking_datasets(video)
        if not candidates:
            raise KeyError(
                "No tracking coordinate datasets are available. Run tracking first or inspect list_data()."
            )
        if len(candidates) > 1 and ref is None and coordinate_key is None:
            candidates = self._preferred_tracking_entries(candidates)
        if len(candidates) > 1 and ref is None:
            raise ValueError(
                f"Multiple tracking datasets are available; pass one id. Available: {[c.get('id') for c in candidates[:12]]}"
            )
        if len(candidates) > 1:
            raise ValueError(
                f"Tracking dataset reference is ambiguous. Matches: {[c.get('id') for c in candidates[:12]]}"
            )

        entry = candidates[0]
        artifact = self.resolve_artifact(entry["id"])
        coords_array = np.load(artifact["path"])
        labels = artifact.get("labels") or []
        if not isinstance(labels, list):
            labels = list(labels) if labels else []
        if coords_array.ndim == 3 and coords_array.shape[-1] == 2:
            coords_3d = coords_array
            if not labels:
                labels = [f"feature_{i}" for i in range(coords_3d.shape[1])]
            elif len(labels) != coords_3d.shape[1]:
                raise ValueError(
                    f"Coordinate array shape {coords_array.shape} does not match {len(labels)} labels "
                    f"(expected {coords_3d.shape[1]} features)."
                )
            coords_flat = coords_array.reshape(coords_array.shape[0], coords_array.shape[1] * 2)
        elif coords_array.ndim == 2:
            if not labels:
                if coords_array.shape[1] % 2 != 0:
                    raise ValueError(
                        f"Cannot infer feature labels from odd coordinate width {coords_array.shape[1]}."
                    )
                labels = [f"feature_{i}" for i in range(coords_array.shape[1] // 2)]
            expected_cols = len(labels) * 2
            if coords_array.shape[1] != expected_cols:
                raise ValueError(
                    f"Coordinate array shape {coords_array.shape} does not match {len(labels)} labels "
                    f"(expected {expected_cols} columns)."
                )
            coords_flat = coords_array
            coords_3d = coords_array.reshape(coords_array.shape[0], len(labels), 2)
        else:
            raise ValueError(f"Unsupported coordinate array shape: {coords_array.shape}")
        metadata = {}
        if artifact.get("metadata_path") and os.path.exists(str(artifact["metadata_path"])):
            with open(str(artifact["metadata_path"]), "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
        confidence_info = _tracking_metadata_info_for_path(
            artifact.get("metadata_path"), artifact.get("path")
        )
        confidence_path = confidence_info.get("confidence_path", artifact.get("confidence_path"))
        source_labels = confidence_info.get("confidence_labels", artifact.get("confidence_labels"))
        confidence = load_tracking_confidence(
            confidence_path, n_frames=coords_3d.shape[0], labels=labels, confidence_labels=source_labels
        )
        provenance = {}
        if include_interpolated_mask:
            path = confidence_info.get("interpolated_mask_path", artifact.get("interpolated_mask_path"))
            provenance["interpolated_mask_path"] = path
            provenance["interpolated_mask"] = load_tracking_interpolated_mask(
                path, n_frames=coords_3d.shape[0], labels=labels, source_labels=source_labels
            )
        accepted = self.get_accepted_tracking_dataset(str(entry.get("video_name") or "")) or None
        if accepted and str(accepted.get("accepted_tracking_dataset_id") or "") != str(entry.get("id") or ""):
            accepted = None
        return {
            "id": artifact.get("id"),
            "coordinate_key": artifact.get("key"),
            "path": artifact.get("path"),
            "coordinate_paths": artifact.get("coordinate_paths") or {},
            "coords_flat": coords_flat,
            "coords_3d": coords_3d,
            "confidence": confidence,
            "confidence_path": confidence_path,
            **provenance,
            "labels": labels,
            "label_indices": TrackingLabelIndices(labels),
            "fps": artifact.get("fps"),
            "video_name": artifact.get("video_name") or artifact.get("label"),
            "video_path": artifact.get("video_path") or artifact.get("source_video"),
            "metadata_path": artifact.get("metadata_path"),
            "metadata": metadata,
            "filter_summary_path": artifact.get("filter_summary_path"),
            "filters_applied": artifact.get("filters_applied") or [],
            "filter_parameters": artifact.get("filter_parameters") or {},
            "accepted_tracking_dataset": accepted,
        }

    @staticmethod
    def resolve_tracking_label(
        dataset_or_labels: Mapping[str, Any] | list[Any] | tuple[Any, ...],
        label: str,
    ) -> str:
        """Resolve a requested keypoint name to one canonical tracking label.

        Exact labels win. Otherwise a normalized unique suffix is accepted so
        that a request such as ``nose`` can resolve to ``mouse_nose``. Multiple
        suffix matches are rejected rather than guessing between animals.
        """
        if isinstance(dataset_or_labels, Mapping):
            labels_value = dataset_or_labels.get("labels") or []
        else:
            labels_value = dataset_or_labels
        try:
            return _resolve_tracking_label_value(labels_value, label)
        except TypeError as exc:
            raise TypeError("Expected a tracking dataset containing 'labels' or a label sequence.") from exc

    def load_pointing_mask(
        self,
        label: str | None = None,
        video_path: str | None = None,
    ) -> dict[str, Any]:
        """Load a reviewed mask from accepted geometry or legacy pointing state.

        Accepted geometry is authoritative. Pass its exact geometry ID, or use
        a stable mask label together with ``video_path`` when the same label was
        reviewed for multiple videos. Legacy pointing artifacts remain the
        fallback when no accepted region-mask geometry matches.

        Returns a dictionary: ``result['mask']`` is the numeric mask array;
        label, path, artifact, and optional accepted_geometry retain provenance.
        Pass the mask field, not the dictionary, to array or polygon operations.
        """
        query = str(label or "").strip().lower()
        requested_video = Path(str(video_path)).name.lower() if video_path else ""
        geometry_matches: list[dict[str, Any]] = []
        for geometry in self.list_accepted_geometries():
            if str(geometry.get("kind") or "").strip().lower() != "region_mask":
                continue
            scope = geometry.get("scope") if isinstance(geometry.get("scope"), dict) else {}
            geometry_video = str(
                geometry.get("video") or scope.get("video") or geometry.get("video_path") or ""
            )
            if requested_video and Path(geometry_video).name.lower() != requested_video:
                continue
            labels = scope.get("labels") if isinstance(scope.get("labels"), list) else []
            references = {
                str(geometry.get("id") or "").strip().lower(),
                *(str(item).strip().lower() for item in labels),
            }
            if query and query not in references:
                continue
            geometry_matches.append(geometry)

        if len(geometry_matches) > 1:
            choices = [
                f"{item.get('id')} ({item.get('video') or (item.get('scope') or {}).get('video')})"
                for item in geometry_matches[:12]
            ]
            raise ValueError(
                "Accepted geometry mask reference is ambiguous. Pass the exact geometry ID "
                f"or label plus video_path. Matches: {choices}"
            )
        if geometry_matches:
            geometry = geometry_matches[0]
            extra = geometry.get("extra") if isinstance(geometry.get("extra"), dict) else {}
            mask_path = extra.get("mask_h5d") or extra.get("mask_png")
            if not mask_path or not os.path.isfile(str(mask_path)):
                raise FileNotFoundError(
                    f"Accepted geometry {geometry.get('id')!r} has no readable mask array. "
                    f"Recorded paths: h5d={extra.get('mask_h5d')!r}, png={extra.get('mask_png')!r}"
                )
            suffix = Path(str(mask_path)).suffix.lower()
            if suffix in H5_MASK_EXTENSIONS:
                mask_array = open_mask_array(str(mask_path))
                try:
                    mask = np.asarray(mask_array)
                finally:
                    if hasattr(mask_array, "close"):
                        mask_array.close()
            elif suffix in IMAGE_EXTENSIONS:
                from PIL import Image

                with Image.open(str(mask_path)) as image:
                    mask = np.asarray(image.convert("L"))
            else:
                raise ValueError(f"Unsupported accepted geometry mask format: {mask_path}")
            geometry_label = next(iter((geometry.get("scope") or {}).get("labels") or []), None)
            artifact = {
                "id": geometry.get("id"),
                "kind": "accepted_geometry_mask",
                "label": geometry_label or geometry.get("id"),
                "path": str(mask_path),
                "source_video": geometry.get("video") or (geometry.get("scope") or {}).get("video"),
                "created_by": "accepted_geometry",
            }
            return {
                "mask": mask,
                "label": artifact["label"],
                "path": str(mask_path),
                "artifact": artifact,
                "accepted_geometry": geometry,
            }

        masks = self.list_artifacts(kind="pointing_mask", label=label)
        if requested_video:
            masks = [
                item
                for item in masks
                if Path(str(item.get("source_video") or "")).name.lower() == requested_video
            ]
        if not masks:
            raise KeyError(
                f"No accepted geometry or pointing masks matched label={label!r}, "
                f"video_path={video_path!r}. Available pointing masks: "
                f"{[a.get('label') for a in self.list_artifacts(kind='pointing_mask')]}"
            )
        if len(masks) > 1:
            raise ValueError(
                f"Pointing mask reference is ambiguous. Matches: {[a.get('id') for a in masks[:12]]}"
            )
        artifact = masks[0]
        mask_array = open_mask_array(str(artifact["path"]))
        try:
            mask = np.asarray(mask_array)
        finally:
            if hasattr(mask_array, "close"):
                mask_array.close()
        return {
            "mask": mask,
            "label": artifact.get("label"),
            "path": artifact.get("path"),
            "artifact": artifact,
        }

    def list_pointing_runs(self, video_path: str | None = None) -> list[dict[str, Any]]:
        """List saved pointing_tool runs from the active experiment."""
        runs: list[dict[str, Any]] = []
        for idx, metadata_path in enumerate(_iter_pointing_metadata_paths(self.analysis_data), start=1):
            run = _parse_pointing_metadata_file(metadata_path, self.analysis_data, idx)
            if run and _pointing_run_matches_video(run, video_path):
                runs.append(run)
        return runs

    def load_pointing_run(self, metadata_path_or_video: str | None = None) -> dict[str, Any]:
        """Load the latest pointing run, or the latest run matching a metadata path/video."""
        if metadata_path_or_video:
            direct = safe_abs_path(metadata_path_or_video)
            if direct and os.path.isfile(direct) and direct.endswith("_metadata.json"):
                run = _parse_pointing_metadata_file(direct, self.analysis_data, 1)
                if run:
                    return run
                raise ValueError(f"Could not parse pointing metadata: {direct}")
        runs = self.list_pointing_runs(metadata_path_or_video)
        if not runs:
            available = [
                run.get("video_name") or run.get("metadata_path") for run in self.list_pointing_runs()
            ]
            raise KeyError(
                f"No pointing runs matched {metadata_path_or_video!r}. Available: {available[:20]}"
            )
        return runs[-1]

    def load_pointing_points_for_video(
        self,
        video_path: str,
        *,
        all_runs: bool = False,
    ) -> dict[str, dict[str, Any]] | list[dict[str, Any]]:
        """Return QA-accepted point coordinates for a video.

        Raw metadata remains inspectable through ``list_pointing_runs`` but is
        intentionally not an analysis input until visual QA promotes it.
        """
        accepted_runs: list[dict[str, Any]] = []
        for run in self.list_pointing_runs(video_path):
            points = {
                str(item.get("label_key") or _pointing_label_key(item.get("label"))): item
                for item in run.get("points") or []
                if pointing_point_is_usable(item)
            }
            if points:
                accepted_runs.append({**run, "points": list(points.values()), "pointing_points": points})
        if not accepted_runs:
            raise KeyError(
                f"No QA-accepted pointing points matched video {video_path!r}. "
                "Inspect raw runs with list_pointing_runs() or complete visual QA."
            )
        if all_runs:
            return accepted_runs
        return {key: dict(item) for key, item in accepted_runs[-1]["pointing_points"].items()}

    @staticmethod
    def _pointing_label_key(label: Any) -> str:
        return _pointing_label_key(label)

    @staticmethod
    def _normalize_pointing_point(
        item: dict[str, Any],
        *,
        run_index: int | None = None,
        metadata_path: str | None = None,
        media_path: str | None = None,
        media: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        return _normalize_pointing_metadata_point(
            item,
            run_index=run_index,
            metadata_path=metadata_path,
            media_path=media_path,
            media=media,
        )

    def _latest_points_by_label(self) -> dict[str, dict[str, Any]]:
        context = state_store.read_memory(self.analysis_data)
        pointing_points = context.get("pointing_points") or {}
        latest: dict[str, dict[str, Any]] = {}
        if isinstance(pointing_points, dict):
            for key, item in pointing_points.items():
                if not pointing_point_is_usable(item):
                    continue
                point = self._normalize_pointing_point(item)
                if point:
                    latest[self._pointing_label_key(key) or point["label_key"]] = point
        return latest

    def list_pointing_points(self, all_runs: bool = False) -> list[dict[str, Any]]:
        if all_runs:
            points: list[dict[str, Any]] = []
            for run in self.list_pointing_runs():
                points.extend(point for point in (run.get("points") or []) if pointing_point_is_usable(point))
            return points
        latest_by_label = self._latest_points_by_label()
        return list(latest_by_label.values())

    def pointing_points_by_label(self) -> dict[str, dict[str, Any]]:
        """Return latest static point landmarks keyed by normalized label."""
        return {
            str(item.get("label_key") or self._pointing_label_key(item.get("label"))): dict(item)
            for item in self.list_pointing_points()
            if item.get("label") or item.get("label_key")
        }

    def get_pointing_point(self, label: str | None = None) -> dict[str, Any]:
        points = self.list_pointing_points()
        if label:
            query = str(label).lower().strip()
            query_key = self._pointing_label_key(label)
            exact = [
                item
                for item in points
                if str(item.get("label", "")).lower() == query
                or str(item.get("label_key", "")).lower() == query_key
            ]
            matches = exact or [
                item
                for item in points
                if query in str(item.get("label", "")).lower()
                or query_key in str(item.get("label_key", "")).lower()
                or query in str(item.get("description", "")).lower()
            ]
        else:
            matches = points
        if not matches:
            available = [item.get("label") for item in points]
            raise KeyError(f"No pointing point matched {label!r}. Available: {available}")
        if len(matches) > 1:
            labels = [str(item.get("label")) for item in matches[:12]]
            raise ValueError(f"Pointing point reference is ambiguous. Matches: {labels}")
        return dict(matches[0])

    def get_pointing_line(self, left_label: str, right_label: str) -> dict[str, Any]:
        left = self.get_pointing_point(left_label)
        right = self.get_pointing_point(right_label)
        xy = np.asarray([left["xy_px"], right["xy_px"]], dtype=np.float32)
        return {
            "points": [left, right],
            "xy_px": xy,
            "xy": xy,
            "x": xy[:, 0],
            "y": xy[:, 1],
        }

    def safe_imread(self, path_or_artifact: Any) -> np.ndarray:
        """Load an image as a channel-last RGB array.

        OpenCV is an implementation detail.  Its native BGR arrays must never
        cross the public analysis boundary because agent code commonly writes
        these arrays with imageio/matplotlib, both of which expect RGB.
        """
        path = self._path_from_any(path_or_artifact)
        if not path:
            raise ValueError("No image path was provided.")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Image path does not exist: {path}")
        import cv2

        image_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"OpenCV could not read image: {path}")
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    def safe_imshow(
        self,
        image_or_path: Any,
        ax: Any = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Display an RGB image-like value after checking shape and dtype."""
        import matplotlib.pyplot as plt

        value = image_or_path
        if isinstance(value, dict):
            for key in ("frame", "image", "mask"):
                if key in value:
                    value = value[key]
                    break
            else:
                value = self._path_from_any(value) or value
        if isinstance(value, (str, os.PathLike)):
            value = self.safe_imread(value)

        arr = np.asarray(value)
        if arr.dtype == object:
            raise TypeError(
                "safe_imshow received an object-dtype array. Inspect the source with "
                "`type(x)`, `np.asarray(x).shape`, and `np.asarray(x).dtype`; select a real "
                "numeric image/mask field before plotting."
            )
        if arr.ndim not in {2, 3}:
            raise ValueError(f"safe_imshow expected a 2D mask or 3D image, got shape {arr.shape}.")
        if arr.ndim == 3:
            if arr.shape[-1] == 1:
                arr = arr[..., 0]
            elif arr.shape[-1] not in {3, 4}:
                raise ValueError(f"safe_imshow expected channel-last RGB/RGBA image, got shape {arr.shape}.")
        if not (np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)):
            raise TypeError(f"safe_imshow expected numeric/bool image data, got dtype {arr.dtype}.")
        target_ax = ax or plt.gca()
        target_ax.imshow(arr, **kwargs)
        if title:
            target_ax.set_title(title)
        target_ax.axis("off")
        return target_ax

    def resolve_video_path(self, video_ref: str | os.PathLike | None = None) -> str:
        """Resolve a video reference through active experiment video metadata."""
        return resolve_video_reference(self.analysis_data, video_ref)

    def compute_silhouette_features(
        self,
        videos: str | list[str] | None = None,
        *,
        stride: int = 2,
        max_frames: int | None = None,
        use_arena: bool = True,
        force: bool = False,
        workers: int = 4,
        **options: Any,
    ):
        """Per-frame silhouette features for single-animal videos, computed once and cached.

        Columns: frame_index, time_s, valid, area_px, cx, cy, bbox_w, bbox_h,
        major_px, minor_px, elongation, orientation_deg, solidity, perimeter_px,
        circularity, speed_px_per_s. Background subtraction uses a median
        background; the accepted arena geometry of the video (widened 8% so
        rearing on the walls is kept) masks everything else when ``use_arena``.
        Results are cached under ``derived_artifacts/silhouette_features`` and
        reloaded by later calls with the same settings. One video returns a
        DataFrame; a list returns one DataFrame with a ``video`` column.
        """
        from tools.interactive.silhouette_features import (
            compute_silhouette_features_many,
            compute_video_silhouette_features,
        )

        single = videos is None or isinstance(videos, (str, os.PathLike))
        names = [videos] if single else list(videos)
        root = self.analysis_data.get("experiment_root")
        cache_dir = Path(str(root)) / "derived_artifacts" / "silhouette_features" if root else None
        jobs = []
        for name in names:
            path = self.resolve_video_path(name)
            polygon = self._arena_polygon_for_video(path) if use_arena else None
            jobs.append(
                dict(
                    video_path=path,
                    stride=stride,
                    max_frames=max_frames,
                    arena_polygon=polygon,
                    cache_dir=cache_dir,
                    force=force,
                    **options,
                )
            )
        if single:
            return compute_video_silhouette_features(**jobs[0])
        return compute_silhouette_features_many(jobs, workers=workers)

    def _arena_polygon_for_video(self, video_path: str) -> list[list[float]] | None:
        """Corner points of the accepted arena geometry recorded for this video, if any."""
        name = os.path.basename(str(video_path))
        try:
            records = self.list_accepted_geometries() or []
        except Exception:
            return None
        for record in records:
            if not isinstance(record, dict):
                continue
            owner = record.get("video") or record.get("video_path") or ""
            if os.path.basename(str(owner)) != name:
                continue
            points = record.get("points_px") or record.get("points") or {}
            values = list(points.values()) if isinstance(points, dict) else list(points)
            values = [v for v in values if isinstance(v, (list, tuple)) and len(v) == 2]
            if len(values) >= 3:
                return [[float(v[0]), float(v[1])] for v in values]
        return None

    def load_video_frame(
        self,
        video_path: str | None = None,
        frame_index: int = 0,
        *,
        video_ref: str | None = None,
        video: str | None = None,
    ) -> dict[str, Any]:
        """Return a dictionary with channel-last RGB pixels in ``result['frame']``.

        Select that field for image operations; retain the dictionary for video,
        frame index, and FPS metadata. ``video_ref`` and ``video`` are accepted
        as aliases of ``video_path`` (``resolve_video_path`` uses ``video_ref``).
        """
        path = self.resolve_video_path(video_path or video_ref or video)
        import cv2

        from core.video_io import video_capture

        with video_capture(path) as cap:
            if not cap.isOpened():
                raise ValueError(f"Could not open video: {path}")
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            idx = max(0, min(int(frame_index or 0), max(total - 1, 0)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame_bgr = cap.read()
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not ok or frame_bgr is None:
            raise ValueError(f"Could not read frame {idx} from {path}")
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return {
            "frame": frame_rgb,
            "color_space": "RGB",
            "frame_index": idx,
            "video_path": path,
            "fps": fps,
            "total_frames": total,
        }

    def _path_from_any(self, value: Any) -> str | None:
        if isinstance(value, dict):
            path = value.get("path") or value.get("mask_h5d") or value.get("mask_png")
            return safe_abs_path(path)
        if isinstance(value, (str, os.PathLike)):
            text = str(value)
            if os.path.exists(os.path.expanduser(text)):
                return safe_abs_path(text)
            try:
                return self.resolve_artifact(text).get("path")
            except Exception:
                return safe_abs_path(text)
        return None


def _coerce_mask_2d(mask: Any):
    import numpy as np

    m = np.squeeze(np.asarray(mask))
    if m.ndim > 2:
        m = m.reshape(-1, *m.shape[-2:])[0]
    return m


def mask_to_bbox(mask: Any) -> list[int] | None:
    """Return [x_min, y_min, x_max, y_max] for a 2D mask's nonzero region, or None if empty."""
    import numpy as np

    m = _coerce_mask_2d(mask)
    ys, xs = np.nonzero(m > 0)
    if xs.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def mask_to_polygon(mask: Any, *, epsilon: float = 1.5, max_points: int = 0) -> list[list[int]]:
    """Trace a 2D mask's largest external contour as a pixel polygon [[x, y], ...].

    epsilon is the Douglas-Peucker simplification tolerance in pixels (0 disables
    it); max_points, if > 0, evenly subsamples to at most that many vertices.
    Returns [] for an empty mask. Use this instead of hand-rolling
    cv2.findContours when converting pointing/segmentation masks to polygons.
    """
    import cv2
    import numpy as np

    binary = (_coerce_mask_2d(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    if epsilon and epsilon > 0:
        contour = cv2.approxPolyDP(contour, float(epsilon), True)
    polygon = [[int(point[0][0]), int(point[0][1])] for point in contour]
    if max_points and len(polygon) > max_points:
        step = max(1, len(polygon) // max_points)
        polygon = polygon[::step]
    return polygon


def make_repl_globals(analysis_data: dict[str, Any] | None) -> dict[str, Any]:
    sdk = AnalysisSDK(analysis_data)
    return {
        "analysis_sdk": sdk,
        "artifact_registry": sdk.artifacts,
        "mask_to_polygon": mask_to_polygon,
        "mask_to_bbox": mask_to_bbox,
        "publish_result": sdk.publish_result,
        "save_analysis_method": sdk.save_analysis_method,
        "find_methods": sdk.find_methods,
        "load_method": sdk.load_method,
        "load_saved_code": sdk.load_saved_code,
        "validate_method": sdk.validate_method,
        "publish_method": sdk.publish_method,
        "remember_result": sdk.remember_result,
        "list_published_results": sdk.list_published_results,
        "get_published_result": sdk.get_published_result,
        "accept_geometry": sdk.accept_geometry,
        "publish_geometry": sdk.publish_geometry,
        "list_accepted_geometries": sdk.list_accepted_geometries,
        "get_accepted_geometry": sdk.get_accepted_geometry,
        "get_experiment_design": sdk.get_experiment_design,
        "update_experiment_design": sdk.update_experiment_design,
        "accept_tracking_dataset": sdk.accept_tracking_dataset,
        "list_accepted_tracking_datasets": sdk.list_accepted_tracking_datasets,
        "get_accepted_tracking_dataset": sdk.get_accepted_tracking_dataset,
        "register_derived_artifact": sdk.register_derived_artifact,
        "list_derived_artifacts": sdk.list_derived_artifacts,
        "get_derived_artifact": sdk.get_derived_artifact,
        "find_compatible_derived_artifact": sdk.find_compatible_derived_artifact,
        "apply_filters_to_tracking_dataset": apply_filters_to_tracking_dataset,
        "save_filtered_tracking_dataset": sdk.save_filtered_tracking_dataset,
        "list_data": sdk.list_data,
        "list_artifacts": sdk.list_artifacts,
        "resolve_artifact": sdk.resolve_artifact,
        "describe_array": sdk.describe_array,
        "load_artifact": sdk.load_artifact,
        "list_experiment_files": sdk.list_experiment_files,
        "load_experiment_file_text": sdk.load_experiment_file_text,
        "list_tracking_datasets": sdk.list_tracking_datasets,
        "list_tracking_models": sdk.list_tracking_models,
        "select_tracking_datasets": sdk.select_tracking_datasets,
        "load_tracking_dataset": sdk.load_tracking_dataset,
        "resolve_tracking_label": sdk.resolve_tracking_label,
        "list_segmentation_masks": sdk.list_segmentation_masks,
        "load_segmentation_masks": sdk.load_segmentation_masks,
        "load_segmentation_mask_frame": sdk.load_segmentation_mask_frame,
        "load_pointing_mask": sdk.load_pointing_mask,
        "list_pointing_runs": sdk.list_pointing_runs,
        "load_pointing_run": sdk.load_pointing_run,
        "load_pointing_points_for_video": sdk.load_pointing_points_for_video,
        "list_pointing_points": sdk.list_pointing_points,
        "pointing_points_by_label": sdk.pointing_points_by_label,
        "get_pointing_point": sdk.get_pointing_point,
        "get_pointing_line": sdk.get_pointing_line,
        "resolve_video_path": sdk.resolve_video_path,
        "safe_imread": sdk.safe_imread,
        "safe_imshow": sdk.safe_imshow,
        "load_video_frame": sdk.load_video_frame,
        "compute_silhouette_features": sdk.compute_silhouette_features,
        "keypoints_on_frame": sdk.keypoints_on_frame,
        "trajectory_on_frame": sdk.trajectory_on_frame,
        "occupancy_heatmap_on_frame": sdk.occupancy_heatmap_on_frame,
        "group_strip_plot": sdk.group_strip_plot,
        "effect_ci_plot": sdk.effect_ci_plot,
    }
