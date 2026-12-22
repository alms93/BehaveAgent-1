"""Persistent registry for trained tracking model bundles.

The library stores compact model cards plus copied checkpoint artifacts outside
any one experiment, so future tracking runs can discover potentially reusable
BehaveAgent models without bloating the global system prompt.
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from core.artifact_paths import relocate_paths as _rewrite_bundle_paths
from core.model_weights import weights_sha256
from core.tracking_schema import common_tracking_object_unordered_keypoint_groups
from core.tracking_schema import normalize_keypoint_name as _normalize_keypoint_name

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_LIBRARY_DIR = "model_library"
REGISTRY_FILENAME = "registry.json"
REGISTRY_LOCK_FILENAME = ".registry.lock"
BUNDLE_LOCK_DIRNAME = ".bundle-locks"

logger = logging.getLogger(__name__)

EDITABLE_MODEL_CARD_FIELDS = frozenset(
    {
        "display_name",
        "title",
        "description",
        "when_to_use",
        "reuse_notes",
        "enabled",
    }
)


class TrackingModelRegistryCorruptionError(RuntimeError):
    """Raised when the on-disk tracking-model registry cannot be trusted."""


class TrackingModelSnapshotError(RuntimeError):
    """Raised when a durable model-bundle snapshot cannot be trusted."""


def _settings_value(analysis_data: dict | None, key: str, default: Any = None) -> Any:
    settings = (analysis_data or {}).get("_settings")
    if settings is not None and hasattr(settings, "get"):
        try:
            return settings.get(key, default)
        except Exception:
            return default
    return (analysis_data or {}).get(key.replace("/", "_"), default)


def resolve_model_library_dir(
    analysis_data: dict | None = None,
    model_library_dir: str | None = None,
) -> Path:
    raw = (
        model_library_dir
        or _settings_value(analysis_data, "paths/model_library")
        or (analysis_data or {}).get("model_library_dir")
        or DEFAULT_MODEL_LIBRARY_DIR
    )
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.mkdir(parents=True, exist_ok=True)
    (path / "models").mkdir(parents=True, exist_ok=True)
    return path


def _registry_path(library_dir: Path) -> Path:
    return library_dir / REGISTRY_FILENAME


@contextmanager
def _registry_file_lock(library_dir: Path, *, exclusive: bool):
    """Serialize registry access across GUI, CLI, and worker processes."""
    lock_path = library_dir / REGISTRY_LOCK_FILENAME
    with lock_path.open("a+b") as lock_handle:
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(lock_handle.fileno(), mode)
        try:
            yield
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _bundle_lock_path(library_dir: Path, model_id: str) -> Path:
    lock_dir = library_dir / BUNDLE_LOCK_DIRNAME
    lock_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(str(model_id).encode("utf-8")).hexdigest()
    return lock_dir / f"{digest}.lock"


@contextmanager
def _bundle_file_lock(library_dir: Path, model_id: str, *, exclusive: bool):
    """Keep one bundle stable while a worker reads it or deletion retires it."""
    lock_path = _bundle_lock_path(library_dir, model_id)
    with lock_path.open("a+b") as lock_handle:
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(lock_handle.fileno(), mode)
        try:
            yield
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _load_registry_path(path: Path) -> dict:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"version": 1, "models": []}
    try:
        data = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise TrackingModelRegistryCorruptionError(
            f"Tracking-model registry is unreadable and was left unchanged: {path}"
        ) from exc
    if not isinstance(data, dict):
        raise TrackingModelRegistryCorruptionError(
            f"Tracking-model registry must contain a JSON object and was left unchanged: {path}"
        )
    models = data.get("models")
    if not isinstance(models, list):
        raise TrackingModelRegistryCorruptionError(
            f"Tracking-model registry has an invalid 'models' collection and was left unchanged: {path}"
        )
    if any(not isinstance(model, dict) for model in models):
        raise TrackingModelRegistryCorruptionError(
            f"Tracking-model registry contains an invalid model card and was left unchanged: {path}"
        )
    data.setdefault("version", 1)
    return _relocate_copied_library_cards(data, path.parent)


def _relocate_copied_library_cards(data: dict, library_dir: Path) -> dict:
    """Point cards of a copied or moved library at this library's own bundles.

    A library copied to a new folder (for example a forked learning lineage)
    keeps absolute ``bundle_dir`` and artifact paths into the original folder,
    which the snapshot safety check rejects ("no safe bundle"). When a bundle
    with the same name exists under this library's models root, the card's
    paths are rewritten to it, so reuse reads only this library. The original
    location is kept in ``relocated_from_bundle_dir``.
    """
    models_root = library_dir / "models"
    try:
        resolved_models_root = models_root.resolve()
    except (OSError, RuntimeError):
        return data
    models = data.get("models") or []
    for index, card in enumerate(models):
        raw = str(card.get("bundle_dir") or "").strip()
        if not raw:
            continue
        old_bundle = Path(raw).expanduser()
        if not old_bundle.is_absolute():
            continue
        try:
            old_resolved = old_bundle.resolve()
        except (OSError, RuntimeError):
            continue
        if old_resolved == resolved_models_root or resolved_models_root in old_resolved.parents:
            continue
        local_bundle = models_root / old_bundle.name
        if not local_bundle.is_dir() or local_bundle.is_symlink():
            continue
        local_resolved = local_bundle.resolve()
        relocated = _rewrite_bundle_paths(card, old_resolved, local_resolved)
        relocated["bundle_dir"] = str(local_resolved)
        relocated.setdefault("relocated_from_bundle_dir", raw)
        models[index] = relocated
    return data


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_bytes_write(path: Path, payload: bytes) -> Path:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        _fsync_directory(path.parent)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    return path


def _atomic_json_write(path: Path, payload: dict) -> Path:
    serialized = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return _atomic_bytes_write(path, serialized)


def _durable_unlink(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return
    _fsync_directory(path.parent)


def _restore_file_snapshot(path: Path, existed: bool, payload: bytes | None) -> None:
    if existed:
        _atomic_bytes_write(path, payload or b"")
    else:
        _durable_unlink(path)


def load_registry(analysis_data: dict | None = None, model_library_dir: str | None = None) -> dict:
    """Load a consistent registry snapshot, raising if its data is corrupt."""
    library_dir = resolve_model_library_dir(analysis_data, model_library_dir)
    with _registry_file_lock(library_dir, exclusive=False):
        return _load_registry_path(_registry_path(library_dir))


def _save_registry_path(registry: dict, path: Path) -> Path:
    if not isinstance(registry, dict) or not isinstance(registry.get("models"), list):
        raise ValueError("Tracking-model registry must be an object with a 'models' list.")
    if any(not isinstance(model, dict) for model in registry["models"]):
        raise ValueError("Tracking-model registry 'models' entries must be objects.")

    return _atomic_json_write(path, registry)


def save_registry(
    registry: dict,
    analysis_data: dict | None = None,
    model_library_dir: str | None = None,
) -> Path:
    """Atomically replace the registry with a caller-supplied snapshot."""
    library_dir = resolve_model_library_dir(analysis_data, model_library_dir)
    path = _registry_path(library_dir)
    with _registry_file_lock(library_dir, exclusive=True):
        return _save_registry_path(registry, path)


def _slugify(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "-", str(value or "").strip().lower()).strip("-")
    return value or "tracking-model"


def _short_slug(value: str, max_len: int = 36) -> str:
    slug = _slugify(value)
    if len(slug) <= max_len:
        return slug
    return slug[:max_len].rstrip("-") or "tracking"


def _clean_subject_phrase(value: str) -> str:
    text = re.sub(r"\s+", " ", str(value or "").strip().lower())
    text = re.sub(r"^(a|an|the)\s+", "", text)
    return text or "object"


def _model_context_name(source_paths: list[str], analysis_data: dict | None) -> str:
    experiment_id = str((analysis_data or {}).get("experiment_id") or "").strip()
    if len(source_paths) > 1:
        return f"{experiment_id or Path(source_paths[0]).stem}-shared"
    if source_paths:
        return Path(source_paths[0]).stem
    return experiment_id or "tracking"


def _readable_model_name_parts(
    schema: dict,
    source_paths: list[str],
    analysis_data: dict | None,
) -> tuple[str, str, str]:
    context = _model_context_name(source_paths, analysis_data)
    subject = _clean_subject_phrase((schema.get("phrases") or ["object"])[0])
    object_count = int(schema.get("object_count") or 1)
    object_part = f"{object_count}x-{subject}" if object_count > 1 else subject
    keypoints = [str(kp).replace("_", "-") for kp in schema.get("keypoint_names") or []]
    if not keypoints:
        keypoint_part = "keypoints"
    elif len(keypoints) <= 3:
        keypoint_part = "-".join(keypoints)
    else:
        keypoint_part = f"{len(keypoints)}-keypoints"
    return context, object_part, keypoint_part


def _canonical_keypoint_sequence(schema: dict) -> list[str]:
    sequences = [
        tuple(str(kp) for kp in seq)
        for seq in (schema.get("keypoint_sequences") or [])
        if isinstance(seq, list) and seq
    ]
    if not sequences:
        return []
    unique = []
    for seq in sequences:
        if seq not in unique:
            unique.append(seq)
    return list(unique[0]) if len(unique) == 1 else []


def _tokenize(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]{2,}", str(value or "").lower())
        if token not in {"the", "and", "for", "with", "that", "this", "from", "into", "body"}
    }


_UNORDERED_SLOT_TOKENS = frozenset(
    {
        "a",
        "b",
        "c",
        "d",
        "first",
        "left",
        "one",
        "right",
        "second",
        "third",
        "three",
        "two",
    }
)


def _unordered_member_family(name: str) -> str:
    """Remove only slot/side qualifiers from one unordered landmark name."""
    tokens: list[str] = []
    for token in _normalize_keypoint_name(name).split("_"):
        token = re.sub(r"\d+$", "", token)
        if token and token not in _UNORDERED_SLOT_TOKENS:
            tokens.append(token)
    return "_".join(tokens)


def _unordered_group_semantic(name: str, labels: list[str]) -> str:
    families = {family for label in labels if (family := _unordered_member_family(label))}
    if len(families) == 1:
        return next(iter(families))
    semantic = _normalize_keypoint_name(name)
    if semantic.endswith("s") and not semantic.endswith("ss"):
        semantic = semantic[:-1]
    return semantic


def _canonical_unordered_group(group: dict) -> dict | None:
    try:
        indices = sorted({int(index) for index in (group.get("indices") or group.get("local_indices") or [])})
    except (TypeError, ValueError):
        return None
    if len(indices) < 2 or indices[0] < 0:
        return None
    labels = [
        _normalize_keypoint_name(label) for label in (group.get("labels") or []) if str(label or "").strip()
    ]
    name = _normalize_keypoint_name(group.get("name") or "")
    semantic = _normalize_keypoint_name(group.get("semantic") or "")
    if not semantic:
        semantic = _unordered_group_semantic(name, labels)
    if not semantic:
        return None
    return {
        "name": name,
        "semantic": semantic,
        "indices": indices,
        "labels": labels,
    }


def _schema_unordered_groups(schema: dict) -> list[dict]:
    groups: list[dict] = []
    occupied: set[int] = set()
    for raw_group in schema.get("unordered_keypoint_groups") or []:
        if not isinstance(raw_group, dict):
            return []
        group = _canonical_unordered_group(raw_group)
        if group is None or occupied.intersection(group["indices"]):
            return []
        occupied.update(group["indices"])
        groups.append(group)
    return sorted(groups, key=lambda item: (item["indices"], item["semantic"]))


def _card_schema_for_matching(card: dict) -> dict:
    """Add read-time unordered metadata to legacy cards without migrating them."""
    schema = dict(card.get("tracking_schema") or {})
    if _schema_unordered_groups(schema):
        return schema
    sequence = _canonical_keypoint_sequence(schema)
    card_groups = restore_model_groups(card.get("groups") or [])
    if not sequence or not card_groups:
        return schema

    shared_signature: tuple[tuple[tuple[int, ...], str], ...] | None = None
    shared_groups: list[dict] = []
    for card_group in card_groups:
        diagnostics = card_group.get("diagnostics") or {}
        unordered = diagnostics.get("unordered_keypoint_groups") or {}
        active = unordered.get("active") if isinstance(unordered, dict) else []
        current_groups: list[dict] = []
        for raw_group in active or []:
            if not isinstance(raw_group, dict):
                continue
            try:
                indices = sorted({int(index) for index in (raw_group.get("local_indices") or [])})
            except (TypeError, ValueError):
                continue
            if len(indices) < 2 or indices[-1] >= len(sequence):
                continue
            canonical = _canonical_unordered_group(
                {
                    "local_indices": indices,
                    "labels": [sequence[index] for index in indices],
                }
            )
            if canonical is not None:
                current_groups.append(canonical)
        signature = tuple(
            sorted((tuple(group["indices"]), str(group["semantic"])) for group in current_groups)
        )
        if not signature or (shared_signature is not None and signature != shared_signature):
            return schema
        shared_signature = signature
        shared_groups = current_groups

    if shared_groups:
        schema["unordered_keypoint_groups"] = shared_groups
    return schema


def _human_join(items: list[str]) -> str:
    cleaned = [str(item).strip() for item in items if str(item).strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}"
    return f"{', '.join(cleaned[:-1])} and {cleaned[-1]}"


def _human_keypoint_name(name: str) -> str:
    return str(name or "").replace("_", " ").strip()


def _pluralize_simple(noun_phrase: str) -> str:
    text = str(noun_phrase or "").strip()
    if not text:
        return "objects"
    if text.endswith("y") and len(text) > 1 and text[-2].lower() not in "aeiou":
        return text[:-1] + "ies"
    if text.endswith(("s", "x", "z", "ch", "sh")):
        return text + "es"
    return text + "s"


def _object_description_for_model(schema: dict) -> str:
    count = int(schema.get("object_count") or 0)
    phrases = [str(phrase).strip() for phrase in (schema.get("phrases") or []) if str(phrase).strip()]
    unique_phrases: list[str] = []
    for phrase in phrases:
        if phrase not in unique_phrases:
            unique_phrases.append(phrase)
    if count <= 1:
        return unique_phrases[0] if unique_phrases else "one object"
    if len(unique_phrases) == 1:
        base = re.sub(r"^(a|an|the)\s+", "", unique_phrases[0], flags=re.IGNORECASE).strip()
        return f"{count} {_pluralize_simple(base)}"
    return f"{count} objects"


def _model_card_short_description(schema: dict, fine_tuned_from: str | None = None) -> str:
    keypoints = _canonical_keypoint_sequence(schema) or list(schema.get("keypoint_names") or [])
    keypoint_text = _human_join([_human_keypoint_name(kp) for kp in keypoints]) or "keypoints"
    description = f"This model can track {keypoint_text} for {_object_description_for_model(schema)}."
    if fine_tuned_from:
        description += f" Fine-tuned from `{fine_tuned_from}`."
    return description


def _tracking_schema_from_objects(tracking_objects: list[dict] | None) -> dict:
    objects = tracking_objects or []
    valid_objects = [obj for obj in objects if isinstance(obj, dict)]
    keypoint_sequences: list[list[str]] = []
    phrases: list[str] = []
    names: list[str] = []
    for obj in valid_objects:
        names.append(str(obj.get("name") or "").strip())
        phrases.append(str(obj.get("phrase") or "").strip())
        keypoint_sequences.append(
            [
                _normalize_keypoint_name(kp.get("name", ""))
                for kp in (obj.get("keypoints") or [])
                if isinstance(kp, dict) and str(kp.get("name") or "").strip()
            ]
        )
    keypoint_names = sorted({kp for seq in keypoint_sequences for kp in seq})
    phrase_tokens = sorted(set().union(*[_tokenize(p) for p in phrases]) if phrases else set())
    unordered_groups = [
        canonical
        for group in common_tracking_object_unordered_keypoint_groups(valid_objects)
        if (canonical := _canonical_unordered_group(group)) is not None
    ]
    return {
        "object_count": len(keypoint_sequences),
        "object_names": [name for name in names if name],
        "phrases": [phrase for phrase in phrases if phrase],
        "phrase_tokens": phrase_tokens,
        "keypoint_sequences": keypoint_sequences,
        "keypoint_names": keypoint_names,
        "keypoints_per_object": len(keypoint_sequences[0]) if keypoint_sequences else 0,
        "unordered_keypoint_groups": unordered_groups,
    }


def _tracking_result_items(result: dict) -> list[tuple[str, dict]]:
    if not isinstance(result, dict):
        return []
    by_video = result.get("results_by_video")
    if isinstance(by_video, dict):
        return [
            (str(video_name), video_result)
            for video_name, video_result in by_video.items()
            if isinstance(video_result, dict) and not video_result.get("skipped")
        ]
    video_name = str(
        result.get("video_name") or os.path.basename(str(result.get("video_path") or "")) or "video"
    )
    return [(video_name, result)]


def _source_video_paths(result: dict) -> list[str]:
    paths: list[str] = []
    for _video_name, item in _tracking_result_items(result):
        path = item.get("video_path")
        if isinstance(path, str) and path and path not in paths:
            paths.append(path)
    return paths


def _dense_tracking_from_result(result: dict) -> dict:
    for _video_name, item in _tracking_result_items(result):
        dense = item.get("dense_tracking")
        if isinstance(dense, dict) and dense.get("model_path"):
            return dense
        if isinstance(dense, dict) and isinstance(dense.get("group_diagnostics"), list):
            if any(
                isinstance(group, dict) and group.get("model_path") for group in dense["group_diagnostics"]
            ):
                return dense
    return {}


def _model_groups_from_dense(dense: dict, fallback_label_order: list[str]) -> list[dict]:
    groups = dense.get("group_diagnostics")
    label_orders = dense.get("group_label_orders")
    if isinstance(groups, list) and groups:
        out: list[dict] = []
        for idx, group in enumerate(groups):
            if not isinstance(group, dict) or not group.get("model_path"):
                continue
            labels = (
                label_orders[idx]
                if isinstance(label_orders, list)
                and idx < len(label_orders)
                and isinstance(label_orders[idx], list)
                else fallback_label_order
            )
            out.append({"index": idx, "label_order": [str(v) for v in labels], "dense_tracking": group})
        return out
    if dense.get("model_path"):
        return [{"index": 0, "label_order": [str(v) for v in fallback_label_order], "dense_tracking": dense}]
    return []


def _copy_artifact(src: str | None, bundle_dir: Path, prefix: str) -> str | None:
    if not isinstance(src, str) or not src or not os.path.exists(src):
        return None
    src_path = Path(src)
    dst = bundle_dir / f"{prefix}_{src_path.name}"
    counter = 2
    while dst.exists():
        dst = bundle_dir / f"{prefix}_{counter}_{src_path.name}"
        counter += 1
    shutil.copy2(src_path, dst)
    return str(dst)


def _copy_final_anchor_artifacts(result: dict, bundle_dir: Path) -> dict:
    """Copy final merged anchors used for training into the model bundle."""
    anchors_dir = bundle_dir / "anchors"
    copied: list[dict] = []
    for video_name, item in _tracking_result_items(result):
        coordinate_paths = item.get("coordinate_paths") if isinstance(item, dict) else None
        if not isinstance(coordinate_paths, dict):
            continue
        anchor_path = coordinate_paths.get("anchors")
        reviewed = coordinate_paths.get("reviewed_anchors")
        dense = item.get("dense_tracking")
        groups = dense.get("group_diagnostics") if isinstance(dense, dict) else None
        # Older single-group results kept the automatic points under "anchors".
        # Merged results could retain only the first group's review in "reviewed_anchors".
        if reviewed and not (isinstance(groups, list) and len(groups) > 1):
            if not isinstance(reviewed, str) or not os.path.isfile(reviewed):
                logger.warning(
                    "Cannot archive the reviewed training anchors for %s. Review file missing.", video_name
                )
                continue
            anchor_path = reviewed
        if not isinstance(anchor_path, str) or not os.path.isfile(anchor_path):
            continue
        anchors_dir.mkdir(parents=True, exist_ok=True)
        safe_video = _short_slug(video_name or Path(str(item.get("video_path") or "video")).stem, 48)
        copied_path = _copy_artifact(anchor_path, anchors_dir, f"{safe_video}_final_merged_anchors")
        if not copied_path:
            continue
        copied.append(
            {
                "video_name": str(video_name),
                "video_path": item.get("video_path"),
                "label_order": [str(v) for v in item.get("labels", [])],
                "source_anchor_path": anchor_path,
                "path": copied_path,
                "stage": "final_merged_training_anchors",
                "total_frames": item.get("total_frames"),
                "fps": item.get("fps"),
            }
        )

    if not copied:
        return {}

    manifest = {
        "version": 1,
        "description": "Final merged sparse anchors used to train this tracking model.",
        "anchors": copied,
    }
    manifest_path = anchors_dir / "manifest.json"
    _atomic_json_write(manifest_path, manifest)
    return {
        "final_merged": copied,
        "manifest": str(manifest_path),
    }


def _card_signature(schema: dict, dense: dict, source_paths: list[str], groups: list[dict]) -> str:
    # Refitting can overwrite the original paths while older model cards retain
    # their own checkpoint copies. Compare all groups, including crop updates.
    models = []
    for group in groups:
        run = group["dense_tracking"]
        models.append(
            {
                "index": group["index"],
                "labels": group["label_order"],
                "weights": {
                    key: (run[key], weights_sha256(Path(run[key])))
                    for key in ("model_path", "crop_pose_model_path")
                    if run.get(key)
                },
            }
        )
    payload = {
        "schema": schema,
        "source_paths": [os.path.basename(p) for p in source_paths],
        "tracking_mode": dense.get("tracking_mode"),
        "models": models,
        "output_label_order": dense.get("output_label_order"),
    }
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _compact_diagnostics(dense: dict) -> dict:
    if not isinstance(dense, dict):
        return {}
    return {
        "method": dense.get("method"),
        "tracking_mode": dense.get("tracking_mode"),
        "detector_only": dense.get("detector_only"),
        "features": dense.get("features"),
        "tracks": dense.get("tracks"),
        "keypoints_per_object": dense.get("keypoints_per_object"),
        "max_objects": dense.get("max_objects"),
        "backbone_name": dense.get("backbone_name"),
        "detector_backbone_name": dense.get("detector_backbone_name"),
        "crop_backbone_name": dense.get("crop_backbone_name"),
        "input_size": dense.get("input_size"),
        "heatmap_size": dense.get("heatmap_size"),
        "crop_size": dense.get("crop_size"),
        "crop_heatmap_size": dense.get("crop_heatmap_size"),
        "sigma": dense.get("sigma"),
        "crop_pad_frac": dense.get("crop_pad_frac"),
        "object_side_multiplier": dense.get("object_side_multiplier"),
        "infer_crop_side_multiplier": dense.get("infer_crop_side_multiplier"),
        "crop_side_stats": dense.get("crop_side_stats"),
        "crop_center_offset": dense.get("crop_center_offset"),
        "motion_gate": dense.get("motion_gate"),
        "duplicate_keypoint_guard": dense.get("duplicate_keypoint_guard"),
        "nms_distance": dense.get("nms_distance"),
        "match_gate": dense.get("match_gate"),
        "center_keypoint_local_indices": dense.get("center_keypoint_local_indices"),
        "permutation_invariant": dense.get("permutation_invariant"),
        # Reuse the same interchangeable slots and calibrated body axes during inference.
        "unordered_keypoint_groups": dense.get("unordered_keypoint_groups"),
        "unordered_group_spacing": dense.get("unordered_group_spacing"),
        "unordered_group_axis_ref": dense.get("unordered_group_axis_ref"),
        "object_local_axis": dense.get("object_local_axis"),
        "unordered_candidate_assignment": dense.get("unordered_candidate_assignment"),
        "unordered_assignment_debug": dense.get("unordered_assignment_debug"),
        "unordered_track_stability": dense.get("unordered_track_stability"),
        "output_label_order": dense.get("output_label_order"),
        "output_label_aliases": dense.get("output_label_aliases"),
        "single_keypoint_uses_detector_center": dense.get("single_keypoint_uses_detector_center"),
        "single_keypoint_detector_center_active": dense.get("single_keypoint_detector_center_active"),
        "multi_object_single_keypoint_crop_pose": dense.get("multi_object_single_keypoint_crop_pose"),
        "training": dense.get("training"),
        "mean_direct_confidence": dense.get("mean_direct_confidence"),
        "per_feature": dense.get("per_feature"),
        "timing": dense.get("timing"),
    }


def _restore_model_group(group: dict, *, merged_labels: bool) -> dict:
    """Recover a compacted session's missing layout from its bundled training summary."""
    saved = group.get("diagnostics") or {}
    files = group.get("files") or {}
    if not isinstance(saved, dict) or not isinstance(files, dict):
        return group
    has_layout = all(saved.get(key) for key in ("keypoints_per_object", "tracks", "input_size"))
    if has_layout and (
        saved.get("duplicate_keypoint_guard") is not None or saved["keypoints_per_object"] == 1
    ):
        return group
    if not files.get("summary") or not files.get("detector_model"):
        return group
    try:
        summary = Path(files["summary"]).resolve()
        if (
            summary.suffix != ".json"
            or summary.parent != Path(files["detector_model"]).resolve().parent
            or not summary.is_file()
        ):
            return group
        dense = json.loads(summary.read_text(encoding="utf-8"))
        if not isinstance(dense, dict) or dense.get("method") != "behaveagent_pose":
            return group
        labels = dense.get("output_label_order")
        if not isinstance(labels, list) or not labels:
            return group
        ordered = group.get("label_order")
        if not merged_labels and labels != ordered:
            alias_info = dense.get("output_label_aliases")
            aliases = alias_info.get("aliases") if isinstance(alias_info, dict) else None
            if not isinstance(aliases, dict) or not ordered:
                return group
            if [aliases.get(name, name) for name in ordered] != labels:
                return group
        tracks = int(dense["tracks"])
        size = int(dense["keypoints_per_object"])
        if min(tracks, size) < 1 or tracks * size != len(labels):
            return group
        for key in ("tracks", "keypoints_per_object", "input_size", "output_label_order"):
            if saved.get(key) is not None and saved[key] != dense.get(key):
                return group
        for role, key, field in (
            ("detector", "detector_model", "model_path"),
            ("crop", "crop_pose_model", "crop_pose_model_path"),
        ):
            path = files.get(key)
            if not path and not dense.get(field):
                continue
            if not path or not dense.get(field):
                return group
            actual = Path(path).resolve()
            name = Path(dense[field]).name
            prefix = f"group{group.get('index', 0)}_{role}_"
            if actual.parent != summary.parent or actual.name not in (name, prefix + name):
                return group
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, OverflowError) as exc:
        logger.debug("Could not recover saved tracking settings: %s", exc)
        return group

    if has_layout:
        guard = dense.get("duplicate_keypoint_guard")
        if not isinstance(guard, dict) or not guard.get("active"):
            return group
        return {**group, "diagnostics": {**saved, "duplicate_keypoint_guard": guard}}

    recovered = _compact_diagnostics(dense)
    recovered.update({key: value for key, value in saved.items() if value is not None})
    return {**group, "diagnostics": recovered, "label_order": labels if merged_labels else ordered}


def restore_model_groups(groups: list[dict]) -> list[dict]:
    """Use older summaries only if their ordered labels match the whole saved layout."""
    groups = [g for g in groups if isinstance(g, dict)]
    if not groups:
        return []
    labels = groups[0].get("label_order")
    # Older compact sessions sometimes copied the combined labels to every group.
    merged = len(groups) > 1 and bool(labels) and all(g.get("label_order") == labels for g in groups)
    restored = [_restore_model_group(g, merged_labels=merged) for g in groups]
    if merged and [name for g in restored for name in g["label_order"]] != labels:
        return groups
    return restored


def register_tracking_model_bundle(
    result: dict,
    tracking_objects: list[dict] | None,
    analysis_data: dict | None = None,
    *,
    scope: str = "single_video",
    training_mode: str = "fresh",
    fine_tuned_from: str | None = None,
) -> dict | None:
    """Copy trained artifacts and register them as one interprocess transaction."""
    library_dir = resolve_model_library_dir(analysis_data)
    with _registry_file_lock(library_dir, exclusive=True):
        return _register_tracking_model_bundle_locked(
            result,
            tracking_objects,
            analysis_data,
            scope=scope,
            training_mode=training_mode,
            fine_tuned_from=fine_tuned_from,
            library_dir=library_dir,
        )


def _register_tracking_model_bundle_locked(
    result: dict,
    tracking_objects: list[dict] | None,
    analysis_data: dict | None = None,
    *,
    scope: str = "single_video",
    training_mode: str = "fresh",
    fine_tuned_from: str | None = None,
    library_dir: Path,
) -> dict | None:
    """Copy trained BehaveAgent artifacts into the model library and index them."""
    dense = _dense_tracking_from_result(result)
    if not dense:
        return None
    schema = _tracking_schema_from_objects(tracking_objects)
    if schema["object_count"] <= 0 or schema["keypoints_per_object"] <= 0:
        return None
    source_paths = _source_video_paths(result)
    label_order = []
    for _video_name, item in _tracking_result_items(result):
        label_order = [str(v) for v in item.get("labels", [])]
        if label_order:
            break
    groups = _model_groups_from_dense(dense, label_order)
    if not groups:
        return None

    try:
        signature = _card_signature(schema, dense, source_paths, groups)
    except OSError as exc:
        logger.warning("Skipping model registration because a checkpoint cannot be read: %s", exc)
        return None
    registry = _load_registry_path(_registry_path(library_dir))
    for existing in registry.get("models", []):
        if existing.get("signature") == signature:
            if not existing.get("training_anchors"):
                bundle_dir = _bundle_dir_within_models_root(existing, library_dir)
                if bundle_dir is not None and bundle_dir.exists() and bundle_dir.is_dir():
                    anchors = _copy_final_anchor_artifacts(result, bundle_dir)
                    if anchors:
                        existing["training_anchors"] = anchors
                        existing["updated_at"] = datetime.now().replace(microsecond=0).isoformat()
                        card_path = bundle_dir / "model_card.json"
                        _atomic_json_write(card_path, existing)
                        _save_registry_path(registry, _registry_path(library_dir))
            return existing

    now = datetime.now().replace(microsecond=0).isoformat()
    context_name, object_part, keypoint_part = _readable_model_name_parts(schema, source_paths, analysis_data)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    model_id_base = "-".join(
        [
            timestamp,
            _short_slug(context_name, 32),
            _short_slug(object_part, 24),
            _short_slug(keypoint_part, 28),
            signature[:6],
        ]
    )
    model_id = model_id_base
    existing_ids = {str(item.get("id") or "") for item in registry["models"]}
    counter = 2
    while model_id in existing_ids or (library_dir / "models" / model_id).exists():
        model_id = f"{model_id_base}-{counter}"
        counter += 1
    display_name = f"{timestamp} · {context_name} · {object_part} · {keypoint_part.replace('-', ' ')}"
    bundle_dir = library_dir / "models" / model_id
    bundle_dir.mkdir(parents=True, exist_ok=True)
    training_anchors = _copy_final_anchor_artifacts(result, bundle_dir)

    copied_groups: list[dict] = []
    for group in groups:
        group_dense = group["dense_tracking"]
        idx = int(group["index"])
        files = {
            "detector_model": _copy_artifact(
                group_dense.get("model_path"), bundle_dir, f"group{idx}_detector"
            ),
            "crop_pose_model": _copy_artifact(
                group_dense.get("crop_pose_model_path"), bundle_dir, f"group{idx}_crop"
            ),
            "summary": _copy_artifact(group_dense.get("summary_path"), bundle_dir, f"group{idx}_summary"),
        }
        copied = {
            "index": idx,
            "label_order": group["label_order"],
            "files": {k: v for k, v in files.items() if v},
            "diagnostics": _compact_diagnostics(group_dense),
        }
        copied_groups.append(copied)
    copied_groups = restore_model_groups(copied_groups)

    training_mode = str(training_mode or "fresh").strip() or "fresh"
    fine_tuned_from = str(fine_tuned_from or "").strip() or None
    description = _model_card_short_description(schema, fine_tuned_from=fine_tuned_from)
    when_to_use = (
        "Consider this model when the request has a similar visual subject phrase and the same "
        "per-object keypoint schema. The runtime object count may differ when the user/agent supplies "
        "the expected max object count. Validate on a preview before trusting outputs."
    )
    card = {
        "id": model_id,
        "display_name": display_name,
        "signature": signature,
        "title": f"BehaveAgent model: {object_part} / {keypoint_part.replace('-', ' ')}",
        "description": description,
        "when_to_use": when_to_use,
        "enabled": True,
        "created_at": now,
        "training_mode": training_mode,
        "fine_tuned_from": fine_tuned_from,
        "scope": str(scope or "single_video"),
        "experiment_id": (analysis_data or {}).get("experiment_id"),
        "experiment_root": (analysis_data or {}).get("experiment_root"),
        "source_videos": source_paths,
        "tracking_schema": schema,
        "generalist_reuse": {
            "count_flexible": bool(_canonical_keypoint_sequence(schema)),
            "trained_object_count": int(schema.get("object_count") or 0),
            "per_object_keypoint_order": _canonical_keypoint_sequence(schema),
            "requires_runtime_max_objects": True,
        },
        "label_order": label_order,
        "training_anchors": training_anchors,
        "groups": copied_groups,
        "library_dir": str(library_dir),
        "bundle_dir": str(bundle_dir),
        "status": "indexed_for_reuse",
        "reuse_notes": (
            "This bundle can be reused for guarded model-only inference, or as a warm-start "
            "for fine-tuning, when the visual subject and per-object keypoint schema match. "
            "For identical objects, the current request supplies the runtime object count. "
            "Validate previews before trusting outputs."
        ),
    }
    _atomic_json_write(bundle_dir / "model_card.json", card)
    registry.setdefault("models", []).append(card)
    registry["models"].sort(key=lambda item: str(item.get("created_at", "")), reverse=True)
    _save_registry_path(registry, _registry_path(library_dir))
    return card


def _schemas_match_by_unordered_groups(request_schema: dict, card_schema: dict) -> bool:
    req_sequence = _canonical_keypoint_sequence(request_schema)
    card_sequence = _canonical_keypoint_sequence(card_schema)
    if not req_sequence or len(req_sequence) != len(card_sequence):
        return False
    req_groups = _schema_unordered_groups(request_schema)
    card_groups = _schema_unordered_groups(card_schema)
    if not req_groups or len(req_groups) != len(card_groups):
        return False

    req_signatures = {(tuple(group["indices"]), str(group["semantic"])) for group in req_groups}
    card_signatures = {(tuple(group["indices"]), str(group["semantic"])) for group in card_groups}
    if req_signatures != card_signatures:
        return False

    unordered_indices = {index for group in req_groups for index in group["indices"]}
    return all(
        req_sequence[index] == card_sequence[index]
        for index in range(len(req_sequence))
        if index not in unordered_indices
    )


def _schema_compatibility_score(request_schema: dict, card_schema: dict) -> tuple[int, list[str]]:
    reasons: list[str] = []
    score = 0
    req_sequence = _canonical_keypoint_sequence(request_schema)
    card_sequence = _canonical_keypoint_sequence(card_schema)
    if req_sequence and card_sequence and req_sequence == card_sequence:
        score += 50
        reasons.append("same per-object keypoint order")
    elif set(request_schema.get("keypoint_names") or []) == set(card_schema.get("keypoint_names") or []):
        score += 30
        reasons.append("same keypoint set")
    elif _schemas_match_by_unordered_groups(request_schema, card_schema):
        score += 45
        reasons.append("same canonical unordered keypoint groups")
    else:
        return 0, ["different keypoint schema"]

    request_count = int(request_schema.get("object_count") or 0)
    trained_count = int(card_schema.get("object_count") or 0)
    if request_count == trained_count:
        score += 20
        reasons.append("same object count")
    else:
        score += 8
        reasons.append(f"runtime object count differs: requested {request_count}, trained {trained_count}")

    req_tokens = set(request_schema.get("phrase_tokens") or [])
    card_tokens = set(card_schema.get("phrase_tokens") or [])
    if req_tokens and card_tokens:
        overlap = req_tokens & card_tokens
        if overlap:
            frac = len(overlap) / max(1, len(req_tokens | card_tokens))
            score += int(round(25 * frac))
            reasons.append(f"phrase overlap: {', '.join(sorted(overlap)[:5])}")
        else:
            score -= 10
            reasons.append("no phrase overlap")
    return max(0, score), reasons


def find_compatible_model_cards(
    tracking_objects: list[dict] | None,
    analysis_data: dict | None = None,
    *,
    max_results: int = 3,
) -> list[dict]:
    request_schema = _tracking_schema_from_objects(tracking_objects)
    if request_schema["object_count"] <= 0 or request_schema["keypoints_per_object"] <= 0:
        return []
    registry = load_registry(analysis_data)
    ranked: list[tuple[int, dict]] = []
    for card in registry.get("models", []):
        if not isinstance(card, dict) or not card.get("enabled", True):
            continue
        score, reasons = _schema_compatibility_score(request_schema, _card_schema_for_matching(card))
        if score < 55:
            continue
        enriched = dict(card)
        enriched["match_score"] = int(score)
        enriched["match_reasons"] = reasons
        ranked.append((score, enriched))
    ranked.sort(key=lambda item: (item[0], str(item[1].get("created_at", ""))), reverse=True)
    return [card for _score, card in ranked[: max(1, int(max_results or 1))]]


def get_model_card(
    model_id: str,
    analysis_data: dict | None = None,
    model_library_dir: str | None = None,
) -> dict | None:
    """Load a model card by id from the registry or its bundle copy."""
    requested = str(model_id or "").strip().strip("`")
    if not requested:
        return None
    library_dir = resolve_model_library_dir(analysis_data, model_library_dir)
    registry = load_registry(analysis_data, str(library_dir))
    idx = _find_registry_model_index(registry, requested)
    if idx is None:
        return None
    return _load_bundle_model_card(registry["models"][idx], library_dir)


def resolve_lineage_anchor_sets(
    model_card: dict | None,
    analysis_data: dict | None = None,
    *,
    max_videos: int = 20,
    model_library_dir: str | None = None,
) -> dict:
    """Collect the stored training anchors of a model and of the models it was fine-tuned from.

    Walks ``fine_tuned_from`` from ``model_card`` back to the first freshly trained
    model. Returns ``{"sets": [...], "models": [...], "skipped": [...]}``. Each set
    has ``model_id``, ``video_path``, ``anchor_path``, ``label_order`` and
    ``total_frames``; sets are ordered newest model first, with at most one set per
    source video and at most ``max_videos`` sets. Missing anchors, missing videos and
    ancestors no longer in the library are reported in ``skipped`` instead of raising.
    """
    sets: list[dict] = []
    models: list[str] = []
    skipped: list[dict] = []
    seen_videos: set[str] = set()
    limit = max(0, int(max_videos or 0))
    card = model_card if isinstance(model_card, dict) else None
    while card is not None and len(sets) < limit:
        model_id = str(card.get("id") or "").strip()
        if model_id and model_id in models:
            skipped.append({"model_id": model_id, "reason": "lineage_cycle"})
            break
        models.append(model_id)
        anchors = (card.get("training_anchors") or {}).get("final_merged") or []
        for entry in anchors:
            if len(sets) >= limit:
                break
            if not isinstance(entry, dict):
                continue
            video_path = str(entry.get("video_path") or "").strip()
            anchor_path = str(entry.get("path") or "").strip()
            video_key = os.path.abspath(os.path.expanduser(video_path)) if video_path else ""
            if not video_key or video_key in seen_videos:
                continue
            if not anchor_path or not os.path.exists(anchor_path):
                skipped.append({"model_id": model_id, "video_path": video_path, "reason": "anchors_missing"})
                continue
            if not os.path.exists(video_key):
                skipped.append({"model_id": model_id, "video_path": video_path, "reason": "video_missing"})
                continue
            seen_videos.add(video_key)
            sets.append(
                {
                    "model_id": model_id,
                    "video_path": video_key,
                    "anchor_path": anchor_path,
                    "label_order": [str(v) for v in entry.get("label_order") or []],
                    "total_frames": entry.get("total_frames"),
                }
            )
        parent_id = str(card.get("fine_tuned_from") or "").strip()
        if not parent_id:
            break
        parent = get_model_card(parent_id, analysis_data, model_library_dir)
        if parent is None:
            skipped.append({"model_id": parent_id, "reason": "ancestor_not_in_library"})
            break
        card = parent
    return {"sets": sets, "models": [model for model in models if model], "skipped": skipped}


def _load_bundle_model_card(card: dict, library_dir: Path) -> dict:
    """Load safe legacy display fields while keeping the registry authoritative."""
    registry_card = dict(card)
    bundle_dir = Path(str(registry_card.get("bundle_dir") or "")).expanduser()
    if not bundle_dir.is_absolute():
        bundle_dir = library_dir / bundle_dir
    card_path = bundle_dir / "model_card.json"
    if card_path.exists():
        try:
            loaded = json.loads(card_path.read_text(encoding="utf-8"))
            registry_id = str(registry_card.get("id") or "")
            if isinstance(loaded, dict) and registry_id and str(loaded.get("id") or "") == registry_id:
                for field in EDITABLE_MODEL_CARD_FIELDS:
                    if field in registry_card or field not in loaded:
                        continue
                    value = loaded[field]
                    if field == "enabled" and isinstance(value, bool):
                        registry_card[field] = value
                    elif field != "enabled" and isinstance(value, str):
                        registry_card[field] = value
        except (OSError, UnicodeError, json.JSONDecodeError):
            pass
    registry_card["card_path"] = str(card_path) if card_path.exists() else None
    return registry_card


def list_model_cards(
    analysis_data: dict | None = None,
    model_library_dir: str | None = None,
) -> list[dict]:
    """Return all model cards, loading the bundle copy when available."""
    library_dir = resolve_model_library_dir(analysis_data, model_library_dir)
    registry = load_registry(analysis_data, str(library_dir))
    cards: list[dict] = []
    for raw_card in registry.get("models", []):
        if not isinstance(raw_card, dict):
            continue
        cards.append(_load_bundle_model_card(raw_card, library_dir))
    cards.sort(key=lambda item: str(item.get("created_at", "")), reverse=True)
    return cards


def _find_registry_model_index(registry: dict, model_id: str) -> int | None:
    requested = str(model_id or "").strip().strip("`")
    if not requested:
        return None
    models = registry.get("models") or []
    exact = [
        idx
        for idx, card in enumerate(models)
        if isinstance(card, dict) and str(card.get("id") or "") == requested
    ]
    if exact:
        return exact[0]
    prefix = [
        idx
        for idx, card in enumerate(models)
        if isinstance(card, dict) and str(card.get("id") or "").startswith(requested)
    ]
    return prefix[0] if len(prefix) == 1 else None


def _resolved_model_id_snapshot(library_dir: Path, requested: str) -> str | None:
    """Resolve a prefix without holding the global lock while a bundle lease waits."""
    with _registry_file_lock(library_dir, exclusive=False):
        registry = _load_registry_path(_registry_path(library_dir))
        idx = _find_registry_model_index(registry, requested)
        if idx is None:
            return None
        return str(registry["models"][idx].get("id") or "")


@contextmanager
def lease_model_card(
    model_id: str,
    analysis_data: dict | None = None,
    model_library_dir: str | None = None,
):
    """Yield a card while preventing another process from deleting its bundle.

    Callers must keep this context open for the complete checkpoint load/use
    window, not only while copying the returned dictionary.
    """
    requested = str(model_id or "").strip().strip("`")
    if not requested:
        yield None
        return
    library_dir = resolve_model_library_dir(analysis_data, model_library_dir)
    resolved_id = _resolved_model_id_snapshot(library_dir, requested)
    if not resolved_id:
        yield None
        return
    with _bundle_file_lock(library_dir, resolved_id, exclusive=False):
        with _registry_file_lock(library_dir, exclusive=False):
            registry = _load_registry_path(_registry_path(library_dir))
            idx = _find_registry_model_index(registry, requested)
            if idx is None or str(registry["models"][idx].get("id") or "") != resolved_id:
                leased_card = None
            else:
                leased_card = _load_bundle_model_card(
                    registry["models"][idx],
                    library_dir,
                )
        yield leased_card


def _bundle_dir_within_models_root(card: dict, library_dir: Path) -> Path | None:
    """Resolve a bundle only when it is a child of this library's models root."""
    bundle_raw = str(card.get("bundle_dir") or "").strip()
    if not bundle_raw:
        return None
    bundle_dir = Path(bundle_raw).expanduser()
    if not bundle_dir.is_absolute():
        bundle_dir = library_dir / bundle_dir
    try:
        resolved_bundle = bundle_dir.resolve()
        models_root = (library_dir / "models").resolve()
        if resolved_bundle == models_root or models_root not in resolved_bundle.parents:
            return None
        return resolved_bundle
    except (OSError, RuntimeError):
        return None


def _hardlink_or_copy(source: str, destination: str) -> str:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination, follow_symlinks=False)
    return destination


def _validate_regular_tree(root: Path) -> None:
    for entry in root.rglob("*"):
        if entry.is_symlink():
            raise TrackingModelSnapshotError(f"Model bundle snapshots do not allow symlinks: {entry}")
        if not entry.is_dir() and not entry.is_file():
            raise TrackingModelSnapshotError(
                f"Model bundle contains an unsupported filesystem entry: {entry}"
            )


def _fsync_regular_tree(root: Path) -> None:
    directories = [root]
    for entry in root.rglob("*"):
        if entry.is_dir():
            directories.append(entry)
        elif entry.is_file():
            descriptor = os.open(entry, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    for directory in sorted(
        directories,
        key=lambda item: len(item.parts),
        reverse=True,
    ):
        _fsync_directory(directory)


def _validate_snapshot_card(
    card: dict,
    snapshot_root: Path,
    expected_model_id: str,
    *,
    materialized_root: Path | None = None,
) -> None:
    if str(card.get("id") or "") != expected_model_id:
        raise TrackingModelSnapshotError(
            f"Snapshot identity does not match model {expected_model_id}: {snapshot_root}"
        )
    if str(card.get("snapshot_source_model_id") or "") != expected_model_id:
        raise TrackingModelSnapshotError(f"Snapshot provenance is missing or mismatched: {snapshot_root}")
    if Path(str(card.get("bundle_dir") or "")).resolve() != snapshot_root:
        raise TrackingModelSnapshotError(
            f"Snapshot card points outside its bundle directory: {snapshot_root}"
        )
    expected_card_path = snapshot_root / "model_card.json"
    if Path(str(card.get("card_path") or "")).resolve() != expected_card_path:
        raise TrackingModelSnapshotError(f"Snapshot card path is invalid: {snapshot_root}")
    for group in card.get("groups") or []:
        if not isinstance(group, dict):
            raise TrackingModelSnapshotError(f"Snapshot contains an invalid model group: {snapshot_root}")
        files = group.get("files") or {}
        if not isinstance(files, dict):
            raise TrackingModelSnapshotError(f"Snapshot contains invalid model files: {snapshot_root}")
        for artifact_path in files.values():
            if not artifact_path:
                continue
            resolved_artifact = Path(str(artifact_path)).expanduser().resolve()
            try:
                relative_artifact = resolved_artifact.relative_to(snapshot_root)
            except ValueError as exc:
                raise TrackingModelSnapshotError(
                    f"Snapshot artifact escapes its bundle: {resolved_artifact}"
                ) from exc
            materialized_artifact = (materialized_root or snapshot_root) / relative_artifact
            if resolved_artifact == snapshot_root or not materialized_artifact.is_file():
                raise TrackingModelSnapshotError(
                    f"Snapshot artifact escapes or is missing: {resolved_artifact}"
                )


def _snapshot_generation_fingerprint(card: dict, source_root: Path) -> str:
    canonical_card = copy.deepcopy(card)
    canonical_card.pop("card_path", None)
    for key in list(canonical_card):
        if key.startswith("snapshot_"):
            canonical_card.pop(key, None)

    artifacts: list[dict[str, Any]] = []
    for group in canonical_card.get("groups") or []:
        if not isinstance(group, dict) or not isinstance(group.get("files") or {}, dict):
            raise TrackingModelSnapshotError(
                f"Model {canonical_card.get('id')} has invalid artifact metadata."
            )
        for role, artifact_path in sorted((group.get("files") or {}).items()):
            if not artifact_path:
                continue
            resolved_artifact = Path(str(artifact_path)).expanduser().resolve()
            try:
                relative = resolved_artifact.relative_to(source_root)
            except ValueError as exc:
                raise TrackingModelSnapshotError(
                    f"Model artifact escapes its leased bundle: {resolved_artifact}"
                ) from exc
            if resolved_artifact.is_symlink() or not resolved_artifact.is_file():
                raise TrackingModelSnapshotError(f"Model artifact is missing or unsafe: {resolved_artifact}")
            stat_result = resolved_artifact.stat()
            artifacts.append(
                {
                    "role": str(role),
                    "path": str(relative),
                    "size": int(stat_result.st_size),
                    "mtime_ns": int(stat_result.st_mtime_ns),
                }
            )

    payload = {
        "card": canonical_card,
        "artifacts": artifacts,
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _load_published_snapshot(
    snapshot_root: Path,
    expected_model_id: str,
) -> dict:
    if snapshot_root.is_symlink() or not snapshot_root.is_dir():
        raise TrackingModelSnapshotError(f"Existing snapshot path is not a safe directory: {snapshot_root}")
    _validate_regular_tree(snapshot_root)
    card_path = snapshot_root / "model_card.json"
    try:
        card = json.loads(card_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TrackingModelSnapshotError(
            f"Existing model snapshot is unreadable and was left unchanged: {snapshot_root}"
        ) from exc
    if not isinstance(card, dict):
        raise TrackingModelSnapshotError(f"Existing model snapshot card is invalid: {snapshot_root}")
    _validate_snapshot_card(card, snapshot_root, expected_model_id)
    return card


def snapshot_model_card_bundle(
    model_id: str,
    destination_root: str | os.PathLike[str],
    analysis_data: dict | None = None,
    model_library_dir: str | None = None,
) -> dict | None:
    """Publish an idempotent experiment-local checkpoint snapshot.

    The source bundle is held under a shared lease for the full hardlink/copy
    window. The returned card points only at the atomically published snapshot,
    so a later library deletion cannot invalidate an active or resumed job.
    """
    library_dir = resolve_model_library_dir(analysis_data, model_library_dir)
    destination = Path(destination_root).expanduser().resolve()

    with lease_model_card(
        model_id,
        analysis_data,
        str(library_dir),
    ) as leased_card:
        if leased_card is None:
            return None
        resolved_id = str(leased_card.get("id") or "")
        source_bundle = _bundle_dir_within_models_root(leased_card, library_dir)
        if source_bundle is None or not source_bundle.is_dir():
            raise TrackingModelSnapshotError(f"Model {resolved_id} has no safe bundle to snapshot.")
        models_root = (library_dir / "models").resolve()
        if destination == models_root or models_root in destination.parents:
            raise TrackingModelSnapshotError(
                "Snapshot destination must be outside the model library's models root."
            )
        if destination == source_bundle or source_bundle in destination.parents:
            raise TrackingModelSnapshotError("Snapshot destination cannot be inside its source bundle.")

        generation = _snapshot_generation_fingerprint(leased_card, source_bundle)
        identity_digest = hashlib.sha256(resolved_id.encode("utf-8")).hexdigest()
        snapshot_name = f"{_short_slug(resolved_id, 64)}-{generation[:12]}"
        destination.mkdir(parents=True, exist_ok=True)
        published = destination / snapshot_name
        lock_path = destination / f".{identity_digest[:12]}.{generation[:12]}.snapshot.lock"
        with lock_path.open("a+b") as snapshot_lock:
            fcntl.flock(snapshot_lock.fileno(), fcntl.LOCK_EX)
            try:
                if published.exists() or published.is_symlink():
                    return _load_published_snapshot(published, resolved_id)

                with _registry_file_lock(library_dir, exclusive=False):
                    registry = _load_registry_path(_registry_path(library_dir))
                    idx = _find_registry_model_index(registry, resolved_id)
                    if idx is None:
                        return None
                    current_card = _load_bundle_model_card(
                        registry["models"][idx],
                        library_dir,
                    )
                    current_source = _bundle_dir_within_models_root(
                        current_card,
                        library_dir,
                    )
                    if current_source != source_bundle:
                        raise TrackingModelSnapshotError(
                            f"Model {resolved_id} changed while preparing its snapshot."
                        )
                    _validate_regular_tree(source_bundle)

                    staging = Path(
                        tempfile.mkdtemp(
                            prefix=f".{snapshot_name}.",
                            suffix=".tmp",
                            dir=destination,
                        )
                    )
                    try:
                        shutil.copytree(
                            source_bundle,
                            staging,
                            copy_function=_hardlink_or_copy,
                            dirs_exist_ok=True,
                            symlinks=True,
                        )
                        _validate_regular_tree(staging)
                        snapshot_card = _rewrite_bundle_paths(
                            current_card,
                            source_bundle,
                            published,
                        )
                        snapshot_card["bundle_dir"] = str(published)
                        snapshot_card["card_path"] = str(published / "model_card.json")
                        snapshot_card["snapshot_source_model_id"] = resolved_id
                        snapshot_card["snapshot_source_bundle_dir"] = str(source_bundle)
                        snapshot_card["snapshot_created_at"] = (
                            datetime.now().replace(microsecond=0).isoformat()
                        )
                        _atomic_json_write(
                            staging / "model_card.json",
                            snapshot_card,
                        )
                        _validate_snapshot_card(
                            snapshot_card,
                            published,
                            resolved_id,
                            materialized_root=staging,
                        )
                        _fsync_regular_tree(staging)
                        os.replace(staging, published)
                        _fsync_directory(destination)
                    except BaseException as exc:
                        if staging.exists():
                            try:
                                shutil.rmtree(staging)
                            except BaseException as cleanup_exc:
                                exc.add_note(f"Could not remove incomplete snapshot {staging}: {cleanup_exc}")
                        raise
                return _load_published_snapshot(published, resolved_id)
            finally:
                fcntl.flock(snapshot_lock.fileno(), fcntl.LOCK_UN)


def update_model_card(
    model_id: str,
    updates: dict,
    analysis_data: dict | None = None,
    model_library_dir: str | None = None,
) -> dict | None:
    """Update user-editable model-card fields in the registry and bundle copy."""
    library_dir = resolve_model_library_dir(analysis_data, model_library_dir)
    requested = str(model_id or "").strip().strip("`")
    if not requested:
        return None
    resolved_id = _resolved_model_id_snapshot(library_dir, requested)
    if not resolved_id:
        return None

    with _bundle_file_lock(library_dir, resolved_id, exclusive=True):
        with _registry_file_lock(library_dir, exclusive=True):
            registry = _load_registry_path(_registry_path(library_dir))
            idx = _find_registry_model_index(registry, requested)
            if idx is None or str(registry["models"][idx].get("id") or "") != resolved_id:
                return None

            base_card = dict(registry["models"][idx])
            full_card = _load_bundle_model_card(base_card, library_dir)
            for key, value in (updates or {}).items():
                if key not in EDITABLE_MODEL_CARD_FIELDS:
                    continue
                if key == "enabled":
                    full_card[key] = bool(value)
                else:
                    full_card[key] = str(value or "").strip()
            full_card["updated_at"] = datetime.now().replace(microsecond=0).isoformat()
            full_card.pop("card_path", None)

            updated_registry = copy.deepcopy(registry)
            updated_registry["models"][idx] = dict(full_card)
            bundle_dir = _bundle_dir_within_models_root(full_card, library_dir)
            card_path = None
            card_existed = False
            previous_card_bytes = None
            if bundle_dir is not None and bundle_dir.exists() and bundle_dir.is_dir():
                card_path = bundle_dir / "model_card.json"
                card_existed = card_path.exists()
                previous_card_bytes = card_path.read_bytes() if card_existed else None
                try:
                    _atomic_json_write(card_path, full_card)
                except BaseException as exc:
                    try:
                        _restore_file_snapshot(
                            card_path,
                            card_existed,
                            previous_card_bytes,
                        )
                    except BaseException as rollback_exc:
                        exc.add_note(f"Could not restore model-card file: {rollback_exc}")
                    raise

            try:
                _save_registry_path(updated_registry, _registry_path(library_dir))
            except BaseException as exc:
                if card_path is not None:
                    try:
                        _restore_file_snapshot(
                            card_path,
                            card_existed,
                            previous_card_bytes,
                        )
                    except BaseException as rollback_exc:
                        exc.add_note(f"Could not roll back model-card file: {rollback_exc}")
                raise
            return _load_bundle_model_card(full_card, library_dir)


def delete_model_card(
    model_id: str,
    analysis_data: dict | None = None,
    model_library_dir: str | None = None,
) -> bool:
    """Retire a model atomically, then clean its tombstoned bundle."""
    library_dir = resolve_model_library_dir(analysis_data, model_library_dir)
    requested = str(model_id or "").strip().strip("`")
    if not requested:
        return False
    resolved_id = _resolved_model_id_snapshot(library_dir, requested)
    if not resolved_id:
        return False

    with _bundle_file_lock(library_dir, resolved_id, exclusive=True):
        with _registry_file_lock(library_dir, exclusive=True):
            registry = _load_registry_path(_registry_path(library_dir))
            idx = _find_registry_model_index(registry, requested)
            if idx is None or str(registry["models"][idx].get("id") or "") != resolved_id:
                return False

            card = dict(registry["models"][idx])
            bundle_raw = str(card.get("bundle_dir") or "").strip()
            bundle_dir = _bundle_dir_within_models_root(card, library_dir) if bundle_raw else None
            if bundle_raw and bundle_dir is None:
                return False
            if bundle_dir is not None and bundle_dir.exists() and not bundle_dir.is_dir():
                return False

            updated_registry = copy.deepcopy(registry)
            updated_registry["models"].pop(idx)
            _save_registry_path(
                updated_registry,
                _registry_path(library_dir),
            )

        if bundle_dir is None or not bundle_dir.exists():
            return True
        models_root = (library_dir / "models").resolve()
        tombstone = models_root / f".{bundle_dir.name}.deleting-{uuid.uuid4().hex}"
        try:
            os.replace(bundle_dir, tombstone)
            _fsync_directory(models_root)
        except OSError as exc:
            logger.warning(
                "Model %s was unindexed but its bundle could not be tombstoned at %s: %s",
                resolved_id,
                bundle_dir,
                exc,
            )
            return True

        try:
            shutil.rmtree(tombstone)
            _fsync_directory(tombstone.parent)
        except Exception as exc:
            logger.warning(
                "Model %s was removed but tombstone cleanup failed at %s: %s",
                resolved_id,
                tombstone,
                exc,
            )
        return True


def format_model_candidates(candidates: list[dict]) -> str:
    if not candidates:
        return ""
    lines = [
        "I found reusable tracking and pose-estimation model(s) that match this request:",
        "",
    ]
    for idx, card in enumerate(candidates, start=1):
        label = card.get("display_name") or card.get("title") or card.get("id")
        description = " ".join(str(card.get("description") or "").split())
        lines.extend(
            [
                f"{idx}. {label}",
                f"   - Model ID: `{card.get('id')}`",
            ]
        )
        if description:
            lines.append(f"   - Description: {description}")
    lines.extend(
        [
            "",
            "Choose one model ID to run model-only inference with a saved checkpoint.",
            "Ask me to fine-tune a model if the preview is close but not quite good enough.",
            "Ask me to train fresh to ignore these and train normally.",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "DEFAULT_MODEL_LIBRARY_DIR",
    "TrackingModelRegistryCorruptionError",
    "TrackingModelSnapshotError",
    "delete_model_card",
    "find_compatible_model_cards",
    "format_model_candidates",
    "get_model_card",
    "lease_model_card",
    "list_model_cards",
    "load_registry",
    "register_tracking_model_bundle",
    "resolve_model_library_dir",
    "save_registry",
    "snapshot_model_card_bundle",
    "update_model_card",
]
