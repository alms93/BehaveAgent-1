"""Canonical tracking-result schema helpers.

Public tracking state and REPL-facing helpers should use these names:
``id``, ``labels``, ``coordinate_paths``, ``metric_paths``, and
``metadata_path``. Algorithm internals may still use local names that describe
model layout, but tool/state outputs should be normalized here before storage.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from typing_extensions import NotRequired, TypedDict


class TrackingKeypointSpec(TypedDict):
    """One named landmark requested from the tracking backend."""

    name: str
    description: NotRequired[str]
    unordered_group: NotRequired[str]


class TrackingObjectSpec(TypedDict):
    """One physical instance and the landmarks that should be tracked on it."""

    name: str
    phrase: str
    keypoints: list[TrackingKeypointSpec]


PRIMARY_COORDINATE_KEYS = ("filtered", "raw")


def validate_tracking_objects(
    tracking_objects: list[TrackingObjectSpec] | None,
) -> list[TrackingObjectSpec]:
    """Validate the nested tool contract before any backend work begins."""
    if not isinstance(tracking_objects, list) or not tracking_objects:
        raise ValueError("`tracking_objects` must be a non-empty list with one object per physical instance.")
    for object_index, obj in enumerate(tracking_objects):
        if not isinstance(obj, dict):
            raise ValueError(f"`tracking_objects[{object_index}]` must be an object.")
        for field in ("name", "phrase"):
            if not str(obj.get(field) or "").strip():
                raise ValueError(f"`tracking_objects[{object_index}].{field}` must be a non-empty string.")
        keypoints = obj.get("keypoints")
        if not isinstance(keypoints, list) or not keypoints:
            raise ValueError(
                f"`tracking_objects[{object_index}].keypoints` must be a "
                'non-empty list of {"name", "description"} objects; a '
                "dictionary keyed by landmark name is not valid."
            )
        seen_keypoint_names: set[str] = set()
        unordered_members: dict[str, list[str]] = {}
        for keypoint_index, keypoint in enumerate(keypoints):
            if not isinstance(keypoint, dict):
                raise ValueError(
                    f"`tracking_objects[{object_index}].keypoints[{keypoint_index}]` must be an object."
                )
            if not str(keypoint.get("name") or "").strip():
                raise ValueError(
                    f"`tracking_objects[{object_index}].keypoints"
                    f"[{keypoint_index}].name` must be a non-empty string."
                )
            keypoint_name = str(keypoint["name"]).strip()
            if keypoint_name in seen_keypoint_names:
                raise ValueError(
                    f"`tracking_objects[{object_index}].keypoints` contains duplicate name {keypoint_name!r}."
                )
            seen_keypoint_names.add(keypoint_name)
            keypoint["name"] = keypoint_name
            if not str(keypoint.get("description") or "").strip():
                keypoint["description"] = "Point to the " + keypoint_name.replace("_", " ")
            unordered_group = str(keypoint.get("unordered_group") or "").strip()
            if unordered_group:
                keypoint["unordered_group"] = unordered_group
                unordered_members.setdefault(unordered_group, []).append(keypoint_name)
            else:
                keypoint.pop("unordered_group", None)
        singleton_groups = {
            group_name: members for group_name, members in unordered_members.items() if len(members) < 2
        }
        if singleton_groups:
            group_name, members = next(iter(singleton_groups.items()))
            raise ValueError(
                f"`tracking_objects[{object_index}]` unordered group {group_name!r} "
                f"must contain at least two distinct keypoints; found {members}."
            )
    if os.environ.get("ROI_POSE_SEPARATE_MODELS", "0") != "1":
        _align_shared_keypoints(tracking_objects)
    return tracking_objects


def normalize_keypoint_name(name: str) -> str:
    """Use the same spelling and aliases for schema lookup and checkpoint channels."""
    normalized = re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_")
    if normalized == "base_of_tail":
        return "tail_base"
    if normalized in {"center", "centre", "centroid", "body_centre"}:
        return "body_center"
    if normalized.endswith("_centroid"):
        return f"{normalized[: -len('_centroid')]}_center"
    if normalized.endswith("_centre"):
        return f"{normalized[: -len('_centre')]}_center"
    return normalized


def tracking_object_unordered_keypoint_groups(obj: TrackingObjectSpec | dict) -> list[dict]:
    """Return explicit unordered landmark groups with object-local indices."""
    grouped: dict[str, list[int]] = {}
    labels: dict[str, list[str]] = {}
    for index, keypoint in enumerate(obj.get("keypoints") or []):
        if not isinstance(keypoint, dict):
            continue
        group_name = str(keypoint.get("unordered_group") or "").strip()
        if not group_name:
            continue
        grouped.setdefault(group_name, []).append(int(index))
        labels.setdefault(group_name, []).append(str(keypoint.get("name") or f"keypoint_{index + 1}"))
    return [
        {
            "name": group_name,
            "indices": list(indices),
            "labels": list(labels.get(group_name) or []),
        }
        for group_name, indices in grouped.items()
        if len(indices) >= 2
    ]


def _channel_names(obj: dict) -> tuple[str, ...]:
    names = tuple(str(kp.get("name", "")).strip() for kp in obj.get("keypoints") or [])
    normalized = tuple(normalize_keypoint_name(name) for name in names)
    # Ambiguous aliases cannot establish a unique channel mapping.
    return normalized if all(normalized) and len(set(normalized)) == len(names) else names


def _training_layout(obj: dict) -> tuple[tuple[str, ...], tuple[tuple[int, ...], ...]]:
    """Match channels and group membership across instances, ignoring local group IDs."""
    groups = tracking_object_unordered_keypoint_groups(obj)
    return _channel_names(obj), tuple(tuple(g["indices"]) for g in groups)


def _align_shared_keypoints(objects: list[TrackingObjectSpec]) -> None:
    """Align specs before grounding, while the descriptions still travel with each name."""
    first_by_phrase: dict[str, TrackingObjectSpec] = {}
    for obj in objects:
        reference = first_by_phrase.setdefault(obj["phrase"], obj)
        if reference is obj:
            continue
        expected, membership = _training_layout(reference)
        names = _channel_names(obj)
        if names != expected and sorted(names) == sorted(expected):
            by_name = dict(zip(names, obj["keypoints"]))
            obj["keypoints"] = [by_name[name] for name in expected]
        if _training_layout(obj) != (expected, membership):
            raise ValueError(
                f"Objects {reference['name']!r} and {obj['name']!r} share a visual phrase. "
                "Use the same landmarks and unordered group membership for both objects."
            )


def common_tracking_object_unordered_keypoint_groups(objects: list[dict]) -> list[dict]:
    """Return object-local unordered groups shared by every object schema."""
    if not objects:
        return []
    expected = _training_layout(objects[0])
    if all(_training_layout(obj) == expected for obj in objects[1:]):
        return tracking_object_unordered_keypoint_groups(objects[0])
    return []


def reviewed_landmark_groups(bundle: dict) -> list[dict]:
    """Recover object-local declarations when an older review omitted them."""
    groups = bundle.get("training_groups") or []
    if len(groups) == 1 and isinstance(groups[0], dict) and "unordered_keypoint_groups" in groups[0]:
        return list(groups[0]["unordered_keypoint_groups"] or [])
    if "unordered_keypoint_groups" in bundle:
        return list(bundle["unordered_keypoint_groups"] or [])
    objects = bundle.get("tracking_objects")
    if len(groups) > 1 or not isinstance(objects, list) or not objects:
        return []
    labels = []
    for obj in objects:
        if not isinstance(obj, dict) or not isinstance(obj.get("keypoints"), list):
            return []
        if not all(isinstance(kp, dict) for kp in obj["keypoints"]):
            return []
        labels.extend(tracking_object_labels(obj))
    if labels != bundle.get("label_order"):
        return []
    return common_tracking_object_unordered_keypoint_groups(objects)


def safe_abs_path(path: Any) -> str | None:
    if not path or not isinstance(path, (str, os.PathLike)):
        return None
    try:
        return os.path.abspath(os.path.expanduser(str(path)))
    except Exception:
        return None


def canonical_tracking_id(video_path_or_name: Any, labels: list[str] | None = None) -> str:
    stem = Path(str(video_path_or_name or "tracking")).stem or "tracking"
    label_part = "_".join(str(label) for label in (labels or [])[:3])
    if len(labels or []) > 3:
        label_part += "_etc"
    return f"{stem}_{label_part}" if label_part else stem


def canonical_coordinate_paths(
    *,
    raw: Any = None,
    filtered: Any = None,
    anchors: Any = None,
    reviewed_anchors: Any = None,
    identity_assignment: Any = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, str | None]:
    paths: dict[str, str | None] = {
        "raw": safe_abs_path(raw),
        "filtered": safe_abs_path(filtered),
        "anchors": safe_abs_path(anchors),
        "reviewed_anchors": safe_abs_path(reviewed_anchors),
        "identity_assignment": safe_abs_path(identity_assignment),
    }
    for key, value in (extra or {}).items():
        if key in paths:
            continue
        safe = safe_abs_path(value)
        if safe:
            paths[str(key)] = safe
    return {key: value for key, value in paths.items() if value is not None}


def preferred_coordinate_path(
    coordinate_paths: dict[str, Any] | None, *, preferred: str = "filtered"
) -> str | None:
    if not isinstance(coordinate_paths, dict):
        return None
    keys = ("raw", "filtered") if str(preferred).lower() == "raw" else PRIMARY_COORDINATE_KEYS
    for key in keys:
        path = safe_abs_path(coordinate_paths.get(key))
        if path:
            return path
    return None


def tracking_result_has_coordinates(result: Any) -> bool:
    """Whether this outcome supplies an existing primary coordinate file."""
    if not isinstance(result, dict) or result.get("error") or result.get("skipped"):
        return False
    paths = result.get("coordinate_paths")
    return isinstance(paths, dict) and any(
        path and os.path.isfile(path)
        for key in PRIMARY_COORDINATE_KEYS
        if (path := safe_abs_path(paths.get(key)))
    )


def tracking_confidence_metadata(result: dict[str, Any]) -> dict[str, Any]:
    """Return recorded score and interpolation paths in their shared column order."""
    dense = result.get("dense_tracking") or {}
    info = {}
    for key in ("confidence_path", "interpolated_mask_path"):
        path = dense.get(key)
        if path is not None:
            info[key] = safe_abs_path(path) or path
    if info:
        # Output aliases may rename unordered landmarks without moving columns.
        info["confidence_labels"] = (
            dense.get("source_label_order") or dense.get("output_label_order") or result.get("labels") or []
        )
    return info


def load_tracking_confidence(
    path: Any,
    *,
    n_frames: int,
    labels: list[str],
    confidence_labels: list[str] | None = None,
):
    """Load model confidence aligned to coordinate frames and labels.

    None means the tracker did not declare confidence. A declared but unreadable
    or incompatible file is an error, never a reason to ignore the declared scores.
    NaNs represent unknown confidence; coordinate smoothing does not revise scores.
    Confidence is the tracker's own score, not accuracy: use it to choose frames to
    check, not on its own to remove points (see the keypoint rules in core.rule_check).
    """
    return _load_landmark_array(path, n_frames, labels, confidence_labels, name="confidence", boolean=False)


def load_tracking_interpolated_mask(
    path: Any,
    *,
    n_frames: int,
    labels: list[str],
    source_labels: list[str] | None = None,
):
    """True marks a repaired or missing landmark. Older trackers may supply no mask."""
    return _load_landmark_array(
        path, n_frames, labels, source_labels, name="interpolation mask", boolean=True
    )


def _load_landmark_array(path, n_frames, labels, source_labels, *, name: str, boolean: bool):
    if path is None:
        return None
    import numpy as np

    resolved = safe_abs_path(path)
    if not resolved:
        raise ValueError(f"Invalid tracking {name} path: {path!r}")
    try:
        values = np.load(resolved, allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise ValueError(f"Cannot load declared tracking {name} file {resolved!r}: {exc}") from exc
    expected_type = "boolean" if boolean else "numeric"
    if not isinstance(values, np.ndarray):
        values.close()
        raise ValueError(f"Tracking {name} must be a {expected_type} NPY array: {resolved}")
    expected_shape = (n_frames, len(labels))
    if values.shape != expected_shape or values.dtype.kind not in ("b" if boolean else "fiu"):
        raise ValueError(
            f"Tracking {name} {resolved!r} has shape {values.shape} and dtype {values.dtype}, "
            f"expected {expected_type} {expected_shape} aligned to coordinates."
        )
    source = list(source_labels) if source_labels else list(labels)
    if len(set(source)) != len(source) or len(source) != len(labels) or set(source) != set(labels):
        raise ValueError(f"Tracking {name} labels {source!r} do not match coordinate labels {labels!r}.")
    if source != labels:
        values = values[:, [source.index(label) for label in labels]]
    return values


def canonical_tracking_result(
    *,
    id: str | None = None,
    video_path: Any = None,
    video_name: str | None = None,
    labels: list[str] | None = None,
    coordinate_paths: dict[str, Any] | None = None,
    metric_paths: dict[str, Any] | None = None,
    metadata_path: Any = None,
    fps: float | None = None,
    total_frames: int | None = None,
    tracking_mode: str | None = None,
    dense_tracking: dict[str, Any] | None = None,
    output_video: Any = None,
    overlay_source: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    safe_video_path = safe_abs_path(video_path)
    resolved_video_name = str(video_name or os.path.basename(str(safe_video_path or video_path or "")) or "")
    canonical_labels = [str(label) for label in (labels or [])]
    result_id = str(id or canonical_tracking_id(resolved_video_name or safe_video_path, canonical_labels))
    paths = {key: safe for key, value in (coordinate_paths or {}).items() if (safe := safe_abs_path(value))}
    metrics = {
        str(key): safe for key, value in (metric_paths or {}).items() if (safe := safe_abs_path(value))
    }
    primary_path = preferred_coordinate_path(paths)
    overlay = dict(overlay_source or {})
    if primary_path:
        overlay.setdefault("type", "coordinate_overlay")
        overlay.setdefault("path", primary_path)
        overlay.setdefault("video_path", safe_video_path or video_path)
        overlay.setdefault("labels", canonical_labels)
        overlay.setdefault("fps", fps)
        overlay.setdefault("metadata_path", safe_abs_path(metadata_path))
    result = {
        "id": result_id,
        "video_name": resolved_video_name,
        "video_path": safe_video_path or video_path,
        "labels": canonical_labels,
        "coordinate_paths": paths,
        "metric_paths": metrics,
        "metadata_path": safe_abs_path(metadata_path),
        "fps": fps,
        "total_frames": total_frames,
        "tracking_mode": tracking_mode,
        "dense_tracking": dense_tracking or {},
        "output_video": safe_abs_path(output_video),
        "overlay_source": overlay or None,
    }
    for key, value in extra.items():
        if value is not None:
            result[key] = value
    return {key: value for key, value in result.items() if value is not None}


def canonical_tracking_summary(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": result.get("id"),
        "video_name": result.get("video_name"),
        "video_path": result.get("video_path"),
        "labels": result.get("labels") or [],
        "coordinate_paths": result.get("coordinate_paths") or {},
        "metric_count": len(result.get("metric_paths") or {}),
        "metadata_path": result.get("metadata_path"),
        "fps": result.get("fps"),
        "total_frames": result.get("total_frames"),
        "tracking_mode": result.get("tracking_mode"),
        "output_video": result.get("output_video"),
        "error": result.get("error"),
        "skipped": bool(result.get("skipped")),
        "tracking_complete": not bool(result.get("error") or result.get("skipped"))
        and result.get("tracking_complete", True),
        "partial_success": bool(result.get("partial_success", False)),
        "group_completion": result.get("group_completion"),
    }


# Training-group layout


def _tracking_group_descriptor(group: dict, index: int) -> dict[str, Any]:
    phase = group.get("phase") if isinstance(group.get("phase"), dict) else {}
    bundle = group.get("bundle") if isinstance(group.get("bundle"), dict) else {}
    labels = group.get("labels") or phase.get("label_order") or bundle.get("label_order") or []
    instance_names = group.get("instance_names") or group.get("names") or []
    return {
        "group_index": int(group.get("index", index)),
        "labels": [str(label) for label in labels],
        "instance_names": [str(name) for name in instance_names],
    }


def build_tracking_group_completion(
    groups: list[dict],
    successful_group_indexes: list[int] | set[int],
    failure_messages: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Describe whether every expected sparse-tracking group completed."""
    success_indexes = {int(index) for index in successful_group_indexes}
    failures = {int(index): str(message) for index, message in (failure_messages or {}).items()}
    expected = [
        _tracking_group_descriptor(group, index)
        for index, group in enumerate(groups or [])
        if isinstance(group, dict)
    ]
    successful: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    for descriptor in expected:
        index = int(descriptor["group_index"])
        if index in success_indexes and index not in failures:
            successful.append(descriptor)
            continue
        failed_descriptor = dict(descriptor)
        failed_descriptor["error"] = failures.get(
            index,
            "The group did not produce a tracking result.",
        )
        failed.append(failed_descriptor)

    complete = bool(expected) and not failed and len(successful) == len(expected)
    partial_success = bool(successful) and not complete
    missing_labels = sorted({label for group in failed for label in group.get("labels", [])})
    missing_objects = sorted({name for group in failed for name in group.get("instance_names", [])})
    if complete:
        warning = ""
    elif partial_success:
        warning = f"Tracking is incomplete: {len(failed)} of {len(expected)} training groups failed."
    else:
        warning = f"Tracking failed: none of the {len(expected)} expected training groups completed."
    if warning and missing_objects:
        warning += f" Missing objects: {', '.join(missing_objects)}."
    if warning and missing_labels:
        warning += f" Missing labels: {', '.join(missing_labels)}."

    return {
        "status": "complete" if complete else "incomplete",
        "complete": complete,
        "partial_success": partial_success,
        "expected_group_count": len(expected),
        "successful_group_count": len(successful),
        "failed_group_count": len(failed),
        "successful_groups": successful,
        "failed_groups": failed,
        "missing_objects": missing_objects,
        "missing_labels": missing_labels,
        "warning": warning,
    }


def refinement_group_completion(
    previous: dict[str, Any],
    current: dict[str, Any] | None,
    error: str | None = None,
) -> dict[str, Any]:
    """Map the surviving groups' local indices back to the original request."""
    if not previous:
        return current or {}
    survivors = previous.get("successful_groups") or []
    if not survivors or (not error and (not current or current.get("complete"))):
        return previous
    if not previous.get("partial_success") and current:
        return current

    failed = previous.get("failed_groups") or []
    original = sorted([*survivors, *failed], key=lambda g: g["group_index"])
    failures = {g["group_index"]: g["error"] for g in failed}
    if current:
        for group in current.get("failed_groups") or []:
            parent = survivors[group["group_index"]]
            failures[parent["group_index"]] = group["error"]
    elif error:
        failures.update({g["group_index"]: error for g in survivors})
    jobs = [{**group, "index": group["group_index"]} for group in original]
    successes = [job["index"] for job in jobs if job["index"] not in failures]
    return build_tracking_group_completion(jobs, successes, failures)


def attach_tracking_group_completion(
    payload: dict[str, Any],
    completion: dict[str, Any],
) -> dict[str, Any]:
    """Attach explicit completeness metadata to a prepared or final result."""
    payload["tracking_complete"] = bool(completion.get("complete"))
    payload["partial_success"] = bool(completion.get("partial_success"))
    payload["group_completion"] = dict(completion)
    dense = payload.get("dense_tracking")
    if isinstance(dense, dict):
        dense = dict(dense)
        dense["group_completion"] = dict(completion)
        payload["dense_tracking"] = dense
    if payload.get("anchor_review_required") and completion.get("warning"):
        message = str(payload.get("message") or "").strip()
        warning = str(completion["warning"])
        payload["message"] = f"{message}\n\n⚠️ {warning}".strip()
    return payload


def tracking_result_is_incomplete(result: dict[str, Any] | None) -> bool:
    if not isinstance(result, dict):
        return False
    if result.get("tracking_complete") is False:
        return True
    completion = result.get("group_completion")
    if isinstance(completion, dict) and completion.get("complete") is False:
        return True
    return any(
        tracking_result_is_incomplete(video_result)
        for video_result in (result.get("results_by_video") or {}).values()
        if isinstance(video_result, dict)
    )


def tracking_object_labels(obj: dict) -> list[str]:
    name = str(obj.get("name", "")).strip()
    labels: list[str] = []
    for kp in obj.get("keypoints") or []:
        kp_name = str(kp.get("name", "feature")).strip() or "feature"
        labels.append(f"{name}_{kp_name}")
    return labels


def split_into_training_groups(
    tracking_objects: list[dict],
    available_names: set[str] | None = None,
    dense_backend: str | None = None,
) -> list[dict]:
    """Group objects by appearance and compatible keypoint schemas.

    Distinct subjects share a detector with fixed identity channels. Repeated
    phrases use permutation-invariant training and temporal matching unless
    ROI_POSE_SEPARATE_MODELS requests one model per object.
    """
    phrase_to_insts: dict[str, list[dict]] = {}
    for obj in tracking_objects:
        if available_names is not None and obj["name"] not in available_names:
            continue
        phrase_to_insts.setdefault(obj.get("phrase", ""), []).append(obj)

    use_behaveagent_grouping = str(dense_backend or "").strip().lower() == "behaveagent_pose"
    shared_singletons: list[dict] = []
    identical_groups: list[list[dict]] = []
    for _phrase, insts in phrase_to_insts.items():
        if len(insts) > 1:
            identical_groups.append(insts)
        else:
            shared_singletons.extend(insts)

    groups: list[dict] = []
    if shared_singletons:
        if use_behaveagent_grouping:
            # BehaveAgent is an object detector first, so preserve object
            # boundaries for distinguishable instances with the same keypoint set.
            keypoint_groups: dict[tuple, list[dict]] = {}
            for obj in shared_singletons:
                keypoint_groups.setdefault(_training_layout(obj), []).append(obj)
            for insts in keypoint_groups.values():
                groups.append(
                    {
                        "instances": insts,
                        "permutation_invariant": False,
                        "n_instances": len(insts),
                    }
                )
        else:
            groups.append(
                {
                    "instances": shared_singletons,
                    "permutation_invariant": False,
                    "n_instances": len(shared_singletons),
                }
            )
    for ig in identical_groups:
        if os.environ.get("ROI_POSE_SEPARATE_MODELS", "0") == "1":
            for obj in ig:
                groups.append(
                    {
                        "instances": [obj],
                        "permutation_invariant": False,
                        "n_instances": 1,
                    }
                )
        else:
            groups.append(
                {
                    "instances": ig,
                    "permutation_invariant": True,
                    "n_instances": len(ig),
                }
            )
    return groups


def sparse_tracking_group_layout(
    tracking_objects: list[dict],
) -> tuple[list[str], dict[str, dict], list[dict], list[dict]]:
    available = {str(obj.get("name", "")).strip() for obj in tracking_objects}
    training_groups = split_into_training_groups(
        tracking_objects,
        available_names=available,
        dense_backend="behaveagent_pose",
    )
    labels, object_ranges, group_ranges = training_group_ranges(training_groups)
    return labels, object_ranges, group_ranges, training_groups


def training_group_ranges(
    training_groups: list[dict],
    labels_by_name: dict[str, list[str]] | None = None,
) -> tuple[list[str], dict[str, dict], list[dict]]:
    """Describe the array layout shared by freshly grounded and saved anchors.

    Each landmark consumes two coordinate columns. Boxes and masks use one
    slot per instance, including instances with more than one landmark.
    """
    label_order: list[str] = []
    object_ranges: dict[str, dict] = {}
    group_ranges = []
    box_offset = 0
    for group in training_groups:
        instances = group["instances"]
        first_label = len(label_order)
        names = []
        for obj in instances:
            name = str(obj.get("name", "")).strip() if labels_by_name is None else obj["name"]
            names.append(name)
            labels = tracking_object_labels(obj) if labels_by_name is None else labels_by_name[name]
            start = len(label_order) * 2
            label_order.extend(labels)
            object_ranges[name] = {"labels": labels, "col_start": start, "col_end": len(label_order) * 2}

        group_labels = label_order[first_label:]
        count = int(group.get("n_instances", len(instances)))
        size = len(group_labels)
        if count > 0 and size % count == 0:
            size //= count
        group_ranges.append(
            {
                "instance_names": names,
                "labels": group_labels,
                "col_start": first_label * 2,
                "col_end": len(label_order) * 2,
                "box_start": box_offset,
                "box_end": box_offset + len(instances),
                "permutation_invariant": bool(group.get("permutation_invariant", False)),
                "n_instances": count,
                "instance_size": size,
                "unordered_keypoint_groups": common_tracking_object_unordered_keypoint_groups(instances),
            }
        )
        box_offset += len(instances)
    return label_order, object_ranges, group_ranges
