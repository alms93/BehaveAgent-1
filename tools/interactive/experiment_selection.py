"""Allocate anchors and counts across the selected experiment videos."""

import os

from core.experiment_data import match_video_reference, video_reference_roots
from tools.interactive.video_selection import (
    VIDEO_EXTENSIONS,
    _video_search_roots,
)


def normalize_tracking_scope(value: str | None) -> str:
    """Apply the same aliases when resuming a pending request and when starting a new one."""
    scope = str(value or "").strip().lower()
    if scope in {"experiment", "all_videos", "all videos", "shared", "experiment_model", "experiment_shared"}:
        return "experiment_shared"
    if scope in {"single", "single_video", "current_video", "video"}:
        return "single_video"
    return scope


def _experiment_video_paths(analysis_data: dict, videos_map: dict) -> list[str]:
    paths: list[str] = []
    for name in sorted(videos_map.keys()):
        meta = videos_map.get(name)
        path = meta.get("path") if isinstance(meta, dict) else None
        if path and os.path.exists(path):
            resolved = os.path.abspath(os.path.expanduser(str(path)))
            if resolved not in paths:
                paths.append(resolved)
    if paths:
        return paths
    for root in _video_search_roots(analysis_data):
        if not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for filename in sorted(filenames):
                if filename.lower().endswith(VIDEO_EXTENSIONS):
                    resolved = os.path.abspath(os.path.join(dirpath, filename))
                    if resolved not in paths:
                        paths.append(resolved)
    return paths


def _resolve_experiment_video_selection(
    available_video_paths: list[str],
    target_video_paths: list[str] | None,
    *,
    all_videos: bool,
    analysis_data: dict | None = None,
) -> tuple[list[str] | None, str | None]:
    """Resolve an explicit shared-tracking target set against the inventory.

    Each reference goes through the shared matcher, so relative paths (against
    the experiment, run or videos folder, symlinks resolved), file names, stems,
    inventory names and unique partial names all resolve the same way here as
    in every other tool.
    """
    available = [os.path.abspath(os.path.expanduser(str(path))) for path in available_video_paths]
    if target_video_paths and all_videos:
        return None, "Pass either `target_video_paths` or `all_videos=True`, not both."
    if all_videos:
        return available, None
    if not target_video_paths:
        return None, (
            "Experiment-shared tracking requires an explicit video selection. "
            "Pass the exact `target_video_paths`, or pass `all_videos=True` only when the user "
            "explicitly requested every video in the experiment."
        )

    data = analysis_data if isinstance(analysis_data, dict) else {}
    roots = video_reference_roots(data)
    real_to_available = {os.path.realpath(path): path for path in available}
    aliases: dict[str, set[str]] = {}
    inventory = data.get("video_inventory") or {}
    entries = inventory.get("videos") if isinstance(inventory, dict) else None
    if isinstance(entries, dict):
        for name, entry in entries.items():
            path = entry.get("path") if isinstance(entry, dict) else None
            target = real_to_available.get(os.path.realpath(os.path.expanduser(str(path)))) if path else None
            if target:
                aliases.setdefault(target, set()).add(str(name))

    resolved: list[str] = []
    for requested_raw in target_video_paths:
        requested = str(requested_raw or "").strip()
        if not requested:
            return None, "`target_video_paths` cannot contain an empty video reference."
        try:
            selected = match_video_reference(requested, available, roots=roots, aliases=aliases)
        except ValueError as exc:
            return None, f"Selected video reference `{requested}` is ambiguous: {exc}"
        except FileNotFoundError:
            names = ", ".join(os.path.basename(path) for path in available[:20])
            return None, (
                f"Selected tracking video is not in the active experiment: `{requested}`. "
                f"Experiment videos: {names or 'none'}."
            )
        if selected not in resolved:
            resolved.append(selected)
    return resolved, None


def _allocate_experiment_anchor_counts(video_paths: list[str], target_anchor_count: int) -> dict[str, int]:
    paths = [str(p) for p in video_paths]
    if not paths:
        return {}
    target = max(1, int(target_anchor_count or 1))
    n = len(paths)
    if target < n:
        raise ValueError(
            f"The shared anchor budget ({target}) must be at least the number of videos ({n}) so every video receives an anchor."
        )
    base = max(1, target // n)
    remainder = max(0, target - base * n)
    out = {path: base for path in paths}
    for path in paths[:remainder]:
        out[path] += 1
    return out


def _allocate_experiment_refinement_counts(video_paths: list[str], target_frame_count: int) -> dict[str, int]:
    paths = [str(p) for p in video_paths]
    if not paths:
        return {}
    target = max(0, int(target_frame_count or 0))
    if target <= 0:
        return {path: 0 for path in paths}
    n = len(paths)
    base = target // n
    remainder = target - base * n
    out = {path: base for path in paths}
    for path in paths[:remainder]:
        out[path] += 1
    return out


def _video_count_lookup_keys(path: str) -> list[str]:
    resolved = os.path.abspath(os.path.expanduser(str(path)))
    base = os.path.basename(resolved)
    stem, _ = os.path.splitext(base)
    keys = [resolved, os.path.realpath(resolved), base, stem]
    out: list[str] = []
    for key in keys:
        if key and key not in out:
            out.append(key)
    return out


def _format_experiment_count_request(video_paths: list[str], max_count: int, target_anchor_count: int) -> str:
    lines = [
        "For an experiment-shared model, I need the number of target objects in each video before grounding anchors.",
        "",
        "This avoids spending VLM/segmentation calls as if every video had the global max count.",
        "",
        f"- Maximum count in the current request: {int(max_count)}",
        f"- Shared anchor budget: {int(target_anchor_count)} total frame(s) across the experiment",
        "",
        "Please provide counts per video, or ask me to estimate them with visual inspection first:",
    ]
    for path in video_paths:
        lines.append(f"- {os.path.basename(path)}: <count>")
    lines.extend(
        [
            "",
            "Example: `video_a.mp4: 1, video_b.mp4: 5, video_c.mp4: 3`.",
        ]
    )
    return "\n".join(lines)


def _tracking_schema_supports_count_slicing(tracking_objects: list[dict]) -> tuple[bool, str | None]:
    if not tracking_objects:
        return False, "No tracking objects were provided."
    phrases = {str(obj.get("phrase", "")).strip().lower() for obj in tracking_objects}
    if len(phrases) > 1:
        return (
            False,
            "Per-video object counts currently require one identical-object phrase across the shared experiment.",
        )
    first_keypoints = [str(kp.get("name", "")).strip() for kp in (tracking_objects[0].get("keypoints") or [])]
    if not first_keypoints:
        return False, "Tracking objects have no keypoints."
    for obj in tracking_objects[1:]:
        names = [str(kp.get("name", "")).strip() for kp in (obj.get("keypoints") or [])]
        if names != first_keypoints:
            return (
                False,
                "Per-video object counts require the same keypoint schema for every target object.",
            )
    return True, None


def _normalize_experiment_object_counts(
    video_paths: list[str],
    counts: dict | None,
    *,
    max_count: int,
) -> tuple[dict[str, int] | None, str | None]:
    if not isinstance(counts, dict) or not counts:
        if max_count <= 1:
            return {str(path): 1 for path in video_paths}, None
        return None, None

    normalized_input: dict[str, int] = {}
    default_count: int | None = None
    for raw_key, raw_value in counts.items():
        key = str(raw_key).strip()
        if not key:
            continue
        try:
            value = int(raw_value)
        except Exception:
            return None, f"Object count for `{key}` must be an integer."
        if key.lower() in {"*", "all", "default", "__default__"}:
            default_count = value
        else:
            normalized_input[key] = value

    out: dict[str, int] = {}
    missing: list[str] = []
    matched_input_keys: set[str] = set()
    for path in video_paths:
        value = None
        for key in _video_count_lookup_keys(path):
            if key in normalized_input:
                value = normalized_input[key]
                matched_input_keys.add(key)
                break
        if value is None:
            value = default_count
        if value is None:
            missing.append(os.path.basename(path))
            continue
        if value < 1:
            return None, f"Object count for `{os.path.basename(path)}` must be at least 1."
        if value > max_count:
            return (
                None,
                f"Object count for `{os.path.basename(path)}` is {value}, "
                f"but the current request only defines {max_count} target object(s).",
            )
        out[str(path)] = int(value)
    unknown = [key for key in normalized_input if key not in matched_input_keys]
    if unknown:
        return None, "Object counts were provided for videos outside the selected set: " + ", ".join(unknown)
    if missing:
        return None, "Missing object counts for: " + ", ".join(missing)
    return out, None


def _object_counts_from_scene(
    video_paths: list[str],
    analysis_context: dict | None,
    *,
    max_count: int,
) -> dict[str, int] | None:
    if max_count <= 1 or not isinstance(analysis_context, dict):
        return None
    video_scene = analysis_context.get("video_scene")
    if not isinstance(video_scene, dict) or not video_scene:
        return None
    out: dict[str, int] = {}
    for path in video_paths:
        value = None
        for key in _video_count_lookup_keys(path):
            scene = video_scene.get(key)
            if isinstance(scene, dict):
                try:
                    value = int(scene.get("num_subjects"))
                except Exception:
                    value = None
                break
        if value is None or value < 1 or value > max_count:
            return None
        out[str(path)] = int(value)
    return out


def _tracking_objects_for_video_count(tracking_objects: list[dict], count: int) -> list[dict]:
    selected = tracking_objects[: max(1, int(count))]
    return [
        {
            **dict(obj),
            "keypoints": [dict(kp) for kp in (obj.get("keypoints") or [])],
        }
        for obj in selected
    ]
