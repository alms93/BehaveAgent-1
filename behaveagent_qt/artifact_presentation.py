"""GUI-only policy for choosing presentational artifacts from tool results."""

from __future__ import annotations

import json
import os

_METADATA_SUFFIX = "_metadata.json"
_OVERLAY_SUFFIXES = ("_segmentation_overlay.png", "_points_overlay.png")


def _preferred_overlay(metadata_path: str) -> str | None:
    """Use the final mask boundary when available, otherwise the combined points."""
    try:
        with open(metadata_path, encoding="utf-8") as handle:
            metadata = json.load(handle)
    except (OSError, ValueError):
        return None

    artifacts = metadata.get("artifacts") if isinstance(metadata, dict) else None
    if isinstance(artifacts, dict):
        for key in ("segmentation_overlay", "points_overlay"):
            path = artifacts.get(key)
            if isinstance(path, str) and path:
                return path
    return None


def result_artifacts_for_display(tool_name: str, artifacts) -> list[str]:
    """Return the small, presentation-only subset of a tool's artifacts.

    Pointing persists source images, masks, metadata, and overlays for downstream
    analysis. Only the final combined overlay for each pointing result belongs
    in the GUI; rendering the complete persisted bundle is redundant and can
    overwhelm Qt for multi-video calls.
    """
    if isinstance(artifacts, str):
        artifacts = [artifacts]
    paths = [str(path) for path in (artifacts or []) if isinstance(path, str) and path]
    if str(tool_name or "").strip().lower() != "pointing_tool":
        return paths

    # Older messages may list a metadata path that is no longer readable.
    # Matching its exact stem excludes overlays for individual targets.
    fallback: dict[str, list[str]] = {}
    for path in paths:
        for suffix in _OVERLAY_SUFFIXES:
            if path.lower().endswith(suffix):
                sibling = path[: -len(suffix)] + _METADATA_SUFFIX
                fallback.setdefault(os.path.abspath(sibling), []).append(path)
                break

    selected: dict[str, str] = {}
    for path in paths:
        if path.lower().endswith(_METADATA_SUFFIX):
            overlay = _preferred_overlay(path)
            candidates = [overlay] if overlay else fallback.get(os.path.abspath(path), ())
            for candidate in candidates:
                selected.setdefault(os.path.abspath(candidate), candidate)
    return list(selected.values())
