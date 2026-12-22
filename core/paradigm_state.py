"""Compact runtime state helpers for paradigm-identification results."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any


def _compact_string_items(values: Any, *, max_items: int = 8) -> list[str]:
    if not isinstance(values, list):
        return []
    out: list[str] = []
    for value in values:
        text = " ".join(str(value or "").split())
        if text:
            out.append(text)
        if len(out) >= max_items:
            break
    return out


def _compact_feature_items(values: Any, *, max_items: int = 8) -> list[dict[str, Any]]:
    if not isinstance(values, list):
        return []
    out: list[dict[str, Any]] = []
    for value in values:
        if isinstance(value, Mapping):
            item = {
                key: value.get(key)
                for key in ("name", "description", "rationale")
                if value.get(key) not in (None, "", [])
            }
        else:
            item = {"name": str(value)}
        if item.get("name"):
            out.append(item)
        if len(out) >= max_items:
            break
    return out


def _drop_empty_values(values: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value not in (None, "", [])}


def compact_paradigm_identity(
    parsed: Mapping[str, Any], existing: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Return the small paradigm identity stored in live analysis context."""
    existing = existing if isinstance(existing, Mapping) else {}
    return _drop_empty_values(
        {
            "label": existing.get("label") or existing.get("paradigm_label") or parsed.get("paradigm_label"),
            "family": existing.get("family")
            or existing.get("paradigm_family")
            or parsed.get("paradigm_family"),
            "familiar": existing.get("familiar")
            if "familiar" in existing
            else parsed.get("paradigm_familiar"),
            "description": existing.get("description")
            or existing.get("paradigm_description")
            or parsed.get("paradigm_description"),
            "confidence": existing.get("confidence")
            or existing.get("overall_confidence")
            or parsed.get("overall_confidence"),
        }
    )


def compact_paradigm_state(
    parsed: Mapping[str, Any],
    *,
    artifact: str | None = None,
    video_path: str | None = None,
    scene: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return compact operational paradigm context without raw reports."""
    scene = scene if isinstance(scene, Mapping) else {}
    state = {
        "artifact": artifact or scene.get("saved_path") or parsed.get("saved_path"),
        "source_video_name": (
            os.path.basename(video_path)
            if video_path
            else scene.get("source_video_name") or parsed.get("source_video_name")
        ),
        "evidence": parsed.get("classification_evidence"),
        "key_behaviors": _compact_string_items(parsed.get("key_behaviors"), max_items=6),
        "behavioral_goals": _compact_string_items(parsed.get("behavioral_goals"), max_items=8),
        "suggested_features": _compact_feature_items(parsed.get("suggested_features"), max_items=8),
        "not_trackable_features": _compact_feature_items(parsed.get("not_trackable_features"), max_items=6),
    }
    return _drop_empty_values(state)


def unparsed_paradigm_state(
    raw: Any, *, artifact: str | None = None, video_path: str | None = None
) -> dict[str, Any]:
    """Return compact state for an unparsed report while keeping raw text in the artifact only."""
    return {
        "status": "unparsed",
        "artifact": artifact,
        "source_video_name": os.path.basename(video_path) if video_path else None,
        "raw_chars": len(str(raw or "")),
    }


def compact_paradigm_context_inplace(context: dict[str, Any]) -> None:
    """Migrate old bulky paradigm fields into the compact runtime shape."""
    if not isinstance(context, dict):
        return

    features = context.get("features") if isinstance(context.get("features"), Mapping) else {}
    paradigm = context.get("paradigm") if isinstance(context.get("paradigm"), Mapping) else {}
    scene = context.get("scene") if isinstance(context.get("scene"), Mapping) else {}

    identity = compact_paradigm_identity(features, existing=paradigm)
    if identity:
        context["paradigm"] = identity
    elif "paradigm" in context:
        context.pop("paradigm", None)

    if not isinstance(context.get("paradigm_state"), Mapping):
        state = compact_paradigm_state(features, scene=scene)
        if state:
            context["paradigm_state"] = state

    context.pop("paradigm_summary", None)
    context.pop("features", None)
