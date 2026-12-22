"""Normalize grounding labels and convert between 0–999 coordinates and pixels."""

from __future__ import annotations

import re


def normalized_999_to_pixel(value: float, size: int) -> float:
    size = max(int(size), 1)
    value = min(max(float(value), 0.0), 999.0)
    if size <= 1:
        return 0.0
    return value / 999.0 * (size - 1)


def pixel_to_normalized_999(value: float, size: int) -> float:
    size = max(int(size), 1)
    value = min(max(float(value), 0.0), float(size - 1))
    if size <= 1:
        return 0.0
    return value / float(size - 1) * 999.0


def normalize_feature_name(name: str) -> str:
    """Normalize a feature name into a stable label-safe identifier."""
    name = str(name).strip().lower()
    name = re.sub(r"\bi want to track\b", "", name)
    name = re.sub(r"\bthe\b", "", name)
    name = re.sub(r"\([^)]*\)", "", name).strip()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    name = name.strip("_")
    return name or "feature"


def sanitize_pointing_label(text: str) -> str:
    text = str(text or "").strip()
    if not text:
        return "target"
    label = normalize_feature_name(text)
    return label if label and label != "feature" else "target"
