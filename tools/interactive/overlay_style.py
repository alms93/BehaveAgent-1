"""Shared drawing conventions for automatic predictions and reviewed results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from tools.interactive.grounding_common import sanitize_pointing_label

POINT_QA_PALETTE_RGB = (
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
)

MASK_QA_LAYOUT = "source_mask_overlay_v1"


MASK_PALETTE_BGR = (
    (64, 160, 255),
    (80, 200, 120),
    (255, 170, 64),
    (190, 120, 255),
    (255, 110, 150),
    (80, 210, 220),
)


def draw_mask_overlay(
    image_bgr: np.ndarray, mask: np.ndarray, color_bgr: tuple[int, int, int] = (255, 0, 255)
) -> np.ndarray:
    """Blend a filled mask and draw its outer boundary on a copy of the frame."""
    output = image_bgr.copy()
    mask_u8 = (mask > 0).astype(np.uint8)
    colored = np.zeros_like(output)
    colored[mask_u8 > 0] = color_bgr
    output = cv2.addWeighted(output, 1.0, colored, 0.35, 0)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, color_bgr, 2, cv2.LINE_AA)
    return output


def mask_qa_panel(source_bgr: np.ndarray, mask: np.ndarray, overlay_bgr: np.ndarray) -> np.ndarray:
    """Aligned native-resolution views of one candidate; one QA verdict per panel.

    The binary view is independent of object/overlay color. Original pixels and
    mask coordinates are preserved, including an empty mask for negative QA.
    """
    if mask.shape != source_bgr.shape[:2] or overlay_bgr.shape != source_bgr.shape:
        raise ValueError("Mask QA views must share the source image dimensions")
    height, width = mask.shape
    gap = 12
    header = 36
    panel = np.full((height + header, 3 * width + 2 * gap, 3), 255, dtype=np.uint8)
    binary = np.repeat(((mask > 0).astype(np.uint8) * 255)[..., None], 3, axis=2)
    for index, (view, title) in enumerate(
        zip((source_bgr, binary, overlay_bgr), ("Source frame", "Binary mask", "Overlay"))
    ):
        left = index * (width + gap)
        panel[header:, left : left + width] = view
        scale = min(0.55, max(0.2, width / 500))
        text_width = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
        cv2.putText(
            panel,
            title,
            (left + max(0, (width - text_width) // 2), 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return panel


@dataclass(frozen=True)
class PointOverlayStyle:
    core_radius: int
    ring_radius: int
    halo_radius: int
    cross_size: int
    label_offset: int
    font_scale: float
    line_thickness: int
    text_thickness: int
    text_outline_thickness: int


def point_overlay_style(frame: np.ndarray) -> PointOverlayStyle:
    """Return frame-scaled point overlay sizes for visual QA/debug renders."""
    height, width = frame.shape[:2]
    min_dim = max(1, min(int(height), int(width)))
    core_radius = max(2, int(round(min_dim * 0.0055)))
    ring_radius = max(core_radius + 2, int(round(min_dim * 0.012)))
    halo_radius = max(ring_radius + 3, int(round(min_dim * 0.018)))
    cross_size = max(core_radius + 2, int(round(min_dim * 0.008)))
    label_offset = max(ring_radius + 4, int(round(min_dim * 0.014)))
    line_thickness = max(1, int(round(min_dim * 0.0015)))
    text_thickness = max(1, int(round(min_dim * 0.0012)))
    text_outline_thickness = max(text_thickness + 1, int(round(min_dim * 0.0025)))
    font_scale = max(0.32, min(0.62, min_dim / 1800.0))
    return PointOverlayStyle(
        core_radius=core_radius,
        ring_radius=ring_radius,
        halo_radius=halo_radius,
        cross_size=cross_size,
        label_offset=label_offset,
        font_scale=font_scale,
        line_thickness=line_thickness,
        text_thickness=text_thickness,
        text_outline_thickness=text_outline_thickness,
    )


def draw_multi_mask_overlay(image_bgr: np.ndarray, segmentations: list[dict[str, Any]]) -> np.ndarray:
    output = image_bgr.copy()
    for idx, segmentation in enumerate(segmentations):
        mask = segmentation.get("mask")
        if mask is None:
            continue
        output = draw_mask_overlay(output, np.asarray(mask), MASK_PALETTE_BGR[idx % len(MASK_PALETTE_BGR)])
    return output


def point_overlay_slots(
    point_results: list[dict[str, Any]],
    returned_points: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Preserve requested P-number slots while adding unmatched returned points."""
    slots = [item for item in point_results if isinstance(item, dict)]
    displayed_labels = {sanitize_pointing_label(item.get("label") or "") for item in slots}
    for item in returned_points:
        if not isinstance(item, dict) or item.get("missing"):
            continue
        label = sanitize_pointing_label(item.get("label") or "")
        matched_label = sanitize_pointing_label(item.get("matched_requested_label") or "")
        if matched_label and matched_label in displayed_labels:
            continue
        if label not in displayed_labels:
            slots.append(item)
            displayed_labels.add(label)
    return slots


def draw_points_overlay(image_bgr: np.ndarray, points: list[dict[str, Any]]) -> np.ndarray:
    output = image_bgr.copy()
    style = point_overlay_style(output)
    for idx, item in enumerate(points):
        if item.get("missing"):
            continue
        x = int(round(float(item["x_px"])))
        y = int(round(float(item["y_px"])))
        color_rgb = POINT_QA_PALETTE_RGB[idx % len(POINT_QA_PALETTE_RGB)]
        color = (color_rgb[2], color_rgb[1], color_rgb[0])
        cv2.circle(
            output,
            (x, y),
            style.halo_radius,
            (12, 12, 12),
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(output, (x, y), style.ring_radius, color, -1, cv2.LINE_AA)
        cv2.circle(output, (x, y), style.core_radius, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(
            output,
            (x, y),
            style.ring_radius,
            (0, 0, 0),
            style.line_thickness,
            cv2.LINE_AA,
        )
        # Keep the overlay readable regardless of how descriptive the requested
        # target is. The durable metadata and QA prompt retain the full semantic
        # label through the matching P1/P2/... identifier.
        label = f"P{idx + 1}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            style.font_scale,
            style.text_outline_thickness,
        )
        image_height, image_width = output.shape[:2]
        text_x = x + style.label_offset
        if text_x + text_width > image_width - style.label_offset:
            text_x = x - style.label_offset - text_width
        text_x = max(style.label_offset, min(text_x, image_width - text_width - style.label_offset))
        text_y = max(
            text_height + style.label_offset,
            min(y - style.label_offset, image_height - baseline - style.label_offset),
        )
        text_origin = (int(text_x), int(text_y))
        cv2.putText(
            output,
            label,
            text_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            style.font_scale,
            color,
            style.text_outline_thickness,
            cv2.LINE_AA,
        )
        cv2.putText(
            output,
            label,
            text_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            style.font_scale,
            (245, 247, 250),
            style.text_thickness,
            cv2.LINE_AA,
        )
    return output
