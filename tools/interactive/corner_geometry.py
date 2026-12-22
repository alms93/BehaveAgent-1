"""Automatic checks and one QA contact sheet for arena-corner pointing across videos.

When the pointing tool locates the four arena corners in many videos of one
study, a shape check flags implausible quadrilaterals (missing or out-of-frame
corners, wrong order, non-convex shapes, extreme angles, too small an area,
points on the frame border, sizes that deviate from the other videos) and a contact sheet shows a zoomed
crop of every corner, one row per video, so visual QA needs one or a few
images instead of one overlay per video.
"""

from __future__ import annotations

import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from core.media_review import write_review_image

CORNER_ORDER = ("tl", "tr", "br", "bl")
_PATTERNS = (
    ("tl", ("top_left", "upper_left", "topleft", "upperleft")),
    ("tr", ("top_right", "upper_right", "topright", "upperright")),
    ("br", ("bottom_right", "lower_right", "bottomright", "lowerright")),
    ("bl", ("bottom_left", "lower_left", "bottomleft", "lowerleft")),
)


def corner_key(label: Any, description: Any = "") -> str | None:
    """Map a pointing target to tl/tr/br/bl from its name, else its description."""

    def norm(text: Any) -> str:
        return "_" + re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_") + "_"

    name = norm(label)
    for key, words in _PATTERNS:
        if f"_{key}_" in name or any(w in name for w in words):
            return key
    desc = norm(description)
    if "corner" not in desc and "corner" not in name:
        return None
    for key, words in _PATTERNS:
        if any(w in desc for w in words):
            return key
    return None


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1, v2 = a - b, c - b
    cos = float(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-9))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def check_corner_quads(
    videos: Iterable[dict[str, Any]],
    *,
    min_angle: float = 60.0,
    max_angle: float = 120.0,
    min_area_fraction: float = 0.15,
    max_size_deviation: float = 0.15,
    border_px: float = 3.0,
) -> dict[str, dict[str, Any]]:
    """Return ``{video: {"status": "OK"|"FLAG", "issues": [...], ...}}``.

    Each item: ``{"video": name, "points": {"tl": (x, y), ...}, "width": w, "height": h}``.
    """
    items = list(videos)
    results: dict[str, dict[str, Any]] = {}
    sizes: dict[str, tuple[float, float]] = {}
    for item in items:
        name = str(item["video"])
        pts = {k: v for k, v in (item.get("points") or {}).items() if v is not None}
        w, h = float(item.get("width") or 0), float(item.get("height") or 0)
        issues: list[str] = []
        missing = [k for k in CORNER_ORDER if k not in pts or not all(np.isfinite(pts[k]))]
        if missing:
            issues.append(f"missing corner(s): {', '.join(missing)}")
        present = {k: np.asarray(pts[k], dtype=float) for k in CORNER_ORDER if k not in missing}
        for k, p in present.items():
            if w and h and not (0 <= p[0] < w and 0 <= p[1] < h):
                issues.append(f"{k} outside the frame")
            elif w and h and min(p[0], p[1], w - 1 - p[0], h - 1 - p[1]) < border_px:
                issues.append(f"{k} on the frame border (likely the image corner, not the arena)")
        if not missing:
            q = [present[k] for k in CORNER_ORDER]
            if not (q[0][0] < q[1][0] and q[3][0] < q[2][0] and q[0][1] < q[3][1] and q[1][1] < q[2][1]):
                issues.append("corners not in top-left, top-right, bottom-right, bottom-left order")
            cross = [np.cross(q[(i + 1) % 4] - q[i], q[(i + 2) % 4] - q[(i + 1) % 4]) for i in range(4)]
            if not (all(c > 0 for c in cross) or all(c < 0 for c in cross)):
                issues.append("quadrilateral is not convex")
            angles = [_angle(q[i - 1], q[i], q[(i + 1) % 4]) for i in range(4)]
            bad = [
                f"{CORNER_ORDER[i]} {a:.0f} deg"
                for i, a in enumerate(angles)
                if not (min_angle <= a <= max_angle)
            ]
            if bad:
                issues.append("corner angle(s) outside 60-120 deg: " + ", ".join(bad))
            area = 0.5 * abs(sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4)))
            if w and h and area / (w * h) < min_area_fraction:
                issues.append(f"arena covers only {100 * area / (w * h):.0f}% of the frame")
            width = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
            height = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
            sizes[name] = (float(width), float(height))
        results[name] = {"issues": issues}
    if len(sizes) >= 3:
        med_w = float(np.median([s[0] for s in sizes.values()]))
        med_h = float(np.median([s[1] for s in sizes.values()]))
        for name, (width, height) in sizes.items():
            dev = max(abs(width - med_w) / max(med_w, 1e-9), abs(height - med_h) / max(med_h, 1e-9))
            if dev > max_size_deviation:
                results[name]["issues"].append(
                    f"arena size {width:.0f} x {height:.0f} px differs {100 * dev:.0f}% from the study median "
                    f"{med_w:.0f} x {med_h:.0f} px"
                )
    for name, res in results.items():
        res["status"] = "FLAG" if res["issues"] else "OK"
        if name in sizes:
            res["width_px"], res["height_px"] = round(sizes[name][0], 1), round(sizes[name][1], 1)
    return results


def build_corner_contact_sheets(
    videos: list[dict[str, Any]],
    out_prefix: str | os.PathLike[str],
    *,
    crop_half: int = 40,
    cell: int = 160,
    rows_per_sheet: int = 8,
) -> list[str]:
    """Write contact sheets: one row per video, one zoomed crop per corner.

    Each item: ``{"video": name, "image_path": source frame, "points": {...},
    "status": "OK"|"FLAG"}``. Returns the written PNG paths.
    """
    paths: list[str] = []
    label_h = 22
    for start in range(0, len(videos), rows_per_sheet):
        chunk = videos[start : start + rows_per_sheet]
        sheet = np.full((len(chunk) * (cell + label_h), 4 * cell, 3), 255, np.uint8)
        for row, item in enumerate(chunk):
            frame = cv2.imread(str(item.get("image_path") or ""))
            y0 = row * (cell + label_h)
            status = str(item.get("status") or "")
            color = (0, 0, 200) if status == "FLAG" else (0, 0, 0)
            cv2.putText(
                sheet,
                f"{item['video']}  {status}",
                (4, y0 + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
            for col, key in enumerate(CORNER_ORDER):
                x0 = col * cell
                tile = np.full((cell, cell, 3), 255, np.uint8)
                point = (item.get("points") or {}).get(key)
                if frame is not None and point is not None and all(np.isfinite(point)):
                    px, py = float(point[0]), float(point[1])
                    cx, cy = int(round(px)), int(round(py))
                    pad = cv2.copyMakeBorder(
                        frame,
                        crop_half,
                        crop_half,
                        crop_half,
                        crop_half,
                        cv2.BORDER_CONSTANT,
                        value=(255, 255, 255),
                    )
                    crop = pad[cy : cy + 2 * crop_half, cx : cx + 2 * crop_half]
                    if crop.size:
                        tile = cv2.resize(crop, (cell, cell), interpolation=cv2.INTER_NEAREST)
                        scale = cell / (2 * crop_half)
                        mx = int(round((px - cx + crop_half) * scale))
                        my = int(round((py - cy + crop_half) * scale))
                        cv2.drawMarker(tile, (mx, my), (0, 0, 255), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
                else:
                    cv2.putText(
                        tile,
                        "missing",
                        (cell // 2 - 30, cell // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 200),
                        1,
                        cv2.LINE_AA,
                    )
                cv2.putText(
                    tile, key, (4, cell - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA
                )
                cv2.putText(
                    tile, key, (4, cell - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
                )
                sheet[y0 + label_h : y0 + label_h + cell, x0 : x0 + cell] = tile
                cv2.rectangle(
                    sheet, (x0, y0 + label_h), (x0 + cell - 1, y0 + label_h + cell - 1), (0, 0, 0), 1
                )
        path = f"{out_prefix}_{start // rows_per_sheet + 1:02d}.png"
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        write_review_image(path, sheet)
        paths.append(path)
    return paths


def _corner_input_from_pointing(video_name: str, metadata: dict, target_rows: list[dict]) -> dict | None:
    """Arena-corner points of one pointing result, or None when the targets are not corners."""
    if not target_rows:
        return None
    points: dict[str, tuple[float, float] | None] = {}
    for row in target_rows:
        key = corner_key(
            row.get("requested_target") or row.get("label"),
            row.get("requested_description") or row.get("description"),
        )
        if key is None:
            return None
        x, y = row.get("x_px"), row.get("y_px")
        points[key] = None if row.get("missing") or x is None or y is None else (float(x), float(y))
    image_path = str(((metadata.get("artifacts") or {}).get("source_image")) or "")
    frame = cv2.imread(image_path) if image_path else None
    height, width = frame.shape[:2] if frame is not None else (0, 0)
    return {"video": video_name, "points": points, "image_path": image_path, "width": width, "height": height}


def _multi_video_corner_qa(corner_inputs: list, video_overlays: dict, metadata_paths: list) -> dict | None:
    """Shape-check arena corners across videos and build contact sheets for one QA pass."""
    if len(corner_inputs) < 2 or any(item is None for item in corner_inputs):
        return None
    if any(len(item["points"]) < 3 for item in corner_inputs):
        return None
    checks = check_corner_quads(corner_inputs)
    for item in corner_inputs:
        item["status"] = checks[item["video"]]["status"]
    out_dir = Path(str(metadata_paths[0])).parent if metadata_paths else Path.cwd()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    sheets = build_corner_contact_sheets(corner_inputs, out_dir / f"corners_contact_sheet_{stamp}")
    image_paths = list(sheets)
    image_roles = [
        f"corner contact sheet {index + 1} of {len(sheets)} (rows = videos; columns = tl, tr, br, bl)"
        for index in range(len(sheets))
    ]
    for name, res in checks.items():
        if res["status"] == "FLAG":
            for path in video_overlays.get(name, []):
                image_paths.append(path)
                image_roles.append(f"`{name}` — full overlay (flagged by the corner shape check)")
    return {"checks": checks, "sheets": sheets, "image_paths": image_paths, "image_roles": image_roles}
