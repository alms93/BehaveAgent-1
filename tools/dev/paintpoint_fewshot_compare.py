"""Compare text-only PaintPoint refinement with crop-matched few-shot refinement."""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.file_store import atomic_output_path, atomic_write_json  # noqa: E402
from core.runtime_settings import load_repository_config  # noqa: E402
from tools.interactive.paintpoint_grounder import (  # noqa: E402
    DEFAULT_IMAGE_MODEL,
    PaintPointGrounder,
)

MANUAL_PREFIX_END = "Only target panels are parsed for coordinates.\n"
HEAD_POINT_LABELS = ["nose", "left_ear", "right_ear"]
HEAD_POINT_COLORS_RGB = [(255, 255, 0), (255, 0, 0), (0, 0, 255)]
HEAD_POINT_HUES = [60.0, 0.0, 240.0]


def strip_manual_example_prefix(prompt: str) -> str:
    """Strip the manual-example prefix before comparing prompts."""
    text = str(prompt or "")
    if not text.startswith("Manual example panels"):
        return text
    idx = text.find(MANUAL_PREFIX_END)
    if idx < 0:
        return text
    return text[idx + len(MANUAL_PREFIX_END) :]


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    atomic_write_json(path, payload, newline=False, ensure_ascii=False)


def _request_fingerprint(grounder: PaintPointGrounder, montage: Image.Image, prompt: str) -> str:
    buf = io.BytesIO()
    montage.save(buf, format="PNG")
    digest = hashlib.sha256()
    settings = (grounder.model, grounder.image_size, grounder.temperature, grounder.seed)
    digest.update(json.dumps(settings).encode("utf-8"))
    digest.update(b"\0")
    digest.update(str(prompt).encode("utf-8"))
    digest.update(b"\0")
    digest.update(buf.getvalue())
    return digest.hexdigest()


def _copy_record_with_y_shift(record: dict, dy: int) -> dict:
    out = copy.deepcopy(record)
    tile = list(out.get("tile_xywh") or [0, 0, 1, 1])
    tile[1] = int(tile[1]) + int(dy)
    out["tile_xywh"] = tile
    placement = list(out.get("image_placement_xywh") or [0, 0, 1, 1])
    placement[1] = int(placement[1]) + int(dy)
    out["image_placement_xywh"] = placement
    source_shape = list(out.get("source_shape_hw") or [])
    if len(source_shape) >= 2 and len(placement) >= 4:
        src_h = max(float(source_shape[0]), 1.0)
        src_w = max(float(source_shape[1]), 1.0)
        out["scale_x"] = float(placement[2]) / src_w
        out["scale_y"] = float(placement[3]) / src_h
    return out


def target_only_from_stage(source: Image.Image, summary: dict) -> tuple[Image.Image, list[dict], int]:
    """Drop any prepended reference rows and return a target-only montage."""
    records = list(summary.get("panels") or [])
    if not records:
        raise ValueError("stage summary has no panel records")
    row_offset = min(int((rec.get("tile_xywh") or [0, 0, 1, 1])[1]) for rec in records)
    max_y = max(
        int((rec.get("tile_xywh") or [0, 0, 1, 1])[1]) + int((rec.get("tile_xywh") or [0, 0, 1, 1])[3])
        for rec in records
    )
    montage = source.crop((0, row_offset, source.size[0], max_y))
    shifted = [_copy_record_with_y_shift(rec, -row_offset) for rec in records]
    return montage, shifted, int(row_offset)


def _point_from_aliases(points: dict, aliases: list[str]) -> np.ndarray | None:
    normalized = {_norm_key(key): value for key, value in (points or {}).items()}
    for alias in aliases:
        value = normalized.get(_norm_key(alias))
        point = _as_point(value)
        if point is not None:
            return point
    return None


def _norm_key(value: object) -> str:
    return "_".join(str(value or "").strip().lower().replace("-", "_").split())


def _as_point(value: object) -> np.ndarray | None:
    try:
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
    except Exception:
        return None
    if arr.size < 2 or not np.isfinite(arr[:2]).all():
        return None
    return arr[:2].astype(np.float32)


def _head_points(example: dict) -> list[np.ndarray | None]:
    points = example.get("points") or {}
    return [
        _point_from_aliases(points, ["nose", "mouse_nose"]),
        _point_from_aliases(points, ["left_ear", "mouse_left_ear", "ear1"]),
        _point_from_aliases(points, ["right_ear", "mouse_right_ear", "ear2"]),
    ]


def build_crop_matched_head_reference(grounder: PaintPointGrounder, example: dict) -> Image.Image:
    """Render a two-panel clean/green example using the same head crop scale."""
    image_bgr = np.asarray(example.get("image_bgr"), dtype=np.uint8)
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("manual example has no BGR image")
    points = _head_points(example)
    valid_points = [point for point in points if point is not None]
    if not valid_points:
        raise ValueError("manual example has no usable head points")
    bounds = grounder._target_local_crop_bounds(image_bgr.shape, valid_points)
    crop_bgr, origin_xy, _frame_shape_hw = grounder._crop_bgr_with_padding(image_bgr, bounds)
    local_points = [
        None
        if point is None
        else np.asarray([float(point[0]) - origin_xy[0], float(point[1]) - origin_xy[1]], dtype=np.float32)
        for point in points
    ]

    tile = int(grounder.montage_tile_size)
    cols = max(3, int(grounder.montage_cols))
    canvas = np.full((tile, cols * tile, 3), 242, dtype=np.uint8)
    clean_placement = grounder._place_bgr_on_tile(canvas, crop_bgr, 0, 0, tile)
    overlay_x = tile
    overlay_placement = grounder._place_bgr_on_tile(canvas, crop_bgr, overlay_x, 0, tile)
    green_x = tile * 2
    canvas[0:tile, green_x : green_x + tile] = (0, 255, 0)
    for point, rgb in zip(local_points, HEAD_POINT_COLORS_RGB):
        if point is None:
            continue
        overlay_dot_x = float(overlay_placement["place_x"]) + float(point[0]) * float(
            overlay_placement["scale_x"]
        )
        overlay_dot_y = float(overlay_placement["place_y"]) + float(point[1]) * float(
            overlay_placement["scale_y"]
        )
        green_dot_x = (
            green_x + float(clean_placement["place_x"]) + float(point[0]) * float(clean_placement["scale_x"])
        )
        green_dot_y = float(clean_placement["place_y"]) + float(point[1]) * float(clean_placement["scale_y"])
        cv2.circle(
            canvas,
            (int(round(overlay_dot_x)), int(round(overlay_dot_y))),
            4,
            tuple(int(v) for v in rgb[::-1]),
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            canvas,
            (int(round(green_dot_x)), int(round(green_dot_y))),
            4,
            tuple(int(v) for v in rgb[::-1]),
            -1,
            cv2.LINE_AA,
        )
    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


def build_crop_matched_fewshot_montage(
    grounder: PaintPointGrounder,
    target_montage: Image.Image,
    target_records: list[dict],
    target_prompt: str,
    example: dict,
) -> tuple[Image.Image, list[dict], str]:
    reference = build_crop_matched_head_reference(grounder, example)
    width = max(reference.size[0], target_montage.size[0])
    height = reference.size[1] + target_montage.size[1]
    combined = Image.new("RGB", (width, height), (242, 242, 242))
    combined.paste(reference, (0, 0))
    combined.paste(target_montage, (0, reference.size[1]))
    shifted = [_copy_record_with_y_shift(rec, reference.size[1]) for rec in target_records]
    return combined, shifted, PaintPointGrounder._manual_example_visual_prompt(len(target_records))


def find_head_stage_summary(experiment_dir: Path) -> Path:
    root = experiment_dir / "long_term_memory" / "paintpoint_stages"
    candidates = sorted(root.glob("*/*/stage4_final_refinement/head_ears_nose_together/chunk_*/summary.json"))
    if not candidates:
        raise FileNotFoundError(f"no head refinement PaintPoint stage summaries under {root}")
    return candidates[0]


def _find_anchor_review_json(experiment_dir: Path) -> Path:
    candidates = sorted((experiment_dir / "long_term_memory" / "coordinates").glob("*/*_anchor_review.json"))
    if not candidates:
        raise FileNotFoundError("could not find anchor review JSON with label order and video path")
    return candidates[0]


def _alias_labels(label: str) -> list[str]:
    clean = _norm_key(label)
    aliases = [clean]
    parts = clean.split("_", 1)
    if len(parts) == 2:
        aliases.append(parts[1])
    return aliases


def crop_example_to_nearest_object_box(example: dict, object_boxes: np.ndarray) -> dict:
    """Convert a full-frame manual example into BA's object-crop coordinate space."""
    frame = np.asarray(example.get("image_bgr"), dtype=np.uint8)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("manual example has no BGR image")
    boxes = np.asarray(object_boxes, dtype=np.float32)
    if boxes.ndim == 3:
        boxes_2d = boxes[:, 0, :]
    elif boxes.ndim == 2:
        boxes_2d = boxes
    else:
        raise ValueError(
            f"object boxes must have shape (frames, objects, 4) or (frames, 4), got {boxes.shape}"
        )
    valid = np.where(np.isfinite(boxes_2d).all(axis=1))[0]
    if len(valid) == 0:
        raise ValueError("object boxes contain no finite rows")
    frame_idx = int(example.get("frame_index", 0) or 0)
    nearest_idx = int(valid[np.argmin(np.abs(valid.astype(np.int64) - int(frame_idx)))])
    x1, y1, x2, y2 = [float(v) for v in boxes_2d[nearest_idx]]
    if not np.isfinite([x1, y1, x2, y2]).all() or x2 <= x1 or y2 <= y1:
        raise ValueError(f"nearest object box is invalid at frame {nearest_idx}: {[x1, y1, x2, y2]}")
    h, w = frame.shape[:2]
    margin = int(np.ceil(max(float(x2 - x1), float(y2 - y1), 1.0) * 0.10))
    crop_x1 = max(0, int(np.floor(x1 - margin)))
    crop_y1 = max(0, int(np.floor(y1 - margin)))
    crop_x2 = min(int(w), int(np.ceil(x2 + margin)))
    crop_y2 = min(int(h), int(np.ceil(y2 + margin)))
    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        raise ValueError(f"invalid object crop bounds: {[crop_x1, crop_y1, crop_x2, crop_y2]}")
    cropped = dict(example)
    cropped["image_bgr"] = frame[crop_y1:crop_y2, crop_x1:crop_x2].copy()
    cropped["points"] = {
        key: [float(point[0]) - float(crop_x1), float(point[1]) - float(crop_y1)]
        for key, value in (example.get("points") or {}).items()
        for point in [_as_point(value)]
        if point is not None
    }
    cropped["source_bbox_frame_index"] = int(nearest_idx)
    cropped["source_crop_xyxy"] = [int(crop_x1), int(crop_y1), int(crop_x2), int(crop_y2)]
    return cropped


def load_manual_example(experiment_dir: Path) -> dict:
    reviewed = sorted(
        (experiment_dir / "long_term_memory" / "paintpoint_manual_examples").glob("*_reviewed.npy")
    )
    if not reviewed:
        raise FileNotFoundError("no reviewed PaintPoint manual examples found")
    coords = np.load(reviewed[0]).astype(np.float32)
    nonempty = np.where(np.isfinite(coords).any(axis=1))[0]
    if len(nonempty) == 0:
        raise ValueError(f"reviewed manual example has no labeled rows: {reviewed[0]}")
    anchor_review = _load_json(_find_anchor_review_json(experiment_dir))
    label_order = list(anchor_review.get("label_order") or [])
    video_path = Path(anchor_review.get("video_path") or "")
    if not label_order or not video_path.exists():
        raise ValueError("anchor review JSON is missing label_order or video_path")
    frame_idx = int(nonempty[0])
    row = coords[frame_idx].reshape(len(label_order), 2)
    points: dict[str, list[float]] = {}
    for label, point in zip(label_order, row):
        if not np.isfinite(point).all():
            continue
        xy = [float(point[0]), float(point[1])]
        for alias in _alias_labels(str(label)):
            points.setdefault(alias, xy)
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"could not open video: {video_path}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"could not decode manual example frame {frame_idx} from {video_path}")
    example = {
        "image_bgr": frame,
        "points": points,
        "frame_index": frame_idx,
        "video_path": str(video_path),
        "reviewed_path": str(reviewed[0]),
    }
    boxes_path = anchor_review.get("object_boxes_path")
    if boxes_path and Path(boxes_path).exists():
        example = crop_example_to_nearest_object_box(example, np.load(boxes_path).astype(np.float32))
    return example


def _extract_head_points(
    grounder: PaintPointGrounder, output: Image.Image, source: Image.Image, records: list[dict]
) -> list[list[np.ndarray | None]]:
    return grounder._extract_montage_points(output, source, records, HEAD_POINT_COLORS_RGB)


def _run_mode(
    grounder: PaintPointGrounder,
    out_dir: Path,
    mode: str,
    montage: Image.Image,
    records: list[dict],
    prompt: str,
) -> dict:
    mode_dir = out_dir / mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    source_path = mode_dir / "source.png"
    prompt_path = mode_dir / "prompt.txt"
    output_path = mode_dir / "gemini_output.png"
    output_fingerprint_path = mode_dir / "gemini_output_request_sha256.txt"
    overlay_dir = mode_dir / "_overlay_stage"
    fingerprint = _request_fingerprint(grounder, montage, prompt)
    montage.save(source_path)
    prompt_path.write_text(prompt, encoding="utf-8")
    output_is_current = (
        output_path.exists()
        and output_fingerprint_path.exists()
        and output_fingerprint_path.read_text(encoding="utf-8").strip() == fingerprint
    )
    if output_is_current:
        with Image.open(output_path) as saved:
            output = saved.convert("RGB")
    else:
        grounder._ensure_loaded()
        output = grounder._edit_with_fallback(montage, prompt)
        with atomic_output_path(output_path) as temporary:
            grounder._save_generated_image(output, temporary)
        output_fingerprint_path.write_text(f"{fingerprint}\n", encoding="utf-8")
    points = _extract_head_points(grounder, output, montage, records)
    grounder.set_stage_output_dir(overlay_dir)
    grounder._save_point_stage_artifacts(
        [],
        "result",
        montage=montage,
        prompt=prompt,
        gemini_output=output,
        records=records,
        points_by_panel=points,
        point_labels=HEAD_POINT_LABELS,
        point_colors_rgb=HEAD_POINT_COLORS_RGB,
        summary_extra={"mode": mode, "stage": "harness_head_refinement"},
    )
    overlay_path = overlay_dir / "result_overlay.png"
    final_overlay = mode_dir / "overlay.png"
    if overlay_path.exists():
        final_overlay.write_bytes(overlay_path.read_bytes())
    summary = {
        "mode": mode,
        "source": str(source_path),
        "prompt": str(prompt_path),
        "gemini_output": str(output_path),
        "overlay": str(final_overlay),
        "points": [
            [None if point is None else [float(point[0]), float(point[1])] for point in panel]
            for panel in points
        ],
    }
    _write_json(mode_dir / "summary.json", summary)
    return summary


def _write_mode_request(
    grounder: PaintPointGrounder, out_dir: Path, mode: str, montage: Image.Image, prompt: str
) -> dict:
    mode_dir = out_dir / mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    source_path = mode_dir / "source.png"
    prompt_path = mode_dir / "prompt.txt"
    request_fingerprint_path = mode_dir / "request_sha256.txt"
    montage.save(source_path)
    prompt_path.write_text(prompt, encoding="utf-8")
    request_fingerprint_path.write_text(
        f"{_request_fingerprint(grounder, montage, prompt)}\n", encoding="utf-8"
    )
    summary = {
        "mode": mode,
        "source": str(source_path),
        "prompt": str(prompt_path),
        "dry_run": True,
    }
    _write_json(mode_dir / "summary.json", summary)
    return summary


def run_comparison(
    experiment_dir: Path,
    out_dir: Path,
    stage_summary_path: Path | None = None,
    *,
    dry_run: bool = False,
) -> dict:
    load_repository_config()
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not dry_run and not api_key:
        raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is required; config.env was checked")
    model = os.environ.get("GEMINI_IMAGE_MODEL") or DEFAULT_IMAGE_MODEL
    stage_summary_path = stage_summary_path or find_head_stage_summary(experiment_dir)
    stage_summary = _load_json(stage_summary_path)
    with Image.open(stage_summary["source_montage"]) as saved:
        source = saved.convert("RGB")
    target_montage, target_records, row_offset = target_only_from_stage(source, stage_summary)
    grounder = PaintPointGrounder(api_key=api_key or "dry-run", model=model)
    assignments = [
        (label.replace("_", " "), (name, rgb, hue))
        for label, name, rgb, hue in zip(
            HEAD_POINT_LABELS, ("yellow", "red", "blue"), HEAD_POINT_COLORS_RGB, HEAD_POINT_HUES, strict=True
        )
    ]
    target_prompt = grounder._build_coarse_prompt(assignments, len(target_records))
    example = load_manual_example(experiment_dir)
    fewshot_montage, fewshot_records, fewshot_prompt = build_crop_matched_fewshot_montage(
        grounder,
        target_montage,
        target_records,
        target_prompt,
        example,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        words_summary = _write_mode_request(grounder, out_dir, "words_only", target_montage, target_prompt)
        fewshot_summary = _write_mode_request(
            grounder, out_dir, "fewshot_crop_matched", fewshot_montage, fewshot_prompt
        )
    else:
        words_summary = _run_mode(
            grounder, out_dir, "words_only", target_montage, target_records, target_prompt
        )
        fewshot_summary = _run_mode(
            grounder, out_dir, "fewshot_crop_matched", fewshot_montage, fewshot_records, fewshot_prompt
        )
    result = {
        "experiment_dir": str(experiment_dir),
        "stage_summary": str(stage_summary_path),
        "target_row_offset_removed_px": int(row_offset),
        "manual_example_frame_index": int(example["frame_index"]),
        "manual_example_reviewed_path": str(example["reviewed_path"]),
        "dry_run": bool(dry_run),
        "words_only": words_summary,
        "fewshot_crop_matched": fewshot_summary,
    }
    _write_json(out_dir / "comparison_summary.json", result)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        required=True,
        help="Experiment directory containing long_term_memory.",
    )
    parser.add_argument(
        "--stage-summary",
        type=Path,
        default=None,
        help="Optional PaintPoint head refinement summary.json to compare.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults under long_term_memory/paintpoint_fewshot_harness.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only write the exact request images/prompts; do not call Gemini.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    experiment_dir = args.experiment_dir.resolve()
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = (
            experiment_dir / "long_term_memory" / "paintpoint_fewshot_harness" / "head_refinement_compare"
        )
    result = run_comparison(experiment_dir, out_dir.resolve(), args.stage_summary, dry_run=args.dry_run)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
