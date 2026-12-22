"""Standalone BehaveAgent pose tester.

Load anchors saved from the Qt review dialog and run the same `BehaveAgentPoseTracker` that the agent uses.

Usage:
    python -m tools.test_behaveagent_model --anchors anchors.json [--video override.mp4] \
        [--out preview.mp4] [--n-instances 1] [--instance-size 0] \
        [--output-dir runs/behaveagent_test]

Environment variables (BEHAVEAGENT_POSE_*) are honored exactly as in the agent.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from core.file_store import atomic_save_array
from core.video_io import video_capture, video_writer
from tools.interactive.behaveagent_pose import BehaveAgentPoseTracker
from tools.interactive.saved_anchors import _anchor_array_from_saved_json
from tools.interactive.tracking_outputs import _filename_component


def _load_anchors_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if int(payload.get("version", 0)) != 1:
        raise ValueError(f"Unsupported anchors JSON version: {payload.get('version')!r}")
    if not payload.get("video_path"):
        raise ValueError("anchors JSON missing 'video_path'")
    if not payload.get("label_order"):
        raise ValueError("anchors JSON missing 'label_order'")
    if not payload.get("anchors"):
        raise ValueError("anchors JSON missing 'anchors'")
    return payload


def _load_review_bundle(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not payload.get("video_path"):
        raise ValueError("review bundle missing 'video_path'")
    if not payload.get("label_order"):
        raise ValueError("review bundle missing 'label_order'")
    if not payload.get("anchor_coords_path"):
        raise ValueError("review bundle missing 'anchor_coords_path'")
    return payload


def _fit_array_rows(arr: np.ndarray, total_frames: int, fill_value: float = np.nan) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape[0] == total_frames:
        return arr
    out = np.full((total_frames, *arr.shape[1:]), fill_value, dtype=np.float32)
    n = min(int(total_frames), int(arr.shape[0]))
    if n > 0:
        out[:n] = arr[:n]
    return out


def _load_anchor_array_from_bundle(payload: dict[str, Any], total_frames: int, n_labels: int) -> np.ndarray:
    path = str(payload["anchor_coords_path"])
    if not os.path.isfile(path):
        raise FileNotFoundError(f"review bundle anchor_coords_path not found: {path}")
    arr = np.load(path).astype(np.float32, copy=False)
    if arr.ndim == 3 and arr.shape[2] == 2:
        arr = arr.reshape(arr.shape[0], arr.shape[1] * 2)
    if arr.ndim != 2 or arr.shape[1] != n_labels * 2:
        raise ValueError(f"review bundle anchors have shape {tuple(arr.shape)}, expected (*, {n_labels * 2})")
    return _fit_array_rows(arr, total_frames)


def _load_object_boxes_from_bundle(
    payload: dict[str, Any],
    total_frames: int,
    n_instances: int,
) -> np.ndarray | None:
    path = payload.get("object_boxes_path")
    if not path:
        return None
    path = str(path)
    if not os.path.isfile(path):
        print(f"[warn] review bundle object_boxes_path not found: {path}")
        return None
    arr = np.load(path).astype(np.float32, copy=False)
    if arr.ndim == 2 and arr.shape[1] == 4 and int(n_instances) == 1:
        arr = arr[:, None, :]
    if arr.ndim != 3 or arr.shape[1] != int(n_instances) or arr.shape[2] != 4:
        print(
            f"[warn] object boxes shape {tuple(arr.shape)} does not match "
            f"expected (*, {int(n_instances)}, 4); skipping boxes"
        )
        return None
    return _fit_array_rows(arr, total_frames)


def _video_total_frames(video_path: str) -> tuple[int, int, int, float]:
    with video_capture(video_path) as cap:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if total <= 0 or w <= 0 or h <= 0:
        raise RuntimeError(f"Invalid video dimensions/length for: {video_path}")
    return total, w, h, fps


def _load_annotations(
    payload: dict[str, Any],
    total_frames: int,
    n_instances: int,
    *,
    review_bundle: bool,
) -> tuple[np.ndarray, np.ndarray | None, set[int]]:
    """Return annotations and only the usable frame indices in the selected video."""
    labels = payload["label_order"]
    if not review_bundle:
        for frame in payload["anchors"]:
            if not 0 <= int(frame) < total_frames:
                print(f"[warn] anchor frame {frame} out of range [0, {total_frames}); skipping")
        coords, frames = _anchor_array_from_saved_json(payload, total_frames, labels)
        return coords, None, set(frames)

    coords = _load_anchor_array_from_bundle(payload, total_frames, len(labels))
    coords[~np.isfinite(coords)] = np.nan
    observed = np.isfinite(coords.reshape(total_frames, len(labels), 2)).all(axis=2).any(axis=1)
    boxes = _load_object_boxes_from_bundle(payload, total_frames, n_instances)
    if boxes is not None:
        valid = np.isfinite(boxes).all(axis=2) & (np.abs(boxes[..., 2:] - boxes[..., :2]) > 1).all(axis=2)
        observed |= valid.any(axis=1)
        print(
            f"[info] object boxes loaded: {int(valid.sum())} boxes across "
            f"{int(valid.any(axis=1).sum())} frames"
        )
    frames = set(np.flatnonzero(observed).tolist())
    if payload.get("sampled_frame_indices"):
        frames.intersection_update(map(int, payload["sampled_frame_indices"]))
    return coords, boxes, frames


def _training_split(
    coords: np.ndarray,
    boxes: np.ndarray | None,
    frames: set[int],
    holdout_every: int,
) -> tuple[np.ndarray, np.ndarray | None, set[int]]:
    """Exclude all supervision on held-out frames, including box-only observations."""
    if holdout_every <= 1:
        return coords.copy(), boxes, set()
    withheld = sorted(frames)[holdout_every - 1 :: holdout_every]
    train_coords = coords.copy()
    train_coords[withheld] = np.nan
    if boxes is not None:
        boxes = boxes.copy()
        boxes[withheld] = np.nan
    print(
        f"[info] holdout: removed {len(withheld)} anchor frames from training; "
        f"{len(frames) - len(withheld)} anchor frames remain for training"
    )
    return train_coords, boxes, set(withheld)


def _print_anchor_error_report(
    coords: np.ndarray,
    anchor_arr: np.ndarray,
    label_order: list[str],
    title: str = "anchor report",
    frame_indices: set[int] | None = None,
) -> None:
    """Report how predictions line up with saved anchors at anchor frames."""
    n_labels = len(label_order)
    if n_labels <= 0:
        return
    pred_xy = coords.reshape(coords.shape[0], n_labels, 2)
    anchor_xy = anchor_arr.reshape(anchor_arr.shape[0], n_labels, 2)
    anchor_valid = np.isfinite(anchor_xy).all(axis=2)
    if frame_indices is not None:
        frame_mask = np.zeros(anchor_valid.shape[0], dtype=bool)
        for idx in frame_indices:
            if 0 <= int(idx) < frame_mask.shape[0]:
                frame_mask[int(idx)] = True
        anchor_valid = anchor_valid & frame_mask[:, None]
    pred_valid = np.isfinite(pred_xy).all(axis=2)
    anchor_frames = np.where(anchor_valid.any(axis=1))[0]
    print(f"[{title}] frames with any anchor: {len(anchor_frames)}")
    if len(anchor_frames) == 0:
        return

    for k, label in enumerate(label_order):
        mask = anchor_valid[:, k] & pred_valid[:, k]
        if not np.any(mask):
            print(f"  {label:>20s}: no comparable predictions at anchor frames")
            continue
        err = np.linalg.norm(pred_xy[mask, k] - anchor_xy[mask, k], axis=1)
        print(
            f"  {label:>20s}: direct anchor err "
            f"mean={float(np.mean(err)):.2f}px "
            f"p95={float(np.percentile(err, 95)):.2f}px "
            f"max={float(np.max(err)):.2f}px "
            f"n={int(err.size)}"
        )

    if n_labels > 8:
        print(f"[{title}] permutation check skipped: too many labels")
        return
    complete = np.where(anchor_valid.all(axis=1) & pred_valid.all(axis=1))[0]
    if len(complete) == 0:
        print(f"[{title}] no complete anchor frames for permutation check")
        return
    identity_wins = 0
    best_errs: list[float] = []
    identity_errs: list[float] = []
    for frame_idx in complete:
        # Each row is a target landmark and each column a predicted landmark.
        errors = np.linalg.norm(anchor_xy[frame_idx, :, None] - pred_xy[frame_idx, None, :], axis=-1)
        rows, cols = linear_sum_assignment(errors)
        direct = float(errors.diagonal().mean())
        best = float(errors[rows, cols].mean())
        identity_wins += int(direct <= best)
        best_errs.append(min(direct, best))
        identity_errs.append(direct)
    print(
        f"[{title}] complete-frame permutation check: "
        f"identity_best={identity_wins}/{len(complete)}, "
        f"identity_mean={float(np.mean(identity_errs)):.2f}px, "
        f"best_any_perm_mean={float(np.mean(best_errs)):.2f}px"
    )


def _color_for_label(label: str, color_map: dict, fallback_idx: int) -> tuple[int, int, int]:
    if label in color_map:
        rgb = color_map[label]
        if len(rgb) >= 3:
            return int(rgb[2]), int(rgb[1]), int(rgb[0])  # BGR
    palette = [
        (66, 135, 245),
        (245, 101, 66),
        (66, 245, 135),
        (245, 66, 200),
        (245, 215, 66),
        (66, 245, 230),
        (180, 66, 245),
        (245, 66, 105),
    ]
    return palette[fallback_idx % len(palette)]


def _render_overlay(
    video_path: str,
    coords: np.ndarray,
    label_order: list[str],
    color_map: dict,
    out_path: str,
    fps_fallback: float,
    anchor_frames: set[int],
):
    total, w, h, fps = _video_total_frames(video_path)
    use_fps = fps if fps > 0 else (fps_fallback if fps_fallback > 0 else 30.0)
    n_labels = len(label_order)
    coords_xy = coords.reshape(total, n_labels, 2)

    label_colors = [_color_for_label(label, color_map, idx) for idx, label in enumerate(label_order)]
    radius = max(3, int(round(min(h, w) * 0.006)))

    with (
        video_capture(video_path) as cap,
        video_writer(out_path, use_fps, (w, h), source=video_path) as write_frame,
    ):
        if not cap.isOpened():
            raise RuntimeError(f"Cannot reopen video for overlay: {video_path}")
        for frame_idx in range(total):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Could not read overlay frame {frame_idx} from {video_path}")
            for k in range(len(label_order)):
                xy = coords_xy[frame_idx, k]
                if not np.isfinite(xy).all():
                    continue
                cx, cy = int(round(float(xy[0]))), int(round(float(xy[1])))
                cv2.circle(frame, (cx, cy), radius, label_colors[k], -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), radius + 1, (0, 0, 0), 1, cv2.LINE_AA)
            badge = f"f={frame_idx}"
            if frame_idx in anchor_frames:
                badge += "  [ANCHOR]"
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 255, 255), 3)
            cv2.putText(
                frame, badge, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
            )
            write_frame(frame)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchors", default=None, help="Path to anchors JSON saved from the review dialog.")
    parser.add_argument(
        "--review-bundle", default=None, help="Path to BehaveAgent anchor_review.json bundle."
    )
    parser.add_argument("--video", default=None, help="Override video path (defaults to one in JSON).")
    parser.add_argument(
        "--out", default=None, help="Path for the rendered overlay mp4. Default: <anchors>_preview.mp4"
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Where to dump model + summary artifacts. Default: alongside the anchors JSON.",
    )
    parser.add_argument("--n-instances", type=int, default=1)
    parser.add_argument("--instance-size", type=int, default=0)
    parser.add_argument(
        "--permutation-invariant",
        action="store_true",
        help="Treat same-type multi-object anchors as unordered instances, matching BehaveAgent identical-object grouping.",
    )
    parser.add_argument(
        "--fixed-identity",
        action="store_true",
        help="Force fixed-label identity even if the anchor/review payload says permutation-invariant.",
    )
    parser.add_argument("--no-overlay", action="store_true", help="Skip overlay video rendering.")
    parser.add_argument(
        "--debug", action="store_true", help="Save stage-level BehaveAgent debug arrays and reports."
    )
    parser.add_argument(
        "--debug-crops",
        action="store_true",
        help="Save annotated crop images for crop-pose training/inference/fallback.",
    )
    parser.add_argument("--debug-crop-limit", type=int, default=None, help="Max debug crop images per stage.")
    parser.add_argument(
        "--debug-crop-every",
        type=int,
        default=None,
        help="Save inference/fallback debug crops every N frames.",
    )
    parser.add_argument(
        "--debug-crop-frames",
        default=None,
        help="Comma-separated frame indices for inference/fallback debug crops.",
    )
    parser.add_argument(
        "--debug-detector-heatmaps",
        action="store_true",
        help="Save detector center heatmap overlays with predicted bboxes.",
    )
    parser.add_argument(
        "--debug-detector-heatmap-limit", type=int, default=None, help="Max detector heatmap/bbox images."
    )
    parser.add_argument(
        "--debug-detector-heatmap-every",
        type=int,
        default=None,
        help="Save detector heatmap/bbox images every N frames.",
    )
    parser.add_argument(
        "--debug-detector-heatmap-frames",
        default=None,
        help="Comma-separated frame indices for detector heatmap/bbox images.",
    )
    parser.add_argument("--input-size", type=int, default=None, help="Override BEHAVEAGENT_POSE_INPUT_SIZE.")
    parser.add_argument(
        "--heatmap-size", type=int, default=None, help="Override BEHAVEAGENT_POSE_HEATMAP_SIZE."
    )
    parser.add_argument("--crop-size", type=int, default=None, help="Override BEHAVEAGENT_POSE_CROP_SIZE.")
    parser.add_argument(
        "--crop-heatmap-size", type=int, default=None, help="Override BEHAVEAGENT_POSE_CROP_HEATMAP_SIZE."
    )
    parser.add_argument(
        "--no-infer-crop-match",
        action="store_true",
        help="Disable inference crop-side matching to the training crop scale.",
    )
    parser.add_argument(
        "--infer-crop-match-percentile",
        type=float,
        default=None,
        help="Training crop-side percentile used as the inference crop target.",
    )
    parser.add_argument(
        "--infer-crop-match-margin",
        type=float,
        default=None,
        help="Allowed fractional margin above the matched training crop side.",
    )
    parser.add_argument(
        "--holdout-every",
        type=int,
        default=0,
        help="Hold out every Nth anchor frame from training, but keep it for evaluation reports.",
    )
    parser.add_argument(
        "--detector-only",
        action="store_true",
        help="Train/run only the detector stage for bbox/linking diagnostics.",
    )
    return parser.parse_args(argv)


def _apply_pose_options(args: argparse.Namespace) -> None:
    """Override only the environment settings specified on the command line."""
    for name in ("debug", "debug_crops", "debug_detector_heatmaps"):
        if getattr(args, name):
            os.environ[f"BEHAVEAGENT_POSE_{name.upper()}"] = "1"
    for name in (
        "debug_crop_limit",
        "debug_crop_every",
        "debug_crop_frames",
        "debug_detector_heatmap_limit",
        "debug_detector_heatmap_every",
        "debug_detector_heatmap_frames",
        "input_size",
        "heatmap_size",
        "crop_size",
        "crop_heatmap_size",
        "infer_crop_match_percentile",
        "infer_crop_match_margin",
    ):
        value = getattr(args, name)
        if value is not None:
            os.environ[f"BEHAVEAGENT_POSE_{name.upper()}"] = str(value)
    if args.no_infer_crop_match:
        os.environ["BEHAVEAGENT_POSE_INFER_CROP_MATCH_TRAIN_SCALE"] = "0"


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if bool(args.anchors) == bool(args.review_bundle):
        print("[error] provide exactly one of --anchors or --review-bundle", file=sys.stderr)
        return 2

    _apply_pose_options(args)
    source_path = args.review_bundle or args.anchors
    if args.review_bundle:
        payload = _load_review_bundle(args.review_bundle)
    else:
        payload = _load_anchors_json(str(args.anchors))
    video_path = args.video or payload["video_path"]
    if not os.path.isfile(video_path):
        print(f"[error] video not found: {video_path}", file=sys.stderr)
        return 2

    label_order = list(payload["label_order"])
    color_map = payload.get("color_map") or {}

    total_frames, w, h, fps = _video_total_frames(video_path)
    print(f"[info] video {video_path}: {total_frames} frames @ {fps:.2f} fps, {w}x{h}")

    n_instances = int(payload.get("n_instances", args.n_instances))
    instance_size = int(payload.get("instance_size", args.instance_size))
    permutation_invariant = bool(payload.get("permutation_invariant", False))
    if args.fixed_identity:
        permutation_invariant = False
    elif args.permutation_invariant:
        permutation_invariant = True

    eval_anchor_arr, boxes, anchor_frames = _load_annotations(
        payload, total_frames, n_instances, review_bundle=bool(args.review_bundle)
    )
    print(
        f"[info] {len(anchor_frames)} anchor frames, {len(label_order)} labels: {label_order}; "
        f"permutation_invariant={permutation_invariant}, n_instances={int(n_instances)}, "
        f"instance_size={int(instance_size)}"
    )

    train_anchor_arr, object_boxes_array, heldout_anchor_frames = _training_split(
        eval_anchor_arr, boxes, anchor_frames, args.holdout_every
    )

    base_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.abspath(str(source_path))),
        "behaveagent_test_" + time.strftime("%Y%m%d_%H%M%S"),
    )
    os.makedirs(base_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(source_path))[0]
    artifact_prefix = _filename_component(str(payload.get("artifact_prefix") or stem), 154)

    tracker = BehaveAgentPoseTracker()
    print(
        f"[info] device={tracker.device}, backbone={tracker.backbone_name}, "
        f"detector_backbone={tracker.detector_backbone_name}, crop_backbone={tracker.crop_backbone_name}, "
        f"epochs={tracker.epochs}, crop_epochs={tracker.crop_epochs}"
    )
    print(
        f"[info] thresholds: min_conf={tracker.min_confidence}, "
        f"center_min_conf={tracker.center_min_confidence}, "
        f"keypoint_min_conf={tracker.keypoint_min_confidence}"
    )

    t0 = time.time()
    result = tracker.track(
        video_path=video_path,
        anchor_coords_array=train_anchor_arr,
        label_order=label_order,
        output_dir=base_dir,
        artifact_prefix=artifact_prefix,
        fps=fps if fps > 0 else 30.0,
        permutation_invariant=bool(permutation_invariant),
        n_instances=int(n_instances),
        instance_size=int(instance_size),
        object_boxes_array=object_boxes_array,
        detector_only=bool(args.detector_only),
    )
    elapsed = time.time() - t0
    print(f"[info] track() finished in {elapsed:.1f}s, success={result.success}")
    if not result.success:
        print(f"[error] {result.diagnostics.get('message')}", file=sys.stderr)
        return 3

    coords = result.coordinates
    display_label_order = result.diagnostics.get("output_label_order")
    if isinstance(display_label_order, list) and len(display_label_order) == len(label_order):
        display_label_order = [str(label) for label in display_label_order]
    else:
        display_label_order = list(label_order)
    coords_path = os.path.join(base_dir, artifact_prefix + "_behaveagent_pose_coordinates.npy")
    anchors_path = os.path.join(base_dir, artifact_prefix + "_behaveagent_pose_anchors.npy")
    eval_anchors_path = os.path.join(base_dir, artifact_prefix + "_behaveagent_pose_eval_anchors.npy")
    atomic_save_array(coords_path, coords.astype(np.float32))
    atomic_save_array(anchors_path, train_anchor_arr.astype(np.float32))
    atomic_save_array(eval_anchors_path, eval_anchor_arr.astype(np.float32))
    print(f"[info] coordinates saved: {coords_path}")
    print(f"[info] training anchors saved: {anchors_path}")
    print(f"[info] eval anchors saved: {eval_anchors_path}")
    if display_label_order != label_order:
        print(f"[info] display/export labels: {display_label_order}")

    valid_mask = np.isfinite(coords.reshape(total_frames, len(display_label_order), 2)).all(axis=2)
    coverage = valid_mask.mean(axis=0)
    for label, c in zip(display_label_order, coverage):
        print(f"  {label:>20s}: {c * 100:5.1f}% frames have a prediction")
    _print_anchor_error_report(coords, train_anchor_arr, label_order, title="train anchor report")
    if heldout_anchor_frames:
        _print_anchor_error_report(
            coords,
            eval_anchor_arr,
            label_order,
            title="held-out anchor report",
            frame_indices=heldout_anchor_frames,
        )
    else:
        _print_anchor_error_report(coords, eval_anchor_arr, label_order, title="eval anchor report")
    if result.diagnostics.get("debug_path"):
        print(f"[info] debug arrays saved: {result.diagnostics['debug_path']}")
    print(f"[info] artifacts: {base_dir}")

    if not args.no_overlay:
        out_path = args.out or os.path.join(base_dir, artifact_prefix + "_preview.mp4")
        print(f"[info] rendering overlay → {out_path}")
        _render_overlay(
            video_path=video_path,
            coords=coords,
            label_order=display_label_order,
            color_map=color_map,
            out_path=out_path,
            fps_fallback=fps,
            anchor_frames=anchor_frames,
        )
        print(f"[info] overlay written: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
