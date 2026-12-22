"""Train and register one shared model from saved, user-reviewed anchors.

For a single subject, use the newest cumulative reviewed anchors for
each video or the initial reviewed file if there was no refinement. The
tracking library indexes the resulting detector and crop-pose bundle.

Audit the selected inputs before training with
    ./behaveai/bin/python -m tools.train_reviewed_anchor_model --experiment-root conversation_histories/demo --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from core.file_store import atomic_save_array, atomic_write_json
from core.video_io import video_capture
from tools.interactive.behaveagent_pose import BehaveAgentPoseTracker
from tools.interactive.tracking_model_library import (
    find_compatible_model_cards,
    register_tracking_model_bundle,
    update_model_card,
)


@dataclass(frozen=True)
class ReviewedTrainingSet:
    video_path: Path
    anchor_path: Path
    initial_anchor_path: Path
    object_boxes_path: Path | None
    object_masks_path: Path | None
    label_order: tuple[str, ...]
    anchor_frame_indices: tuple[int, ...]
    hard_frame_indices: tuple[int, ...]
    total_frames: int
    fps: float

    def backend_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "video_path": str(self.video_path),
            "anchor_coords_array": np.load(self.anchor_path).astype(np.float32),
            "label_order": list(self.label_order),
            "n_instances": 1,
            "instance_size": len(self.label_order),
            "hard_frame_indices": list(self.hard_frame_indices),
        }
        if self.object_boxes_path is not None:
            payload["object_boxes_array"] = np.load(self.object_boxes_path).astype(np.float32)
        return payload


def _canonical_layout(tracking_objects: list[dict]) -> tuple[list[str], int, int]:
    labels: list[str] = []
    keypoint_counts: list[int] = []
    for obj in tracking_objects:
        object_name = str(obj.get("name") or "").strip()
        keypoints = [
            str(kp.get("name") or "").strip()
            for kp in (obj.get("keypoints") or [])
            if isinstance(kp, dict) and str(kp.get("name") or "").strip()
        ]
        if not object_name or not keypoints:
            raise ValueError("Each tracking object needs a name and at least one named keypoint.")
        labels.extend(f"{object_name}_{keypoint}" for keypoint in keypoints)
        keypoint_counts.append(len(keypoints))
    if not labels:
        raise ValueError("No tracking schema was found in the saved review bundles.")
    if len(set(keypoint_counts)) != 1:
        raise ValueError("BehaveAgent shared training requires equal keypoint counts per object.")
    return labels, len(tracking_objects), keypoint_counts[0]


def _newest_reviewed_anchor(video_dir: Path) -> tuple[Path, Path]:
    initial = sorted(video_dir.glob("*_reviewed_sparse_anchors.npy"))
    if len(initial) != 1:
        raise ValueError(f"Expected one reviewed initial anchor file in {video_dir}, found {len(initial)}.")
    cumulative = list(video_dir.glob("*_iterative_merged_*_round*_anchors.npy"))
    if not cumulative:
        return initial[0], initial[0]
    latest = max(cumulative, key=lambda path: (path.stat().st_mtime_ns, path.name))
    return initial[0], latest


def _video_metadata(video_path: Path) -> tuple[int, float]:
    with video_capture(str(video_path)) as cap:
        if not cap.isOpened():
            raise ValueError(f"Could not open source video: {video_path}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if total_frames <= 0:
        raise ValueError(f"Could not read the frame count for: {video_path}")
    return total_frames, fps if fps > 0 else 30.0


def _existing_bundle_path(bundle: dict, key: str) -> Path | None:
    raw = bundle.get(key)
    if not raw:
        return None
    candidate = Path(str(raw)).expanduser().resolve()
    return candidate if candidate.is_file() else None


def discover_reviewed_training_sets(
    experiment_root: str | Path,
) -> tuple[list[ReviewedTrainingSet], list[dict]]:
    """Discover cumulative reviewed anchors and their canonical semantic schema."""
    experiment_root = Path(experiment_root).expanduser().resolve()
    coordinates_root = experiment_root / "long_term_memory" / "coordinates"
    if not coordinates_root.is_dir():
        raise ValueError(f"Tracking coordinates directory not found: {coordinates_root}")

    bundles: list[tuple[Path, dict]] = []
    for bundle_path in sorted(coordinates_root.glob("*/*_anchor_review.json")):
        try:
            payload = json.loads(bundle_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Could not read review bundle {bundle_path}: {exc}") from exc
        if isinstance(payload, dict) and payload.get("tracking_objects") and payload.get("video_path"):
            bundles.append((bundle_path, payload))
    if not bundles:
        raise ValueError(f"No saved anchor-review bundles found under: {coordinates_root}")

    tracking_objects = bundles[0][1]["tracking_objects"]
    canonical_labels, object_count, keypoints_per_object = _canonical_layout(tracking_objects)
    if object_count != 1:
        raise ValueError("Reviewed shared training requires one tracking object per video.")

    training_sets: list[ReviewedTrainingSet] = []
    for bundle_path, bundle in bundles:
        bundle_labels, bundle_objects, bundle_keypoints = _canonical_layout(bundle["tracking_objects"])
        if (
            bundle_labels != canonical_labels
            or bundle_objects != object_count
            or bundle_keypoints != keypoints_per_object
        ):
            raise ValueError(f"Inconsistent tracking schema in {bundle_path}")

        video_path = Path(str(bundle["video_path"])).expanduser().resolve()
        if not video_path.is_file():
            raise ValueError(f"Saved source video is missing: {video_path}")
        initial_path, anchor_path = _newest_reviewed_anchor(bundle_path.parent)
        initial = np.load(initial_path).astype(np.float32)
        anchors = np.load(anchor_path).astype(np.float32)
        expected_cols = len(canonical_labels) * 2
        if initial.ndim != 2 or anchors.ndim != 2 or initial.shape != anchors.shape:
            raise ValueError(
                f"Initial/final reviewed anchor shape mismatch for {video_path.name}: "
                f"{initial.shape} versus {anchors.shape}"
            )
        if anchors.shape[1] != expected_cols:
            raise ValueError(
                f"Reviewed anchors for {video_path.name} have {anchors.shape[1]} columns; "
                f"the canonical schema requires {expected_cols}."
            )

        initial_valid = np.isfinite(initial.reshape(initial.shape[0], -1, 2)).all(axis=2)
        anchor_valid = np.isfinite(anchors.reshape(anchors.shape[0], -1, 2)).all(axis=2)
        if np.any(initial_valid & ~anchor_valid):
            raise ValueError(f"Newest cumulative anchors dropped an initial reviewed point: {anchor_path}")
        initial_frames = set(np.flatnonzero(initial_valid.any(axis=1)).tolist())
        anchor_frames = set(np.flatnonzero(anchor_valid.any(axis=1)).tolist())
        if not anchor_frames:
            raise ValueError(f"No reviewed points found in: {anchor_path}")

        total_frames, fps = _video_metadata(video_path)
        if anchors.shape[0] != total_frames:
            raise ValueError(
                f"Anchor/video frame mismatch for {video_path.name}: "
                f"anchors={anchors.shape[0]}, video={total_frames}"
            )

        training_sets.append(
            ReviewedTrainingSet(
                video_path=video_path,
                anchor_path=anchor_path.resolve(),
                initial_anchor_path=initial_path.resolve(),
                object_boxes_path=_existing_bundle_path(bundle, "object_boxes_path"),
                object_masks_path=_existing_bundle_path(bundle, "object_masks_path"),
                label_order=tuple(canonical_labels),
                anchor_frame_indices=tuple(sorted(anchor_frames)),
                hard_frame_indices=tuple(sorted(anchor_frames - initial_frames)),
                total_frames=total_frames,
                fps=fps,
            )
        )
    return training_sets, tracking_objects


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "reviewed_shared"


def _audit_payload(
    experiment_root: Path,
    training_sets: list[ReviewedTrainingSet],
    tracking_objects: list[dict],
) -> dict[str, Any]:
    return {
        "version": 1,
        "experiment_root": str(experiment_root),
        "selection_policy": (
            "Newest cumulative user-reviewed iterative_merged anchors per video; "
            "fallback to reviewed_sparse anchors; raw proposals excluded."
        ),
        "tracking_objects": tracking_objects,
        "label_order": list(training_sets[0].label_order),
        "video_count": len(training_sets),
        "reviewed_anchor_frames": sum(len(item.anchor_frame_indices) for item in training_sets),
        "reviewed_refinement_frames": sum(len(item.hard_frame_indices) for item in training_sets),
        "videos": [
            {
                "video_path": str(item.video_path),
                "anchor_path": str(item.anchor_path),
                "initial_anchor_path": str(item.initial_anchor_path),
                "anchor_frames": len(item.anchor_frame_indices),
                "refinement_frames": len(item.hard_frame_indices),
                "refinement_frame_indices": list(item.hard_frame_indices),
            }
            for item in training_sets
        ],
    }


def train_and_register(args: argparse.Namespace) -> dict[str, Any]:
    experiment_root = Path(args.experiment_root).expanduser().resolve()
    training_sets, tracking_objects = discover_reviewed_training_sets(experiment_root)
    audit = _audit_payload(experiment_root, training_sets, tracking_objects)
    print(json.dumps(audit, indent=2))
    if args.dry_run:
        return {"dry_run": True, "audit": audit}

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Reviewed shared training requires a CUDA GPU. Check the PyTorch installation and driver."
        )

    source = training_sets[0]
    subject = _safe_name(str(tracking_objects[0]["name"]))
    run_name = f"reviewed_shared_{subject}_{len(source.label_order)}kp"
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else experiment_root / "long_term_memory" / "model_training" / run_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        output_dir / "reviewed_anchor_training_manifest.json", audit, sort_keys=True, newline=False
    )

    tracker = BehaveAgentPoseTracker()
    if not str(tracker.device).startswith("cuda"):
        raise RuntimeError(f"BehaveAgent selected {tracker.device}, expected a CUDA device.")

    backend_sets = [item.backend_payload() for item in training_sets]
    artifact_prefix = _safe_name(f"{experiment_root.name}_{run_name}")
    result = tracker.track(
        video_path=str(source.video_path),
        anchor_coords_array=backend_sets[0]["anchor_coords_array"],
        label_order=list(source.label_order),
        output_dir=str(output_dir),
        artifact_prefix=artifact_prefix,
        fps=source.fps,
        n_instances=1,
        instance_size=len(source.label_order),
        object_boxes_array=backend_sets[0].get("object_boxes_array"),
        object_masks_path=str(source.object_masks_path) if source.object_masks_path else None,
        hard_frame_indices=list(source.hard_frame_indices),
        inference_stride=max(1, int(args.inference_stride)),
        shared_training_sets=backend_sets,
    )
    if not result.success:
        raise RuntimeError(result.diagnostics.get("message") or "BehaveAgent training failed.")

    probe_coordinates_path = output_dir / f"{artifact_prefix}_probe_coordinates.npy"
    atomic_save_array(probe_coordinates_path, result.coordinates.astype(np.float32))
    results_by_video: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(training_sets):
        video_result: dict[str, Any] = {
            "video_path": str(item.video_path),
            "labels": list(item.label_order),
            "total_frames": item.total_frames,
            "fps": item.fps,
            "coordinate_paths": {"anchors": str(item.anchor_path)},
        }
        if index == 0:
            video_result["dense_tracking"] = dict(result.diagnostics)
            video_result["coordinate_paths"]["coordinates"] = str(probe_coordinates_path)
        results_by_video[item.video_path.name] = video_result

    registration_result = {
        "experiment_shared": True,
        "tracking_mode": "experiment_shared_behaveagent_pose",
        "labels": list(source.label_order),
        "results_by_video": results_by_video,
    }
    analysis_data: dict[str, Any] = {
        "experiment_id": experiment_root.name,
        "experiment_root": str(experiment_root),
    }
    if args.model_library:
        analysis_data["model_library_dir"] = str(Path(args.model_library).expanduser().resolve())

    card = register_tracking_model_bundle(
        registration_result,
        tracking_objects,
        analysis_data,
        scope="experiment_shared",
        training_mode="fresh",
    )
    if not card:
        raise RuntimeError("Training succeeded, but the model library did not accept the bundle.")

    reviewed_count = int(audit["reviewed_anchor_frames"])
    refinement_count = int(audit["reviewed_refinement_frames"])
    card = update_model_card(
        card["id"],
        {
            "reuse_notes": (
                f"Training used {reviewed_count} reviewed frames across {len(training_sets)} "
                f"{'video' if len(training_sets) == 1 else 'videos'}, including "
                f"{refinement_count} refinement frames. "
                "Training excluded unreviewed proposals. Check a preview before reuse."
            ),
        },
        analysis_data,
    )
    if not card:
        raise RuntimeError("The registered model card could not be updated.")

    matches = find_compatible_model_cards(tracking_objects, analysis_data, max_results=10)
    match = next((item for item in matches if item.get("id") == card.get("id")), None)
    if match is None:
        raise RuntimeError("The registered model was not discoverable for its own tracking schema.")

    summary = {
        "success": True,
        "device": str(tracker.device),
        "output_dir": str(output_dir),
        "model_id": card.get("id"),
        "model_card_path": card.get("card_path") or str(Path(card["bundle_dir"]) / "model_card.json"),
        "bundle_dir": card.get("bundle_dir"),
        "match_score": match.get("match_score"),
        "match_reasons": match.get("match_reasons"),
        "audit": audit,
    }
    atomic_write_json(output_dir / "registered_model_result.json", summary, sort_keys=True, newline=False)
    print(json.dumps(summary, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--model-library", default=None)
    parser.add_argument(
        "--inference-stride",
        type=int,
        default=1000,
        help="Sparse probe inference interval after training; model training still uses every reviewed anchor.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Audit selected reviewed anchors without training."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    train_and_register(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
