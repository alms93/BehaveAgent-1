"""Write sparse anchor artifacts and prepare single-video training groups."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from core.file_store import atomic_save_array
from core.tracking_progress import tracking_diagnostic
from core.tracking_schema import (
    attach_tracking_group_completion,
    build_tracking_group_completion,
    common_tracking_object_unordered_keypoint_groups,
    split_into_training_groups,
    training_group_ranges,
)
from tools.interactive.grounding_tool import GroundingTracking
from tools.interactive.model_reuse import _apply_finetune_warm_start_to_phase
from tools.interactive.saved_anchors import (
    _build_anchor_review_request,
    _persist_grounded_anchors,
    _save_sparse_object_masks_sidecar,
)


@dataclass(frozen=True)
class SparseAnchorBatch:
    """Video metadata shared by the combined review and each training group."""

    tracker: GroundingTracking
    analysis_data: dict
    video_path: str
    every_n: int
    fps: float
    total_frames: int
    sampled_indices: list[int]
    frame_shape: tuple[int, int]
    iterative_refinement: dict | None

    def write_phase(
        self, anchors: list[dict], unordered_groups: list, *, group_index: int | None = None
    ) -> dict:
        """Write arrays in label order and describe the artifacts for review or training."""
        labels = [label for item in anchors for label in item["label_order"]]
        features = [(label, label) for label in labels]
        output = self.tracker._resolve_video_output_context(self.video_path, features)
        prefix = os.path.join(output["video_dir"], output["artifact_prefix"])
        coords_path = f"{prefix}_sparse_anchors.npy"
        boxes_path = f"{prefix}_object_boxes.npy"
        coords = np.concatenate([item["anchor_coords"] for item in anchors], axis=1).astype(
            np.float32, copy=False
        )
        boxes = np.stack([item["object_boxes"] for item in anchors], axis=1).astype(np.float32, copy=False)
        atomic_save_array(coords_path, coords)
        atomic_save_array(boxes_path, boxes)
        masks_path = _save_sparse_object_masks_sidecar(
            f"{prefix}_object_masks.h5d",
            [item.get("object_masks_by_frame", {}) for item in anchors],
            total_frames=self.total_frames,
            frame_shape=self.frame_shape,
        )
        tracker = self.tracker
        phase = {
            "video_path": self.video_path,
            "feature_tuples": features,
            "prompt": "",
            "every_n": self.every_n,
            "fps": self.fps,
            "total_frames": self.total_frames,
            "sampled_frame_indices": list(self.sampled_indices),
            "tracking_mode": "sparse_segmented_grounding",
            "grounding_backend": tracker.grounding_backend,
            "label_order": labels,
            "all_labels": sorted(set(labels)),
            "color_map": tracker.get_label_color_map(labels),
            "anchor_coords": coords,
            "anchor_coords_path": coords_path,
            "tracking_backend": "behaveagent_pose",
            "use_superresolution_for_grounding": getattr(tracker, "use_superresolution_for_grounding", False),
            "grounding_superresolution_scale": getattr(tracker, "grounding_superresolution_scale", 4),
            "paintpoint_use_direct_bbox_localization": getattr(
                tracker, "paintpoint_use_direct_bbox_localization", True
            ),
            "paintpoint_use_manual_examples": getattr(tracker, "paintpoint_use_manual_examples", False),
            "paintpoint_manual_example_count": getattr(tracker, "paintpoint_manual_example_count", 1),
            "unordered_keypoint_groups": list(unordered_groups or []),
            **output,
            "object_boxes_array": boxes,
            "object_boxes_path": boxes_path,
        }
        if masks_path:
            phase["object_masks_path"] = masks_path
        if self.iterative_refinement:
            phase["iterative_refinement_state"] = dict(self.iterative_refinement)
            phase["behaveagent_detector_only"] = True
        _apply_finetune_warm_start_to_phase(phase, self.analysis_data, group_index=group_index)
        return phase

    def request_review(self, phase: dict, count: int) -> dict:
        """Present one review bundle even when training needs several models."""
        phase["review_bundle_path"] = self.tracker._write_anchor_review_bundle(phase)
        phase["needs_anchor_review"] = True
        n_labels = len(phase["label_order"])
        entry = {
            "display_name": os.path.basename(self.video_path),
            "review_bundle_path": phase["review_bundle_path"],
            "video_path": self.video_path,
            "label_order": phase["label_order"],
            "sampled_frame_indices": list(self.sampled_indices),
            "anchor_coords_path": phase["anchor_coords_path"],
            "object_boxes_path": phase["object_boxes_path"],
            "object_masks_path": phase.get("object_masks_path"),
            "n_instances": count,
            "instance_size": n_labels // count if n_labels % count == 0 else 0,
            "color_map": phase["color_map"],
            "tracking_objects": phase["tracking_objects"],
        }
        if count > 1:
            entry["per_object_label_ranges"] = phase["per_object_label_ranges"]
            entry["training_groups"] = phase["training_groups"]
        return _build_anchor_review_request(
            mode="single_video_tracking" if count == 1 else "sparse_multi_object",
            entries=[entry],
            raw_video_path=self.video_path,
            tracking_objects=phase["tracking_objects"],
        )

    def training_job(self, index: int, group: dict, by_name: dict[str, dict]) -> dict:
        instances = group["instances"]
        names = [obj["name"] for obj in instances]
        anchors = [by_name[name] for name in names]
        phase = self.write_phase(
            anchors, common_tracking_object_unordered_keypoint_groups(instances), group_index=index
        )
        counts = [len(item["label_order"]) for item in anchors]
        count = int(group["n_instances"])
        same_size = len(set(counts)) == 1
        invariant = bool(group["permutation_invariant"])
        if invariant and not same_size:
            tracking_diagnostic(
                f"[sparse seg] WARNING: permutation-invariant group {names} "
                f"has differing keypoint counts {counts}; falling back to fixed-channel training."
            )
            invariant = False
        keep_boundaries = invariant or (
            getattr(self.tracker, "dense_tracking_backend", "") == "behaveagent_pose"
            and count > 1
            and same_size
        )
        phase["permutation_invariant"] = invariant
        phase["n_instances"] = count if keep_boundaries else 1
        phase["instance_size"] = counts[0] if keep_boundaries else 1
        return _anchor_job(index, "permutation-invariant" if invariant else "fixed-channel", names, phase)


def _anchor_job(index: int, mode: str, names: list[str], phase: dict) -> dict:
    return {
        "index": index,
        "mode_label": mode,
        "instance_names": names,
        "label_count": len(phase["label_order"]),
        "anchor_path": phase["anchor_coords_path"],
        "phase": phase,
    }


def prepared_anchor_result(phase: dict, jobs: list[dict]) -> dict:
    return {
        "prepared_anchor_only": True,
        "video_path": phase["video_path"],
        "anchor_phase": phase,
        "group_jobs": jobs,
        "sampled_frame_indices": list(phase["sampled_frame_indices"]),
    }


def prepare_sparse_tracking(
    batch: SparseAnchorBatch,
    tracking_objects: list[dict],
    by_name: dict[str, dict],
    *,
    save_fingerprint: str | None,
    review: bool,
    prepare_only: bool,
) -> dict:
    """Prepare a merged review and independent jobs for compatible groups of subjects."""
    count = len(by_name)
    tracker = batch.tracker
    if count == 1:
        name, anchors = next(iter(by_name.items()))
        phase = batch.write_phase([anchors], anchors.get("unordered_keypoint_groups"))
    else:
        groups = split_into_training_groups(
            tracking_objects,
            available_names=set(by_name),
            dense_backend=getattr(tracker, "dense_tracking_backend", ""),
        )
        if not groups:
            return {"error": "All per-instance anchors empty after grounding."}
        _, object_ranges, group_ranges = training_group_ranges(
            groups, {key: value["label_order"] for key, value in by_name.items()}
        )
        ordered = [by_name[obj["name"]] for group in groups for obj in group["instances"]]
        phase = batch.write_phase(ordered, common_tracking_object_unordered_keypoint_groups(tracking_objects))
        phase["training_groups"] = group_ranges
        phase["per_object_label_ranges"] = object_ranges
        if len(group_ranges) == 1:
            for field in ("permutation_invariant", "n_instances", "instance_size"):
                phase[field] = group_ranges[0][field]

    phase["tracking_objects"] = tracking_objects
    if save_fingerprint:
        _persist_grounded_anchors(
            batch.video_path,
            phase,
            phase["label_order"],
            phase["anchor_coords"],
            phase.get("object_masks_path"),
            tracking_objects,
            save_fingerprint,
        )
    # Shared tracking collects each video's prepared anchors before opening one review.
    if review and not prepare_only:
        return batch.request_review(phase, count)

    if count == 1:
        if prepare_only:
            return prepared_anchor_result(phase, [_anchor_job(0, "single-instance", [name], phase)])
        result = tracker._continue_prepared_tracking(phase)
        if result.get("error"):
            return result
        iterative = tracker.continue_or_request_iterative_refinement(result, output_path=None)
        if iterative is not None:
            return iterative
        return tracker.finalize_prepared_tracking(result, output_path=None)

    tracking_diagnostic(
        f"[sparse seg] {count} instance(s) → {len(groups)} training group(s): "
        + ", ".join(
            ("[perm:" if group["permutation_invariant"] else "[")
            + ",".join(obj["name"] for obj in group["instances"])
            + "]"
            for group in groups
        )
    )
    jobs = [batch.training_job(index, group, by_name) for index, group in enumerate(groups)]
    if prepare_only:
        return prepared_anchor_result(phase, jobs)
    return run_anchor_groups(tracker, batch.video_path, jobs, saved=False)


def run_anchor_groups(tracker: GroundingTracking, video_path: str, jobs: list[dict], *, saved: bool) -> dict:
    """Retain successful groups and attach failures to the final result or refinement request."""
    prepared = []
    failed = {}
    completed = []
    prefix = "saved anchors" if saved else "sparse seg"
    for job in jobs:
        index = int(job["index"])
        phase = dict(job["phase"])
        if saved and len(jobs) > 1:
            tracking_diagnostic(
                f"[saved anchors] Group {index + 1}/{len(jobs)} ({phase['label_order']}) from saved anchors"
            )
        elif not saved:
            tracking_diagnostic(
                f"[sparse seg] Group {index + 1}/{len(jobs)} "
                f"({job['mode_label']}): {job['instance_names']} on {job['label_count']} channel(s)"
            )
        item = tracker._continue_prepared_tracking(phase, reviewed_anchor_path=job["anchor_path"])
        if item.get("error"):
            if saved and len(jobs) == 1:
                return item
            failed[index] = str(item["error"])
            tracking_diagnostic(f"[{prefix}] Group {index + 1} failed: {item['error']}")
            continue
        prepared.append(item)
        completed.append(index)

    completion = build_tracking_group_completion(jobs, completed, failed)
    if not prepared:
        error = (
            "All saved-anchor training groups failed." if saved else "All per-group training attempts failed."
        )
        return attach_tracking_group_completion({"error": error}, completion)

    result = (
        prepared[0] if len(prepared) == 1 else tracker._merge_prepared_tracking_groups(video_path, prepared)
    )
    if result.get("error"):
        return result
    attach_tracking_group_completion(result, completion)
    iterative = tracker.continue_or_request_iterative_refinement(result, output_path=None)
    if iterative is not None:
        if not iterative.get("group_completion"):
            attach_tracking_group_completion(iterative, completion)
        return iterative
    return tracker.finalize_prepared_tracking(result, output_path=None)
