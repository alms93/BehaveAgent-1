"""Train the keypoint network on detector-centered crops."""

from __future__ import annotations

import math
import os

import numpy as np

from tools.interactive.behaveagent_pose.core import (
    DataLoader,
    F,
    _behaveagent_focal_loss,
    _crop_from_points,
    _crop_sigma_divisor,
    _CropPoseDataset,
    _CropPoseModel,
    _dataloader_worker_kwargs,
    _gather_perm,
    _hungarian_match_keypoints,
    _pose_flag,
    _PoseObservation,
    load_compatible_state_dict,
    torch,
)
from tools.interactive.behaveagent_pose.crop_geometry import CropGeometryMixin
from tools.interactive.behaveagent_pose.crop_inference import CropInferenceMixin
from tools.interactive.behaveagent_pose.crop_validation import CropValidationMixin
from tools.interactive.behaveagent_pose.training import TrainingRun


class BehaveAgentCropPoseMixin(CropValidationMixin, CropGeometryMixin, CropInferenceMixin):
    def _record_crop_side_stats(self, dataset: "_CropPoseDataset") -> dict:
        sides = [
            float(
                max(
                    int(sample["crop"][2]) - int(sample["crop"][0]),
                    int(sample["crop"][3]) - int(sample["crop"][1]),
                )
            )
            for sample in dataset.samples
        ]
        if not sides:
            self._crop_side_stats = {}
            return {}
        arr = np.asarray(sides, dtype=np.float32)
        margin = max(0.0, float(self.crop_side_clamp_margin))
        p05 = float(np.percentile(arr, 5))
        p25 = float(np.percentile(arr, 25))
        p50 = float(np.percentile(arr, 50))
        p75 = float(np.percentile(arr, 75))
        p95 = float(np.percentile(arr, 95))
        clamp_min = max(16.0, p05 * (1.0 - margin))
        clamp_max = max(clamp_min, p95 * (1.0 + margin))
        stats = {
            "samples": int(arr.size),
            "min": float(np.min(arr)),
            "p05": p05,
            "p25": p25,
            "p50": p50,
            "p75": p75,
            "p95": p95,
            "max": float(np.max(arr)),
            "clamp_margin": margin,
            "clamp_min": float(clamp_min),
            "clamp_max": float(clamp_max),
        }
        self._crop_side_stats = stats
        self._log(f"crop side stats: p50={p50:.1f}px p95={p95:.1f}px clamp=[{clamp_min:.1f},{clamp_max:.1f}]")
        return stats

    def _clamp_pose_crop_side(self, side: float) -> float:
        stats = getattr(self, "_crop_side_stats", {}) or {}
        if not stats:
            return float(side)
        return float(
            np.clip(float(side), float(stats.get("clamp_min", side)), float(stats.get("clamp_max", side)))
        )

    def _effective_crop_batch_size(self, dataset_len: int) -> tuple[int, dict]:
        dataset_len = max(1, int(dataset_len))
        explicit_crop = os.environ.get("BEHAVEAGENT_POSE_CROP_BATCH_SIZE")
        explicit_global = os.environ.get("BEHAVEAGENT_POSE_BATCH_SIZE")
        try:
            requested = int(
                explicit_crop
                or explicit_global
                or getattr(self, "crop_batch_size", getattr(self, "batch_size", 16))
                or 16
            )
        except (TypeError, ValueError):
            requested = 16
        requested = max(1, requested)
        auto_enabled = _pose_flag("BEHAVEAGENT_POSE_CROP_AUTO_BATCH", default=True)
        explicit = explicit_crop is not None or explicit_global is not None
        auto_target = requested
        if auto_enabled and not explicit and str(getattr(self, "device", "")).startswith("cuda"):
            try:
                auto_target = max(
                    requested, int(os.environ.get("BEHAVEAGENT_POSE_CROP_AUTO_BATCH_MAX", "16"))
                )
            except (TypeError, ValueError):
                auto_target = max(requested, 16)
            requested = min(auto_target, dataset_len)
        batch_size = max(1, min(requested, dataset_len))
        return batch_size, {
            "batch_size": int(batch_size),
            "dataset_len": int(dataset_len),
            "auto_enabled": bool(auto_enabled),
            "explicit": bool(explicit),
            "auto_target": int(auto_target),
        }

    def _clone_pose_observation_with_center(
        self, obs: "_PoseObservation", center: np.ndarray
    ) -> "_PoseObservation":
        return _PoseObservation(
            np.asarray(obs.keypoints, dtype=np.float32).copy(),
            np.asarray(obs.valid, dtype=bool).copy(),
            np.asarray(center, dtype=np.float32).reshape(2),
            center_keypoint_index=getattr(obs, "center_keypoint_index", None),
            object_bbox=(
                None
                if getattr(obs, "object_bbox", None) is None
                else np.asarray(obs.object_bbox, dtype=np.float32).copy()
            ),
            keypoints_labeled=bool(getattr(obs, "keypoints_labeled", True)),
            mask=(None if getattr(obs, "mask", None) is None else np.asarray(obs.mask)),
        )

    def _detector_center_assignments_for_crop_pose(
        self,
        frames_by_idx: dict[int, np.ndarray],
        observations_by_frame: dict[int, list["_PoseObservation"]],
        frame_indices: list[int],
    ) -> tuple[dict[tuple[int, int], np.ndarray], dict]:
        assignments: dict[tuple[int, int], np.ndarray] = {}
        diag = {"frames": 0, "detections": 0, "assigned": 0, "missing": 0}
        if getattr(self, "_model", None) is None:
            diag["reason"] = "detector_unavailable"
            return assignments, diag
        max_objects = max(
            1, max((len(observations_by_frame.get(int(idx), [])) for idx in frame_indices), default=1)
        )
        saved_pose_model = getattr(self, "_pose_model", None)
        self._pose_model = None
        try:
            for frame_idx in [int(v) for v in frame_indices]:
                frame_obs = list(observations_by_frame.get(frame_idx, []))
                frame = frames_by_idx.get(frame_idx)
                if frame is None or not frame_obs:
                    continue
                diag["frames"] += 1
                try:
                    detections = self._predict_frame(frame, max_objects=max_objects, frame_idx=frame_idx)
                except Exception:
                    detections = []
                centers = []
                for det in detections:
                    center = np.asarray(det.get("center"), dtype=np.float32).reshape(-1)[:2]
                    if center.shape == (2,) and np.isfinite(center).all():
                        centers.append(center.astype(np.float32))
                diag["detections"] += int(len(centers))
                if not centers:
                    diag["missing"] += int(len(frame_obs))
                    continue
                pairs: list[tuple[float, int, int]] = []
                for obs_idx, obs in enumerate(frame_obs):
                    gt = np.asarray(obs.center, dtype=np.float32).reshape(-1)[:2]
                    if gt.shape != (2,) or not np.isfinite(gt).all():
                        continue
                    for det_idx, center in enumerate(centers):
                        pairs.append((float(np.linalg.norm(center - gt)), obs_idx, det_idx))
                used_obs: set[int] = set()
                used_det: set[int] = set()
                for _dist, obs_idx, det_idx in sorted(pairs, key=lambda item: item[0]):
                    if obs_idx in used_obs or det_idx in used_det:
                        continue
                    assignments[(frame_idx, obs_idx)] = centers[det_idx]
                    used_obs.add(obs_idx)
                    used_det.add(det_idx)
                diag["assigned"] += int(len(used_obs))
                diag["missing"] += max(0, int(len(frame_obs)) - int(len(used_obs)))
        finally:
            self._pose_model = saved_pose_model
        return assignments, diag

    def _crop_pose_center_policy_observations(
        self,
        frames_by_idx: dict[int, np.ndarray],
        observations_by_frame: dict[int, list["_PoseObservation"]],
        train_frame_indices: list[int],
        validation_frame_indices: list[int],
    ) -> tuple[dict[int, list["_PoseObservation"]], dict[int, list["_PoseObservation"]], dict]:
        all_indices = sorted(
            {int(v) for v in train_frame_indices} | {int(v) for v in validation_frame_indices}
        )
        assignments, assign_diag = self._detector_center_assignments_for_crop_pose(
            frames_by_idx,
            observations_by_frame,
            all_indices,
        )
        train_set = {int(v) for v in train_frame_indices}
        val_set = {int(v) for v in validation_frame_indices}
        detector_fraction = 0.5
        diag = {
            "mode": "fixed_crop_mixed_centers",
            "training_detector_fraction": detector_fraction,
            "validation_center_policy": "detector_with_gt_fallback",
            "assignment": assign_diag,
            "train_detector": 0,
            "train_gt": 0,
            "validation_detector": 0,
            "validation_gt": 0,
        }

        def use_detector_for_training(frame_idx: int, obs_idx: int) -> bool:
            bucket = ((int(frame_idx) * 1103515245 + int(obs_idx) * 12345 + 0x9E3779B9) & 0xFFFFFFFF) / float(
                0x100000000
            )
            return bucket < detector_fraction

        def build(indices: set[int], *, training: bool) -> dict[int, list["_PoseObservation"]]:
            out: dict[int, list[_PoseObservation]] = {}
            for frame_idx in sorted(indices):
                new_obs: list[_PoseObservation] = []
                for obs_idx, obs in enumerate(observations_by_frame.get(frame_idx, [])):
                    gt_center = np.asarray(obs.center, dtype=np.float32).reshape(-1)[:2]
                    det_center = assignments.get((frame_idx, obs_idx))
                    want_detector = use_detector_for_training(frame_idx, obs_idx) if training else True
                    if want_detector and det_center is not None and np.isfinite(det_center).all():
                        center = det_center
                        key = "train_detector" if training else "validation_detector"
                    else:
                        center = gt_center
                        key = "train_gt" if training else "validation_gt"
                    if center.shape == (2,) and np.isfinite(center).all():
                        new_obs.append(self._clone_pose_observation_with_center(obs, center))
                        diag[key] += 1
                if new_obs:
                    out[frame_idx] = new_obs
            return out

        train_obs = build(train_set, training=True)
        validation_obs = build(val_set, training=False)
        return train_obs, validation_obs, diag

    def _match_inference_crop_side_to_training(
        self, side: float, motion_px: float = 0.0
    ) -> tuple[float, dict]:
        stats = getattr(self, "_crop_side_stats", {}) or {}
        raw_side = float(side)
        motion_px = max(0.0, float(motion_px))
        diag = {
            "enabled": bool(getattr(self, "infer_crop_match_train_scale", True)),
            "raw_side": raw_side,
            "matched_side": raw_side,
            "target_side": None,
            "target_percentile": float(getattr(self, "infer_crop_match_percentile", 50.0)),
            "margin": float(getattr(self, "infer_crop_match_margin", 0.08)),
            "motion_px": motion_px,
            "motion_expand": float(getattr(self, "infer_crop_motion_expand", 1.5)),
            "capped": False,
        }
        if not diag["enabled"] or not stats:
            return raw_side, diag

        percentile = float(np.clip(float(getattr(self, "infer_crop_match_percentile", 50.0)), 5.0, 95.0))
        keys = sorted(
            (float(key[1:]), float(value))
            for key, value in stats.items()
            if isinstance(key, str) and key.startswith("p") and key[1:].isdigit()
        )
        if keys:
            xs = np.asarray([item[0] for item in keys], dtype=np.float32)
            ys = np.asarray([item[1] for item in keys], dtype=np.float32)
            target = float(np.interp(percentile, xs, ys))
        else:
            target = float(stats.get("p50", raw_side))
        margin = max(0.0, float(getattr(self, "infer_crop_match_margin", 0.08)))
        motion_expand = max(0.0, float(getattr(self, "infer_crop_motion_expand", 1.5)))
        max_side = max(
            float(stats.get("clamp_min", target)), target * (1.0 + margin) + motion_px * motion_expand
        )
        max_side = min(max_side, float(stats.get("clamp_max", max_side)))
        matched = min(raw_side, max_side)
        diag.update(
            {
                "target_side": target,
                "target_percentile": percentile,
                "max_side": float(max_side),
                "matched_side": float(matched),
                "capped": bool(matched < raw_side - 1e-3),
            }
        )
        return float(matched), diag

    def _anchor_pairwise_geometry_loss(
        self,
        pred_points: "torch.Tensor",
        target_points: "torch.Tensor",
        valid_mask: "torch.Tensor",
    ) -> "torch.Tensor":
        if torch is None or float(getattr(self, "anchor_pairwise_loss_weight", 0.0)) <= 0:
            return pred_points.sum() * 0.0
        if pred_points.ndim != 3 or target_points.ndim != 3 or pred_points.shape != target_points.shape:
            return pred_points.sum() * 0.0
        k = int(pred_points.shape[1])
        if k < 2:
            return pred_points.sum() * 0.0
        pair_losses = []
        for i in range(k - 1):
            for j in range(i + 1, k):
                ok = (valid_mask[:, i] > 0.5) & (valid_mask[:, j] > 0.5)
                if not bool(ok.any()):
                    continue
                pred_d = torch.linalg.norm(pred_points[:, i] - pred_points[:, j], dim=-1)
                target_d = torch.linalg.norm(target_points[:, i] - target_points[:, j], dim=-1)
                pair_losses.append(F.smooth_l1_loss(pred_d[ok], target_d[ok], reduction="none"))
        if not pair_losses:
            return pred_points.sum() * 0.0
        return torch.cat(pair_losses).mean()

    def _anchor_bone_vector_loss(
        self,
        pred_points: "torch.Tensor",
        target_points: "torch.Tensor",
        valid_mask: "torch.Tensor",
    ) -> "torch.Tensor":
        """Match relative landmark positions, normalized over observed edge weights."""
        if torch is None or float(getattr(self, "anchor_bone_loss_weight", 0.0)) <= 0:
            return pred_points.sum() * 0.0
        bones = getattr(self, "_crop_skeleton_bones", None)
        if not bones or pred_points.ndim != 3 or pred_points.shape != target_points.shape:
            return pred_points.sum() * 0.0
        losses = []
        total_weight = 0.0
        for (i, j), weight in zip(bones, self._crop_skeleton_weights):
            ok = (valid_mask[:, i] > 0.5) & (valid_mask[:, j] > 0.5)
            if not bool(ok.any()):
                continue
            pred_vec = pred_points[:, i] - pred_points[:, j]
            target_vec = target_points[:, i] - target_points[:, j]
            error = F.smooth_l1_loss(pred_vec[ok], target_vec[ok], reduction="none").sum(dim=-1)
            losses.append(error * weight)
            total_weight += weight * len(error)
        if not losses:
            return pred_points.sum() * 0.0
        return torch.cat(losses).sum() / total_weight

    def _autotune_crop_sigma(
        self,
        frames_by_idx: dict[int, np.ndarray],
        observations_by_frame: dict[int, list[_PoseObservation]],
        frame_indices: list[int],
        min_crop_side: float,
    ) -> dict:
        if self.crop_sigma_manual:
            return {
                "enabled": False,
                "reason": "manual_crop_sigma",
                "sigma": float(self.crop_sigma),
            }
        if not self.crop_sigma_autotune:
            return {
                "enabled": False,
                "reason": "disabled",
                "sigma": float(self.crop_sigma),
            }

        base = float(self.crop_heatmap_size) / _crop_sigma_divisor()
        min_sigma = float(
            os.environ.get(
                "BEHAVEAGENT_POSE_CROP_SIGMA_MIN",
                str(max(2.0, float(self.crop_heatmap_size) / 64.0)),
            )
        )
        max_sigma = float(
            os.environ.get(
                "BEHAVEAGENT_POSE_CROP_SIGMA_MAX",
                str(max(min_sigma, float(self.crop_heatmap_size) / 16.0)),
            )
        )
        nearest_frac = float(os.environ.get("BEHAVEAGENT_POSE_CROP_SIGMA_NEAREST_FRAC", "0.30"))
        nearest_distances: list[float] = []
        crop_sides: list[float] = []

        for frame_idx in frame_indices:
            frame = frames_by_idx.get(int(frame_idx))
            if frame is None:
                continue
            frame_h, frame_w = frame.shape[:2]
            for obs in observations_by_frame.get(int(frame_idx), []):
                crop = _crop_from_points(
                    obs.keypoints,
                    obs.valid,
                    frame_h,
                    frame_w,
                    min_crop_side,
                    pad_frac=self.crop_pad_frac,
                    center_xy=obs.center,
                )
                if crop is None:
                    continue
                x1, y1, x2, y2 = crop
                crop_w = max(float(x2 - x1), 1.0)
                crop_h = max(float(y2 - y1), 1.0)
                pts = obs.keypoints.astype(np.float32, copy=False)
                valid = obs.valid.astype(bool, copy=False)
                local = np.full((pts.shape[0], 2), np.nan, dtype=np.float32)
                local[valid, 0] = (pts[valid, 0] - float(x1)) * float(self.crop_heatmap_size) / crop_w
                local[valid, 1] = (pts[valid, 1] - float(y1)) * float(self.crop_heatmap_size) / crop_h
                in_crop = (
                    valid
                    & (local[:, 0] >= 0)
                    & (local[:, 1] >= 0)
                    & (local[:, 0] < self.crop_heatmap_size)
                    & (local[:, 1] < self.crop_heatmap_size)
                )
                local_valid = local[in_crop]
                crop_sides.append(max(crop_w, crop_h))
                if local_valid.shape[0] < 2:
                    continue
                diff = local_valid[:, None, :] - local_valid[None, :, :]
                dists = np.sqrt(np.sum(diff * diff, axis=-1))
                tri = dists[np.triu_indices(local_valid.shape[0], k=1)]
                tri = tri[np.isfinite(tri) & (tri > 0)]
                if tri.size:
                    nearest_distances.append(float(np.min(tri)))

        spacing_cap = max_sigma
        nearest_p10 = None
        nearest_median = None
        if nearest_distances:
            dist_arr = np.asarray(nearest_distances, dtype=np.float32)
            nearest_p10 = float(np.percentile(dist_arr, 10))
            nearest_median = float(np.median(dist_arr))
            spacing_cap = max(min_sigma, nearest_p10 * max(0.05, float(nearest_frac)))

        tuned = min(base, spacing_cap, max_sigma)
        tuned = max(min_sigma, float(tuned))
        self.crop_sigma = float(tuned)
        self.sigma = float(tuned)
        diag = {
            "enabled": True,
            "sigma": float(self.crop_sigma),
            "base_sigma": float(base),
            "min_sigma": float(min_sigma),
            "max_sigma": float(max_sigma),
            "nearest_frac": float(nearest_frac),
            "nearest_pair_distance_p10_heatmap_px": nearest_p10,
            "nearest_pair_distance_median_heatmap_px": nearest_median,
            "samples": int(len(crop_sides)),
            "spacing_limited": bool(nearest_p10 is not None and spacing_cap < base),
            "crop_side_median_px": float(np.median(np.asarray(crop_sides, dtype=np.float32)))
            if crop_sides
            else None,
        }
        self._sigma_diag["crop"] = {
            "value": float(self.crop_sigma),
            "source": "autotune",
            "autotune_enabled": True,
            "manual": False,
            "autotune": diag,
        }
        return diag

    def _crop_pose_compute_loss(
        self,
        model,
        images,
        target_heatmaps,
        target_points,
        target_valid,
    ):
        """Per-batch crop-pose loss (heatmap focal + point + visibility + pairwise +
        bone, with permutation matching). Shared by production training and the
        k-fold validation so both optimise the identical objective. Call inside an
        autocast context."""
        logits, visibility_logits = model(images)
        pred_points = model.logits_to_points_soft(logits, self.crop_size)
        if self.keypoint_order_fixed:
            if getattr(self, "_unordered_keypoint_groups", []):
                perm = self._partial_unordered_keypoint_perm(
                    pred_points.float(),
                    target_points.float(),
                    target_valid,
                )
                matched_mask = (perm >= 0).float()
                perm_target_heatmaps = _gather_perm(target_heatmaps.unsqueeze(1), perm.unsqueeze(1)).squeeze(
                    1
                )
                perm_target_points = _gather_perm(target_points.unsqueeze(1), perm.unsqueeze(1)).squeeze(1)
            else:
                matched_mask = (target_valid > 0.5).float()
                perm_target_heatmaps = target_heatmaps
                perm_target_points = target_points
        else:
            object_valid = torch.ones(pred_points.shape[0], 1, device=pred_points.device)
            perm = _hungarian_match_keypoints(
                pred_points.unsqueeze(1).float(),
                target_points.unsqueeze(1).float(),
                target_valid.unsqueeze(1),
                object_valid,
            )
            matched_mask = (perm >= 0).float().squeeze(1)
            perm_target_heatmaps = _gather_perm(target_heatmaps.unsqueeze(1), perm).squeeze(1)
            perm_target_points = _gather_perm(target_points.unsqueeze(1), perm).squeeze(1)
        heatmap_loss = _behaveagent_focal_loss(logits, perm_target_heatmaps)
        visibility_item_loss = F.binary_cross_entropy_with_logits(
            visibility_logits,
            matched_mask,
            reduction="none",
        )
        visibility_loss = visibility_item_loss.mean()
        point_loss = (
            F.smooth_l1_loss(pred_points, perm_target_points, reduction="none").sum(dim=-1) * matched_mask
        ).sum() / matched_mask.sum().clamp(min=1.0)
        pairwise_loss = self._anchor_pairwise_geometry_loss(
            pred_points,
            perm_target_points,
            matched_mask,
        )
        bone_loss = self._anchor_bone_vector_loss(
            pred_points,
            perm_target_points,
            matched_mask,
        )
        loss = (
            heatmap_loss
            + (point_loss / max(float(self.crop_size), 1.0))
            + 0.25 * visibility_loss
            + float(getattr(self, "anchor_pairwise_loss_weight", 0.0))
            * (pairwise_loss / max(float(self.crop_size), 1.0))
            + float(getattr(self, "anchor_bone_loss_weight", 0.0))
            * (bone_loss / max(float(self.crop_size), 1.0))
        )
        return loss

    def _train_pose_stage(
        self,
        frames_by_idx: dict[int, np.ndarray],
        observations_by_frame: dict[int, list[_PoseObservation]],
        num_keypoints: int,
        *,
        detector_only: bool,
        output_dir: str | None,
        artifact_prefix: str | None,
    ) -> dict:
        """Calibrate crops on the trained detector and fit keypoints when required."""
        frame_indices = sorted(observations_by_frame)
        crop_center_offset_diag = self._fit_pose_crop_center_offset(observations_by_frame)
        if crop_center_offset_diag.get("active"):
            ox, oy = crop_center_offset_diag.get("offset_xy", [0.0, 0.0])
            self._log(f"crop center offset: learned [{float(ox):.1f}, {float(oy):.1f}] px from anchors")
        crop_sigma_diag = self._autotune_crop_sigma(
            frames_by_idx,
            observations_by_frame,
            frame_indices,
            self._default_crop_side,
        )
        if crop_sigma_diag.get("enabled"):
            nearest = crop_sigma_diag.get("nearest_pair_distance_p10_heatmap_px")
            nearest_text = "none" if nearest is None else f"{float(nearest):.1f}"
            self._log(
                "crop sigma autotune: "
                f"sigma={float(self.crop_sigma):.2f} heatmap={int(self.crop_heatmap_size)} "
                f"nearest_p10={nearest_text} "
                f"clamp=[{float(crop_sigma_diag.get('min_sigma', 0.0)):.2f}, "
                f"{float(crop_sigma_diag.get('max_sigma', 0.0)):.2f}]"
            )
        center_only = int(num_keypoints) == 1 and bool(
            getattr(
                self, "_single_keypoint_detector_center_active", self.single_keypoint_uses_detector_center
            )
        )
        if detector_only or center_only:
            pose_diag = {
                "trained": False,
                "reason": "detector_only_preview"
                if detector_only
                else "single_keypoint_detector_center_active",
                "samples": 0,
                "default_crop_side": float(self._default_crop_side),
                "sigma": float(self.crop_sigma),
                "sigma_autotune": crop_sigma_diag,
            }
        else:
            validation_config = self._crop_pose_validation_config()
            if validation_config.get("mode") == "kfold":
                try:
                    kfold_diag = self._run_crop_pose_kfold_validation(
                        frames_by_idx,
                        observations_by_frame,
                        frame_indices,
                        num_keypoints,
                        self._default_crop_side,
                        int(getattr(self, "training_validation_folds", 5)),
                    )
                except Exception as exc:
                    raise RuntimeError(f"Crop-pose k-fold validation failed: {exc}") from exc
                if not bool(kfold_diag.get("ran", False)):
                    reason = str(kfold_diag.get("reason", "unavailable"))
                    self._log(f"[validation] k-fold calibration unavailable: {reason}; training aborted")
                    return {
                        "trained": False,
                        "reason": f"validation_unavailable:{reason}",
                        "validation": kfold_diag,
                    }
            pose_diag = self._train_crop_pose(
                frames_by_idx,
                observations_by_frame,
                frame_indices,
                num_keypoints,
                self._default_crop_side,
                output_dir=output_dir,
                artifact_prefix=artifact_prefix,
            )
            if not pose_diag.get("trained") and pose_diag.get("reason") != "insufficient_crop_samples":
                return pose_diag
            pose_diag["sigma_autotune"] = crop_sigma_diag
            pose_diag["warm_start"] = dict(
                getattr(self, "_last_crop_pose_warm_start_diag", None) or {"enabled": False}
            )
        pose_diag["crop_center_offset"] = crop_center_offset_diag
        return pose_diag

    def _crop_pose_batch_loss(self, model, optimizer, batch: dict, *, amp_enabled: bool, channels_last: bool):
        images = batch["image"].to(self.device, non_blocking=True)
        if channels_last:
            images = images.to(memory_format=torch.channels_last)
        target_heatmaps = batch["target_heatmaps"].to(self.device, non_blocking=True)
        target_points = batch["target_points"].to(self.device, non_blocking=True)
        target_valid = batch["target_valid"].to(self.device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            return self._crop_pose_compute_loss(model, images, target_heatmaps, target_points, target_valid)

    def _train_crop_pose(
        self,
        frames_by_idx: dict[int, np.ndarray],
        observations_by_frame: dict[int, list[_PoseObservation]],
        frame_indices: list[int],
        num_keypoints: int,
        min_crop_side: float,
        output_dir: str | None = None,
        artifact_prefix: str | None = None,
    ) -> dict:
        ds_kwargs = dict(
            input_size=self.crop_size,
            heatmap_size=self.crop_heatmap_size,
            sigma=self.crop_sigma,
            num_keypoints=num_keypoints,
            min_crop_side=min_crop_side,
        )
        validation_config = self._crop_pose_validation_config()
        validation_mode = str(validation_config.get("mode", "none"))
        validation_diag = {
            **validation_config,
            "enabled": False,
            "reason": "disabled" if validation_mode == "none" else "not_active",
        }
        train_frame_indices = [int(frame_idx) for frame_idx in frame_indices]
        validation_frame_indices: list[int] = []
        val_dataset = None
        if validation_mode == "holdout":
            train_frame_indices, validation_frame_indices, split_diag = self._split_crop_pose_holdout_frames(
                train_frame_indices,
                observations_by_frame,
            )
            validation_diag.update(split_diag)
            if validation_diag.get("enabled"):
                self._log(
                    "[validation] holdout crop-pose training: "
                    f"{validation_diag['train_frames']} train frame(s), "
                    f"{validation_diag['validation_frames']} validation frame(s), "
                    "full detector-to-pose scoring for checkpoint selection, "
                    f"eval every {validation_config['eval_every']} epoch(s), "
                    f"patience {validation_config['patience']} validation eval(s), "
                    f"warmup {validation_config['warmup_epochs']} epoch(s)"
                )
            else:
                reason = str(validation_diag.get("reason", "unavailable"))
                self._log(f"[validation] holdout unavailable: {reason}; training aborted")
                return {
                    "trained": False,
                    "reason": f"validation_unavailable:{reason}",
                    "samples": 0,
                    "validation": validation_diag,
                }

        train_observations_by_frame, validation_observations_by_frame, center_policy_diag = (
            self._crop_pose_center_policy_observations(
                frames_by_idx,
                observations_by_frame,
                train_frame_indices,
                validation_frame_indices,
            )
        )
        dataset = _CropPoseDataset(
            frames_by_idx,
            train_observations_by_frame,
            train_frame_indices,
            **ds_kwargs,
        )
        if validation_mode == "holdout" and validation_diag.get("enabled"):
            val_dataset = _CropPoseDataset(
                frames_by_idx,
                validation_observations_by_frame,
                validation_frame_indices,
                training=False,
                **ds_kwargs,
            )
            if len(dataset) < 2 or len(val_dataset) < 1:
                reason = (
                    "insufficient_train_crop_samples"
                    if len(dataset) < 2
                    else "insufficient_validation_crop_samples"
                )
                self._log(f"[validation] holdout unavailable: {reason}; training aborted")
                validation_diag.update(
                    {
                        "enabled": False,
                        "reason": reason,
                        "train_samples": int(len(dataset)),
                        "validation_samples": int(len(val_dataset)),
                    }
                )
                return {
                    "trained": False,
                    "reason": f"validation_unavailable:{reason}",
                    "samples": int(len(dataset)),
                    "validation": validation_diag,
                }
            else:
                validation_diag.update(
                    {
                        "train_samples": int(len(dataset)),
                        "validation_samples": int(len(val_dataset)),
                    }
                )
        elif validation_mode == "external":
            val_dataset, external_diag = self._crop_pose_external_validation_dataset(
                ds_kwargs,
                train_frame_indices=train_frame_indices,
            )
            validation_diag.update(external_diag)
            validation_frame_indices = [
                int(idx)
                for idx in (
                    getattr(self, "_external_crop_validation_frame_indices", None)
                    or sorted(
                        (getattr(self, "_external_crop_validation_observations_by_frame", {}) or {}).keys()
                    )
                )
            ]
            if val_dataset is None:
                reason = str(validation_diag.get("reason", "unavailable"))
                self._log(f"[validation] external fixed validation unavailable: {reason}; training aborted")
                return {
                    "trained": False,
                    "reason": f"validation_unavailable:{reason}",
                    "samples": int(len(dataset)),
                    "validation": validation_diag,
                }
            else:
                self._log(
                    "[validation] external fixed crop-pose validation: "
                    f"{validation_diag['train_frames']} train frame(s), "
                    f"{validation_diag['validation_frames']} validation frame(s), "
                    "full detector-to-pose scoring for checkpoint selection, "
                    f"eval every {validation_config['eval_every']} epoch(s), "
                    f"patience {validation_config['patience']} validation eval(s), "
                    f"warmup {validation_config['warmup_epochs']} epoch(s)"
                )
        if len(dataset) < 2:
            return {
                "trained": False,
                "reason": "insufficient_crop_samples",
                "samples": len(dataset),
                "sigma": float(self.crop_sigma),
                "validation": validation_diag,
            }
        crop_side_stats = self._record_crop_side_stats(dataset)
        self._compute_crop_skeleton_bones(dataset, num_keypoints)
        self._save_debug_training_crops(dataset)
        self._save_debug_augmented_training_crops(dataset)
        dl_workers = max(0, int(os.environ.get("BEHAVEAGENT_POSE_DATALOADER_WORKERS", "0")))
        dl_kwargs = _dataloader_worker_kwargs(dl_workers)
        batch_size, batch_diag = self._effective_crop_batch_size(len(dataset))
        requested_batch = max(1, int(getattr(self, "crop_batch_size", getattr(self, "batch_size", 16)) or 16))
        if batch_size != min(requested_batch, len(dataset)):
            self._log(
                "crop pose batch size: "
                f"{batch_size} ({int(math.ceil(float(len(dataset)) / max(float(batch_size), 1.0)))} "
                f"batch(es)/epoch, {len(dataset)} crop sample(s))"
            )
        batch_diag["batches_per_epoch"] = int(math.ceil(float(len(dataset)) / max(float(batch_size), 1.0)))
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=dl_workers,
            pin_memory=str(self.device).startswith("cuda"),
            **dl_kwargs,
        )
        model = _CropPoseModel(
            num_keypoints=num_keypoints,
            input_size=self.crop_size,
            heatmap_size=self.crop_heatmap_size,
            backbone_name=self.crop_backbone_name,
        ).to(self.device)
        warm_start_diag = load_compatible_state_dict(
            model,
            getattr(self, "_crop_pose_warm_start_path", None),
            self.device,
        )
        self._last_crop_pose_warm_start_diag = warm_start_diag
        if warm_start_diag.get("loaded"):
            self._log(
                "[crop pose] warm-start: loaded "
                f"{warm_start_diag.get('matched_tensors')}/{warm_start_diag.get('model_tensors')} tensors "
                f"from {os.path.basename(str(warm_start_diag.get('path')))}"
            )
        elif warm_start_diag.get("enabled"):
            self._log(f"[crop pose] warm-start skipped: {warm_start_diag.get('reason')}")
        if str(self.device).startswith("cuda"):
            model = model.to(memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.crop_learning_rate, weight_decay=1e-4)
        hard_mining_lr_scale = float(os.environ.get("BEHAVEAGENT_POSE_CROP_HARD_MINING_LR_SCALE", "1.0"))
        hard_mining_warmup_epochs = max(
            0,
            int(os.environ.get("BEHAVEAGENT_POSE_CROP_HARD_MINING_WARMUP_EPOCHS", "0")),
        )
        hard_mining_lr_base = [
            float(group.get("lr", self.crop_learning_rate)) for group in optimizer.param_groups
        ]
        hard_mining_lr_applied = False
        hard_mining_lr_history: list[dict] = []
        amp_enabled = str(self.device).startswith("cuda")
        checkpoint_validation_enabled = validation_mode in {"holdout", "external"}
        validation_scorer = self._crop_pose_validation_scorer(final=False)
        final_validation_scorer = self._crop_pose_validation_scorer(final=True)
        if checkpoint_validation_enabled and validation_scorer is None:
            if validation_mode == "external":
                scorer_frames_by_idx = dict(
                    getattr(self, "_external_crop_validation_frames_by_idx", None) or {}
                )
                scorer_observations_by_frame = dict(
                    getattr(self, "_external_crop_validation_observations_by_frame", None) or {}
                )
            else:
                scorer_frames_by_idx = frames_by_idx
                scorer_observations_by_frame = validation_observations_by_frame
            validation_scorer = self._build_crop_pose_production_validation_scorer(
                scorer_frames_by_idx,
                scorer_observations_by_frame,
                validation_frame_indices,
            )
            validation_diag["scorer"] = "production_detector_to_pose"
        elif checkpoint_validation_enabled:
            validation_diag["scorer"] = "injected"
        validation_enabled = checkpoint_validation_enabled and callable(validation_scorer)
        if checkpoint_validation_enabled and not validation_enabled:
            raise RuntimeError(
                "Crop-pose validation was enabled, but no validation scorer could be constructed."
            )
        if validation_enabled:
            selection_metric_label = self._crop_pose_validation_metric_name()
            validation_diag.update(
                {
                    "enabled": True,
                    "reason": "ok",
                    "selection_metric": selection_metric_label,
                    "selection_metric_name": f"validation_{selection_metric_label}_loss",
                    "has_internal_crop_dataset": bool(val_dataset is not None and len(val_dataset) > 0),
                    "final_scorer": bool(final_validation_scorer is not None),
                    "top_k": int(getattr(self, "training_validation_top_k", 3)),
                }
            )
            self._log(
                "[validation] crop-pose checkpoint selection uses full detector-to-pose scorer "
                f"({selection_metric_label})"
            )
        selection_metric_name = (
            str(
                validation_diag.get("selection_metric_name")
                or f"validation_{self._crop_pose_validation_metric_name()}_loss"
            )
            if validation_enabled
            else "loss"
        )
        best_validation_error = float("inf")
        validation_candidates: list[dict] = []
        channels_last = str(self.device).startswith("cuda")
        checkpoint_every = max(0, int(getattr(self, "crop_checkpoint_every", 0)))
        checkpoint_dir = None
        if checkpoint_every > 0 and output_dir and artifact_prefix:
            checkpoint_dir = os.path.join(
                str(output_dir), f"{artifact_prefix}_behaveagent_crop_pose_checkpoints"
            )
            self._log(
                f"[crop pose] saving epoch checkpoints every {checkpoint_every} epoch(s) to {checkpoint_dir}"
            )
        saved_checkpoints: list[dict] = []
        run = TrainingRun(
            self,
            model,
            optimizer,
            phase="crop_pose",
            batches_per_epoch=max(1, batch_diag["batches_per_epoch"]),
            validation_enabled=validation_enabled,
            validation_config=validation_config,
            metric_name=selection_metric_name,
        )
        for epoch in range(max(1, self.crop_epochs)):
            if (
                not hard_mining_lr_applied
                and 0.0 < hard_mining_lr_scale < 1.0
                and (epoch + 1) > hard_mining_warmup_epochs
            ):
                before = [float(group.get("lr", self.crop_learning_rate)) for group in optimizer.param_groups]
                for group, base_lr in zip(optimizer.param_groups, hard_mining_lr_base):
                    group["lr"] = float(base_lr) * float(hard_mining_lr_scale)
                after = [float(group.get("lr", self.crop_learning_rate)) for group in optimizer.param_groups]
                hard_mining_lr_applied = True
                hard_mining_lr_history.append(
                    {
                        "epoch": int(epoch + 1),
                        "scale": float(hard_mining_lr_scale),
                        "warmup_epochs": int(hard_mining_warmup_epochs),
                        "from": before,
                        "to": after,
                    }
                )
                self._log(
                    "[crop pose] hard-mining lr scale after warmup at epoch "
                    f"{epoch + 1}: {before[0]:.3g} -> {after[0]:.3g}"
                )
            model.train()
            epoch_losses: list[float] = []
            for batch_idx, batch in enumerate(loader, start=1):
                loss = self._crop_pose_batch_loss(
                    model, optimizer, batch, amp_enabled=amp_enabled, channels_last=channels_last
                )
                batch_loss = run.step(epoch + 1, batch_idx, loss)
                if batch_loss is not None:
                    epoch_losses.append(batch_loss)
            if not epoch_losses:
                continue
            epoch_loss = float(np.mean(epoch_losses))
            validation_metrics = None
            validation_error = None
            selection_metric = epoch_loss
            if run.needs_validation(epoch + 1):
                try:
                    validation_metrics = self._crop_pose_eval_unified_validation(
                        validation_scorer,
                        model,
                        epoch=epoch + 1,
                        train_loss=epoch_loss,
                        output_dir=output_dir,
                        artifact_prefix=artifact_prefix,
                        final=False,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Crop-pose validation scorer failed at epoch {epoch + 1}: {exc}"
                    ) from exc
                selection_metric = float(validation_metrics.get("score", float("nan")))
                if not np.isfinite(selection_metric):
                    raise RuntimeError(
                        f"Crop-pose validation scorer returned no finite selection metric at epoch {epoch + 1}."
                    )
                raw_validation_error = float(validation_metrics.get("median_px", float("nan")))
                validation_error = raw_validation_error if np.isfinite(raw_validation_error) else None
                if validation_error is not None and validation_error < best_validation_error:
                    best_validation_error = float(validation_error)
            current_lr = run.record_epoch(epoch + 1, epoch_loss, validation_metrics)
            if validation_metrics is not None:
                # Store weights for rescoring only when a final scorer is present.
                candidate = {
                    "epoch": epoch + 1,
                    "score": selection_metric,
                    "metrics": dict(validation_metrics),
                }
                validation_candidates.append(candidate)
                validation_candidates.sort(key=lambda item: item["score"])
                del validation_candidates[max(1, int(getattr(self, "training_validation_top_k", 3))) :]
                if final_validation_scorer is not None and any(
                    item is candidate for item in validation_candidates
                ):
                    candidate["state"] = run.best_state if run.best_epoch == epoch + 1 else run.snapshot()
            if epoch == 0 or (epoch + 1) % 20 == 0 or epoch == self.crop_epochs - 1:
                validation_text = ""
                if validation_enabled:
                    shown_metrics = validation_metrics or run.last_metrics
                    if shown_metrics:
                        prefix = "val" if validation_metrics else "val_last"
                        validation_text = (
                            f" {prefix}_{shown_metrics.get('selection_metric', 'metric')}="
                            f"{float(shown_metrics.get('selection_value', float('nan'))):.4f}"
                            f" {prefix}_pck5={float(shown_metrics.get('pck5', float('nan'))):.4f}"
                            f" {prefix}_median_px={float(shown_metrics.get('median_px', float('nan'))):.3f}"
                        )
                self._log(
                    f"[crop pose] epoch {epoch + 1}/{self.crop_epochs} loss={epoch_loss:.5f}"
                    f"{validation_text} best_{selection_metric_name}={run.best_metric:.5f}@{run.best_epoch} "
                    f"no_improve={run.no_improvement} lr={current_lr:.3g}"
                )
            if (
                checkpoint_every > 0
                and output_dir
                and artifact_prefix
                and (epoch + 1) % checkpoint_every == 0
            ):
                try:
                    checkpoint_path = self._save_crop_pose_epoch_checkpoint(
                        model,
                        output_dir,
                        artifact_prefix,
                        epoch=epoch + 1,
                        loss=epoch_loss,
                        best_loss=run.best_loss,
                        best_epoch=run.best_epoch,
                        validation_error=validation_error,
                        best_validation_error=(
                            best_validation_error if np.isfinite(best_validation_error) else None
                        ),
                        validation_metrics=validation_metrics,
                        best_validation_metrics=run.best_metrics,
                        selection_metric=selection_metric,
                        selection_metric_name=selection_metric_name,
                    )
                    if checkpoint_path:
                        checkpoint_entry = {
                            "epoch": int(epoch + 1),
                            "path": str(checkpoint_path),
                            "loss": float(epoch_loss),
                            "best_loss": float(run.best_loss),
                            "best_epoch": run.best_epoch,
                            "selection_metric": float(selection_metric),
                            "selection_metric_name": selection_metric_name,
                        }
                        if validation_error is not None:
                            checkpoint_entry["validation_error"] = float(validation_error)
                        if np.isfinite(best_validation_error):
                            checkpoint_entry["best_validation_error"] = float(best_validation_error)
                        if validation_metrics:
                            checkpoint_entry["validation_metrics"] = validation_metrics
                        if run.best_metrics:
                            checkpoint_entry["best_validation_metrics"] = run.best_metrics
                        saved_checkpoints.append(checkpoint_entry)
                except Exception as exc:
                    self._log(f"[crop pose] checkpoint save skipped at epoch {epoch + 1}: {exc}")
            if run.finish_epoch(epoch + 1, epoch_loss):
                break
        final_validation_history = self._rescore_crop_pose_candidates(
            run, validation_candidates, final_validation_scorer, output_dir, artifact_prefix
        )
        run.restore()
        if validation_enabled:
            validation_diag.update(
                {
                    **run.validation_report(),
                    "best_error": (
                        float(best_validation_error) if np.isfinite(best_validation_error) else None
                    ),
                    "candidate_epochs": [int(item["epoch"]) for item in validation_candidates],
                    "final_history": final_validation_history,
                    "errors": [],
                }
            )
        self._pose_model = model.eval()
        return {
            "trained": True,
            "reason": "ok",
            "samples": len(dataset),
            "train_frames": int(len(train_frame_indices)),
            "validation_frames": int(len(validation_frame_indices)),
            **run.report(),
            "best_train_loss": run.best_loss,
            "best_train_epoch": run.best_train_epoch,
            "hard_mining_lr": {
                "enabled": bool(0.0 < hard_mining_lr_scale < 1.0),
                "scale": float(hard_mining_lr_scale),
                "warmup_epochs": int(hard_mining_warmup_epochs),
                "applied": bool(hard_mining_lr_applied),
                "history": hard_mining_lr_history,
            },
            "crop_size": self.crop_size,
            "heatmap_size": self.crop_heatmap_size,
            "sigma": float(self.crop_sigma),
            "backbone_name": self.crop_backbone_name,
            "default_crop_side": float(min_crop_side),
            "crop_pad_frac": float(self.crop_pad_frac),
            "object_side_multiplier": float(self.object_side_multiplier),
            "crop_side_stats": crop_side_stats,
            "structural_loss": {
                "weight": self.anchor_bone_loss_weight,
                "edges": self._crop_skeleton_bones,
                "edge_weights": self._crop_skeleton_weights,
            },
            "crop_center_policy": center_policy_diag,
            "batch": batch_diag,
            "checkpoints": {
                "enabled": bool(checkpoint_every > 0),
                "every": int(checkpoint_every),
                "dir": checkpoint_dir,
                "saved": saved_checkpoints,
            },
            "validation": validation_diag,
        }
