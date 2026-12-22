"""Train and validate the object center detector on reviewed frames."""

from __future__ import annotations

import math
import os
import time

import numpy as np

from tools.interactive.behaveagent_pose.core import (
    DataLoader,
    F,
    WeightedRandomSampler,
    _behaveagent_focal_loss,
    _BehaveAgentPoseDataset,
    _BehaveAgentPoseModel,
    _dataloader_worker_kwargs,
    _detector_sigma_divisor,
    _gather_perm,
    _hungarian_match_keypoints,
    _median_object_side,
    _nms_topk_centers,
    _pose_flag,
    _PoseObservation,
    nn,
    torch,
)
from tools.interactive.behaveagent_pose.training import TrainingRun


class DetectorTrainingMixin:
    def _detector_sample_weights(
        self,
        frame_indices: list[int],
        hard_frame_indices: list[int] | None,
    ) -> tuple[np.ndarray | None, int, dict]:
        frames = [int(v) for v in frame_indices]
        hard_set = {int(v) for v in (hard_frame_indices or [])}
        hard_mask = np.asarray([idx in hard_set for idx in frames], dtype=bool)
        hard_count = int(hard_mask.sum())
        weight = max(1.0, float(getattr(self, "refinement_anchor_sample_weight", 1.0)))
        if not frames or hard_count <= 0 or weight <= 1.0:
            return (
                None,
                len(frames),
                {
                    "enabled": False,
                    "frames": int(len(frames)),
                    "hard_frames": int(hard_count),
                    "weight": float(weight),
                    "samples_per_epoch": int(len(frames)),
                },
            )
        weights = np.ones(len(frames), dtype=np.float64)
        weights[hard_mask] = float(weight)
        samples_per_epoch = max(len(frames), int(round(float(weights.sum()))))
        return (
            weights,
            samples_per_epoch,
            {
                "enabled": True,
                "frames": int(len(frames)),
                "hard_frames": int(hard_count),
                "easy_frames": int(len(frames) - hard_count),
                "weight": float(weight),
                "samples_per_epoch": int(samples_per_epoch),
            },
        )

    def _effective_detector_batch_size(self, dataset_len: int) -> tuple[int, dict]:
        dataset_len = max(1, int(dataset_len))
        explicit_detector = os.environ.get("BEHAVEAGENT_POSE_DETECTOR_BATCH_SIZE")
        explicit_global = os.environ.get("BEHAVEAGENT_POSE_BATCH_SIZE")
        requested = int(explicit_detector or explicit_global or getattr(self, "batch_size", 16) or 16)
        requested = max(1, requested)
        auto_enabled = _pose_flag("BEHAVEAGENT_POSE_DETECTOR_AUTO_BATCH", default=True)
        explicit = explicit_detector is not None or explicit_global is not None
        auto_target = requested
        if auto_enabled and not explicit and str(getattr(self, "device", "")).startswith("cuda"):
            backbone = str(getattr(self, "detector_backbone_name", "")).lower()
            default_cap = (
                16
                if backbone in {"resnet18", "mobilenet_v3_large", "mobilenet_v3_small", "regnet_y_400mf"}
                else requested
            )
            auto_target = max(
                requested, int(os.environ.get("BEHAVEAGENT_POSE_DETECTOR_AUTO_BATCH_MAX", str(default_cap)))
            )
            requested = min(auto_target, dataset_len)
        batch_size = max(1, min(requested, dataset_len))
        return batch_size, {
            "batch_size": int(batch_size),
            "dataset_len": int(dataset_len),
            "auto_enabled": bool(auto_enabled),
            "explicit": bool(explicit),
            "auto_target": int(auto_target),
        }

    def _detector_augmentation_scale(self, frame_count: int, hard_sampling_diag: dict) -> dict:
        enabled = _pose_flag("BEHAVEAGENT_POSE_AUG_ADAPTIVE", default=True)
        if not enabled:
            return {"enabled": False, "scale": 1.0}
        frame_count = max(0, int(frame_count))
        full_until = max(1, int(os.environ.get("BEHAVEAGENT_POSE_AUG_ADAPTIVE_FULL_UNTIL", "40")))
        reduced_at = max(
            full_until + 1, int(os.environ.get("BEHAVEAGENT_POSE_AUG_ADAPTIVE_REDUCED_AT", "160"))
        )
        min_scale = max(
            0.0, min(1.0, float(os.environ.get("BEHAVEAGENT_POSE_AUG_ADAPTIVE_MIN_SCALE", "0.65")))
        )
        if frame_count <= full_until:
            scale = 1.0
        elif frame_count >= reduced_at:
            scale = min_scale
        else:
            frac = float(frame_count - full_until) / max(float(reduced_at - full_until), 1.0)
            scale = 1.0 + frac * (min_scale - 1.0)
        if int((hard_sampling_diag or {}).get("hard_frames", 0) or 0) > 0:
            hard_multiplier = max(
                0.0, min(1.0, float(os.environ.get("BEHAVEAGENT_POSE_AUG_ADAPTIVE_HARD_MULTIPLIER", "0.90")))
            )
            scale = max(min_scale, scale * hard_multiplier)
        return {
            "enabled": True,
            "scale": float(scale),
            "frame_count": int(frame_count),
            "full_until": int(full_until),
            "reduced_at": int(reduced_at),
            "min_scale": float(min_scale),
        }

    def _detector_validation_config(self) -> dict:
        crop_config = self._crop_pose_validation_config()
        raw_enabled = os.environ.get("BEHAVEAGENT_POSE_DETECTOR_VALIDATE")
        if raw_enabled is None:
            enabled = crop_config.get("mode") in {"holdout", "external"}
        else:
            enabled = raw_enabled.strip().lower() in {"1", "true", "yes", "on"}
        raw_mode = (
            os.environ.get(
                "BEHAVEAGENT_POSE_DETECTOR_VALIDATION_MODE",
                str(crop_config.get("mode", "none")),
            )
            .strip()
            .lower()
            .replace("-", "_")
        )
        if not enabled or raw_mode in {"", "0", "false", "no", "none", "off", "disabled", "kfold", "k_fold"}:
            mode = "none"
        elif raw_mode in {"holdout", "split", "validation_split", "internal_holdout"}:
            mode = "holdout"
        elif raw_mode in {"external", "fixed", "fixed_external", "external_fixed", "fixed_validation"}:
            mode = "external"
        else:
            mode = "none"
        try:
            fraction = float(
                os.environ.get(
                    "BEHAVEAGENT_POSE_DETECTOR_VALIDATION_FRACTION",
                    str(crop_config.get("fraction", 0.20)),
                )
            )
        except (TypeError, ValueError):
            fraction = 0.20
        fraction = float(np.clip(fraction, 0.01, 0.50))
        try:
            seed = int(
                os.environ.get(
                    "BEHAVEAGENT_POSE_DETECTOR_VALIDATE_SEED",
                    str(crop_config.get("seed", 13)),
                )
            )
        except (TypeError, ValueError):
            seed = 13
        eval_every = max(
            1,
            int(
                os.environ.get(
                    "BEHAVEAGENT_POSE_DETECTOR_VALIDATE_EVAL_EVERY",
                    str(crop_config.get("eval_every", 10)),
                )
            ),
        )
        patience = max(
            0,
            int(
                os.environ.get(
                    "BEHAVEAGENT_POSE_DETECTOR_VALIDATE_PATIENCE",
                    str(crop_config.get("patience", 6)),
                )
            ),
        )
        warmup_epochs = max(
            0,
            int(os.environ.get("BEHAVEAGENT_POSE_DETECTOR_VALIDATE_WARMUP_EPOCHS", "20")),
        )
        return {
            "enabled": bool(mode != "none"),
            "mode": mode,
            "fraction": fraction,
            "seed": int(seed),
            "eval_every": int(eval_every),
            "patience": int(patience),
            "warmup_epochs": int(warmup_epochs),
        }

    def _split_detector_holdout_frames(
        self,
        frame_indices: list[int],
        observations_by_frame: dict[int, list[_PoseObservation]],
    ) -> tuple[list[int], list[int], dict]:
        config = self._detector_validation_config()
        frames = sorted(
            int(frame_idx) for frame_idx in frame_indices if observations_by_frame.get(int(frame_idx))
        )
        diag = {
            "mode": "holdout",
            "frames": int(len(frames)),
            "fraction": float(config["fraction"]),
            "seed": int(config["seed"]),
            "enabled": False,
        }
        if len(frames) < 3:
            diag["reason"] = "insufficient_frames"
            return frames, [], diag
        val_count = int(round(float(len(frames)) * float(config["fraction"])))
        val_count = max(1, min(val_count, len(frames) - 2))
        rng = np.random.default_rng(int(config["seed"]))
        chosen = set(
            int(v) for v in rng.choice(np.asarray(frames, dtype=np.int64), size=val_count, replace=False)
        )
        val_frames = sorted(chosen)
        train_frames = [int(frame_idx) for frame_idx in frames if int(frame_idx) not in chosen]
        if len(train_frames) < 2 or not val_frames:
            diag["reason"] = "insufficient_split"
            return frames, [], diag
        diag.update(
            {
                "enabled": True,
                "reason": "ok",
                "train_frames": int(len(train_frames)),
                "validation_frames": int(len(val_frames)),
            }
        )
        return train_frames, val_frames, diag

    def _detector_validation_pck_thresholds(self) -> tuple[float, ...]:
        raw = os.environ.get(
            "BEHAVEAGENT_POSE_DETECTOR_VALIDATE_PCK_THRESHOLDS",
            os.environ.get("BEHAVEAGENT_POSE_VALIDATE_PCK_THRESHOLDS", "1,2,3,5,10"),
        )
        thresholds: list[float] = []
        for part in str(raw).split(","):
            try:
                value = float(part.strip())
            except (TypeError, ValueError):
                continue
            if value > 0:
                thresholds.append(value)
        return tuple(thresholds or [1.0, 2.0, 3.0, 5.0, 10.0])

    def _detector_validation_metrics_from_arrays(
        self,
        pred_centers: np.ndarray,
        target_centers: np.ndarray,
        target_valid: np.ndarray,
        pred_keep: np.ndarray | None = None,
    ) -> dict:
        thresholds = self._detector_validation_pck_thresholds()
        pred = np.asarray(pred_centers, dtype=np.float32)
        target = np.asarray(target_centers, dtype=np.float32)
        valid = np.asarray(target_valid).astype(bool)
        if pred_keep is None:
            keep = np.ones(valid.shape, dtype=bool)
        else:
            keep = np.asarray(pred_keep).astype(bool)
        detected = valid & keep
        dist = np.linalg.norm(pred - target, axis=-1)
        total_valid = int(valid.sum())
        detected_count = int(detected.sum())
        if total_valid < 1:
            return {
                "score": float("nan"),
                "center_pck_auc": float("nan"),
                "center_recall": float("nan"),
                "mean_px": float("nan"),
                "median_px": float("nan"),
                "rmse_px": float("nan"),
                "total_centers": 0,
                "detected_centers": 0,
                "thresholds_px": list(thresholds),
                "pck": {},
            }
        pck: dict[str, float] = {}
        pck_values: list[float] = []
        for threshold in thresholds:
            correct = int(((dist <= float(threshold)) & detected).sum())
            value = float(correct / max(float(total_valid), 1.0))
            pck[str(float(threshold))] = value
            pck_values.append(value)
        center_pck_auc = (
            float(np.mean(np.asarray(pck_values, dtype=np.float32))) if pck_values else float("nan")
        )
        center_recall = float(detected_count / max(float(total_valid), 1.0))
        detected_dist = dist[detected]
        if detected_count > 0:
            mean_px = float(np.mean(detected_dist))
            median_px = float(np.median(detected_dist))
            rmse_px = float(np.sqrt(np.mean(detected_dist * detected_dist)))
        else:
            mean_px = float("nan")
            median_px = float("nan")
            rmse_px = float("nan")
        return {
            "score": float(1.0 - center_pck_auc),
            "center_pck_auc": center_pck_auc,
            "center_recall": center_recall,
            "mean_px": mean_px,
            "median_px": median_px,
            "rmse_px": rmse_px,
            "total_centers": int(total_valid),
            "detected_centers": int(detected_count),
            "thresholds_px": list(thresholds),
            "pck": pck,
        }

    def _match_detector_centers_to_targets(
        self,
        pred_centers: np.ndarray,
        target_centers: np.ndarray,
        target_valid: np.ndarray,
        pred_keep: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        target = np.asarray(target_centers, dtype=np.float32)
        pred = np.asarray(pred_centers, dtype=np.float32)
        valid = np.asarray(target_valid).astype(bool)
        keep = np.asarray(pred_keep).astype(bool)
        matched_pred = np.zeros_like(target, dtype=np.float32)
        matched_keep = np.zeros(valid.shape, dtype=bool)
        for batch_idx in range(target.shape[0]):
            target_ids = [
                int(idx)
                for idx in np.where(valid[batch_idx])[0]
                if not np.isnan(target[batch_idx, int(idx)]).any()
            ]
            pred_ids = [
                int(idx)
                for idx in np.where(keep[batch_idx])[0]
                if not np.isnan(pred[batch_idx, int(idx)]).any()
            ]
            pairs: list[tuple[float, int, int]] = []
            for target_idx in target_ids:
                for pred_idx in pred_ids:
                    d = float(np.linalg.norm(pred[batch_idx, pred_idx] - target[batch_idx, target_idx]))
                    if np.isfinite(d):
                        pairs.append((d, target_idx, pred_idx))
            used_targets: set[int] = set()
            used_preds: set[int] = set()
            for _dist, target_idx, pred_idx in sorted(pairs, key=lambda item: item[0]):
                if target_idx in used_targets or pred_idx in used_preds:
                    continue
                matched_pred[batch_idx, target_idx] = pred[batch_idx, pred_idx]
                matched_keep[batch_idx, target_idx] = True
                used_targets.add(target_idx)
                used_preds.add(pred_idx)
        return matched_pred, matched_keep

    def _detector_validation_is_better(
        self, metrics: dict | None, best_metrics: dict | None, min_delta: float
    ) -> bool:
        if not metrics:
            return False
        pck_auc = float(metrics.get("center_pck_auc", float("nan")))
        if not np.isfinite(pck_auc):
            return False
        if not best_metrics:
            return True
        best_pck_auc = float(best_metrics.get("center_pck_auc", float("nan")))
        if not np.isfinite(best_pck_auc):
            return True
        delta = max(float(min_delta), 0.0)
        if pck_auc > best_pck_auc + delta:
            return True
        if pck_auc < best_pck_auc - delta:
            return False
        recall = float(metrics.get("center_recall", float("nan")))
        best_recall = float(best_metrics.get("center_recall", float("nan")))
        if np.isfinite(recall) and np.isfinite(best_recall):
            if recall > best_recall + delta:
                return True
            if recall < best_recall - delta:
                return False
        median_px = float(metrics.get("median_px", float("nan")))
        best_median_px = float(best_metrics.get("median_px", float("nan")))
        if np.isfinite(median_px) and not np.isfinite(best_median_px):
            return True
        if np.isfinite(median_px) and np.isfinite(best_median_px):
            return median_px < best_median_px - 1e-6
        return False

    def _detector_val_metrics(
        self, model, val_ds, max_objects: int, amp_enabled: bool, channels_last: bool
    ) -> dict:
        if len(val_ds) < 1:
            return {"score": float("nan"), "center_pck_auc": float("nan"), "center_recall": float("nan")}
        val_batch_size, _ = self._effective_detector_batch_size(len(val_ds))
        loader = DataLoader(val_ds, batch_size=val_batch_size, shuffle=False)
        was_training = model.training
        model.eval()
        matched_predictions: list[np.ndarray] = []
        matched_keeps: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        target_valids: list[np.ndarray] = []
        heatmap_nms_px = max(
            1.0,
            float(getattr(self, "nms_min_distance_px", 12.0))
            * float(self.heatmap_size)
            / max(float(self.input_size), 1.0),
        )
        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(self.device, non_blocking=True)
                if channels_last:
                    images = images.to(memory_format=torch.channels_last)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    outputs = model(images)
                    center_logits = outputs[0]
                center_probs = torch.sigmoid(center_logits.float())[:, 0].detach().cpu().numpy()
                target_centers = batch["centers"].detach().cpu().numpy().astype(np.float32)
                target_valid = batch["object_valid"].detach().cpu().numpy() > 0.5
                batch_pred = np.full(
                    (center_probs.shape[0], max(1, int(max_objects)), 2),
                    np.nan,
                    dtype=np.float32,
                )
                batch_keep = np.zeros((center_probs.shape[0], max(1, int(max_objects))), dtype=bool)
                for b_idx in range(center_probs.shape[0]):
                    centers_hm, scores = _nms_topk_centers(
                        center_probs[b_idx],
                        max_objects=max(1, int(max_objects)),
                        min_distance_px=heatmap_nms_px,
                    )
                    hm_scale = float(self.input_size) / max(float(center_probs.shape[-1]), 1.0)
                    valid_scores = np.asarray(scores, dtype=np.float32) >= float(
                        getattr(self, "center_min_confidence", 0.05)
                    )
                    for pred_idx, center_hm in enumerate(centers_hm):
                        if pred_idx >= batch_pred.shape[1] or np.isnan(center_hm).any():
                            continue
                        batch_pred[b_idx, pred_idx] = np.asarray(
                            [
                                (float(center_hm[0]) + 0.5) * hm_scale,
                                (float(center_hm[1]) + 0.5) * hm_scale,
                            ],
                            dtype=np.float32,
                        )
                        batch_keep[b_idx, pred_idx] = bool(valid_scores[pred_idx])
                matched_pred, matched_keep = self._match_detector_centers_to_targets(
                    batch_pred,
                    target_centers,
                    target_valid,
                    batch_keep,
                )
                matched_predictions.append(matched_pred)
                matched_keeps.append(matched_keep)
                targets.append(target_centers)
                target_valids.append(target_valid)
        if was_training:
            model.train()
        if not targets:
            return {"score": float("nan"), "center_pck_auc": float("nan"), "center_recall": float("nan")}
        return self._detector_validation_metrics_from_arrays(
            np.concatenate(matched_predictions, axis=0),
            np.concatenate(targets, axis=0),
            np.concatenate(target_valids, axis=0),
            np.concatenate(matched_keeps, axis=0),
        )

    def _autotune_detector_sigma(
        self,
        frames_by_idx: dict[int, np.ndarray],
        observations_by_frame: dict[int, list[_PoseObservation]],
        frame_indices: list[int],
    ) -> dict:
        if bool(getattr(self, "detector_sigma_manual", False)):
            return {
                "enabled": False,
                "reason": "manual_detector_sigma",
                "sigma": float(self.detector_sigma),
            }
        if not bool(getattr(self, "detector_sigma_autotune", True)):
            return {
                "enabled": False,
                "reason": "disabled",
                "sigma": float(self.detector_sigma),
            }
        base = float(self.heatmap_size) / _detector_sigma_divisor()
        min_sigma = float(
            os.environ.get(
                "BEHAVEAGENT_POSE_DETECTOR_SIGMA_MIN",
                str(max(1.0, float(self.heatmap_size) / 128.0)),
            )
        )
        max_sigma = float(
            os.environ.get(
                "BEHAVEAGENT_POSE_DETECTOR_SIGMA_MAX",
                str(max(min_sigma, float(self.heatmap_size) / 32.0)),
            )
        )
        nearest_frac = float(os.environ.get("BEHAVEAGENT_POSE_DETECTOR_SIGMA_NEAREST_FRAC", "0.20"))
        nearest_distances: list[float] = []
        frames_with_pairs = 0
        for frame_idx in frame_indices:
            frame = frames_by_idx.get(int(frame_idx))
            if frame is None:
                continue
            frame_h, frame_w = frame.shape[:2]
            centers: list[np.ndarray] = []
            for obs in observations_by_frame.get(int(frame_idx), []):
                center = np.asarray(obs.center, dtype=np.float32).reshape(-1)
                if center.size != 2 or not np.isfinite(center).all():
                    continue
                centers.append(
                    np.asarray(
                        [
                            float(center[0]) * float(self.heatmap_size) / max(float(frame_w), 1.0),
                            float(center[1]) * float(self.heatmap_size) / max(float(frame_h), 1.0),
                        ],
                        dtype=np.float32,
                    )
                )
            if len(centers) < 2:
                continue
            frames_with_pairs += 1
            arr = np.stack(centers, axis=0)
            diff = arr[:, None, :] - arr[None, :, :]
            dists = np.sqrt(np.sum(diff * diff, axis=-1))
            tri = dists[np.triu_indices(arr.shape[0], k=1)]
            tri = tri[np.isfinite(tri) & (tri > 0)]
            if tri.size:
                nearest_distances.append(float(np.min(tri)))
        nearest_p10 = None
        nearest_median = None
        spacing_cap = max_sigma
        if nearest_distances:
            dist_arr = np.asarray(nearest_distances, dtype=np.float32)
            nearest_p10 = float(np.percentile(dist_arr, 10))
            nearest_median = float(np.median(dist_arr))
            spacing_cap = max(min_sigma, nearest_p10 * max(0.05, float(nearest_frac)))
        tuned = min(base, spacing_cap, max_sigma)
        tuned = max(min_sigma, float(tuned))
        self.detector_sigma = float(tuned)
        diag = {
            "enabled": True,
            "sigma": float(self.detector_sigma),
            "base_sigma": float(base),
            "min_sigma": float(min_sigma),
            "max_sigma": float(max_sigma),
            "nearest_frac": float(nearest_frac),
            "nearest_center_distance_p10_heatmap_px": nearest_p10,
            "nearest_center_distance_median_heatmap_px": nearest_median,
            "frames_with_pairs": int(frames_with_pairs),
            "spacing_limited": bool(nearest_p10 is not None and spacing_cap < base),
        }
        self._sigma_diag["detector"] = {
            "value": float(self.detector_sigma),
            "source": "autotune",
            "heatmap_divisor": _detector_sigma_divisor(),
            "autotune_enabled": True,
            "manual": False,
            "autotune": diag,
        }
        return diag

    def _detector_batch_loss(self, model, optimizer, batch: dict, *, amp_enabled: bool, channels_last: bool):
        images = batch["image"].to(self.device, non_blocking=True)
        if channels_last:
            images = images.to(memory_format=torch.channels_last)
        target_hm = batch["center_heatmap"].to(self.device, non_blocking=True)
        centers = batch["centers"].to(self.device, non_blocking=True)
        offsets_t = batch["offsets"].to(self.device, non_blocking=True)
        kp_valid = batch["kp_valid"].to(self.device, non_blocking=True)
        kp_supervised = batch.get("kp_supervised")
        kp_supervised = (
            kp_supervised.to(self.device, non_blocking=True)
            if kp_supervised is not None
            else torch.ones_like(kp_valid)
        )
        object_valid = batch["object_valid"].to(self.device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            outputs = model(images)
            center_logits, offsets, visibility_logits = outputs[:3]
            center_loss = _behaveagent_focal_loss(center_logits, target_hm)
            sampled_offsets, sampled_vis = self._sample_object_heads(offsets, visibility_logits, centers)
            if self.keypoint_order_fixed:
                if getattr(self, "_unordered_keypoint_groups", []):
                    perm = self._partial_unordered_keypoint_perm(
                        sampled_offsets.float(),
                        offsets_t.float(),
                        kp_valid,
                        object_valid,
                    )
                    matched_mask = (perm >= 0).float()
                    perm_offsets_t = _gather_perm(offsets_t, perm)
                else:
                    matched_mask = (kp_valid > 0.5).float()
                    perm_offsets_t = offsets_t
            else:
                perm = _hungarian_match_keypoints(
                    sampled_offsets.float(), offsets_t.float(), kp_valid, object_valid
                )
                matched_mask = (perm >= 0).float()
                perm_offsets_t = _gather_perm(offsets_t, perm)
            vis_target = matched_mask
            kp_mask = matched_mask * object_valid.unsqueeze(-1)
            kp_denom = kp_mask.sum().clamp(min=1.0)
            offset_loss = (
                F.smooth_l1_loss(sampled_offsets, perm_offsets_t, reduction="none").sum(dim=-1) * kp_mask
            ).sum() / kp_denom
            vis_mask = kp_supervised * object_valid.unsqueeze(-1)
            visibility_loss = (
                F.binary_cross_entropy_with_logits(sampled_vis, vis_target, reduction="none") * vis_mask
            ).sum() / (vis_mask.sum().clamp(min=1.0))
            return center_loss + (offset_loss / max(float(self.input_size), 1.0)) + 0.25 * visibility_loss

    def _train_detector(
        self,
        frames_by_idx: dict[int, np.ndarray],
        observations_by_frame: dict[int, list[_PoseObservation]],
        num_keypoints: int,
        max_objects: int,
        hard_frame_indices: list[int] | None,
        detector_warm_start_model_path: str | None,
    ) -> dict:
        if torch is None or nn is None or DataLoader is None:
            return {"trained": False, "reason": "torch_unavailable"}
        frame_indices = sorted(observations_by_frame.keys())
        if len(frame_indices) < 2:
            return {"trained": False, "reason": "insufficient_anchor_frames"}
        train_frame_indices = [int(frame_idx) for frame_idx in frame_indices]
        validation_frame_indices: list[int] = []
        detector_val_frames_by_idx = frames_by_idx
        detector_val_observations_by_frame = observations_by_frame
        detector_validation_config = self._detector_validation_config()
        detector_validation_diag = {
            "mode": detector_validation_config.get("mode", "none"),
            "enabled": False,
            "frames": int(len(frame_indices)),
        }
        if detector_validation_config.get("mode") == "holdout":
            train_frame_indices, validation_frame_indices, split_diag = self._split_detector_holdout_frames(
                frame_indices,
                observations_by_frame,
            )
            detector_validation_diag.update(split_diag)
            if detector_validation_diag.get("enabled"):
                self._log(
                    "[validation] holdout detector training: "
                    f"{detector_validation_diag['train_frames']} train frame(s), "
                    f"{detector_validation_diag['validation_frames']} validation frame(s), "
                    "metric center PCK-AUC, "
                    f"eval every {detector_validation_config['eval_every']} epoch(s), "
                    f"patience {detector_validation_config['patience']} validation eval(s), "
                    f"warmup {detector_validation_config['warmup_epochs']} epoch(s)"
                )
            else:
                reason = str(detector_validation_diag.get("reason", "unavailable"))
                self._log(f"[validation] detector holdout unavailable: {reason}; training aborted")
                return {
                    "trained": False,
                    "reason": f"validation_unavailable:{reason}",
                    "detector": {"validation": detector_validation_diag},
                }
        elif detector_validation_config.get("mode") == "external":
            external_frames = getattr(self, "_external_crop_validation_frames_by_idx", None) or {}
            external_observations = (
                getattr(self, "_external_crop_validation_observations_by_frame", None) or {}
            )
            external_indices = getattr(self, "_external_crop_validation_frame_indices", None)
            if external_indices is None:
                external_indices = sorted(int(idx) for idx in external_observations.keys())
            validation_frame_indices = [
                int(idx)
                for idx in external_indices
                if int(idx) in external_frames and int(idx) in external_observations
            ]
            detector_validation_diag.update(
                {
                    "mode": "external",
                    "train_frames": int(len(train_frame_indices)),
                    "validation_frames": int(len(validation_frame_indices)),
                    "enabled": bool(validation_frame_indices),
                }
            )
            if validation_frame_indices:
                detector_val_frames_by_idx = external_frames
                detector_val_observations_by_frame = external_observations
                self._log(
                    "[validation] external fixed detector validation: "
                    f"{detector_validation_diag['train_frames']} train frame(s), "
                    f"{detector_validation_diag['validation_frames']} validation frame(s), "
                    "metric center PCK-AUC, "
                    f"eval every {detector_validation_config['eval_every']} epoch(s), "
                    f"patience {detector_validation_config['patience']} validation eval(s), "
                    f"warmup {detector_validation_config['warmup_epochs']} epoch(s)"
                )
            else:
                detector_validation_diag["reason"] = "missing_external_validation_frames"
                self._log(
                    "[validation] external fixed detector validation unavailable: no validation frames; training aborted"
                )
                return {
                    "trained": False,
                    "reason": "validation_unavailable:missing_external_validation_frames",
                    "detector": {"validation": detector_validation_diag},
                }

        detector_sigma_diag = self._autotune_detector_sigma(
            frames_by_idx,
            observations_by_frame,
            train_frame_indices,
        )
        if detector_sigma_diag.get("enabled"):
            nearest = detector_sigma_diag.get("nearest_center_distance_p10_heatmap_px")
            nearest_text = "none" if nearest is None else f"{float(nearest):.1f}"
            self._log(
                "detector sigma autotune: "
                f"sigma={float(self.detector_sigma):.2f} heatmap={int(self.heatmap_size)} "
                f"nearest_p10={nearest_text} "
                f"clamp=[{float(detector_sigma_diag.get('min_sigma', 0.0)):.2f}, "
                f"{float(detector_sigma_diag.get('max_sigma', 0.0)):.2f}]"
            )
        sample_weights, num_samples, hard_sampling_diag = self._detector_sample_weights(
            train_frame_indices,
            hard_frame_indices,
        )
        aug_diag = self._detector_augmentation_scale(len(train_frame_indices), hard_sampling_diag)
        if aug_diag.get("enabled") and float(aug_diag.get("scale", 1.0)) < 0.999:
            self._log(
                "detector augmentation scale: "
                f"{float(aug_diag.get('scale', 1.0)):.2f} "
                f"for {int(aug_diag.get('frame_count', len(frame_indices)))} anchor frame(s)"
            )
        dataset = _BehaveAgentPoseDataset(
            frames_by_idx,
            observations_by_frame,
            train_frame_indices,
            input_size=self.input_size,
            heatmap_size=self.heatmap_size,
            sigma=self.detector_sigma,
            max_objects=max_objects,
            num_keypoints=num_keypoints,
            augmentation_scale=float(aug_diag.get("scale", 1.0)),
        )
        val_dataset = None
        if detector_validation_diag.get("enabled"):
            val_dataset = _BehaveAgentPoseDataset(
                detector_val_frames_by_idx,
                detector_val_observations_by_frame,
                validation_frame_indices,
                input_size=self.input_size,
                heatmap_size=self.heatmap_size,
                sigma=self.detector_sigma,
                max_objects=max_objects,
                num_keypoints=num_keypoints,
                training=False,
                augmentation_scale=0.0,
            )
            detector_validation_diag["validation_samples"] = int(len(val_dataset))
            detector_validation_diag["train_samples"] = int(len(dataset))
            if len(val_dataset) < 1:
                detector_validation_diag.update(
                    {
                        "enabled": False,
                        "reason": "insufficient_validation_samples",
                    }
                )
                return {
                    "trained": False,
                    "reason": "validation_unavailable:insufficient_validation_samples",
                    "detector": {"validation": detector_validation_diag},
                }
        sampler = None
        if (
            hard_sampling_diag.get("enabled")
            and WeightedRandomSampler is not None
            and sample_weights is not None
        ):
            sampler = WeightedRandomSampler(
                weights=torch.as_tensor(sample_weights, dtype=torch.double),
                num_samples=int(num_samples),
                replacement=True,
            )
            self._log(
                "detector hard-frame sampling: "
                f"{hard_sampling_diag['hard_frames']}/{hard_sampling_diag['frames']} frame(s), "
                f"weight={hard_sampling_diag['weight']:.2f}, "
                f"samples/epoch={hard_sampling_diag['samples_per_epoch']}"
            )
        batch_size, batch_diag = self._effective_detector_batch_size(len(dataset))
        batches_per_epoch = (
            int(math.ceil(float(int(num_samples)) / max(float(batch_size), 1.0)))
            if sampler is not None
            else int(math.ceil(float(len(dataset)) / max(float(batch_size), 1.0)))
        )
        if batch_size != min(max(1, int(getattr(self, "batch_size", 16))), len(dataset)):
            self._log(
                "detector batch size: "
                f"{batch_size} ({batches_per_epoch} batch(es)/epoch, {len(dataset)} frame sample(s))"
            )
        dl_workers = max(0, int(os.environ.get("BEHAVEAGENT_POSE_DATALOADER_WORKERS", "0")))
        dl_kwargs = _dataloader_worker_kwargs(dl_workers)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=dl_workers,
            pin_memory=str(self.device).startswith("cuda"),
            **dl_kwargs,
        )
        model = _BehaveAgentPoseModel(
            num_keypoints=num_keypoints,
            input_size=self.input_size,
            heatmap_size=self.heatmap_size,
            backbone_name=self.detector_backbone_name,
        ).to(self.device)
        if str(self.device).startswith("cuda"):
            model = model.to(memory_format=torch.channels_last)
        warm_start_diag = {
            "enabled": False,
            "path": None,
            "loaded": False,
        }
        if detector_warm_start_model_path:
            warm_start_path = str(detector_warm_start_model_path)
            warm_start_diag.update({"enabled": True, "path": warm_start_path})
            if not os.path.exists(warm_start_path):
                warm_start_diag["reason"] = "checkpoint_missing"
                return {
                    "trained": False,
                    "reason": "warm_start_checkpoint_missing",
                    "detector_warm_start": warm_start_diag,
                }
            try:
                state = torch.load(warm_start_path, map_location=self.device)
                model.load_detector_state(state)
                warm_start_diag["loaded"] = True
                warm_start_diag["reason"] = "loaded_previous_refinement_checkpoint"
                self._log(f"detector warm-start: loaded previous checkpoint {warm_start_path}")
            except Exception as exc:
                warm_start_diag["reason"] = "load_failed"
                warm_start_diag["error"] = str(exc)
                return {
                    "trained": False,
                    "reason": "warm_start_checkpoint_load_failed",
                    "detector_warm_start": warm_start_diag,
                }
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        amp_enabled = str(self.device).startswith("cuda") and _pose_flag(
            "BEHAVEAGENT_POSE_DETECTOR_AMP", default=True
        )
        validation_enabled = val_dataset is not None and len(val_dataset) > 0
        selection_metric_name = "validation_center_pck_auc_loss" if validation_enabled else "loss"
        channels_last = str(self.device).startswith("cuda")
        run = TrainingRun(
            self,
            model,
            optimizer,
            phase="detector",
            batches_per_epoch=batches_per_epoch,
            validation_enabled=validation_enabled,
            validation_config=detector_validation_config,
            metric_name=selection_metric_name,
        )
        for epoch in range(max(1, self.epochs)):
            model.train()
            epoch_losses = []
            for batch_idx, batch in enumerate(loader, start=1):
                loss = self._detector_batch_loss(
                    model, optimizer, batch, amp_enabled=amp_enabled, channels_last=channels_last
                )
                batch_loss = run.step(epoch + 1, batch_idx, loss)
                if batch_loss is not None:
                    epoch_losses.append(batch_loss)
            if not epoch_losses:
                continue
            epoch_loss = float(np.mean(epoch_losses))
            validation_metrics = None
            if run.needs_validation(epoch + 1):
                metrics = self._detector_val_metrics(
                    model, val_dataset, max_objects, amp_enabled, channels_last
                )
                if np.isfinite(float(metrics.get("score", np.nan))):
                    validation_metrics = metrics
            current_lr = run.record_epoch(epoch + 1, epoch_loss, validation_metrics)
            if epoch == 0 or (epoch + 1) % 20 == 0 or epoch == self.epochs - 1:
                validation_text = ""
                if validation_enabled:
                    shown_metrics = validation_metrics or run.last_metrics
                    if shown_metrics:
                        prefix = "val" if validation_metrics else "val_last"
                        validation_text = (
                            f" {prefix}_center_pck_auc={float(shown_metrics.get('center_pck_auc', float('nan'))):.4f}"
                            f" {prefix}_center_recall={float(shown_metrics.get('center_recall', float('nan'))):.4f}"
                            f" {prefix}_median_px={float(shown_metrics.get('median_px', float('nan'))):.3f}"
                        )
                self._log(
                    f"epoch {epoch + 1}/{self.epochs} loss={epoch_loss:.5f}"
                    f"{validation_text} best_{selection_metric_name}={run.best_metric:.5f}@{run.best_epoch} "
                    f"no_improve={run.no_improvement} lr={current_lr:.3g}"
                )
            if run.finish_epoch(epoch + 1, epoch_loss):
                break
        run.restore()
        if validation_enabled:
            detector_validation_diag.update(run.validation_report())
        # A new detector must never inherit keypoints from an earlier training run.
        self._pose_model = None
        self._model = model.eval()
        first_frame = frames_by_idx[train_frame_indices[0]]
        self._default_crop_side = _median_object_side(
            observations_by_frame,
            first_frame.shape[:2],
            side_multiplier=self.object_side_multiplier,
        )
        return {
            "trained": True,
            "reason": "ok",
            "epochs": len(run.losses),
            "losses": run.losses,
            "elapsed_sec": float(time.time() - run.started),
            "detector": {
                **run.report(),
                "active_patience": run.active_patience,
                "validation": detector_validation_diag,
                "sigma": float(self.detector_sigma),
                "backbone_name": self.detector_backbone_name,
                "amp_enabled": bool(amp_enabled),
                "batch": {
                    **batch_diag,
                    "batches_per_epoch": int(batches_per_epoch),
                    "samples_per_epoch": int(num_samples),
                },
                "augmentation": aug_diag,
                "sigma_autotune": detector_sigma_diag,
                "warm_start": warm_start_diag,
                "hard_frame_sampling": hard_sampling_diag,
            },
        }

    def _train(
        self,
        frames_by_idx: dict[int, np.ndarray],
        observations_by_frame: dict[int, list[_PoseObservation]],
        num_keypoints: int,
        max_objects: int,
        detector_only: bool = False,
        hard_frame_indices: list[int] | None = None,
        detector_warm_start_model_path: str | None = None,
        output_dir: str | None = None,
        artifact_prefix: str | None = None,
    ) -> dict:
        """Train a detector first and expose the network pair only after pose training succeeds."""
        completed = False
        try:
            report = self._train_detector(
                frames_by_idx,
                observations_by_frame,
                num_keypoints,
                max_objects,
                hard_frame_indices,
                detector_warm_start_model_path,
            )
            if not report.get("trained"):
                return report
            pose_start = time.time()
            pose_diag = self._train_pose_stage(
                frames_by_idx,
                observations_by_frame,
                num_keypoints,
                detector_only=detector_only,
                output_dir=output_dir,
                artifact_prefix=artifact_prefix,
            )
            # A preview, a center-only model and a shortage of pose samples all
            # allow detector-based inference. Requested validation is mandatory.
            if not pose_diag.get("trained") and pose_diag.get("reason") not in {
                "detector_only_preview",
                "single_keypoint_detector_center_active",
                "insufficient_crop_samples",
            }:
                return {
                    "trained": False,
                    "reason": pose_diag.get("reason", "crop_pose_training_failed"),
                    "detector": {"validation": report["detector"]["validation"]},
                    "crop_pose": pose_diag,
                }
            report["elapsed_sec"] += time.time() - pose_start
            report["detector_only"] = bool(detector_only)
            report["crop_pose"] = pose_diag
            completed = True
            return report
        finally:
            if not completed:
                self._pose_model = None
                self._model = None
