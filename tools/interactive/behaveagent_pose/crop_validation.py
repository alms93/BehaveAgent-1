"""Select held-out frames, score pose predictions and choose crop checkpoints."""

from __future__ import annotations

import json
import os
from copy import copy

import numpy as np

from core.file_store import atomic_write_json
from tools.interactive.behaveagent_pose.core import (
    DataLoader,
    _CropPoseDataset,
    _CropPoseModel,
    _dataloader_worker_kwargs,
    _gather_perm,
    _hungarian_match_keypoints,
    _PoseObservation,
    torch,
)
from tools.interactive.behaveagent_pose.training import TrainingRun, apply_training_step
from tools.interactive.behaveagent_pose.validation import score_pose_predictions


class CropValidationMixin:
    def _crop_pose_validation_config(self) -> dict:
        raw_mode = str(getattr(self, "training_validation_mode", "none") or "none").strip().lower()
        raw_mode = raw_mode.replace("-", "_")
        legacy_enabled = bool(getattr(self, "training_validation_enabled", False))
        if raw_mode in {"", "0", "false", "no", "none", "off", "disabled"}:
            mode = "kfold" if legacy_enabled else "none"
        elif raw_mode in {"holdout", "split", "validation_split", "internal_holdout"}:
            mode = "holdout"
        elif raw_mode in {"external", "fixed", "fixed_external", "external_fixed", "fixed_validation"}:
            mode = "external"
        elif raw_mode in {"kfold", "k_fold", "cross_validation", "calibration"}:
            mode = "kfold"
        else:
            raise ValueError(
                "Unsupported crop-pose validation mode "
                f"{raw_mode!r}; expected none, holdout, external, or kfold."
            )
        try:
            fraction = float(getattr(self, "training_validation_fraction", 0.2))
        except (TypeError, ValueError):
            fraction = 0.2
        fraction = float(np.clip(fraction, 0.01, 0.50))
        try:
            seed = int(getattr(self, "training_validation_seed", 13))
        except (TypeError, ValueError):
            seed = 13
        eval_every = max(
            1,
            int(
                getattr(
                    self,
                    "training_validation_eval_every",
                    os.environ.get("BEHAVEAGENT_POSE_VALIDATE_EVAL_EVERY", "10"),
                )
            ),
        )
        patience = max(
            0,
            int(
                getattr(
                    self,
                    "training_validation_patience",
                    os.environ.get("BEHAVEAGENT_POSE_VALIDATE_PATIENCE", "6"),
                )
            ),
        )
        warmup_epochs = max(
            0,
            int(
                getattr(
                    self,
                    "training_validation_warmup_epochs",
                    os.environ.get("BEHAVEAGENT_POSE_VALIDATE_WARMUP_EPOCHS", "80"),
                )
            ),
        )
        return {
            "mode": mode,
            "legacy_enabled": legacy_enabled,
            "fraction": fraction,
            "seed": seed,
            "eval_every": int(eval_every),
            "patience": int(patience),
            "warmup_epochs": int(warmup_epochs),
        }

    def _split_crop_pose_holdout_frames(
        self,
        frame_indices: list[int],
        observations_by_frame: dict[int, list[_PoseObservation]],
    ) -> tuple[list[int], list[int], dict]:
        config = self._crop_pose_validation_config()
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

    def _prepare_external_validation(
        self,
        label_order: list[str],
        groups: list[list[int]],
        num_keypoints: int,
    ) -> None:
        if self._crop_pose_validation_config().get("mode") != "external":
            return
        validation_sets = list(getattr(self, "training_validation_sets", None) or [])
        if not validation_sets:
            self._log(
                "[validation] external validation mode requested but no training_validation_sets were provided"
            )
            return
        external_frames, external_observations, _external_hard = self._shared_training_observations(
            validation_sets,
            label_order=label_order,
            groups=groups,
            num_keypoints=num_keypoints,
            source_label="external validation set",
        )
        self._external_crop_validation_frames_by_idx = external_frames
        self._external_crop_validation_observations_by_frame = external_observations
        self._external_crop_validation_frame_indices = sorted(
            int(idx) for idx in external_observations.keys()
        )

    def _crop_pose_external_validation_dataset(
        self,
        ds_kwargs: dict,
        *,
        train_frame_indices: list[int],
    ) -> tuple["_CropPoseDataset | None", dict]:
        frames_by_idx = getattr(self, "_external_crop_validation_frames_by_idx", None) or {}
        observations_by_frame = getattr(self, "_external_crop_validation_observations_by_frame", None) or {}
        frame_indices = getattr(self, "_external_crop_validation_frame_indices", None)
        if frame_indices is None:
            frame_indices = sorted(int(idx) for idx in observations_by_frame.keys())
        frame_indices = [int(idx) for idx in frame_indices if int(idx) in observations_by_frame]
        diag = {
            "mode": "external",
            "enabled": False,
            "train_frames": int(len(train_frame_indices)),
            "validation_frames": int(len(frame_indices)),
            "validation_samples": 0,
        }
        if not frames_by_idx or not observations_by_frame or not frame_indices:
            diag["reason"] = "missing_external_validation_frames"
            return None, diag
        _unused_train_obs, validation_observations, center_diag = self._crop_pose_center_policy_observations(
            frames_by_idx,
            observations_by_frame,
            [],
            frame_indices,
        )
        val_dataset = _CropPoseDataset(
            frames_by_idx,
            validation_observations,
            frame_indices,
            training=False,
            **ds_kwargs,
        )
        diag["center_policy"] = center_diag
        diag["validation_samples"] = int(len(val_dataset))
        if len(val_dataset) < 1:
            diag["reason"] = "insufficient_external_validation_samples"
            return None, diag
        diag.update(
            {
                "enabled": True,
                "reason": "ok",
            }
        )
        return val_dataset, diag

    def _crop_pose_validation_scorer(self, *, final: bool = False):
        attr = "training_validation_final_scorer" if final else "training_validation_scorer"
        scorer = getattr(self, attr, None)
        return scorer if callable(scorer) else None

    def _build_crop_pose_production_validation_scorer(
        self,
        frames_by_idx: dict[int, np.ndarray],
        observations_by_frame: dict[int, list["_PoseObservation"]],
        frame_indices: list[int],
    ):
        """Build the normal GUI/CLI full detector-to-pose validation scorer."""
        selected_indices = [
            int(frame_idx)
            for frame_idx in frame_indices
            if int(frame_idx) in frames_by_idx and observations_by_frame.get(int(frame_idx))
        ]
        if not selected_indices:
            raise RuntimeError(
                "Crop-pose validation was enabled, but no held-out frames with annotations are available."
            )
        max_objects = max(
            len(observations_by_frame.get(frame_idx, []) or []) for frame_idx in selected_indices
        )
        if max_objects < 1:
            raise RuntimeError(
                "Crop-pose validation was enabled, but the held-out frames contain no instances."
            )
        try:
            oks_sigma = float(os.environ.get("BEHAVEAGENT_POSE_VALIDATE_OKS_SIGMA", "0.025"))
        except (TypeError, ValueError):
            oks_sigma = 0.025
        if not np.isfinite(oks_sigma) or oks_sigma <= 0.0:
            raise RuntimeError("BEHAVEAGENT_POSE_VALIDATE_OKS_SIGMA must be a positive number.")

        def scorer(tracker, _context):
            predictions_by_frame: dict[int, list[dict]] = {}
            for frame_idx in selected_indices:
                predictions_by_frame[frame_idx] = tracker._predict_frame(
                    frames_by_idx[frame_idx],
                    max_objects=max_objects,
                    proposal_hints=None,
                    frame_idx=frame_idx,
                )
            return score_pose_predictions(
                observations_by_frame,
                predictions_by_frame,
                selected_indices,
                oks_sigma=oks_sigma,
            )

        return scorer

    def _crop_pose_validation_metric_name(self) -> str:
        raw = str(getattr(self, "training_validation_selection_metric", "mAP") or "mAP").strip()
        normalized = raw.lower().replace("_", "").replace("-", "").replace(" ", "")
        aliases = {
            "map": "mAP",
            "oksvocmap": "mAP",
            "oksmAP".lower(): "mAP",
            "mar": "mAR",
            "oksvocmar": "mAR",
            "moks": "mOKS",
            "meanoks": "mOKS",
            "pck5": "PCK@5",
            "pck@5": "PCK@5",
            "pck10": "PCK@10",
            "pck@10": "PCK@10",
            "keypointrecall": "keypoint_recall",
            "instancerecall": "instance_recall",
            "meanpx": "mean_px",
            "meanerrorpx": "mean_px",
            "medianpx": "median_px",
            "medianerrorpx": "median_px",
            "p95px": "p95_px",
            "p95errorpx": "p95_px",
            "rmsepx": "rmse_px",
        }
        return aliases.get(normalized, raw or "mAP")

    def _crop_pose_metric_lower_is_better(self, metric_name: str) -> bool:
        name = str(metric_name).lower()
        return any(
            token in name for token in ("error", "median", "mean_px", "p95", "rmse", "distance", "loss")
        )

    def _crop_pose_float_or_nan(self, value) -> float:
        try:
            out = float(value)
        except (TypeError, ValueError):
            return float("nan")
        return out if np.isfinite(out) else float("nan")

    def _crop_pose_pck_value(self, pck: dict, px: int) -> float:
        for key in (f"{float(px):.1f}", str(px), float(px), int(px), f"PCK@{px}", f"pck{px}"):
            if key in pck:
                return self._crop_pose_float_or_nan(pck.get(key))
        return float("nan")

    def _crop_pose_unified_threshold_payload(self, raw_metrics: dict) -> tuple[str, dict] | tuple[None, None]:
        if not isinstance(raw_metrics, dict):
            return None, None
        if isinstance(raw_metrics.get("overall"), dict):
            metadata = raw_metrics.get("metadata") or raw_metrics["overall"].get("metadata") or {}
            return str(metadata.get("threshold", "normal")), raw_metrics
        if isinstance(raw_metrics.get("normal"), dict):
            return "normal", raw_metrics["normal"]
        for threshold, payload in raw_metrics.items():
            if isinstance(payload, dict) and isinstance(payload.get("overall"), dict):
                return str(threshold), payload
        return None, None

    def _crop_pose_unified_validation_metrics(
        self, raw_metrics: dict, *, epoch: int, train_loss: float
    ) -> dict:
        threshold, payload = self._crop_pose_unified_threshold_payload(raw_metrics)
        if payload is None:
            return {
                "source": "unified_scorer",
                "score": float("nan"),
                "selection_metric_name": "validation_unavailable",
                "selection_value": float("nan"),
                "epoch": int(epoch),
                "train_loss": float(train_loss),
            }
        overall = payload.get("overall", payload)
        oks = overall.get("oks_voc") or {}
        pck = overall.get("pck") or {}
        values = {
            "mAP": self._crop_pose_float_or_nan(oks.get("mAP", overall.get("mAP"))),
            "mAR": self._crop_pose_float_or_nan(oks.get("mAR", overall.get("mAR"))),
            "mOKS": self._crop_pose_float_or_nan(overall.get("mOKS", overall.get("mean_oks"))),
            "PCK@5": self._crop_pose_pck_value(pck, 5),
            "PCK@10": self._crop_pose_pck_value(pck, 10),
            "keypoint_recall": self._crop_pose_float_or_nan(overall.get("keypoint_recall")),
            "instance_recall": self._crop_pose_float_or_nan(overall.get("instance_recall")),
            "mean_px": self._crop_pose_float_or_nan(overall.get("mean_error_px", overall.get("mean_px"))),
            "median_px": self._crop_pose_float_or_nan(
                overall.get("median_error_px", overall.get("median_px"))
            ),
            "p95_px": self._crop_pose_float_or_nan(overall.get("p95_error_px", overall.get("p95_px"))),
            "rmse_px": self._crop_pose_float_or_nan(overall.get("rmse_px")),
        }
        metric_name = self._crop_pose_validation_metric_name()
        fallback_order = [metric_name, "mAP", "mOKS", "PCK@5", "PCK@10", "median_px"]
        selection_name = metric_name
        selection_value = float("nan")
        for candidate in fallback_order:
            value = values.get(candidate, float("nan"))
            if np.isfinite(value):
                selection_name = candidate
                selection_value = float(value)
                break
        lower_is_better = self._crop_pose_metric_lower_is_better(selection_name)
        if not np.isfinite(selection_value):
            score = float("nan")
        elif lower_is_better:
            score = float(selection_value)
        else:
            score = float((100.0 if selection_value > 1.0 else 1.0) - selection_value)
        return {
            "source": "unified_scorer",
            "threshold": threshold,
            "score": score,
            "selection_metric_name": f"validation_{selection_name}_loss",
            "selection_metric": selection_name,
            "selection_direction": "min" if lower_is_better else "max",
            "selection_value": selection_value,
            "mAP": values["mAP"],
            "mAR": values["mAR"],
            "mOKS": values["mOKS"],
            "pck5": values["PCK@5"],
            "pck10": values["PCK@10"],
            "keypoint_recall": values["keypoint_recall"],
            "instance_recall": values["instance_recall"],
            "mean_px": values["mean_px"],
            "median_px": values["median_px"],
            "p95_px": values["p95_px"],
            "rmse_px": values["rmse_px"],
            "epoch": int(epoch),
            "train_loss": float(train_loss),
        }

    def _crop_pose_unified_validation_is_better(
        self,
        metrics: dict | None,
        best_metrics: dict | None,
        min_delta: float,
    ) -> bool:
        if not metrics:
            return False
        score = self._crop_pose_float_or_nan(metrics.get("score"))
        if not np.isfinite(score):
            return False
        if not best_metrics:
            return True
        best_score = self._crop_pose_float_or_nan(best_metrics.get("score"))
        if not np.isfinite(best_score):
            return True
        delta = max(float(min_delta), 0.0)
        if score < best_score - delta:
            return True
        if score > best_score + delta:
            return False
        if delta > 0.0:
            return False
        median_px = self._crop_pose_float_or_nan(metrics.get("median_px"))
        best_median_px = self._crop_pose_float_or_nan(best_metrics.get("median_px"))
        if np.isfinite(median_px) and np.isfinite(best_median_px):
            return median_px < best_median_px - 1e-6
        return False

    def _crop_pose_eval_unified_validation(
        self,
        scorer,
        model,
        *,
        epoch: int,
        train_loss: float,
        output_dir: str | None,
        artifact_prefix: str | None,
        final: bool = False,
    ) -> dict:
        previous_pose_model = getattr(self, "_pose_model", None)
        had_pose_model = hasattr(self, "_pose_model")
        was_training = bool(getattr(model, "training", False))
        self._pose_model = model.eval()
        context = {
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "output_dir": output_dir,
            "artifact_prefix": artifact_prefix,
            "final": bool(final),
        }
        try:
            raw_metrics = scorer(self, context)
        finally:
            if had_pose_model:
                self._pose_model = previous_pose_model
            else:
                try:
                    delattr(self, "_pose_model")
                except AttributeError:
                    pass
            if was_training:
                model.train()
        metrics = self._crop_pose_unified_validation_metrics(
            raw_metrics,
            epoch=int(epoch),
            train_loss=float(train_loss),
        )
        metrics["stage"] = "final_full_validation" if final else "probe_validation"
        return metrics

    def _crop_pose_val_error(self, model, val_ds, amp_enabled, channels_last) -> float:
        """Mean normalized keypoint error over a held-out crop dataset:
        ||pred - target|| in crop pixels / crop_size (≈ fraction of object size).
        Uses the same permutation matching as training so unordered keypoints are
        scored fairly."""
        if len(val_ds) < 1:
            return float("nan")
        val_batch_size, _ = self._effective_crop_batch_size(len(val_ds))
        loader = DataLoader(val_ds, batch_size=val_batch_size, shuffle=False)
        was_training = model.training
        model.eval()
        total_err = 0.0
        total_n = 0
        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(self.device, non_blocking=True)
                if channels_last:
                    images = images.to(memory_format=torch.channels_last)
                target_points = batch["target_points"].to(self.device).float()
                target_valid = batch["target_valid"].to(self.device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    logits, _ = model(images)
                    pred_points = model.logits_to_points_soft(logits, self.crop_size).float()
                if self.keypoint_order_fixed and getattr(self, "_unordered_keypoint_groups", []):
                    perm = self._partial_unordered_keypoint_perm(pred_points, target_points, target_valid)
                    matched_mask = (perm >= 0).float()
                    perm_target = _gather_perm(target_points.unsqueeze(1), perm.unsqueeze(1)).squeeze(1)
                elif self.keypoint_order_fixed:
                    matched_mask = (target_valid > 0.5).float()
                    perm_target = target_points
                else:
                    object_valid = torch.ones(pred_points.shape[0], 1, device=pred_points.device)
                    perm = _hungarian_match_keypoints(
                        pred_points.unsqueeze(1),
                        target_points.unsqueeze(1),
                        target_valid.unsqueeze(1),
                        object_valid,
                    )
                    matched_mask = (perm >= 0).float().squeeze(1)
                    perm_target = _gather_perm(target_points.unsqueeze(1), perm).squeeze(1)
                dist = torch.linalg.norm(pred_points - perm_target, dim=-1)
                total_err += float((dist * matched_mask).sum())
                total_n += int(matched_mask.sum())
        if was_training:
            model.train()
        if total_n == 0:
            return float("nan")
        return (total_err / total_n) / max(float(self.crop_size), 1.0)

    def _run_crop_pose_kfold_validation(
        self,
        frames_by_idx: dict[int, np.ndarray],
        observations_by_frame: dict[int, list["_PoseObservation"]],
        frame_indices: list[int],
        num_keypoints: int,
        min_crop_side: float,
        folds: int,
    ) -> dict:
        """Estimate keypoint error on contiguous, held-out time blocks.

        Each fold trains a separate model. The aggregate error curve informs
        epoch selection without modifying the tracker used for inference.
        """
        if torch is None or DataLoader is None:
            return {"ran": False, "reason": "torch_unavailable"}
        frames = sorted(
            int(f) for f in frame_indices if int(f) in frames_by_idx and observations_by_frame.get(int(f))
        )
        k = max(2, int(folds))
        need = max(2 * k, 6)
        if len(frames) < need:
            self._log(
                f"[validation] skipped k-fold: only {len(frames)} usable anchor frame(s) "
                f"for k={k} (need >= {need})"
            )
            return {"ran": False, "reason": "insufficient_frames", "frames": len(frames)}
        blocks = [list(b) for b in np.array_split(np.asarray(frames), k) if len(b) > 0]
        k = len(blocks)
        amp_enabled = str(self.device).startswith("cuda")
        channels_last = str(self.device).startswith("cuda")
        max_epochs = max(1, int(self.crop_epochs))
        eval_every = max(1, int(os.environ.get("BEHAVEAGENT_POSE_VALIDATE_EVAL_EVERY", "10")))
        dl_workers = max(0, int(os.environ.get("BEHAVEAGENT_POSE_DATALOADER_WORKERS", "0")))
        self._log(
            f"[validation] k-fold crop-pose calibration: {k} fold(s), {len(frames)} frames, "
            f"up to {max_epochs} epochs, eval every {eval_every} (this is extra one-time work; "
            f"the shipped model is unaffected)"
        )
        val_curve: dict[int, list[float]] = {}
        fold_summaries: list[dict] = []
        for fi, val_frames in enumerate(blocks):
            this_fold: dict[int, float] = {}
            val_set = set(val_frames)
            train_frames = [f for f in frames if f not in val_set]
            ds_kwargs = dict(
                input_size=self.crop_size,
                heatmap_size=self.crop_heatmap_size,
                sigma=self.crop_sigma,
                num_keypoints=num_keypoints,
                min_crop_side=min_crop_side,
            )
            train_ds = _CropPoseDataset(frames_by_idx, observations_by_frame, train_frames, **ds_kwargs)
            val_ds = _CropPoseDataset(
                frames_by_idx, observations_by_frame, val_frames, training=False, **ds_kwargs
            )
            if len(train_ds) < 1 or len(val_ds) < 1:
                self._log(f"[validation] fold {fi + 1}/{k}: empty train/val crops, skipped")
                continue
            # Geometry, like the network weights, belongs to this training split.
            fold = copy(self)
            fold._compute_crop_skeleton_bones(train_ds, num_keypoints)
            train_batch_size, _ = self._effective_crop_batch_size(len(train_ds))
            loader = DataLoader(
                train_ds,
                batch_size=train_batch_size,
                shuffle=True,
                num_workers=dl_workers,
                pin_memory=channels_last,
                **_dataloader_worker_kwargs(dl_workers),
            )
            model = _CropPoseModel(
                num_keypoints=num_keypoints,
                input_size=self.crop_size,
                heatmap_size=self.crop_heatmap_size,
                backbone_name=self.crop_backbone_name,
            ).to(self.device)
            if channels_last:
                model = model.to(memory_format=torch.channels_last)
            optimizer = torch.optim.AdamW(model.parameters(), lr=self.crop_learning_rate, weight_decay=1e-4)
            trained = False
            for epoch in range(1, max_epochs + 1):
                model.train()
                for batch in loader:
                    loss = fold._crop_pose_batch_loss(
                        model, optimizer, batch, amp_enabled=amp_enabled, channels_last=channels_last
                    )
                    if apply_training_step(model, optimizer, loss):
                        trained = True
                if trained and (epoch % eval_every == 0 or epoch == max_epochs):
                    err = self._crop_pose_val_error(model, val_ds, amp_enabled, channels_last)
                    if np.isfinite(err):
                        val_curve.setdefault(epoch, []).append(err)
                        this_fold[epoch] = err
            del model, optimizer, loader
            if str(self.device).startswith("cuda"):
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            if this_fold:
                f_best = min(this_fold, key=lambda e: this_fold[e])
                f_last = max(this_fold)
                fold_summaries.append(
                    {
                        "fold": fi + 1,
                        "best_epoch": int(f_best),
                        "best_err": float(this_fold[f_best]),
                        "curve": {int(e): float(v) for e, v in this_fold.items()},
                    }
                )
                self._log(
                    f"[validation] fold {fi + 1}/{k} done ({len(val_frames)} held-out frame(s)) — "
                    f"best epoch {f_best} (err {100 * this_fold[f_best]:.2f}%), "
                    f"final epoch {f_last} (err {100 * this_fold[f_last]:.2f}%)"
                )
            else:
                self._log(
                    f"[validation] fold {fi + 1}/{k} done ({len(val_frames)} held-out frame(s)) — no eval points"
                )
        epochs_sorted = sorted(e for e, v in val_curve.items() if v)
        if not epochs_sorted:
            self._log("[validation] no held-out evaluations produced (too few valid keypoints)")
            return {"ran": False, "reason": "no_eval_points"}
        avg = {e: float(np.mean(val_curve[e])) for e in epochs_sorted}
        eps = np.asarray(epochs_sorted, dtype=float)
        errs = np.asarray([avg[e] for e in epochs_sorted], dtype=float)
        n = len(errs)
        # The per-epoch held-out error is noisy on small anchor sets, so the raw
        # argmin (a lucky trough) and the raw endpoint are both unreliable. Smooth
        # (centered window-3), estimate the noise from the residuals, and only call
        # "overfitting" when the late rise exceeds that noise.
        sm = errs.copy()
        for i in range(n):
            sm[i] = float(errs[max(0, i - 1) : min(n, i + 2)].mean())
        # Noise from successive differences (robust σ ≈ MAD(Δ)/√2): captures the true
        # epoch-to-epoch variability independent of the underlying trend, so the
        # overfitting test isn't fooled by a single lucky trough.
        if n >= 4:
            diffs = np.diff(errs)
            noise = float(np.median(np.abs(diffs - np.median(diffs))) * 1.4826 / np.sqrt(2.0))
        else:
            noise = 0.0
        noise = max(noise, 0.03 * float(np.median(errs)))
        best_i = int(np.argmin(sm))
        best_epoch = int(eps[best_i])
        best_err = float(sm[best_i])
        # Earliest epoch already within noise of the smoothed best: past this point
        # more training buys nothing — the efficient stopping epoch.
        band = best_err + noise
        rec_i = next((i for i in range(n) if sm[i] <= band), best_i)
        rec_epoch = int(eps[rec_i])
        # Mean of the last quartile (not the lone endpoint) so a single noisy final
        # eval can't masquerade as an overfitting trend.
        q = max(1, n // 4)
        tail_err = float(np.mean(sm[-q:]))
        last_epoch = int(eps[-1])
        noise_band = max(2.0 * noise, 0.08 * best_err)
        if best_i >= n - 2 and sm[-1] <= sm[max(0, n - 3)] + 1e-9:
            verdict = (
                f"UNDERFITTING — smoothed held-out error still falling at epoch {last_epoch}; "
                f"train longer (raise BEHAVEAGENT_POSE_CROP_EPOCHS above {max_epochs})"
            )
        elif tail_err - best_err > noise_band:
            verdict = (
                f"OVERFITTING past epoch {rec_epoch} — smoothed held-out error rises "
                f"{100 * (tail_err - best_err) / max(best_err, 1e-9):.0f}% (beyond the "
                f"~{100 * noise:.2f}% noise) by epoch {last_epoch}; cap crop epochs near {rec_epoch}"
            )
        else:
            verdict = (
                f"WELL-CALIBRATED — held-out error plateaus near {100 * avg[rec_epoch]:.2f}% from "
                f"epoch ~{rec_epoch}; the swing out to epoch {last_epoch} is within the "
                f"~{100 * noise:.2f}% noise (not overfitting). Cap crop epochs near {rec_epoch} "
                f"for the same accuracy in less time"
            )
        lines = [
            f"[validation] k-fold crop-pose calibration ({k} folds) — "
            f"held-out keypoint error as % of object size (lower is better):",
            f"  {'epoch':>6}  {'val_err':>9}",
        ]
        for idx, e in enumerate(epochs_sorted):
            if idx == rec_i and idx == best_i:
                mark = "   <- best / recommended stop"
            elif idx == rec_i:
                mark = "   <- recommended stop"
            elif idx == best_i:
                mark = "   <- best"
            else:
                mark = ""
            lines.append(f"  {e:>6}  {100 * avg[e]:>8.2f}%{mark}")
        if fold_summaries:
            spread = "  ".join(
                f"f{s['fold']}={s['best_epoch']}({100 * s['best_err']:.1f}%)" for s in fold_summaries
            )
            lines.append(f"  per-fold best epochs: {spread}")
        lines.append(
            f"  noise ~{100 * noise:.2f}%  |  best {100 * avg[best_epoch]:.2f}% @ epoch {best_epoch}"
            f"  |  recommended stop ~epoch {rec_epoch} ({100 * avg[rec_epoch]:.2f}%)"
        )
        lines.append(f"  VERDICT: {verdict}")
        self._log("\n".join(lines))
        return {
            "ran": True,
            "folds": k,
            "best_epoch": int(best_epoch),
            "best_error": float(avg[best_epoch]),
            "recommended_epoch": int(rec_epoch),
            "noise": float(noise),
            "curve": {int(e): float(avg[e]) for e in epochs_sorted},
            "fold_summaries": fold_summaries,
            "verdict": verdict,
        }

    def _rescore_crop_pose_candidates(
        self,
        run: TrainingRun,
        validation_candidates: list[dict],
        final_validation_scorer,
        output_dir: str | None,
        artifact_prefix: str | None,
    ) -> list[dict]:
        """Choose among shortlisted checkpoints with full validation when available."""
        final_validation_history = []
        if final_validation_scorer is None or not validation_candidates:
            return final_validation_history
        model = run.model
        final_best: dict | None = None
        self._log(
            f"[validation] rescoring top {len(validation_candidates)} crop-pose checkpoint candidate(s) "
            "with full unified validation"
        )
        for candidate in validation_candidates:
            try:
                model.load_state_dict(candidate["state"])
                final_metrics = self._crop_pose_eval_unified_validation(
                    final_validation_scorer,
                    model,
                    epoch=int(candidate["epoch"]),
                    train_loss=float(candidate["metrics"].get("train_loss", float("nan"))),
                    output_dir=output_dir,
                    artifact_prefix=artifact_prefix,
                    final=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Full crop-pose validation scorer failed for candidate epoch {candidate['epoch']}: {exc}"
                ) from exc
            final_entry = {
                "candidate_epoch": int(candidate["epoch"]),
                "probe_score": float(candidate["score"]),
                **final_metrics,
            }
            final_validation_history.append(final_entry)
            if self._crop_pose_unified_validation_is_better(
                final_metrics,
                None if final_best is None else final_best["metrics"],
                min_delta=0.0,
            ):
                final_best = {
                    "epoch": int(candidate["epoch"]),
                    "score": float(final_metrics.get("score", float("nan"))),
                    "metrics": dict(final_metrics),
                    "state": candidate["state"],
                }
        if final_best is not None:
            run.select(final_best["epoch"], final_best["score"], final_best["metrics"], final_best["state"])
            selection_metric_name = str(final_best["metrics"].get("selection_metric_name", run.metric_name))
            run.metric_name = selection_metric_name
            self._log(
                "crop pose: full validation selected epoch "
                f"{run.best_epoch} ({selection_metric_name}={run.best_metric:.5f})"
            )
        return final_validation_history

    def _save_crop_pose_epoch_checkpoint(
        self,
        model,
        output_dir: str | os.PathLike,
        artifact_prefix: str,
        *,
        epoch: int,
        loss: float,
        best_loss: float,
        best_epoch: int,
        validation_error: float | None = None,
        best_validation_error: float | None = None,
        validation_metrics: dict | None = None,
        best_validation_metrics: dict | None = None,
        selection_metric: float | None = None,
        selection_metric_name: str | None = None,
    ) -> str | None:
        if torch is None or model is None or not output_dir or not artifact_prefix:
            return None
        prefix = str(artifact_prefix).strip() or "behaveagent"
        checkpoint_dir = os.path.join(str(output_dir), f"{prefix}_behaveagent_crop_pose_checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{int(epoch):06d}.pt")
        payload = {
            "format": "behaveagent_crop_pose_epoch_checkpoint_v1",
            "epoch": int(epoch),
            "loss": float(loss),
            "best_loss": float(best_loss),
            "best_epoch": int(best_epoch),
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        }
        if validation_error is not None:
            payload["validation_error"] = float(validation_error)
        if best_validation_error is not None:
            payload["best_validation_error"] = float(best_validation_error)
        if validation_metrics:
            payload["validation_metrics"] = validation_metrics
        if best_validation_metrics:
            payload["best_validation_metrics"] = best_validation_metrics
        if selection_metric is not None:
            payload["selection_metric"] = float(selection_metric)
        if selection_metric_name:
            payload["selection_metric_name"] = str(selection_metric_name)
        torch.save(payload, checkpoint_path)

        manifest_path = os.path.join(checkpoint_dir, "manifest.json")
        manifest = {
            "format": "behaveagent_crop_pose_checkpoint_manifest_v1",
            "artifact_prefix": prefix,
            "checkpoints": [],
        }
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    existing = json.load(f)
                if isinstance(existing, dict):
                    manifest.update(existing)
            except Exception:
                pass
        entries = [
            entry
            for entry in (manifest.get("checkpoints") or [])
            if int(entry.get("epoch", -1)) != int(epoch)
        ]
        entries.append(
            {
                "epoch": int(epoch),
                "path": os.path.basename(checkpoint_path),
                "loss": float(loss),
                "best_loss": float(best_loss),
                "best_epoch": int(best_epoch),
            }
        )
        if validation_error is not None:
            entries[-1]["validation_error"] = float(validation_error)
        if best_validation_error is not None:
            entries[-1]["best_validation_error"] = float(best_validation_error)
        if validation_metrics:
            entries[-1]["validation_metrics"] = validation_metrics
        if best_validation_metrics:
            entries[-1]["best_validation_metrics"] = best_validation_metrics
        if selection_metric is not None:
            entries[-1]["selection_metric"] = float(selection_metric)
        if selection_metric_name:
            entries[-1]["selection_metric_name"] = str(selection_metric_name)
        manifest["format"] = "behaveagent_crop_pose_checkpoint_manifest_v1"
        manifest["artifact_prefix"] = prefix
        manifest["checkpoints"] = sorted(entries, key=lambda entry: int(entry["epoch"]))
        atomic_write_json(manifest_path, manifest, sort_keys=True)
        return checkpoint_path
