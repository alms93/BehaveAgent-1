"""Shared optimizer and checkpoint rules for detector and crop-pose training."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Literal

import numpy as np

from tools.interactive.behaveagent_pose.core import torch

if TYPE_CHECKING:
    from tools.interactive.behaveagent_pose.backend import BehaveAgentPoseTracker


def apply_training_step(model, optimizer, loss) -> bool:
    """Only a finite loss and finite gradient norm count as a training iteration."""
    if not torch.isfinite(loss):
        return False
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not torch.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        return False
    optimizer.step()
    return True


class TrainingRun:
    """Own optimizer progress, validation decisions and checkpoint history for one network.

    Epochs are one-based, as in the saved reports. With validation on, patience
    counts successful evaluations, while warmup still counts training epochs.
    """

    def __init__(
        self,
        tracker: BehaveAgentPoseTracker,
        model,
        optimizer,
        *,
        phase: Literal["detector", "crop_pose"],
        batches_per_epoch: int,
        validation_enabled: bool,
        validation_config: dict,
        metric_name: str,
    ):
        self.tracker = tracker
        self.model = model
        self.optimizer = optimizer
        self.phase = phase
        self.batches_per_epoch = batches_per_epoch
        self.validate = validation_enabled
        self.metric_name = metric_name
        self.min_delta = float(os.environ.get("BEHAVEAGENT_POSE_MIN_DELTA", "1e-5"))
        if phase == "detector":
            self.epochs = tracker.epochs
            self.learning_rate = tracker.learning_rate
            self.patience = int(os.environ.get("BEHAVEAGENT_POSE_PATIENCE", "20"))
            self._better = tracker._detector_validation_is_better
            self._scope = "detector"
            self._log_prefix = ""
            self._label = "Detector"
            self._configure_plateau("detector", 15)
        else:
            self.epochs = tracker.crop_epochs
            self.learning_rate = tracker.crop_learning_rate
            self.patience = int(
                os.environ.get(
                    "BEHAVEAGENT_POSE_CROP_PATIENCE", os.environ.get("BEHAVEAGENT_POSE_PATIENCE", "40")
                )
            )
            self._better = tracker._crop_pose_unified_validation_is_better
            self._scope = "[crop pose]"
            self._log_prefix = "[crop pose] "
            self._label = "Crop-pose"
            self._configure_plateau("crop", 8)
        self.total_iterations = max(1, int(batches_per_epoch) * max(1, int(self.epochs)))
        self.eval_every = max(1, int(validation_config.get("eval_every", 10)))
        self.active_patience = (
            max(0, int(validation_config.get("patience", 6))) if self.validate else self.patience
        )
        self.warmup_epochs = (
            max(0, int(validation_config.get("warmup_epochs", 20 if phase == "detector" else 80)))
            if self.validate
            else 0
        )

        self.losses: list[float] = []
        self.iterations: list[dict] = []
        self.validation_history: list[dict] = []
        self.lr_history: list[float] = []
        self.lr_reductions: list[dict] = []
        self.best_loss = float("inf")
        self.best_train_epoch = -1
        self.best_metric = float("inf")
        self.best_epoch = -1
        self.best_state: dict | None = None
        self.best_metrics: dict | None = None
        self.last_metrics: dict | None = None
        self.no_improvement = 0
        self.stop_reason: str | None = None
        self.started = time.time()

    def _configure_plateau(self, prefix: str, default_patience: int) -> None:
        name = f"{prefix}_lr_plateau"
        self.plateau = {
            "enabled": bool(getattr(self.tracker, f"{name}_enabled", True)),
            "factor": float(getattr(self.tracker, f"{name}_factor", 0.5)),
            "patience": int(getattr(self.tracker, f"{name}_patience", default_patience)),
            "min_lr": float(getattr(self.tracker, f"{name}_min_lr", 0.0)),
        }
        self.scheduler = None
        if self.plateau["enabled"]:
            env_key = f"BEHAVEAGENT_POSE_{name.upper()}"
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=max(1e-3, min(0.999, self.plateau["factor"])),
                patience=max(0, self.plateau["patience"]),
                threshold=float(os.environ.get(f"{env_key}_THRESHOLD", "1e-4")),
                threshold_mode="rel",
                cooldown=max(0, int(os.environ.get(f"{env_key}_COOLDOWN", "0"))),
                min_lr=max(0.0, self.plateau["min_lr"]),
            )

    def step(self, epoch: int, batch: int, loss) -> float | None:
        """Return the loss of a completed optimizer update, or None for a skipped batch."""
        if not apply_training_step(self.model, self.optimizer, loss):
            return None
        value = float(loss.item())
        entry = self.tracker._training_iteration_entry(
            phase=self.phase,
            epoch=epoch,
            epochs=self.epochs,
            batch=batch,
            batches_per_epoch=self.batches_per_epoch,
            iteration=len(self.iterations) + 1,
            iterations=self.total_iterations,
            loss=value,
            lr=self._current_lr(),
            elapsed_sec=time.time() - self.started,
        )
        self.iterations.append(entry)
        self.tracker._emit_training_iteration_progress(
            phase=self.phase, entry=entry, best_loss=self.best_loss if np.isfinite(self.best_loss) else None
        )
        return value

    def needs_validation(self, epoch: int) -> bool:
        return self.validate and (epoch in (1, self.epochs) or epoch % self.eval_every == 0)

    def snapshot(self) -> dict:
        """Clone tensors so later optimizer steps cannot mutate a saved candidate."""
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def select(self, epoch: int, metric: float, metrics: dict | None, state: dict) -> None:
        self.best_metric = metric
        self.best_epoch = epoch
        self.best_metrics = dict(metrics) if metrics is not None else None
        self.best_state = state
        self.no_improvement = 0

    def record_epoch(self, epoch: int, loss: float, metrics: dict | None) -> float:
        """Select a checkpoint on the configured objective and update the learning rate."""
        self.losses.append(loss)
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.best_train_epoch = epoch
        if self.validate and metrics is None:
            # Training loss and validation scores are on different scales.
            # Neither the scheduler nor patience advances between evaluations.
            self.lr_history.append(self._current_lr())
            return self.lr_history[-1]
        if metrics is not None:
            metric = float(metrics["score"])
            self.last_metrics = dict(metrics)
            self.validation_history.append({"epoch": epoch, "train_loss": loss, **metrics})
            improved = self._better(metrics, self.best_metrics, self.min_delta)
        else:
            metric = loss
            improved = metric < self.best_metric - self.min_delta
        if improved:
            self.select(epoch, metric, metrics, self.snapshot())
        else:
            self.no_improvement += 1
        return self._update_lr(epoch, loss, metric)

    def _current_lr(self) -> float:
        return float(self.optimizer.param_groups[0].get("lr", self.learning_rate))

    def _update_lr(self, epoch: int, loss: float, metric: float) -> float:
        before = self._current_lr()
        if self.scheduler is not None:
            self.scheduler.step(metric)
        current = self._current_lr()
        self.lr_history.append(current)
        if current < before - 1e-15:
            self.lr_reductions.append(
                {
                    "epoch": epoch,
                    "from": before,
                    "to": current,
                    "loss": loss,
                    "metric": metric,
                    "metric_name": self.metric_name,
                }
            )
            self.tracker._log(
                f"{self._scope} lr plateau reduction at epoch {epoch}: "
                f"{before:.3g} -> {current:.3g} ({self.metric_name}={metric:.5f})"
            )
        return current

    def _emit_epoch(self, loss: float, *, stopped: bool = False) -> None:
        if self.iterations:
            self.tracker._emit_training_iteration_progress(
                phase=self.phase,
                entry=dict(self.iterations[-1]),
                best_loss=self.best_loss,
                epoch_loss=loss,
                early_stopped=stopped,
                force=True,
            )

    def finish_epoch(self, epoch: int, loss: float) -> bool:
        """Publish the epoch summary and return whether training should stop."""
        if epoch in (1, self.epochs) or epoch % 5 == 0:
            self._emit_epoch(loss)
        if (
            self.active_patience <= 0
            or epoch < self.warmup_epochs
            or self.no_improvement < self.active_patience
        ):
            return False
        unit = "validation eval(s)" if self.validate else "epochs"
        self.stop_reason = f"no_{self.metric_name}_improvement"
        self.tracker._log(
            f"{self._log_prefix}early stop at epoch {epoch}: no improvement for "
            f"{self.active_patience} {unit} "
            f"(best_{self.metric_name}={self.best_metric:.5f}@{self.best_epoch})"
        )
        self._emit_epoch(loss, stopped=True)
        return True

    def restore(self) -> None:
        """Only publish a model trained on at least one usable batch."""
        if not self.losses:
            raise RuntimeError(f"{self._label} training produced no valid optimizer steps.")
        if self.validate and (self.best_state is None or self.best_metrics is None):
            raise RuntimeError(
                f"{self._label} validation was enabled, but it did not select a valid checkpoint."
            )
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
            label = "crop pose" if self.phase == "crop_pose" else "detector"
            self.tracker._log(
                f"{label}: restored best checkpoint from epoch "
                f"{self.best_epoch} ({self.metric_name}={self.best_metric:.5f})"
            )

    def validation_report(self) -> dict:
        return {
            "enabled": self.validate,
            "history": self.validation_history,
            "eval_count": len(self.validation_history),
            "best_epoch": self.best_epoch if self.best_epoch > 0 else None,
            "best_metrics": self.best_metrics,
            "selection_metric_name": self.metric_name,
            "patience": self.active_patience,
            "eval_every": self.eval_every,
            "warmup_epochs": self.warmup_epochs,
        }

    def report(self) -> dict:
        return {
            "epochs": len(self.losses),
            "losses": self.losses,
            "iteration_history": self.iterations,
            "iteration_count": len(self.iterations),
            "total_iterations_planned": self.total_iterations,
            "best_epoch": self.best_epoch,
            "best_loss": self.best_loss,
            "selection_metric_name": self.metric_name,
            "best_selection_metric": self.best_metric,
            "early_stopped": self.stop_reason is not None,
            "early_stop_reason": self.stop_reason,
            "patience": self.patience,
            "learning_rate": float(self.learning_rate),
            "lr_plateau": {**self.plateau, "history": self.lr_history, "reductions": self.lr_reductions},
        }
