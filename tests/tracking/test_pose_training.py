"""Training, validation and preview of pose models."""

import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from tools import test_behaveagent_model as preview
from tools.interactive.behaveagent_pose import _anchor_observations
from tools.interactive.behaveagent_pose.backend import BehaveAgentPoseTracker
from tools.interactive.behaveagent_pose.core import (
    _behaveagent_focal_loss,
    _gather_perm,
    _hungarian_match_keypoints,
    _PoseObservation,
    torch,
)
from tools.interactive.behaveagent_pose.crop_pose import BehaveAgentCropPoseMixin
from tools.interactive.behaveagent_pose.validation import score_pose_predictions
from tools.interactive.dense_tracking import DenseTrackingResult
from tools.train_reviewed_anchor_model import discover_reviewed_training_sets

# Training iterations


@pytest.mark.parametrize("precision", ["bfloat16", "float16"])
@pytest.mark.parametrize("peak_target", [0.0, 1.0])
def test_heatmap_loss_at_confident_peaks_is_finite_in_mixed_precision(precision, peak_target):
    if torch is None or not torch.cuda.is_available():
        pytest.skip("Mixed precision training uses CUDA")
    if precision == "bfloat16" and not torch.cuda.is_bf16_supported():
        pytest.skip("This GPU lacks bfloat16")
    dtype = getattr(torch, precision)
    target = torch.tensor([[[[peak_target, 0.0], [0.5, 1.0]]]], device="cuda")
    logits = torch.tensor([[[[9.0, -3.0], [0.0, 2.0]]]], device="cuda", dtype=dtype, requires_grad=True)
    reference = logits.detach().float().requires_grad_()
    expected = _behaveagent_focal_loss(reference, target)
    expected.backward()
    with torch.amp.autocast("cuda", dtype=dtype):
        actual = _behaveagent_focal_loss(logits, target)
    actual.backward()
    assert torch.isfinite(actual)
    assert torch.isfinite(logits.grad).all()
    torch.testing.assert_close(actual.float(), expected)
    torch.testing.assert_close(logits.grad, reference.grad.to(dtype))


def test_training_iteration_entry_records_batch_metadata():
    tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)

    entry = tracker._training_iteration_entry(
        phase="crop_pose",
        epoch=2,
        epochs=10,
        batch=3,
        batches_per_epoch=7,
        iteration=10,
        iterations=70,
        loss=0.125,
        lr=3e-4,
        elapsed_sec=1.5,
    )

    assert entry["phase"] == "crop_pose"
    assert entry["epoch"] == 2
    assert entry["batch"] == 3
    assert entry["batches_per_epoch"] == 7
    assert entry["iteration"] == 10
    assert entry["iterations"] == 70
    assert entry["loss"] == 0.125
    assert entry["lr"] == 3e-4
    assert entry["elapsed_sec"] == 1.5


def test_training_iteration_progress_is_throttled():
    tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
    tracker.training_iteration_progress_interval_sec = 1.0
    tracker._training_progress_last_emit_time = {}
    emitted = []
    tracker._emit_ui_progress = lambda stage, **payload: emitted.append((stage, payload))

    tracker._emit_training_iteration_progress(
        phase="detector",
        entry={
            "epoch": 1,
            "epochs": 5,
            "batch": 1,
            "batches_per_epoch": 4,
            "iteration": 1,
            "iterations": 20,
            "loss": 1.0,
            "lr": 3e-4,
        },
        best_loss=1.0,
        now=10.0,
    )
    tracker._emit_training_iteration_progress(
        phase="detector",
        entry={
            "epoch": 1,
            "epochs": 5,
            "batch": 2,
            "batches_per_epoch": 4,
            "iteration": 2,
            "iterations": 20,
            "loss": 0.8,
            "lr": 3e-4,
        },
        best_loss=1.0,
        now=10.1,
    )
    tracker._emit_training_iteration_progress(
        phase="detector",
        entry={
            "epoch": 1,
            "epochs": 5,
            "batch": 3,
            "batches_per_epoch": 4,
            "iteration": 3,
            "iterations": 20,
            "loss": 0.7,
            "lr": 3e-4,
        },
        best_loss=1.0,
        now=10.2,
        force=True,
    )

    assert len(emitted) == 2
    assert emitted[0][0] == "training"
    assert emitted[0][1]["iteration"] == 1
    assert emitted[0][1]["current"] == 1
    assert emitted[0][1]["total"] == 20
    assert emitted[1][1]["iteration"] == 3
    assert emitted[1][1]["iteration_progress"]


@pytest.fixture
def tiny_detector(monkeypatch):
    if torch is None or not torch.cuda.is_available():
        pytest.skip("The training smoke test uses CUDA")
    for option, value in {
        "DETECTOR_BACKBONE": "none",
        "BACKBONE": "none",
        "CROP_BACKBONE": "none",
        "EPOCHS": "2",
        "INPUT_SIZE": "96",
        "HEATMAP_SIZE": "24",
        "BATCH_SIZE": "4",
        "DATALOADER_WORKERS": "0",
        "DETECTOR_VALIDATE": "1",
        "DETECTOR_VALIDATION_MODE": "holdout",
    }.items():
        monkeypatch.setenv("BEHAVEAGENT_POSE_" + option, value)

    tracker = BehaveAgentPoseTracker()
    frames = {i: np.zeros((96, 96, 3), dtype=np.uint8) for i in range(10)}
    observations = {}
    for i in frames:
        center = np.array([40 + i, 50], dtype=np.float32)
        observations[i] = [_PoseObservation(center[None], np.ones(1, dtype=bool), center)]
    return tracker, frames, observations


@pytest.mark.parametrize("recovers", [False, True])
def test_detector_requires_a_valid_checkpoint_when_validation_is_enabled(
    monkeypatch, tiny_detector, recovers
):
    tracker, frames, observations = tiny_detector
    invalid = {"score": np.nan}
    valid = {"score": 0.1, "center_pck_auc": 0.9}
    evaluate = Mock(side_effect=[invalid, valid if recovers else invalid])
    monkeypatch.setattr(tracker, "_detector_val_metrics", evaluate)

    def train():
        return tracker._train(frames, observations, num_keypoints=1, max_objects=1, detector_only=True)

    if recovers:
        result = train()
        assert result["trained"]
        assert result["detector"]["best_epoch"] == 2
        assert result["detector"]["validation"]["eval_count"] == 1
    else:
        with pytest.raises(RuntimeError, match=r"Detector validation.+valid checkpoint"):
            train()
    assert evaluate.call_count == 2


@pytest.mark.parametrize("failure", ["loss", "gradient"])
def test_training_cannot_report_success_without_an_optimizer_step(monkeypatch, tiny_detector, failure):
    from tools.interactive.behaveagent_pose import detector_training

    tracker, frames, observations = tiny_detector
    monkeypatch.setenv("BEHAVEAGENT_POSE_DETECTOR_VALIDATE", "0")
    if failure == "loss":
        monkeypatch.setattr(
            detector_training, "_behaveagent_focal_loss", lambda pred, target: pred.sum() * np.nan
        )
    else:
        monkeypatch.setattr(
            torch.nn.utils, "clip_grad_norm_", lambda *args: torch.tensor(np.inf, device="cuda")
        )

    with pytest.raises(RuntimeError, match="no valid optimizer steps"):
        tracker._train(frames, observations, num_keypoints=1, max_objects=1, detector_only=True)


@pytest.mark.parametrize("phase", ["detector", "crop_pose"])
def test_patience_and_lr_advance_only_on_valid_evaluations(tiny_detector, phase):
    from tools.interactive.behaveagent_pose.training import TrainingRun

    tracker, _, _ = tiny_detector
    tracker.epochs = tracker.crop_epochs = 6
    tracker.detector_lr_plateau_enabled = tracker.crop_lr_plateau_enabled = True
    tracker.detector_lr_plateau_patience = tracker.crop_lr_plateau_patience = 0
    tracker.detector_lr_plateau_factor = tracker.crop_lr_plateau_factor = 0.5
    model = torch.nn.Linear(1, 1, bias=False, device="cuda")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.10)
    run = TrainingRun(
        tracker,
        model,
        optimizer,
        phase=phase,
        batches_per_epoch=1,
        validation_enabled=True,
        validation_config={"eval_every": 3, "warmup_epochs": 0, "patience": 1},
        metric_name="validation_loss",
    )
    assert [i for i in range(1, 7) if run.needs_validation(i)] == [1, 3, 6]
    initial = model.weight.detach().clone()
    score = {"score": 0.5, "center_pck_auc": 0.5}

    run.record_epoch(1, 0.8, score)
    with torch.no_grad():
        model.weight.add_(1)
    # A lower training loss between evaluations must not replace a validated model.
    run.record_epoch(2, 0.1, None)
    assert not run.finish_epoch(2, 0.1)
    run.record_epoch(3, 0.09, score)
    assert run.finish_epoch(3, 0.09)
    assert run.best_epoch == 1
    assert run.best_train_epoch == 3
    assert run.lr_history == pytest.approx([0.10, 0.10, 0.05])
    assert run.validation_report()["eval_count"] == 2
    run.restore()
    torch.testing.assert_close(model.weight, initial)


def test_detector_success_does_not_hide_unavailable_pose_validation(tiny_detector, monkeypatch):
    tracker, frames, observations = tiny_detector
    monkeypatch.setenv("BEHAVEAGENT_POSE_DETECTOR_VALIDATE", "0")
    tracker.training_validation_mode = "external"
    tracker._single_keypoint_detector_center_active = False
    result = tracker._train(frames, observations, num_keypoints=1, max_objects=1)
    assert not result["trained"]
    assert result["reason"] == "validation_unavailable:missing_external_validation_frames"
    assert result["crop_pose"]["validation"]["enabled"] is False
    assert tracker._model is None and tracker._pose_model is None


def test_detector_fallback_cannot_reuse_a_previous_videos_pose_model(tiny_detector, monkeypatch):
    tracker, frames, observations = tiny_detector
    tracker._single_keypoint_detector_center_active = False
    tracker._pose_model = object()
    monkeypatch.setattr(
        tracker,
        "_train_crop_pose",
        lambda *args, **kwargs: {"trained": False, "reason": "insufficient_crop_samples"},
    )
    result = tracker._train(frames, observations, num_keypoints=1, max_objects=1)
    assert result["trained"] and not result["crop_pose"]["trained"]
    assert tracker._model is not None
    assert tracker._pose_model is None


def test_failed_pose_stage_leaves_no_partial_model_for_reuse(tiny_detector, monkeypatch):
    tracker, frames, observations = tiny_detector
    tracker._single_keypoint_detector_center_active = False
    monkeypatch.setattr(tracker, "_train_crop_pose", Mock(side_effect=RuntimeError("scorer failed")))
    with pytest.raises(RuntimeError, match="scorer failed"):
        tracker._train(frames, observations, num_keypoints=1, max_objects=1)
    assert tracker._model is None and tracker._pose_model is None


def test_calibration_does_not_score_an_untrained_fold(tiny_detector, monkeypatch):
    tracker, frames, observations = tiny_detector
    tracker.crop_epochs = 1
    monkeypatch.setattr(
        tracker, "_crop_pose_compute_loss", lambda model, images, *args: images.new_tensor(np.nan)
    )
    evaluate = Mock(return_value=0.5)
    monkeypatch.setattr(tracker, "_crop_pose_val_error", evaluate)

    result = tracker._run_crop_pose_kfold_validation(frames, observations, sorted(frames), 1, 48.0, 2)
    assert not result["ran"]
    evaluate.assert_not_called()


def _samples(points):
    return SimpleNamespace(samples=[{"points": p, "valid": np.isfinite(p).all(-1)} for p in points])


@pytest.mark.parametrize("groups", [[[1, 2]], [[1, 2], [3, 4]], [[1, 2, 3]], "all"])
def test_structural_supervision_is_independent_of_anonymous_slot_order(groups):
    tracker = BehaveAgentPoseTracker(backbone_name="none")
    tracker.keypoint_order_fixed = groups != "all"
    tracker._unordered_keypoint_groups = [] if groups == "all" else groups
    tracker.anchor_bone_loss_weight = 0.1
    order = np.arange(5)
    for group in [list(range(5))] if groups == "all" else groups:
        order[group] = group[::-1]
    anchors = np.tile(np.float32([[0, 0], [5, 2], [10, 2], [12, 2], [21, 0]]), (5, 1, 1))
    anchors[0, 1] = np.nan
    anchors[1, 3] = np.nan
    shuffled = anchors.copy()
    shuffled[1:] = anchors[1:, order]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target = torch.tensor(np.nan_to_num(anchors), device=device)
    valid = torch.isfinite(torch.tensor(anchors, device=device)).all(dim=-1)
    delta = torch.tensor([[1.0, 0.0], [-2.0, 1.0], [0.0, 1.5], [1.0, 2.0], [1.0, 3.0]], device=device)

    def evaluate(points, indices):
        tracker._compute_crop_skeleton_bones(_samples(points), 5)
        pred = (target + delta).requires_grad_()
        loss = tracker._anchor_bone_vector_loss(pred[:, indices], target[:, indices], valid[:, indices])
        loss.backward()
        return loss.detach(), pred.grad

    ref = evaluate(anchors, np.arange(5))
    assert float(ref[0]) > 0
    torch.testing.assert_close(evaluate(shuffled, np.arange(5)), ref)
    torch.testing.assert_close(evaluate(anchors, order), ref)


def test_fixed_geometry_stays_local_and_disconnected_labels_have_no_edge():
    tracker = BehaveAgentPoseTracker(backbone_name="none")
    tracker.keypoint_order_fixed = True
    tracker._unordered_keypoint_groups = []
    anchors = np.float32([[[0, 0], [3, 0], [1, 0], [np.nan, np.nan]]])
    tracker._compute_crop_skeleton_bones(_samples(anchors), 4)
    assert tracker._crop_skeleton_bones == [(0, 2), (2, 1)]


def test_unmatched_points_are_zero_even_with_nan_padding():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    values = torch.tensor([[[[float("nan"), 0.0], [1.0, 3.0]]]], device=device, requires_grad=True)
    perm = torch.tensor([[[-1, 1]]], device=device)
    matched = _gather_perm(values, perm)
    assert matched.tolist() == [[[[0.0, 0.0], [1.0, 3.0]]]]
    matched.sum().backward()
    assert values.grad.tolist() == [[[[0.0, 0.0], [1.0, 1.0]]]]


def test_tied_assignment_is_independent_of_target_order():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pred = torch.zeros((1, 1, 2, 2), device=device)
    target = torch.tensor([[[[2.0, 1.0], [-2.0, 1.0]]]], device=device)
    valid = torch.ones((1, 1, 2), device=device)

    def align(points):
        perm = _hungarian_match_keypoints(pred, points, valid, valid[..., 0])
        return _gather_perm(points, perm)

    torch.testing.assert_close(align(target), align(target.flip(2)))


def test_each_fold_uses_only_its_training_geometry(tiny_detector, monkeypatch):
    tracker, frames, observations = tiny_detector
    tracker.crop_epochs = 1
    marker = [(8, 9)]
    tracker._crop_skeleton_bones = marker
    fitted, seen = [], []

    def fit(model, dataset, count):
        train = {s["frame_idx"] for s in dataset.samples}
        fitted.append(train)
        model._crop_skeleton_bones = train

    def step(model, *args, **kwargs):
        seen.append(model._crop_skeleton_bones)
        return torch.tensor(float("nan"), device=model.device)

    monkeypatch.setattr(type(tracker), "_compute_crop_skeleton_bones", fit)
    monkeypatch.setattr(type(tracker), "_crop_pose_batch_loss", step)
    tracker._run_crop_pose_kfold_validation(frames, observations, sorted(frames), 1, 48.0, 2)
    assert len(fitted) == 2
    assert fitted[0].isdisjoint(fitted[1]) and fitted[0] | fitted[1] == set(frames)
    assert all(g in fitted for g in seen) and all(g in seen for g in fitted)
    assert tracker._crop_skeleton_bones is marker


# Batch size
# Retry oversized pose batches while retaining every crop in order.


class _FakeTracker(BehaveAgentCropPoseMixin):
    def __init__(self, fits: int):
        self.device = "cpu"
        self.fits = fits
        self.batches: list[int] = []
        self.messages: list[str] = []

    def _log(self, message):
        self.messages.append(message)

    def _run_offline_fast_pose_crop_tensor_batch_once(
        self, jobs, job_indices, batch_cpu, diag, *, non_blocking=False
    ):
        if len(job_indices) > self.fits:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.69 GiB")
        assert len(batch_cpu) == len(job_indices)
        self.batches.append(len(job_indices))
        for idx in job_indices:
            jobs[idx]["pose_result"] = idx


def test_oom_splits_batches_until_they_fit_and_remembers_the_size():
    tracker = _FakeTracker(fits=3)
    jobs = [{} for _ in range(16)]
    diag = {}
    tracker._run_offline_fast_pose_crop_tensor_batch(jobs, list(range(16)), np.zeros((16, 1)), diag)
    assert [job["pose_result"] for job in jobs] == list(range(16))  # every crop predicted once, in order
    assert max(tracker.batches) <= 3 and sum(tracker.batches) == 16
    assert tracker._oom_batch_cap == 2 and diag["oom_splits"] >= 1
    tracker.batches.clear()
    jobs = [{} for _ in range(8)]
    tracker._run_offline_fast_pose_crop_tensor_batch(jobs, list(range(8)), np.zeros((8, 1)), {})
    assert tracker.batches == [2, 2, 2, 2]  # later batches start at the size that fitted


def test_oom_on_a_single_crop_and_other_errors_are_raised():
    with pytest.raises(torch.OutOfMemoryError):
        _FakeTracker(fits=0)._run_offline_fast_pose_crop_tensor_batch([{}], [0], np.zeros((1, 1)), {})

    class Broken(_FakeTracker):
        def _run_offline_fast_pose_crop_tensor_batch_once(self, *args, **kwargs):
            raise ValueError("not a memory problem")

    with pytest.raises(ValueError):
        Broken(fits=8)._run_offline_fast_pose_crop_tensor_batch([{}, {}], [0, 1], np.zeros((2, 1)), {})


# Validation


class CropPoseValidationSelectionTests(unittest.TestCase):
    @staticmethod
    def _observation(offset_x: float = 0.0) -> _PoseObservation:
        points = np.asarray(
            [[20.0 + offset_x, 30.0], [40.0 + offset_x, 35.0], [60.0 + offset_x, 40.0]],
            dtype=np.float32,
        )
        return _PoseObservation(
            keypoints=points,
            valid=np.ones(3, dtype=bool),
            center=points[1].copy(),
            object_bbox=np.asarray([10.0 + offset_x, 10.0, 80.0 + offset_x, 70.0], dtype=np.float32),
        )

    def test_production_pose_scorer_is_perfect_for_exact_prediction(self):
        observation = self._observation()
        metrics = score_pose_predictions(
            {7: [observation]},
            {7: [{"score": 0.9, "keypoints": observation.keypoints.copy()}]},
            [7],
        )

        overall = metrics["normal"]["overall"]
        self.assertAlmostEqual(overall["oks_voc"]["mAP"], 1.0)
        self.assertAlmostEqual(overall["oks_voc"]["mAR"], 1.0)
        self.assertAlmostEqual(overall["mOKS"], 1.0)
        self.assertAlmostEqual(overall["pck"]["5.0"], 1.0)
        self.assertAlmostEqual(overall["keypoint_recall"], 1.0)
        self.assertAlmostEqual(overall["instance_recall"], 1.0)
        self.assertAlmostEqual(overall["median_error_px"], 0.0)

    def test_production_pose_scorer_counts_missing_prediction_as_failure(self):
        observation = self._observation()
        metrics = score_pose_predictions({3: [observation]}, {3: []}, [3])

        overall = metrics["normal"]["overall"]
        self.assertAlmostEqual(overall["oks_voc"]["mAP"], 0.0)
        self.assertAlmostEqual(overall["keypoint_recall"], 0.0)
        self.assertAlmostEqual(overall["instance_recall"], 0.0)

    def test_normal_tracker_builds_full_frame_validation_scorer(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.training_validation_selection_metric = "mAP"
        observation = self._observation()
        tracker._predict_frame = lambda frame, max_objects, proposal_hints, frame_idx: [
            {"score": 0.95, "keypoints": observation.keypoints.copy()}
        ]
        scorer = tracker._build_crop_pose_production_validation_scorer(
            {11: np.zeros((96, 96, 3), dtype=np.uint8)},
            {11: [observation]},
            [11],
        )

        raw_metrics = scorer(tracker, {"epoch": 1})
        selection = tracker._crop_pose_unified_validation_metrics(
            raw_metrics,
            epoch=1,
            train_loss=2.0,
        )

        self.assertEqual(selection["selection_metric_name"], "validation_mAP_loss")
        self.assertAlmostEqual(selection["selection_value"], 1.0)
        self.assertAlmostEqual(selection["score"], 0.0)

    def test_holdout_validation_fails_closed_when_split_is_impossible(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.crop_size = 64
        tracker.crop_heatmap_size = 32
        tracker.crop_sigma = 2.0
        tracker.training_validation_mode = "holdout"
        tracker.training_validation_enabled = True
        tracker.training_validation_fraction = 0.2
        tracker.training_validation_seed = 13
        tracker.training_validation_eval_every = 10
        tracker.training_validation_patience = 6
        tracker.training_validation_warmup_epochs = 20
        tracker._log = lambda *_args, **_kwargs: None
        observation = self._observation()

        result = tracker._train_crop_pose(
            {
                0: np.zeros((96, 96, 3), dtype=np.uint8),
                1: np.zeros((96, 96, 3), dtype=np.uint8),
            },
            {0: [observation], 1: [observation]},
            [0, 1],
            num_keypoints=3,
            min_crop_side=64.0,
        )

        self.assertFalse(result["trained"])
        self.assertTrue(result["reason"].startswith("validation_unavailable:"))

    def test_invalid_validation_mode_fails_closed(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.training_validation_mode = "typo"
        tracker.training_validation_enabled = True

        with self.assertRaisesRegex(ValueError, "Unsupported crop-pose validation mode"):
            tracker._crop_pose_validation_config()

    def test_unified_validation_metrics_use_map_as_loss(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.training_validation_selection_metric = "mAP"

        metrics = tracker._crop_pose_unified_validation_metrics(
            {
                "normal": {
                    "overall": {
                        "oks_voc": {"mAP": 0.42, "mAR": 0.50},
                        "mOKS": 0.61,
                        "pck": {"5.0": 0.72, "10.0": 0.84},
                        "keypoint_recall": 0.91,
                        "instance_recall": 0.96,
                        "median_error_px": 3.25,
                        "p95_error_px": 17.5,
                        "rmse_px": 8.0,
                    }
                }
            },
            epoch=7,
            train_loss=0.125,
        )

        self.assertEqual(metrics["source"], "unified_scorer")
        self.assertEqual(metrics["threshold"], "normal")
        self.assertEqual(metrics["selection_metric_name"], "validation_mAP_loss")
        self.assertAlmostEqual(metrics["selection_value"], 0.42)
        self.assertAlmostEqual(metrics["score"], 0.58)
        self.assertAlmostEqual(metrics["pck5"], 0.72)
        self.assertAlmostEqual(metrics["pck10"], 0.84)
        self.assertAlmostEqual(metrics["median_px"], 3.25)
        self.assertEqual(metrics["epoch"], 7)
        self.assertAlmostEqual(metrics["train_loss"], 0.125)

    def test_unified_validation_comparison_minimizes_score(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)

        self.assertTrue(
            tracker._crop_pose_unified_validation_is_better(
                {"score": 0.35, "selection_value": 0.65, "median_px": 4.0},
                {"score": 0.40, "selection_value": 0.60, "median_px": 2.0},
                0.0,
            )
        )
        self.assertFalse(
            tracker._crop_pose_unified_validation_is_better(
                {"score": 0.405, "selection_value": 0.595, "median_px": 1.0},
                {"score": 0.400, "selection_value": 0.600, "median_px": 2.0},
                0.01,
            )
        )


# Preview command
# Exercise the standalone pose preview with both saved annotation formats.


@pytest.fixture
def run_preview(monkeypatch, tmp_path):
    video = tmp_path / "input.avi"
    video.touch()
    monkeypatch.setattr(preview, "_video_total_frames", lambda path: (4, 64, 48, 20.0))
    received = {}

    def capture_inputs(self, **kwargs):
        received.update(kwargs)
        return DenseTrackingResult(True, kwargs["anchor_coords_array"].copy(), {}, None)

    monkeypatch.setattr(preview.BehaveAgentPoseTracker, "track", capture_inputs)

    def run(mode, payload, *flags):
        source = tmp_path / "sample.json"
        data = {"version": 1, "video_path": str(video), "label_order": ["nose"], **payload}
        source.write_text(json.dumps(data), encoding="utf-8")
        args = [mode, str(source), "--output-dir", str(tmp_path / "results"), "--no-overlay"]
        assert preview.main([*args, *flags]) == 0
        return received

    return run


@pytest.mark.parametrize(
    ("stored", "flags", "expected"),
    [(True, ["--fixed-identity"], False), (False, ["--permutation-invariant"], True), (True, [], True)],
)
def test_explicit_identity_overrides_saved_anchors(run_preview, stored, flags, expected):
    payload = {"anchors": {"0": [[1, 2]], "1": [[3, 4]]}, "permutation_invariant": stored}
    assert run_preview("--anchors", payload, *flags)["permutation_invariant"] is expected


def test_skipped_frames_cannot_change_the_holdout_split(run_preview):
    anchors = {"-1": [[2, 2]], "0": [[3, 4]], "1": [None], "2": [[4, 5]], "4": [[5, 6]]}
    inputs = run_preview("--anchors", {"anchors": anchors}, "--holdout-every", "2")
    np.testing.assert_array_equal(inputs["anchor_coords_array"][0], [3, 4])
    assert np.isnan(inputs["anchor_coords_array"][1:]).all()


def test_holdout_prevents_box_only_training_and_preserves_evaluation_data(tmp_path, run_preview):
    coords = np.arange(8, dtype=np.float32).reshape(4, 1, 2)
    boxes = np.tile([0, 0, 12, 14], (4, 1))
    np.save(tmp_path / "points.npy", coords)
    np.save(tmp_path / "boxes.npy", boxes)
    payload = {
        "anchor_coords_path": str(tmp_path / "points.npy"),
        "object_boxes_path": str(tmp_path / "boxes.npy"),
        "sampled_frame_indices": [0, 1, 2, 3],
        "permutation_invariant": True,
    }
    inputs = run_preview("--review-bundle", payload, "--fixed-identity", "--holdout-every", "2")
    observations = _anchor_observations(
        inputs["anchor_coords_array"].reshape(4, 1, 2), [[0]], object_boxes=inputs["object_boxes_array"]
    )
    assert set(observations) == {0, 2}
    assert inputs["permutation_invariant"] is False
    np.testing.assert_array_equal(inputs["object_boxes_array"][::2, 0], boxes[::2])
    np.testing.assert_array_equal(np.load(tmp_path / "boxes.npy"), boxes)
    evaluation = tmp_path / "results" / "sample_behaveagent_pose_eval_anchors.npy"
    np.testing.assert_array_equal(np.load(evaluation), coords[:, 0])


def test_bundle_frame_indices_are_clipped_to_the_selected_video(tmp_path, run_preview):
    np.save(tmp_path / "points.npy", np.arange(12).reshape(6, 2))
    payload = {"anchor_coords_path": str(tmp_path / "points.npy"), "sampled_frame_indices": [0, 1, 2, 5]}
    inputs = run_preview("--review-bundle", payload, "--holdout-every", "2")
    assert np.isnan(inputs["anchor_coords_array"][1]).all()


def test_artifact_prefix_stays_inside_preview_directory(tmp_path, run_preview):
    payload = {"anchors": {"0": [[1, 2]]}, "artifact_prefix": "../sample"}
    inputs = run_preview("--anchors", payload)
    assert "/" not in inputs["artifact_prefix"]
    assert not list(tmp_path.glob("*.npy"))
    assert len(list((tmp_path / "results").glob("*.npy"))) == 3


def test_preview_options_leave_unspecified_pose_settings_intact(monkeypatch):
    settings = {"BEHAVEAGENT_POSE_INPUT_SIZE": "256"}
    monkeypatch.setattr(preview.os, "environ", settings)
    args = preview._parse_args(
        [
            "--debug-crops",
            "--debug-crop-limit",
            "0",
            "--infer-crop-match-margin",
            "0.2",
            "--no-infer-crop-match",
        ]
    )
    preview._apply_pose_options(args)
    assert settings == {
        "BEHAVEAGENT_POSE_INPUT_SIZE": "256",
        "BEHAVEAGENT_POSE_DEBUG_CROPS": "1",
        "BEHAVEAGENT_POSE_DEBUG_CROP_LIMIT": "0",
        "BEHAVEAGENT_POSE_INFER_CROP_MATCH_MARGIN": "0.2",
        "BEHAVEAGENT_POSE_INFER_CROP_MATCH_TRAIN_SCALE": "0",
    }


def test_anchor_report_counts_ties_and_ignores_incomplete_frames(capsys):
    anchors = np.array([[0, 0, 4, 0], [1, 0, 1, 0], [1, 0, 2, 0], [0, 0, 1, 1]])
    predictions = np.array([[4, 0, 0, 0], [1, 0, 1, 0], [1, 0, 2, 0], [0, 0, np.inf, 1]])
    preview._print_anchor_error_report(predictions, anchors, ["a", "b"])
    report = capsys.readouterr().out
    assert "identity_best=2/3, identity_mean=1.33px, best_any_perm_mean=0.00px" in report
    assert "inf" not in report


# Training from reviewed anchors


def _write_video(path: Path, frames: int = 6) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 24))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
    writer.release()


def test_discovers_latest_cumulative_reviewed_anchors_with_canonical_labels(tmp_path):
    experiment = tmp_path / "experiment"
    video_dir = experiment / "long_term_memory" / "coordinates" / "video_a"
    video_dir.mkdir(parents=True)
    video_path = experiment / "video_a.avi"
    _write_video(video_path)

    initial = np.full((6, 10), np.nan, dtype=np.float32)
    initial[0] = np.arange(10, dtype=np.float32)
    detector = initial.copy()
    detector[2] = np.arange(10, dtype=np.float32) + 20
    keypoint = detector.copy()
    keypoint[4, :4] = np.arange(4, dtype=np.float32) + 40
    raw_unreviewed = np.full((6, 10), 999.0, dtype=np.float32)

    np.save(video_dir / "video_a_reviewed_sparse_anchors.npy", initial)
    detector_path = video_dir / "video_a_iterative_merged_detector_round1_anchors.npy"
    keypoint_path = video_dir / "video_a_iterative_merged_keypoint_round1_anchors.npy"
    np.save(detector_path, detector)
    np.save(keypoint_path, keypoint)
    np.save(video_dir / "video_a_iterative_round2_anchors.npy", raw_unreviewed)
    os.utime(detector_path, (1, 1))
    os.utime(keypoint_path, (2, 2))

    tracking_objects = [
        {
            "name": "mouse",
            "phrase": "the mouse",
            "keypoints": [
                {"name": "nose"},
                {"name": "ear1"},
                {"name": "ear2"},
                {"name": "body_center"},
                {"name": "tail_base"},
            ],
        }
    ]
    bundle = {
        "video_path": str(video_path),
        # Refinement aliases can differ from the canonical tracking labels.
        "label_order": ["mouse_nose", "mouse_a", "mouse_b", "mouse_body_center", "mouse_tail_base"],
        "tracking_objects": tracking_objects,
    }
    (video_dir / "video_a_anchor_review.json").write_text(json.dumps(bundle), encoding="utf-8")

    datasets, schema = discover_reviewed_training_sets(experiment)

    assert schema == tracking_objects
    assert len(datasets) == 1
    dataset = datasets[0]
    assert dataset.anchor_path == keypoint_path.resolve()
    assert dataset.label_order == (
        "mouse_nose",
        "mouse_ear1",
        "mouse_ear2",
        "mouse_body_center",
        "mouse_tail_base",
    )
    assert dataset.anchor_frame_indices == (0, 2, 4)
    assert dataset.hard_frame_indices == (2, 4)


def test_falls_back_to_initial_reviewed_anchors(tmp_path):
    experiment = tmp_path / "experiment"
    video_dir = experiment / "long_term_memory" / "coordinates" / "video_a"
    video_dir.mkdir(parents=True)
    video_path = experiment / "video_a.avi"
    _write_video(video_path)
    anchors = np.full((6, 2), np.nan, dtype=np.float32)
    anchors[3] = [5.0, 6.0]
    initial_path = video_dir / "video_a_reviewed_sparse_anchors.npy"
    np.save(initial_path, anchors)
    (video_dir / "video_a_anchor_review.json").write_text(
        json.dumps(
            {
                "video_path": str(video_path),
                "label_order": ["mouse_nose"],
                "tracking_objects": [
                    {"name": "mouse", "phrase": "the mouse", "keypoints": [{"name": "nose"}]}
                ],
            }
        ),
        encoding="utf-8",
    )

    datasets, _schema = discover_reviewed_training_sets(experiment)

    assert datasets[0].anchor_path == initial_path.resolve()
    assert datasets[0].anchor_frame_indices == (3,)
    assert datasets[0].hard_frame_indices == ()


def test_registered_model_uses_the_reviewed_subject_and_landmarks(tmp_path, monkeypatch):
    from tools import train_reviewed_anchor_model as training
    from tools.interactive.dense_tracking import DenseTrackingResult

    experiment = tmp_path / "study"
    video_dir = experiment / "long_term_memory" / "coordinates" / "clip"
    video_dir.mkdir(parents=True)
    video = experiment / "clip.avi"
    _write_video(video)
    points = np.full((6, 2), np.nan, dtype=np.float32)
    points[[0, 3]] = [[2.0, 4.0], [7.0, 8.0]]
    np.save(video_dir / "clip_reviewed_sparse_anchors.npy", points)
    bundle = {
        "video_path": str(video),
        "tracking_objects": [{"name": "fish", "phrase": "a fish", "keypoints": [{"name": "head"}]}],
    }
    (video_dir / "clip_anchor_review.json").write_text(json.dumps(bundle))

    class Tracker:
        device = "cuda"

        def track(self, **kwargs):
            assert kwargs["label_order"] == ["fish_head"]
            model_path = Path(kwargs["output_dir"]) / "detector.pt"
            model_path.write_bytes(b"fixture")
            return DenseTrackingResult(True, points, {"model_path": str(model_path)})

    monkeypatch.setattr(training.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(training, "BehaveAgentPoseTracker", Tracker)
    args = training.build_parser().parse_args(
        [
            "--experiment-root",
            str(experiment),
            "--model-library",
            str(tmp_path / "models"),
        ]
    )
    result = training.train_and_register(args)
    card = json.loads(Path(result["model_card_path"]).read_text())
    assert Path(result["output_dir"]).name == "reviewed_shared_fish_1kp"
    assert "fish" in card["title"] and "head" in card["description"]
    assert card["label_order"] == ["fish_head"]
    assert "2 reviewed frames across 1 video" in card["reuse_notes"]
    assert "mouse" not in card["when_to_use"]
