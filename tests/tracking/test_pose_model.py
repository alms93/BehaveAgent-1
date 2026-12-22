"""Pose model, detector and inference."""

import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

from interactive_tools import _split_into_training_groups
from tools.interactive.behaveagent_pose import (
    BehaveAgentPoseTracker,
    _anchor_observations,
    _crop_from_points,
    _infer_center_keypoint_indices,
    _infer_instance_groups,
)


class BehaveAgentPoseBackendTests(unittest.TestCase):
    def test_missing_scipy_preserves_greedy_matching_and_padded_slots(self):
        from tools.interactive.behaveagent_pose.core import _hungarian_match_keypoints

        device = "cuda" if torch.cuda.is_available() else "cpu"
        predictions = torch.tensor([[[[4.0, 0.0], [0.0, 1.0], [8.0, 0.0]]]], device=device)
        targets = predictions.flip(2)
        valid = torch.tensor([[[True, False, True]]], device=device)
        objects = torch.tensor([[True]], device=device)
        with mock.patch.dict("sys.modules", {"scipy.optimize": None}):
            assignment = _hungarian_match_keypoints(predictions, targets, valid, objects)
            pairs = BehaveAgentPoseTracker._linear_assignment(np.array([[1, 1, 3], [2, 4, 0]]))
        self.assertEqual(assignment.device, predictions.device)
        self.assertEqual(assignment.tolist(), [[[2, -1, 0]]])
        self.assertEqual(pairs, [(1, 2), (0, 0)])

    def test_saved_label_permutation_maps_reordered_keypoint_set(self):
        requested = [
            "mouse_body_center",
            "mouse_ear1",
            "mouse_ear2",
            "mouse_nose",
            "mouse_tail_base",
        ]
        saved = [
            "mouse_nose",
            "mouse_ear1",
            "mouse_ear2",
            "mouse_body_center",
            "mouse_tail_base",
        ]

        permutation = BehaveAgentPoseTracker._saved_label_permutation(requested, saved, 5)

        self.assertEqual(permutation, [3, 1, 2, 0, 4])
        self.assertIsNone(BehaveAgentPoseTracker._saved_label_permutation(saved, saved, 5))
        self.assertIsNone(
            BehaveAgentPoseTracker._saved_label_permutation(
                ["mouse_head", "mouse_ear1", "mouse_ear2", "mouse_nose", "mouse_tail_base"],
                saved,
                5,
            )
        )

    def test_saved_label_permutation_handles_multiple_instances(self):
        requested = ["m1_nose", "m1_ear", "m1_tail", "m2_nose", "m2_ear", "m2_tail"]
        saved = ["mouse_tail", "mouse_ear", "mouse_nose"]

        permutation = BehaveAgentPoseTracker._saved_label_permutation(requested, saved, 3)

        self.assertEqual(permutation, [2, 1, 0, 5, 4, 3])

    def test_model_card_runtime_layout_records_channel_permutation(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        saved = [
            "mouse_nose",
            "mouse_ear1",
            "mouse_ear2",
            "mouse_body_center",
            "mouse_tail_base",
        ]
        card = {
            "groups": [
                {
                    "label_order": saved,
                    "diagnostics": {"tracks": 1, "keypoints_per_object": 5},
                }
            ],
        }
        requested = [
            "mouse_body_center",
            "mouse_ear1",
            "mouse_ear2",
            "mouse_nose",
            "mouse_tail_base",
        ]

        layout, error = tracker._model_card_runtime_layout(card, requested)

        self.assertIsNone(error)
        self.assertEqual(layout[0]["channel_permutation"], [3, 1, 2, 0, 4])

        same_order, error = tracker._model_card_runtime_layout(card, saved)

        self.assertIsNone(error)
        self.assertIsNone(same_order[0]["channel_permutation"])

    def test_model_preview_uses_distinct_keypoint_colors_and_complete_legend(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        labels = ["mouse_nose", "mouse_body_center", "mouse_tail_base"]
        predictions = {
            0: [
                {
                    "bbox": [70.0, 80.0, 300.0, 240.0],
                    "keypoints": [[125.0, 140.0], [210.0, 165.0], [282.0, 190.0]],
                    "keypoint_labels": labels,
                }
            ]
        }
        frame = np.zeros((300, 520, 3), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = str(Path(temp_dir) / "preview.png")
            with (
                mock.patch.object(cv2, "putText", wraps=cv2.putText) as put_text,
                mock.patch.object(cv2, "circle", wraps=cv2.circle) as circle,
            ):
                tracker._render_model_preview_sheet(
                    frames_by_idx={0: frame},
                    predictions_by_frame=predictions,
                    output_path=output_path,
                    model_id="test-model",
                )
            rendered = cv2.imread(output_path, cv2.IMREAD_COLOR)

        self.assertIsNotNone(rendered)
        written_text = [str(call.args[1]) for call in put_text.call_args_list]
        for index, label in enumerate(labels, start=1):
            self.assertIn(f"K{index}  {label}", written_text)
            self.assertIn(f"K{index}", written_text)
        self.assertTrue(any("identity-free saved model preview" in text for text in written_text))
        self.assertTrue(any("NOT SUBJECT IDENTITIES" in text for text in written_text))
        circle_colors = [tuple(call.args[3]) for call in circle.call_args_list]
        self.assertNotIn((255, 255, 255), circle_colors)
        expected_colors = [tracker._preview_keypoint_color(index) for index in range(3)]
        for color in expected_colors:
            self.assertIn(color, circle_colors)
        self.assertEqual(len(set(expected_colors)), 3)

    def test_model_preview_detail_crop_includes_bbox_and_off_body_keypoint(self):
        prediction = {
            "bbox": [100.0, 120.0, 220.0, 240.0],
            "keypoints": [[160.0, 180.0], [285.0, 200.0]],
        }

        crop = BehaveAgentPoseTracker._model_preview_detail_crop(
            (480, 640, 3),
            prediction,
        )

        self.assertIsNotNone(crop)
        left, top, right, bottom = crop
        self.assertLessEqual(left, 100)
        self.assertLessEqual(top, 120)
        self.assertGreaterEqual(right, 285)
        self.assertGreaterEqual(bottom, 240)

    def test_preview_label_placement_avoids_nearby_labels(self):
        points = ((220, 150), (226, 155), (232, 160))
        marker_boxes = [(x - 8, y - 8, x + 8, y + 8) for x, y in points]
        occupied = [(0, 0, 520, 34), *marker_boxes]
        boxes = []
        for point in points:
            box = BehaveAgentPoseTracker._preview_label_origin(
                frame_shape=(300, 520, 3),
                point_xy=point,
                text_size=(140, 12),
                occupied=occupied,
            )
            occupied.append(box)
            boxes.append(box)

        for index, box in enumerate(boxes):
            for other in boxes[index + 1 :]:
                overlap_width = max(0, min(box[2], other[2]) - max(box[0], other[0]))
                overlap_height = max(0, min(box[3], other[3]) - max(box[1], other[1]))
                self.assertEqual(overlap_width * overlap_height, 0)
            for marker_box in marker_boxes:
                overlap_width = max(0, min(box[2], marker_box[2]) - max(box[0], marker_box[0]))
                overlap_height = max(0, min(box[3], marker_box[3]) - max(box[1], marker_box[1]))
                self.assertEqual(overlap_width * overlap_height, 0)

    def test_tracker_rejects_legacy_pseudo_label_kwarg(self):
        with self.assertRaises(TypeError):
            BehaveAgentPoseTracker(backbone_name="none", use_pseudo_labels=False)

    def test_confidence_thresholds_are_floored_by_default(self):
        with mock.patch.dict(
            "os.environ",
            {
                "BEHAVEAGENT_POSE_ALLOW_ZERO_CONFIDENCE": "0",
                "BEHAVEAGENT_POSE_MIN_CONFIDENCE": "0",
                "BEHAVEAGENT_POSE_CENTER_MIN_CONFIDENCE": "0",
                "BEHAVEAGENT_POSE_KEYPOINT_MIN_CONFIDENCE": "0",
            },
            clear=False,
        ):
            tracker = BehaveAgentPoseTracker(backbone_name="none")

        self.assertGreaterEqual(tracker.min_confidence, 0.10)
        self.assertGreaterEqual(tracker.center_min_confidence, 0.05)
        self.assertGreaterEqual(tracker.keypoint_min_confidence, 0.05)

    def test_heatmap_divisors_use_the_training_lower_bound_at_startup(self):
        overrides = {
            "BEHAVEAGENT_POSE_CROP_SIGMA_HEATMAP_DIVISOR": "0",
            "BEHAVEAGENT_POSE_DETECTOR_SIGMA_HEATMAP_DIVISOR": "-2",
            "BEHAVEAGENT_POSE_SIGMA_AUTOTUNE": "1",
        }
        with mock.patch.dict("os.environ", overrides):
            tracker = BehaveAgentPoseTracker(backbone_name="none")
        self.assertEqual(tracker.crop_sigma, tracker.crop_heatmap_size)
        self.assertEqual(tracker.detector_sigma, tracker.heatmap_size)
        self.assertEqual(tracker._sigma_diag["detector"]["heatmap_divisor"], 1.0)

    def test_detector_sigma_defaults_to_sharp_object_center(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            tracker = BehaveAgentPoseTracker(backbone_name="none")

        self.assertEqual(tracker.input_size, 256)
        self.assertEqual(tracker.heatmap_size, 96)
        self.assertAlmostEqual(tracker.detector_sigma, 1.5)
        self.assertEqual(tracker._sigma_diag["detector"]["source"], "default_heatmap_size/64")
        self.assertLess(tracker.detector_sigma, tracker.crop_sigma)

    def test_crop_pose_defaults_to_longer_training_with_checkpoints(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            tracker = BehaveAgentPoseTracker(backbone_name="none")

        self.assertEqual(tracker.crop_epochs, 300)
        self.assertEqual(tracker.epochs, 200)
        self.assertEqual(tracker.crop_checkpoint_every, 20)
        self.assertEqual(tracker.batch_size, 16)
        self.assertEqual(tracker.crop_batch_size, 16)
        self.assertEqual(tracker.training_validation_eval_every, 10)
        self.assertEqual(tracker.training_validation_patience, 6)
        self.assertEqual(tracker.training_validation_warmup_epochs, 80)

    def test_single_keypoint_uses_crop_pose_by_default_for_precision(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            tracker = BehaveAgentPoseTracker(backbone_name="none")

        self.assertFalse(tracker.single_keypoint_uses_detector_center)
        self.assertFalse(tracker._single_keypoint_detector_center_active)

    def test_single_keypoint_detector_center_can_be_enabled_for_debug(self):
        with mock.patch.dict(
            "os.environ",
            {"BEHAVEAGENT_POSE_SINGLE_KEYPOINT_USE_DETECTOR_CENTER": "1"},
            clear=True,
        ):
            tracker = BehaveAgentPoseTracker(backbone_name="none")

        self.assertTrue(tracker.single_keypoint_uses_detector_center)
        self.assertTrue(tracker._single_keypoint_detector_center_active)

    def test_offline_fast_inference_defaults_on_and_is_sized_by_env(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            tracker = BehaveAgentPoseTracker(backbone_name="none")

        self.assertTrue(tracker.offline_fast_inference_enabled)
        self.assertEqual(tracker.offline_fast_detector_batch_size, 32)
        self.assertEqual(tracker.offline_fast_crop_batch_size, 128)
        self.assertEqual(tracker.offline_fast_frame_batch_size, 128)
        self.assertTrue(tracker.fast_crop_input_enabled)
        self.assertTrue(tracker.prealloc_crop_batch_enabled)
        self.assertTrue(tracker.pinned_crop_batch_enabled)

        with mock.patch.dict(
            "os.environ",
            {
                "BEHAVEAGENT_POSE_OFFLINE_FAST": "1",
                "BEHAVEAGENT_POSE_OFFLINE_FAST_DETECTOR_BATCH_SIZE": "7",
                "BEHAVEAGENT_POSE_OFFLINE_FAST_CROP_BATCH_SIZE": "11",
                "BEHAVEAGENT_POSE_OFFLINE_FAST_FRAME_BATCH_SIZE": "13",
            },
            clear=True,
        ):
            configured = BehaveAgentPoseTracker(backbone_name="none")

        self.assertTrue(configured.offline_fast_inference_enabled)
        self.assertEqual(configured.offline_fast_detector_batch_size, 7)
        self.assertEqual(configured.offline_fast_crop_batch_size, 11)
        self.assertEqual(configured.offline_fast_frame_batch_size, 13)
        configured._model = object()
        configured._pose_model = None
        configured.retry_bad_pose_crop_enabled = False
        configured.single_keypoint_uses_detector_center = False
        configured._active_num_keypoints = 2
        self.assertTrue(
            configured._should_use_offline_fast_inference(
                anchor_coords=None,
                groups=None,
            )
        )
        configured._pose_model = object()
        self.assertTrue(
            configured._should_use_offline_fast_inference(
                anchor_coords=None,
                groups=None,
            )
        )
        self.assertFalse(
            configured._should_use_offline_fast_inference(
                anchor_coords=np.zeros((1, 1, 2), dtype=np.float32),
                groups=[[0]],
            )
        )

        with mock.patch.dict("os.environ", {"BEHAVEAGENT_POSE_OFFLINE_FAST": "0"}, clear=True):
            offline_fast_disabled = BehaveAgentPoseTracker(backbone_name="none")

        self.assertFalse(offline_fast_disabled.offline_fast_inference_enabled)

        with mock.patch.dict("os.environ", {"BEHAVEAGENT_POSE_FAST_CROP_INPUT": "0"}, clear=True):
            fast_disabled = BehaveAgentPoseTracker(backbone_name="none")

        self.assertFalse(fast_disabled.fast_crop_input_enabled)

        with mock.patch.dict("os.environ", {"BEHAVEAGENT_POSE_PREALLOC_CROP_BATCH": "0"}, clear=True):
            prealloc_disabled = BehaveAgentPoseTracker(backbone_name="none")

        self.assertFalse(prealloc_disabled.prealloc_crop_batch_enabled)

        with mock.patch.dict("os.environ", {"BEHAVEAGENT_POSE_PINNED_CROP_BATCH": "0"}, clear=True):
            pinned_disabled = BehaveAgentPoseTracker(backbone_name="none")

        self.assertFalse(pinned_disabled.pinned_crop_batch_enabled)

    def test_fast_pose_crop_input_matches_legacy_builder(self):
        class FakePoseModel:
            cue_conditioned = True

        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.crop_size = 32
        tracker._pose_model = FakePoseModel()

        frame = (np.arange(96 * 80 * 3, dtype=np.uint32) % 251).astype(np.uint8).reshape(96, 80, 3)
        crop = (7, 11, 61, 73)
        center = np.array([32.25, 41.75], dtype=np.float32)

        legacy = tracker._build_pose_crop_input_legacy(frame, crop, center)
        fast = tracker._build_pose_crop_input_fast(frame, crop, center)
        self.assertEqual(fast.shape, (6, 32, 32))
        np.testing.assert_allclose(fast, legacy, rtol=0.0, atol=1e-6)
        fast_into = np.empty_like(fast)
        self.assertTrue(tracker._build_pose_crop_input_into(frame, crop, center, fast_into))
        np.testing.assert_array_equal(fast_into, fast)

        legacy_center_default = tracker._build_pose_crop_input_legacy(frame, crop, None)
        fast_center_default = tracker._build_pose_crop_input_fast(frame, crop, None)
        np.testing.assert_allclose(fast_center_default, legacy_center_default, rtol=0.0, atol=1e-6)

    def test_offline_fast_detector_decode_returns_compact_gpu_candidates(self):
        class FakeDetector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []

            def forward(self, batch):
                self.calls.append(int(batch.shape[0]))
                logits = torch.full((int(batch.shape[0]), 1, 4, 4), -20.0, dtype=torch.float32)
                logits[0, 0, 1, 2] = 12.0
                logits[1, 0, 3, 0] = 12.0
                offsets = torch.zeros((int(batch.shape[0]), 2, 4, 4), dtype=torch.float32)
                visibility = torch.zeros((int(batch.shape[0]), 1, 4, 4), dtype=torch.float32)
                return logits, offsets, visibility

        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker._model = FakeDetector()
        tracker.device = "cpu"
        tracker.input_size = 8
        tracker.center_min_confidence = 0.05
        tracker.raw_detection_multiplier = 1.0
        tracker.raw_detection_extra = 0
        tracker.raw_detection_cap = 8
        tracker.raw_candidate_nms_floor_px = 1.0
        tracker.raw_candidate_nms_frac = 0.5
        tracker.nms_min_distance_px = 1.0
        tracker._active_nms_min_distance_raw_px = 1.0

        frames = [np.zeros((8, 8, 3), dtype=np.uint8), np.zeros((8, 8, 3), dtype=np.uint8)]

        outputs = tracker._detector_batch_candidate_outputs(frames, max_objects=1)

        self.assertEqual(tracker._model.calls, [2])
        self.assertEqual(len(outputs), 2)
        for output in outputs:
            self.assertIsNotNone(output)
            self.assertIn("candidate_infos", output)
            self.assertNotIn("center_prob", output)
            self.assertNotIn("offsets_np", output)
            self.assertNotIn("vis_np", output)
        first = outputs[0]["candidate_infos"][0]
        second = outputs[1]["candidate_infos"][0]
        np.testing.assert_allclose(first["center_raw"], np.array([5.0, 3.0], dtype=np.float32), atol=1e-5)
        np.testing.assert_allclose(second["center_raw"], np.array([1.0, 7.0], dtype=np.float32), atol=1e-5)

    def test_offline_fast_detector_decode_can_include_keypoint_heads_for_refinement(self):
        class FakeDetector(torch.nn.Module):
            def forward(self, batch):
                b = int(batch.shape[0])
                logits = torch.full((b, 1, 4, 4), -20.0, dtype=torch.float32)
                logits[:, 0, 1, 2] = 12.0
                offsets = torch.zeros((b, 2, 4, 4), dtype=torch.float32)
                offsets[:, 0, 1, 2] = 1.0
                offsets[:, 1, 1, 2] = -1.0
                visibility = torch.full((b, 1, 4, 4), -20.0, dtype=torch.float32)
                visibility[:, 0, 1, 2] = 2.0
                return logits, offsets, visibility

        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker._model = FakeDetector()
        tracker.device = "cpu"
        tracker.input_size = 8
        tracker.center_min_confidence = 0.05
        tracker.raw_detection_multiplier = 1.0
        tracker.raw_detection_extra = 0
        tracker.raw_detection_cap = 8
        tracker.raw_candidate_nms_floor_px = 1.0
        tracker.raw_candidate_nms_frac = 0.5
        tracker.nms_min_distance_px = 1.0
        tracker._active_nms_min_distance_raw_px = 1.0

        outputs = tracker._detector_batch_candidate_outputs(
            [np.zeros((8, 8, 3), dtype=np.uint8)],
            max_objects=1,
            include_keypoint_heads=True,
        )

        self.assertIn("offsets_np", outputs[0])
        self.assertIn("vis_np", outputs[0])
        self.assertEqual(outputs[0]["offsets_np"].shape, (2, 4, 4))
        self.assertEqual(outputs[0]["vis_np"].shape, (1, 4, 4))

    def test_offline_fast_finalize_decodes_detector_keypoints_without_pose_model(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.input_size = 8
        tracker.keypoint_min_confidence = 0.05
        tracker.detector_candidate_cap_to_max = True
        tracker._multiobject_tracking_diag = {}
        offsets = np.zeros((2, 4, 4), dtype=np.float32)
        offsets[0, 1, 2] = 1.0
        offsets[1, 1, 2] = -1.0
        visibility = np.zeros((1, 4, 4), dtype=np.float32)
        visibility[0, 1, 2] = 0.8
        decoded = {
            "candidate_infos": [
                {
                    "raw_rank": 0,
                    "score": 0.9,
                    "center_score": 0.9,
                    "px": 2,
                    "py": 1,
                    "center_input": np.array([5.0, 3.0], dtype=np.float32),
                    "center_raw": np.array([5.0, 3.0], dtype=np.float32),
                }
            ],
            "geoms": [
                {
                    "score": 0.9,
                    "center_raw": np.array([5.0, 3.0], dtype=np.float32),
                    "bbox_source": "offline_fast_detector_center",
                }
            ],
            "offsets_np": offsets,
            "vis_np": visibility,
        }

        detections = tracker._offline_fast_finalize_frame(
            np.zeros((8, 8, 3), dtype=np.uint8),
            decoded,
            max_objects=1,
            frame_idx=0,
        )

        self.assertEqual(len(detections), 1)
        np.testing.assert_allclose(detections[0]["keypoints"], np.array([[6.0, 2.0]], dtype=np.float32))
        np.testing.assert_allclose(detections[0]["confidence"], np.array([0.8], dtype=np.float32))

    def test_offline_fast_pose_crop_jobs_decode_without_single_crop_predictor(self):
        class FakePoseModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []

            def forward(self, batch):
                self.calls.append(int(batch.shape[0]))
                b = int(batch.shape[0])
                logits = torch.full((b, 1, 2, 2), -20.0, dtype=torch.float32)
                logits[:, 0, 0, 0] = 12.0
                return (
                    logits,
                    torch.full((b, 1), 12.0, dtype=torch.float32),
                )

            def logits_to_points_local(self, logits, output_size):
                return torch.full((int(logits.shape[0]), int(logits.shape[1]), 2), float(output_size) * 0.25)

        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker._pose_model = FakePoseModel()
        tracker.device = "cpu"
        tracker.crop_size = 8
        tracker.min_confidence = 0.10
        tracker.keypoint_min_confidence = 0.05
        tracker.keypoint_peak_min_confidence = 0.20
        tracker.border_penalty_frac = 0.01
        tracker._pose_crop_predict_count = 0
        tracker._keypoint_peak_reject_count = 0
        tracker._build_pose_crop_input = lambda _frame, _crop, _center: np.zeros((3, 8, 8), dtype=np.float32)

        def fail_single_crop_predictor(*_args, **_kwargs):
            raise AssertionError("_run_offline_fast_pose_crop_jobs must decode the batch directly")

        tracker._predict_pose_crop = fail_single_crop_predictor
        jobs = [
            {
                "frame_rgb": np.zeros((16, 16, 3), dtype=np.uint8),
                "crop": (idx, 0, idx + 8, 8),
                "center_xy": np.array([4.0, 4.0], dtype=np.float32),
                "frame_idx": idx,
            }
            for idx in range(5)
        ]

        diag = tracker._run_offline_fast_pose_crop_jobs(jobs, batch_size=2)

        self.assertEqual(tracker._pose_model.calls, [2, 2, 1])
        self.assertEqual(diag["jobs"], 5)
        self.assertEqual(diag["valid_jobs"], 5)
        self.assertEqual(diag["batches"], 3)
        self.assertEqual(diag["decode"], "batched")
        self.assertEqual(tracker._pose_crop_predict_count, 5)
        for idx, job in enumerate(jobs):
            points, confidence, candidates = job["pose_result"]
            np.testing.assert_allclose(points, np.array([[float(idx + 2), 2.0]], dtype=np.float32), atol=1e-5)
            self.assertGreater(float(confidence[0]), 0.99)
            self.assertEqual(candidates, [])

    def test_offline_fast_pose_crop_jobs_can_fill_preallocated_batch_without_stack(self):
        class FakePoseModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []

            def forward(self, batch):
                self.calls.append(int(batch.shape[0]))
                b = int(batch.shape[0])
                logits = torch.full((b, 1, 2, 2), -20.0, dtype=torch.float32)
                logits[:, 0, 0, 0] = 12.0
                return (
                    logits,
                    torch.full((b, 1), 12.0, dtype=torch.float32),
                )

            def logits_to_points_local(self, logits, output_size):
                return torch.full((int(logits.shape[0]), int(logits.shape[1]), 2), float(output_size) * 0.25)

        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker._pose_model = FakePoseModel()
        tracker.device = "cpu"
        tracker.crop_size = 8
        tracker.min_confidence = 0.10
        tracker.keypoint_min_confidence = 0.05
        tracker.keypoint_peak_min_confidence = 0.20
        tracker.border_penalty_frac = 0.01
        tracker.prealloc_crop_batch_enabled = True
        tracker.pinned_crop_batch_enabled = False
        tracker.offline_fast_candidate_decode_enabled = False
        tracker._pose_crop_predict_count = 0
        tracker._keypoint_peak_reject_count = 0

        def fill_input(_frame, _crop, _center, out):
            out.fill(0.0)
            return True

        tracker._build_pose_crop_input_into = fill_input
        tracker._build_pose_crop_input = lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("preallocated path must not allocate per-crop images")
        )
        jobs = [
            {
                "frame_rgb": np.zeros((16, 16, 3), dtype=np.uint8),
                "crop": (idx, 0, idx + 8, 8),
                "center_xy": np.array([4.0, 4.0], dtype=np.float32),
                "frame_idx": idx,
            }
            for idx in range(5)
        ]

        with mock.patch(
            "tools.interactive.behaveagent_pose.crop_pose.np.stack",
            side_effect=AssertionError("preallocated path must not call np.stack"),
        ):
            diag = tracker._run_offline_fast_pose_crop_jobs(jobs, batch_size=2)

        self.assertEqual(tracker._pose_model.calls, [2, 2, 1])
        self.assertEqual(diag["jobs"], 5)
        self.assertEqual(diag["valid_jobs"], 5)
        self.assertEqual(diag["batches"], 3)
        self.assertEqual(diag["input_batch_storage"], "preallocated_numpy")
        for idx, job in enumerate(jobs):
            points, confidence, candidates = job["pose_result"]
            np.testing.assert_allclose(points, np.array([[float(idx + 2), 2.0]], dtype=np.float32), atol=1e-5)
            self.assertGreater(float(confidence[0]), 0.99)
            self.assertEqual(candidates, [])

    def test_offline_fast_stream_progress_is_block_throttled(self):
        class FakeCapture:
            def __init__(self, _path):
                self.index = 0

            def isOpened(self):
                return True

            def read(self):
                if self.index >= 200:
                    return False, None
                self.index += 1
                return True, np.zeros((4, 4, 3), dtype=np.uint8)

            def release(self):
                pass

        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.offline_fast_frame_batch_size = 64
        tracker.offline_fast_detector_batch_size = 16
        tracker.offline_fast_crop_batch_size = 128
        progress_calls = []
        tracker._emit_ui_progress = lambda *_args, **kwargs: progress_calls.append(dict(kwargs))
        tracker._detector_batch_candidate_outputs = lambda frames, **kwargs: [None] * len(frames)
        tracker._predict_frames_offline_fast_batch = (
            lambda frames, _max_objects, _detector_outputs, *, start_frame_idx: (
                [[] for _ in frames],
                {"batches": 0, "jobs": 0, "valid_jobs": 0},
            )
        )

        with mock.patch("tools.interactive.behaveagent_pose.detector.cv2.VideoCapture", FakeCapture):
            detections = tracker._stream_detections_offline_fast(
                "/tmp/fake.avi",
                total_frames=200,
                max_objects=1,
            )

        self.assertEqual(len(detections), 200)
        self.assertLessEqual(len(progress_calls), 5)
        self.assertEqual(progress_calls[-1]["current"], 200)

    def test_offline_fast_stream_stride_batches_only_sampled_frames(self):
        class FakeCapture:
            def __init__(self, _path):
                self.index = 0

            def isOpened(self):
                return True

            def read(self):
                if self.index >= 20:
                    return False, None
                self.index += 1
                return True, np.zeros((4, 4, 3), dtype=np.uint8)

            def release(self):
                pass

        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.offline_fast_frame_batch_size = 8
        tracker.offline_fast_detector_batch_size = 8
        tracker.offline_fast_crop_batch_size = 8
        tracker._pose_model = None
        tracker._emit_ui_progress = lambda *_args, **_kwargs: None
        tracker._detector_batch_candidate_outputs = lambda frames, *, max_objects, include_keypoint_heads: (
            [None] * len(frames)
        )
        received_indices = []

        def predict_batch(frames, _max_objects, _detector_outputs, *, start_frame_idx, frame_indices=None):
            received_indices.extend(frame_indices or range(start_frame_idx, start_frame_idx + len(frames)))
            return ([[] for _ in frames], {"batches": 0, "jobs": 0, "valid_jobs": 0})

        tracker._predict_frames_offline_fast_batch = predict_batch

        with mock.patch("tools.interactive.behaveagent_pose.detector.cv2.VideoCapture", FakeCapture):
            detections = tracker._stream_detections_offline_fast(
                "/tmp/fake.avi",
                total_frames=20,
                max_objects=1,
                inference_stride=5,
            )

        self.assertEqual(len(detections), 20)
        self.assertEqual(received_indices, [0, 5, 10, 15])
        self.assertEqual(tracker._stream_predicted_frame_indices, [0, 5, 10, 15])
        self.assertEqual(tracker._stream_inference_stride, 5)
        self.assertEqual(tracker._stream_offline_fast_diag["detector_frames"], 4)

    def test_refinement_frame_weight_defaults_to_unweighted(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            tracker = BehaveAgentPoseTracker(backbone_name="none")

        self.assertEqual(tracker.refinement_anchor_sample_weight, 1.0)

        minimal_tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        weights, samples_per_epoch, diag = minimal_tracker._detector_sample_weights(
            frame_indices=[0, 10, 20],
            hard_frame_indices=[10],
        )

        self.assertIsNone(weights)
        self.assertEqual(samples_per_epoch, 3)
        self.assertFalse(diag["enabled"])
        self.assertEqual(diag["weight"], 1.0)

    def test_crop_pose_unified_validation_metrics_use_map_as_loss(self):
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

    def test_crop_pose_unified_validation_comparison_minimizes_score(self):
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

    def test_crop_pose_auto_batch_raises_to_16_on_cuda_when_not_explicit(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.batch_size = 8
        tracker.crop_batch_size = 8
        tracker.device = "cuda"

        with mock.patch.dict("os.environ", {}, clear=True):
            batch_size, diag = tracker._effective_crop_batch_size(40)

        self.assertEqual(batch_size, 16)
        self.assertTrue(diag["auto_enabled"])
        self.assertFalse(diag["explicit"])
        self.assertEqual(diag["auto_target"], 16)

    def test_crop_pose_auto_batch_respects_explicit_crop_batch(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.batch_size = 8
        tracker.crop_batch_size = 8
        tracker.device = "cuda"

        with mock.patch.dict("os.environ", {"BEHAVEAGENT_POSE_CROP_BATCH_SIZE": "12"}, clear=True):
            batch_size, diag = tracker._effective_crop_batch_size(40)

        self.assertEqual(batch_size, 12)
        self.assertTrue(diag["explicit"])

    def test_crop_pose_epoch_checkpoint_writer_records_manifest(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker._log = lambda *_args, **_kwargs: None
        model = torch.nn.Linear(2, 1)

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_path = tracker._save_crop_pose_epoch_checkpoint(
                model,
                tmp,
                "demo",
                epoch=20,
                loss=1.25,
                best_loss=1.0,
                best_epoch=15,
            )

            checkpoint_path = Path(checkpoint_path)
            self.assertTrue(checkpoint_path.is_file())
            payload = torch.load(str(checkpoint_path), map_location="cpu")
            self.assertEqual(payload["format"], "behaveagent_crop_pose_epoch_checkpoint_v1")
            self.assertEqual(payload["epoch"], 20)
            self.assertIn("model_state_dict", payload)

            manifest_path = checkpoint_path.parent / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["artifact_prefix"], "demo")
            self.assertEqual([entry["epoch"] for entry in manifest["checkpoints"]], [20])

    def test_training_validation_mode_keeps_legacy_kfold_enabled(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.training_validation_enabled = True
        tracker.training_validation_mode = "none"

        config = tracker._crop_pose_validation_config()

        self.assertEqual(config["mode"], "kfold")

    def test_training_validation_external_mode_is_explicit(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.training_validation_enabled = True
        tracker.training_validation_mode = "fixed_external"

        config = tracker._crop_pose_validation_config()

        self.assertEqual(config["mode"], "external")

    def test_external_crop_validation_dataset_uses_separate_frames(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.crop_size = 64
        tracker.crop_heatmap_size = 32
        tracker.crop_sigma = 2.0
        train_frame_indices = [0, 1, 2]
        val_frame_idx = 100
        val_frame = np.zeros((80, 80, 3), dtype=np.uint8)
        val_coords = np.array([[[20.0, 20.0], [30.0, 20.0], [25.0, 30.0]]], dtype=np.float32)
        tracker._external_crop_validation_frames_by_idx = {val_frame_idx: val_frame}
        tracker._external_crop_validation_observations_by_frame = {
            val_frame_idx: _anchor_observations(val_coords, [[0, 1, 2]], [0])[0]
        }
        tracker._external_crop_validation_frame_indices = [val_frame_idx]

        val_dataset, diag = tracker._crop_pose_external_validation_dataset(
            {
                "input_size": tracker.crop_size,
                "heatmap_size": tracker.crop_heatmap_size,
                "sigma": tracker.crop_sigma,
                "num_keypoints": 3,
                "min_crop_side": 32.0,
            },
            train_frame_indices=train_frame_indices,
        )

        self.assertIsNotNone(val_dataset)
        self.assertEqual(len(val_dataset), 1)
        self.assertEqual(diag["mode"], "external")
        self.assertEqual(diag["train_frames"], 3)
        self.assertEqual(diag["validation_frames"], 1)
        self.assertEqual(train_frame_indices, [0, 1, 2])

    def test_training_validation_holdout_split_is_deterministic(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.training_validation_fraction = 0.25
        tracker.training_validation_seed = 123

        observations = {idx: [object()] for idx in range(12)}
        train_a, val_a, diag_a = tracker._split_crop_pose_holdout_frames(
            list(range(12)),
            observations,
        )
        train_b, val_b, diag_b = tracker._split_crop_pose_holdout_frames(
            list(reversed(range(12))),
            observations,
        )

        self.assertEqual(train_a, train_b)
        self.assertEqual(val_a, val_b)
        self.assertEqual(len(val_a), 3)
        self.assertEqual(len(train_a), 9)
        self.assertFalse(set(train_a) & set(val_a))
        self.assertEqual(diag_a["mode"], "holdout")
        self.assertEqual(diag_b["frames"], 12)

    def test_training_validation_holdout_disables_when_too_few_frames(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.training_validation_fraction = 0.5
        tracker.training_validation_seed = 123

        train, val, diag = tracker._split_crop_pose_holdout_frames(
            [1],
            {1: [object()]},
        )

        self.assertEqual(train, [1])
        self.assertEqual(val, [])
        self.assertEqual(diag["reason"], "insufficient_frames")

    def test_detector_validation_defaults_are_disabled(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            tracker = BehaveAgentPoseTracker(backbone_name="none")

        config = tracker._detector_validation_config()

        self.assertEqual(config["mode"], "none")
        self.assertFalse(config["enabled"])
        self.assertEqual(config["eval_every"], 10)
        self.assertEqual(config["patience"], 6)
        self.assertEqual(config["warmup_epochs"], 20)

    def test_detector_validation_holdout_split_is_deterministic(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.training_validation_fraction = 0.25
        tracker.training_validation_seed = 123

        observations = {idx: [object()] for idx in range(12)}
        train_a, val_a, diag_a = tracker._split_detector_holdout_frames(
            list(range(12)),
            observations,
        )
        train_b, val_b, diag_b = tracker._split_detector_holdout_frames(
            list(reversed(range(12))),
            observations,
        )

        self.assertEqual(train_a, train_b)
        self.assertEqual(val_a, val_b)
        self.assertEqual(len(val_a), 3)
        self.assertEqual(len(train_a), 9)
        self.assertFalse(set(train_a) & set(val_a))
        self.assertEqual(diag_a["mode"], "holdout")
        self.assertEqual(diag_b["frames"], 12)

    def test_detector_validation_metric_penalizes_missing_centers(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)

        pred_centers = np.array(
            [
                [[0.0, 0.0], [8.0, 0.0], [3.0, 4.0]],
            ],
            dtype=np.float32,
        )
        target_centers = np.zeros((1, 3, 2), dtype=np.float32)
        target_valid = np.ones((1, 3), dtype=bool)
        pred_keep = np.array([[True, False, True]], dtype=bool)

        metrics = tracker._detector_validation_metrics_from_arrays(
            pred_centers,
            target_centers,
            target_valid,
            pred_keep,
        )

        self.assertAlmostEqual(metrics["center_pck_auc"], 7.0 / 15.0)
        self.assertAlmostEqual(metrics["center_recall"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["mean_px"], 2.5)
        self.assertAlmostEqual(metrics["median_px"], 2.5)
        self.assertAlmostEqual(metrics["score"], 1.0 - (7.0 / 15.0))

    def test_detector_uses_single_center_signal_by_default(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            tracker = BehaveAgentPoseTracker(backbone_name="none")

        self.assertFalse(hasattr(tracker, "object_extent_loss_weight"))
        self.assertFalse(hasattr(tracker, "object_extent_score_weight"))
        self.assertFalse(hasattr(tracker, "size_loss_weight"))
        self.assertFalse(hasattr(tracker, "size_head_inference_enabled"))
        self.assertFalse(hasattr(tracker, "object_size_link_weight"))
        self.assertFalse(tracker.inference_anchor_resets_enabled)

    def test_removed_detector_extent_env_flags_are_ignored(self):
        with mock.patch.dict(
            "os.environ",
            {
                "BEHAVEAGENT_POSE_OBJECT_EXTENT_LOSS_WEIGHT": "0.2",
                "BEHAVEAGENT_POSE_OBJECT_EXTENT_SCORE_WEIGHT": "0.4",
                "BEHAVEAGENT_POSE_SIZE_LOSS_WEIGHT": "1.0",
                "BEHAVEAGENT_POSE_SIZE_HEAD_INFERENCE": "1",
                "BEHAVEAGENT_POSE_INFER_ANCHOR_RESETS": "1",
            },
            clear=True,
        ):
            tracker = BehaveAgentPoseTracker(backbone_name="none")

        self.assertTrue(tracker.inference_anchor_resets_enabled)
        self.assertFalse(hasattr(tracker, "object_extent_loss_weight"))
        self.assertFalse(hasattr(tracker, "object_extent_score_weight"))
        self.assertFalse(hasattr(tracker, "size_loss_weight"))
        self.assertFalse(hasattr(tracker, "size_head_inference_enabled"))

    def test_infer_instance_groups_preserves_multi_object_structure(self):
        groups = _infer_instance_groups(
            ["mouse_1_nose", "mouse_1_tail", "mouse_2_nose", "mouse_2_tail"],
            n_instances=2,
            instance_size=2,
        )
        self.assertEqual(groups, [[0, 1], [2, 3]])

    def test_duplicate_guard_uses_calibrated_keypoint_geometry(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.keypoint_min_confidence = 0.05
        tracker.duplicate_track_weak_conf_ratio = 0.35
        tracker._duplicate_keypoint_guard_thresholds = {
            (0, 1): 2.0,
            (1, 2): 6.0,
        }
        tracker._duplicate_keypoint_guard_diag = {"enabled": True}

        coords = np.array(
            [
                # A naturally close 5 px pair must be preserved when GT says
                # that pair normally sits farther apart than the collapse
                # threshold.
                [[0.0, 0.0], [5.0, 0.0], [20.0, 0.0]],
                # The same generic guard should still remove a genuinely
                # collapsed pair whose calibrated threshold is larger.
                [[0.0, 0.0], [20.0, 0.0], [22.0, 0.0]],
            ],
            dtype=np.float32,
        )
        confidence = np.array(
            [
                [0.9, 0.8, 0.7],
                [0.9, 0.8, 0.2],
            ],
            dtype=np.float32,
        )

        diag = tracker._apply_duplicate_track_guard(coords, confidence, [[0, 1, 2]])

        self.assertTrue(np.isfinite(coords[0]).all())
        self.assertTrue(np.isfinite(coords[1, 0]).all())
        self.assertTrue(np.isfinite(coords[1, 1]).all())
        self.assertTrue(np.isnan(coords[1, 2]).all())
        self.assertEqual(confidence[1, 2], 0.0)
        self.assertEqual(diag["rejected_points"], 1)
        self.assertEqual(diag["checked_pairs"], 1)
        self.assertEqual(diag["threshold_source"], "gt_calibrated")

    def test_duplicate_guard_calibrates_from_shared_training_observations(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.duplicate_keypoint_guard_frac = 0.35
        tracker.duplicate_keypoint_guard_percentile = 5.0
        tracker.duplicate_keypoint_guard_min_samples = 3

        groups = [[0, 1, 2]]
        shared_coords = np.array(
            [
                [[0.0, 0.0], [10.0, 0.0], [30.0, 0.0]],
                [[0.0, 1.0], [11.0, 1.0], [31.0, 1.0]],
                [[0.0, 2.0], [12.0, 2.0], [32.0, 2.0]],
                [[0.0, 3.0], [13.0, 3.0], [33.0, 3.0]],
            ],
            dtype=np.float32,
        )
        observations = _anchor_observations(shared_coords, groups, [None])

        calibration_coords = tracker._coords_from_training_observations(
            observations,
            groups,
            total_labels=3,
        )
        diag = tracker._fit_duplicate_keypoint_guard(calibration_coords, groups)

        self.assertTrue(diag["enabled"])
        self.assertEqual(diag["active_count"], 3)
        self.assertGreaterEqual(diag["active"][0]["samples"], 4)

    def test_removed_crop_experiment_env_flags_are_ignored(self):
        with mock.patch.dict(
            "os.environ",
            {
                "BEHAVEAGENT_POSE_CROP_MULTI_INSTANCE": "1",
                "BEHAVEAGENT_POSE_CROP_MULTI_INSTANCE_TARGET": "all",
                "BEHAVEAGENT_POSE_CROP_MULTI_INSTANCE_OWNER_WEIGHT": "2.0",
                "BEHAVEAGENT_POSE_CROP_OWNER_AFFINITY_ENABLED": "1",
                "BEHAVEAGENT_POSE_CROP_OWNER_AFFINITY_INFERENCE": "1",
                "BEHAVEAGENT_POSE_CROP_OWNER_AFFINITY_WEIGHT": "1.0",
                "BEHAVEAGENT_POSE_CROP_OWNER_NEGATIVE_WEIGHT": "1.0",
            },
            clear=True,
        ):
            tracker = BehaveAgentPoseTracker(backbone_name="none")

        self.assertFalse(hasattr(tracker, "crop_multi_instance_enabled"))
        self.assertFalse(hasattr(tracker, "crop_multi_instance_all_targets_enabled"))
        self.assertFalse(hasattr(tracker, "crop_multi_instance_owner_weight"))
        self.assertFalse(hasattr(tracker, "crop_owner_affinity_enabled"))
        self.assertFalse(hasattr(tracker, "crop_owner_affinity_inference_enabled"))
        self.assertFalse(hasattr(tracker, "crop_owner_negative_weight"))

    def test_removed_multi_instance_target_env_keeps_cue_and_target_only_heatmaps(self):
        from tools.interactive.behaveagent_pose import core as pose_core

        frame = np.zeros((96, 96, 3), dtype=np.uint8)
        observations = {
            0: [
                pose_core._PoseObservation(
                    keypoints=np.array([[20.0, 20.0]], dtype=np.float32),
                    valid=np.array([True]),
                    center=np.array([20.0, 20.0], dtype=np.float32),
                ),
                pose_core._PoseObservation(
                    keypoints=np.array([[40.0, 40.0]], dtype=np.float32),
                    valid=np.array([True]),
                    center=np.array([40.0, 40.0], dtype=np.float32),
                ),
            ]
        }
        kwargs = dict(
            frames_by_idx={0: frame},
            observations_by_frame=observations,
            frame_indices=[0],
            input_size=64,
            heatmap_size=32,
            sigma=1.0,
            num_keypoints=1,
            min_crop_side=64.0,
            training=False,
            cue_conditioned=True,
        )

        with mock.patch.dict(
            "os.environ",
            {
                "BEHAVEAGENT_POSE_CROP_MULTI_INSTANCE": "1",
                "BEHAVEAGENT_POSE_CROP_MULTI_INSTANCE_TARGET": "all",
            },
            clear=True,
        ):
            target_ds = pose_core._CropPoseDataset(**kwargs)
            target_item = target_ds[0]

        self.assertEqual(target_item["image"].shape[0], 6)
        # Crop for the first target is [0, 0, 64, 64], so raw (40, 40)
        # maps to heatmap pixel (20, 20). Removed multi-instance env vars
        # must not make the other instance a positive peak.
        self.assertLess(float(target_item["target_heatmaps"][0, 20, 20]), 0.05)

    def test_behaveagent_grouping_preserves_distinguishable_objects(self):
        tracking_objects = [
            {
                "name": "black_mouse",
                "phrase": "the black mouse",
                "keypoints": [{"name": "nose"}, {"name": "tail_base"}],
            },
            {
                "name": "white_mouse",
                "phrase": "the white mouse",
                "keypoints": [{"name": "nose"}, {"name": "tail_base"}],
            },
        ]
        groups = _split_into_training_groups(
            tracking_objects,
            dense_backend="behaveagent_pose",
        )
        self.assertEqual(len(groups), 1)
        self.assertFalse(groups[0]["permutation_invariant"])
        self.assertEqual(groups[0]["n_instances"], 2)
        self.assertEqual([obj["name"] for obj in groups[0]["instances"]], ["black_mouse", "white_mouse"])

    def test_explicit_center_keypoint_defines_detector_object_center(self):
        labels = ["black_mouse_body_center", "black_mouse_left_ear", "black_mouse_nose"]
        groups = [[0, 1, 2]]
        center_indices = _infer_center_keypoint_indices(labels, groups)
        self.assertEqual(center_indices, [0])

        coords = np.full((1, 3, 2), np.nan, dtype=np.float32)
        coords[0] = [[10.0, 20.0], [100.0, 20.0], [100.0, 80.0]]
        observations = _anchor_observations(coords, groups, center_indices)

        self.assertEqual(len(observations[0]), 1)
        np.testing.assert_allclose(observations[0][0].center, [10.0, 20.0])

    def test_bbox_does_not_override_explicit_center_keypoint(self):
        coords = np.full((1, 3, 2), np.nan, dtype=np.float32)
        coords[0] = [[10.0, 20.0], [100.0, 20.0], [100.0, 80.0]]
        boxes = np.array([[[200.0, 200.0, 300.0, 300.0]]], dtype=np.float32)

        observations = _anchor_observations(coords, [[0, 1, 2]], [0], object_boxes=boxes)

        self.assertEqual(len(observations[0]), 1)
        np.testing.assert_allclose(observations[0][0].center, [10.0, 20.0])
        np.testing.assert_allclose(observations[0][0].object_bbox, [200.0, 200.0, 300.0, 300.0])

    def test_bbox_center_used_only_for_box_only_observation(self):
        coords = np.full((1, 3, 2), np.nan, dtype=np.float32)
        boxes = np.array([[[200.0, 200.0, 300.0, 300.0]]], dtype=np.float32)

        observations = _anchor_observations(coords, [[0, 1, 2]], [0], object_boxes=boxes)

        self.assertEqual(len(observations[0]), 1)
        np.testing.assert_allclose(observations[0][0].center, [250.0, 250.0])

    def test_anchor_resets_use_explicit_center_keypoint_not_pose_mean(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker._center_keypoint_local_indices = [0]

        anchors = np.full((1, 3, 2), np.nan, dtype=np.float32)
        anchors[0] = [[10.0, 20.0], [100.0, 20.0], [100.0, 80.0]]

        centers = tracker._anchor_centers_for_frame(anchors[0], [[0, 1, 2]])

        self.assertEqual(len(centers), 1)
        np.testing.assert_allclose(centers[0], [10.0, 20.0])

    def test_crop_center_offset_learns_anchor_extent_center(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.pose_crop_center_offset_enabled = True
        tracker.pose_crop_center_offset_max_frac = 0.5
        tracker.pose_crop_center_offset_max_mad_frac = 1.0
        tracker.pose_crop_center_offset_min_samples = 3
        tracker._default_crop_side = 100.0

        anchors = np.full((3, 3, 2), np.nan, dtype=np.float32)
        anchors[:, 0] = [[10.0, 10.0], [12.0, 10.0], [14.0, 10.0]]
        anchors[:, 1] = [[40.0, 10.0], [42.0, 10.0], [44.0, 10.0]]
        anchors[:, 2] = [[20.0, 20.0], [22.0, 20.0], [24.0, 20.0]]
        observations = _anchor_observations(anchors, [[0, 1, 2]], [0])

        diag = tracker._fit_pose_crop_center_offset(observations)

        self.assertTrue(diag["active"])
        np.testing.assert_allclose(tracker._pose_crop_center_offset, [15.0, 5.0])
        np.testing.assert_allclose(diag["offset_xy"], [15.0, 5.0])

    def test_crop_center_offset_disables_unstable_anchor_offsets(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.pose_crop_center_offset_enabled = True
        tracker.pose_crop_center_offset_max_frac = 1.0
        tracker.pose_crop_center_offset_max_mad_frac = 0.1
        tracker.pose_crop_center_offset_min_samples = 3
        tracker._default_crop_side = 100.0

        anchors = np.full((3, 3, 2), np.nan, dtype=np.float32)
        anchors[0] = [[50.0, 50.0], [90.0, 50.0], [90.0, 60.0]]
        anchors[1] = [[50.0, 50.0], [10.0, 50.0], [10.0, 60.0]]
        anchors[2] = [[50.0, 50.0], [50.0, 90.0], [60.0, 90.0]]
        observations = _anchor_observations(anchors, [[0, 1, 2]], [0])

        diag = tracker._fit_pose_crop_center_offset(observations)

        self.assertFalse(diag["active"])
        self.assertEqual(diag["reason"], "unstable_anchor_offsets")
        np.testing.assert_allclose(tracker._pose_crop_center_offset, [0.0, 0.0])

    def test_crop_center_offset_is_applied_and_clamped_to_frame(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker._pose_crop_center_offset = np.array([15.0, -20.0], dtype=np.float32)

        center = tracker._apply_pose_crop_center_offset(
            np.array([90.0, 5.0], dtype=np.float32),
            frame_h=80,
            frame_w=100,
        )

        np.testing.assert_allclose(center, [99.0, 0.0])

    def test_linking_anchor_reanchor_uses_explicit_center_keypoint(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.max_fill_gap = 0
        tracker.track_max_step_px = 30.0
        tracker._active_track_max_step_px = 30.0
        tracker.keypoint_order_fixed = True
        tracker._center_keypoint_local_indices = [0]
        tracker.center_min_confidence = 0.05
        tracker.keypoint_motion_gate_floor_px = 35.0
        tracker.keypoint_motion_gate_multiplier = 2.0
        tracker.keypoint_motion_gate_cap_px = 120.0
        tracker.keypoint_motion_gate_gap_cap = 3
        tracker.keypoint_motion_gate_reset_gap = 30
        tracker._keypoint_motion_reject_count = 0

        detections = [
            [
                {
                    "center": np.array([100.0, 100.0], dtype=np.float32),
                    "keypoints": np.array([[100.0, 100.0], [220.0, 100.0], [260.0, 100.0]], dtype=np.float32),
                    "confidence": np.ones(3, dtype=np.float32),
                    "score": 1.0,
                }
            ],
            [],
            [
                {
                    "center": np.array([130.0, 100.0], dtype=np.float32),
                    "keypoints": np.array([[130.0, 100.0], [230.0, 100.0], [270.0, 100.0]], dtype=np.float32),
                    "confidence": np.ones(3, dtype=np.float32),
                    "score": 1.0,
                }
            ],
        ]
        anchors = np.full((3, 3, 2), np.nan, dtype=np.float32)
        # The body-center keypoint is near the true track. The pose mean is far
        # toward the head keypoints; using the mean would make frame 2 fail the
        # 30 px association gate.
        anchors[1] = [[120.0, 100.0], [320.0, 100.0], [360.0, 100.0]]

        coords, confidence = tracker._link_detections(
            detections,
            groups=[[0, 1, 2]],
            total_labels=3,
            anchor_coords=anchors,
        )

        np.testing.assert_allclose(coords[1, 0], [120.0, 100.0])
        np.testing.assert_allclose(coords[2, 0], [130.0, 100.0])
        self.assertGreater(float(confidence[2, 0]), 0.0)

    def test_crop_from_points_can_use_detector_center(self):
        crop = _crop_from_points(
            np.array([[80.0, 80.0], [100.0, 80.0], [100.0, 100.0]], dtype=np.float32),
            np.array([True, True, True]),
            frame_h=200,
            frame_w=200,
            min_side=60.0,
            center_xy=np.array([80.0, 80.0], dtype=np.float32),
        )

        self.assertIsNotNone(crop)
        x1, y1, x2, y2 = crop
        self.assertLessEqual(abs(((x1 + x2) * 0.5) - 80.0), 1.0)
        self.assertLessEqual(abs(((y1 + y2) * 0.5) - 80.0), 1.0)

    def test_inference_crop_side_can_match_training_median_scale(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.infer_crop_match_train_scale = True
        tracker.infer_crop_match_percentile = 50.0
        tracker.infer_crop_match_margin = 0.08
        tracker._crop_side_stats = {
            "p05": 180.0,
            "p25": 190.0,
            "p50": 200.0,
            "p75": 230.0,
            "p95": 280.0,
            "clamp_min": 170.0,
            "clamp_max": 310.0,
        }

        matched, diag = tracker._match_inference_crop_side_to_training(290.0)

        self.assertAlmostEqual(matched, 216.0)
        self.assertTrue(diag["capped"])
        self.assertEqual(diag["target_side"], 200.0)

        motion_matched, motion_diag = tracker._match_inference_crop_side_to_training(290.0, motion_px=20.0)
        self.assertAlmostEqual(motion_matched, 246.0)
        self.assertTrue(motion_diag["capped"])

    def test_match_gate_uses_object_size_floor_for_fast_motion(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.track_max_step_px = 180.0
        tracker._active_track_max_step_px = 20.0
        tracker._default_crop_side = 200.0
        tracker.track_match_floor_px = 40.0
        tracker.track_match_object_frac = 0.30
        tracker.track_match_cap_px = 120.0

        self.assertAlmostEqual(tracker._match_gate_px(), 60.0)

    def test_lost_track_reacquires_real_detection_after_gap(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.max_fill_gap = 0
        tracker.track_max_step_px = 20.0
        tracker._active_track_max_step_px = 20.0
        tracker._default_crop_side = 40.0
        tracker.track_match_floor_px = 20.0
        tracker.track_match_object_frac = 0.0
        tracker.track_match_cap_px = 20.0
        tracker.center_min_confidence = 0.05
        tracker.fallback_keypoint_min_confidence = 0.02
        tracker.link_real_detections_only = True
        tracker.lost_track_reacquire_enabled = True
        tracker.lost_track_reacquire_min_gap = 3
        tracker.lost_track_reacquire_max_gap = 20
        tracker.lost_track_reacquire_gate_cap_px = 90.0
        tracker.lost_track_reacquire_margin_px = 8.0
        tracker.lost_track_reacquire_step_frac = 0.5
        tracker.lost_track_reacquire_gap_cap = 12
        tracker.keypoint_order_fixed = True
        tracker._unordered_keypoint_groups = []
        tracker._object_local_axis_by_group = {}
        tracker._center_keypoint_local_indices = [0, 0]
        tracker._pose_model = None
        tracker._single_keypoint_detector_center_active = True
        tracker.keypoint_motion_gate_floor_px = 200.0
        tracker.keypoint_motion_gate_multiplier = 1.0
        tracker.keypoint_motion_gate_cap_px = 300.0
        tracker.keypoint_motion_gate_gap_cap = 12
        tracker.keypoint_motion_gate_reset_gap = 30
        tracker._keypoint_motion_reject_count = 0
        tracker._multiobject_tracking_diag = {}
        tracker._occlusion_memory_events = []
        tracker.identity_debug_event_limit = 20

        def det(x, y, score=1.0, fallback=False):
            center = np.array([x, y], dtype=np.float32)
            return {
                "center": center,
                "keypoints": center.reshape(1, 2).copy(),
                "confidence": np.ones(1, dtype=np.float32) * float(score),
                "score": float(score),
                "fallback": bool(fallback),
            }

        detections = [
            [det(0.0, 0.0), det(100.0, 0.0)],
            [det(105.0, 0.0)],
            [det(110.0, 0.0)],
            [det(115.0, 0.0)],
            [det(120.0, 0.0)],
            [det(125.0, 0.0)],
            [det(60.0, 0.0), det(130.0, 0.0)],
        ]

        coords, confidence = tracker._link_detections(detections, groups=[[0], [1]], total_labels=2)

        np.testing.assert_allclose(coords[6, 0], [60.0, 0.0])
        np.testing.assert_allclose(coords[6, 1], [130.0, 0.0])
        self.assertGreater(float(confidence[6, 0]), 0.0)
        self.assertEqual(tracker._multiobject_tracking_diag.get("lost_track_reacquire_success"), 1)

    def test_lost_track_reacquire_ignores_fallback_detection(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.max_fill_gap = 0
        tracker.track_max_step_px = 20.0
        tracker._active_track_max_step_px = 20.0
        tracker._default_crop_side = 40.0
        tracker.track_match_floor_px = 20.0
        tracker.track_match_object_frac = 0.0
        tracker.track_match_cap_px = 20.0
        tracker.center_min_confidence = 0.05
        tracker.fallback_keypoint_min_confidence = 0.02
        tracker.link_real_detections_only = True
        tracker.lost_track_reacquire_enabled = True
        tracker.lost_track_reacquire_min_gap = 3
        tracker.lost_track_reacquire_max_gap = 20
        tracker.lost_track_reacquire_gate_cap_px = 90.0
        tracker.lost_track_reacquire_margin_px = 8.0
        tracker.lost_track_reacquire_step_frac = 0.5
        tracker.lost_track_reacquire_gap_cap = 12
        tracker.keypoint_order_fixed = True
        tracker._unordered_keypoint_groups = []
        tracker._object_local_axis_by_group = {}
        tracker._center_keypoint_local_indices = [0]
        tracker._pose_model = None
        tracker._single_keypoint_detector_center_active = True
        tracker.keypoint_motion_gate_floor_px = 200.0
        tracker.keypoint_motion_gate_multiplier = 1.0
        tracker.keypoint_motion_gate_cap_px = 300.0
        tracker.keypoint_motion_gate_gap_cap = 12
        tracker.keypoint_motion_gate_reset_gap = 30
        tracker._keypoint_motion_reject_count = 0
        tracker._multiobject_tracking_diag = {}
        tracker._occlusion_memory_events = []
        tracker.identity_debug_event_limit = 20

        def det(x, y, fallback=False):
            center = np.array([x, y], dtype=np.float32)
            return {
                "center": center,
                "keypoints": center.reshape(1, 2).copy(),
                "confidence": np.ones(1, dtype=np.float32),
                "score": 1.0,
                "fallback": bool(fallback),
            }

        detections = [
            [det(0.0, 0.0)],
            [],
            [],
            [det(40.0, 0.0, fallback=True)],
        ]

        coords, confidence = tracker._link_detections(detections, groups=[[0]], total_labels=1)

        self.assertTrue(np.isnan(coords[3, 0]).all())
        self.assertEqual(float(confidence[3, 0]), 0.0)
        self.assertNotIn("lost_track_reacquire_success", tracker._multiobject_tracking_diag)

    def test_detector_sample_weights_virtually_expand_refinement_frames(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.refinement_anchor_sample_weight = 1.5

        weights, samples_per_epoch, diag = tracker._detector_sample_weights(
            frame_indices=[0, 10, 20, 30],
            hard_frame_indices=[10, 30, 99],
        )

        self.assertTrue(diag["enabled"])
        self.assertEqual(diag["frames"], 4)
        self.assertEqual(diag["hard_frames"], 2)
        self.assertEqual(samples_per_epoch, 5)
        np.testing.assert_allclose(weights, [1.0, 1.5, 1.0, 1.5])

    def test_fallback_detection_rejects_confident_nan_keypoints(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.single_keypoint_uses_detector_center = False
        tracker._active_num_keypoints = 2
        tracker._pose_model = object()
        tracker._default_crop_side = 64
        tracker.fallback_keypoint_min_confidence = 0.5

        with mock.patch.object(
            tracker,
            "_predict_pose_crop",
            return_value=(
                np.array([[np.nan, np.nan], [5.0, 5.0]], dtype=np.float32),
                np.array([0.9, 0.1], dtype=np.float32),
            ),
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                det = tracker._make_fallback_detection(
                    np.zeros((32, 32, 3), dtype=np.uint8),
                    np.array([10.0, 10.0], dtype=np.float32),
                )

        self.assertIsNone(det)
        self.assertFalse(any("Mean of empty slice" in str(w.message) for w in caught))

    def test_fallback_detection_keeps_motion_predicted_center(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.single_keypoint_uses_detector_center = False
        tracker._active_num_keypoints = 2
        tracker._pose_model = object()
        tracker._default_crop_side = 64
        tracker.fallback_keypoint_min_confidence = 0.5

        with mock.patch.object(
            tracker,
            "_predict_pose_crop",
            return_value=(
                np.array([[80.0, 80.0], [90.0, 90.0]], dtype=np.float32),
                np.array([0.9, 0.8], dtype=np.float32),
            ),
        ):
            det = tracker._make_fallback_detection(
                np.zeros((128, 128, 3), dtype=np.uint8),
                np.array([20.0, 30.0], dtype=np.float32),
            )

        self.assertIsNotNone(det)
        np.testing.assert_allclose(det["center"], [20.0, 30.0])

    def test_prepare_detection_rejects_large_keypoint_jump(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.center_min_confidence = 0.05
        tracker.keypoint_motion_gate_floor_px = 20.0
        tracker.keypoint_motion_gate_multiplier = 1.0
        tracker.keypoint_motion_gate_cap_px = 30.0
        tracker.keypoint_motion_gate_gap_cap = 1
        tracker._active_track_max_step_px = 25.0
        tracker._center_keypoint_local_indices = [None]
        tracker._keypoint_motion_reject_count = 0

        det = {
            "keypoints": np.array([[100.0, 0.0], [12.0, 0.0]], dtype=np.float32),
            "confidence": np.array([0.9, 0.8], dtype=np.float32),
            "center": np.array([0.0, 0.0], dtype=np.float32),
            "score": 0.9,
        }
        last = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32)

        out = tracker._prepare_detection_for_track(0, det, last, frame_gap=1)

        self.assertTrue(np.isnan(out["keypoints"][0]).all())
        self.assertEqual(float(out["confidence"][0]), 0.0)
        np.testing.assert_allclose(out["keypoints"][1], [12.0, 0.0])
        self.assertEqual(tracker._keypoint_motion_reject_count, 1)

    def test_prepare_detection_overrides_center_keypoint_from_detector_center(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.center_min_confidence = 0.05
        tracker.keypoint_motion_gate_floor_px = 20.0
        tracker.keypoint_motion_gate_multiplier = 1.0
        tracker.keypoint_motion_gate_cap_px = 30.0
        tracker.keypoint_motion_gate_gap_cap = 1
        tracker._active_track_max_step_px = 25.0
        tracker._center_keypoint_local_indices = [0]
        tracker._keypoint_motion_reject_count = 0

        det = {
            "keypoints": np.array([[99.0, 99.0], [12.0, 0.0]], dtype=np.float32),
            "confidence": np.array([0.1, 0.8], dtype=np.float32),
            "center": np.array([10.0, 20.0], dtype=np.float32),
            "score": 0.7,
        }
        last = np.full((2, 2), np.nan, dtype=np.float32)

        out = tracker._prepare_detection_for_track(0, det, last, frame_gap=1)

        np.testing.assert_allclose(out["keypoints"][0], [10.0, 20.0])
        self.assertAlmostEqual(float(out["confidence"][0]), 0.7, places=5)

    def test_prepare_detection_keeps_crop_pose_center_keypoint_when_pose_model_active(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.center_min_confidence = 0.05
        tracker.keypoint_motion_gate_floor_px = 200.0
        tracker.keypoint_motion_gate_multiplier = 1.0
        tracker.keypoint_motion_gate_cap_px = 300.0
        tracker.keypoint_motion_gate_gap_cap = 1
        tracker._active_track_max_step_px = 25.0
        tracker._center_keypoint_local_indices = [0]
        tracker._keypoint_motion_reject_count = 0
        tracker._pose_model = object()
        tracker._single_keypoint_detector_center_active = False

        det = {
            "keypoints": np.array([[99.0, 99.0], [12.0, 0.0]], dtype=np.float32),
            "confidence": np.array([0.1, 0.8], dtype=np.float32),
            "center": np.array([10.0, 20.0], dtype=np.float32),
            "score": 0.7,
        }
        last = np.full((2, 2), np.nan, dtype=np.float32)

        out = tracker._prepare_detection_for_track(0, det, last, frame_gap=1)

        np.testing.assert_allclose(out["keypoints"][0], [99.0, 99.0])
        self.assertAlmostEqual(float(out["confidence"][0]), 0.1, places=5)

    def test_anchor_proximity_guard_rejects_points_near_anchor_that_are_too_far(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker._active_track_max_step_px = 25.0
        tracker.anchor_proximity_window = 2
        tracker.anchor_proximity_multiplier = 2.0
        tracker.anchor_proximity_floor_px = 35.0
        tracker.anchor_proximity_cap_px = 100.0

        dense = np.full((4, 1, 2), np.nan, dtype=np.float32)
        conf = np.ones((4, 1), dtype=np.float32)
        anchors = np.full((4, 1, 2), np.nan, dtype=np.float32)
        anchors[2, 0] = [10.0, 10.0]
        dense[1, 0] = [200.0, 10.0]
        dense[3, 0] = [30.0, 10.0]

        diag = tracker._apply_anchor_proximity_guard(dense, conf, anchors)

        self.assertEqual(diag["rejected_points"], 1)
        self.assertTrue(np.isnan(dense[1, 0]).all())
        self.assertEqual(float(conf[1, 0]), 0.0)
        np.testing.assert_allclose(dense[3, 0], [30.0, 10.0])

    def test_keypoint_confidence_calibration_drops_bad_low_confidence_channel(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.keypoint_min_confidence = 0.05
        tracker.track_max_step_px = 25.0
        tracker._active_track_max_step_px = 25.0
        tracker._center_keypoint_local_indices = [0]

        detections = []
        anchors = np.full((6, 2, 2), np.nan, dtype=np.float32)
        for frame_idx in range(6):
            anchors[frame_idx, 0] = [float(frame_idx), 0.0]
            anchors[frame_idx, 1] = [10.0 + float(frame_idx), 0.0]
            if frame_idx < 3:
                point = np.array([110.0 + float(frame_idx), 0.0], dtype=np.float32)
                point_conf = 0.2
            else:
                point = np.array([10.5 + float(frame_idx), 0.0], dtype=np.float32)
                point_conf = 0.8
            detections.append(
                [
                    {
                        "center": anchors[frame_idx, 0].copy(),
                        "keypoints": np.array([anchors[frame_idx, 0], point], dtype=np.float32),
                        "confidence": np.array([1.0, point_conf], dtype=np.float32),
                        "score": 1.0,
                    }
                ]
            )

        with mock.patch.dict(
            "os.environ",
            {
                "BEHAVEAGENT_POSE_CALIBRATION_TARGET_PX": "10",
                "BEHAVEAGENT_POSE_CALIBRATION_MIN_SAMPLES": "6",
                "BEHAVEAGENT_POSE_CALIBRATION_MIN_KEEP_FRAC": "0.15",
            },
            clear=False,
        ):
            thresholds, report = tracker._calibrate_keypoint_confidence_thresholds(
                detections,
                anchors,
                groups=[[0, 1]],
                label_order=["body_center", "right_ear"],
                num_keypoints=2,
            )

        self.assertGreater(float(thresholds[1]), 0.2)
        self.assertIn("right_ear", report["raised"])

        rejected = tracker._apply_keypoint_confidence_thresholds(detections, thresholds)

        self.assertEqual(rejected, 3)
        for frame_idx in range(3):
            self.assertTrue(np.isnan(detections[frame_idx][0]["keypoints"][1]).all())
        for frame_idx in range(3, 6):
            self.assertFalse(np.isnan(detections[frame_idx][0]["keypoints"][1]).any())

    def test_anchor_overwrite_aligns_objects_and_keypoints_by_geometry(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.keypoint_order_fixed = False

        dense = np.array(
            [
                [
                    [10.0, 10.0],
                    [20.0, 10.0],
                    [100.0, 100.0],
                    [110.0, 100.0],
                ]
            ],
            dtype=np.float32,
        )
        confidence = np.zeros((1, 4), dtype=np.float32)

        # The anchor labels are intentionally wrong in two ways:
        # - object slots are swapped
        # - keypoint slots inside each object are swapped
        anchors = np.array(
            [
                [
                    [110.0, 100.0],
                    [100.0, 100.0],
                    [20.0, 10.0],
                    [10.0, 10.0],
                ]
            ],
            dtype=np.float32,
        )

        tracker._overwrite_aligned_anchors(
            dense,
            confidence,
            anchors,
            groups=[[0, 1], [2, 3]],
        )

        expected = np.array(
            [
                [
                    [10.0, 10.0],
                    [20.0, 10.0],
                    [100.0, 100.0],
                    [110.0, 100.0],
                ]
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(dense, expected, atol=1e-4)
        np.testing.assert_allclose(confidence, np.ones((1, 4), dtype=np.float32))

    def test_anchor_overwrite_preserves_semantic_keypoint_order_for_single_object(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.keypoint_order_fixed = True

        dense = np.array(
            [
                [
                    [0.0, 0.0],
                    [100.0, 0.0],
                    [200.0, 0.0],
                    [300.0, 0.0],
                ]
            ],
            dtype=np.float32,
        )
        confidence = np.zeros((1, 4), dtype=np.float32)
        anchors = np.array(
            [
                [
                    [300.0, 0.0],
                    [200.0, 0.0],
                    [100.0, 0.0],
                    [0.0, 0.0],
                ]
            ],
            dtype=np.float32,
        )

        tracker._overwrite_aligned_anchors(dense, confidence, anchors, groups=[[0, 1, 2, 3]])

        np.testing.assert_allclose(dense, anchors, atol=1e-4)
        np.testing.assert_allclose(confidence, np.ones((1, 4), dtype=np.float32))

    def test_detection_slot_permutation_preserves_semantic_order_by_default(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.keypoint_order_fixed = True
        det = {
            "keypoints": np.array([[100.0, 0.0], [0.0, 0.0]], dtype=np.float32),
            "confidence": np.array([0.8, 0.9], dtype=np.float32),
        }
        last_slot_pos = np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float32)

        out = tracker._permute_detection_to_slots(det, last_slot_pos)

        self.assertIs(out, det)
        np.testing.assert_allclose(out["keypoints"], det["keypoints"])

    def test_explicit_unordered_override_supports_more_than_two_landmarks(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.unordered_groups_override = [[0, 1, 2]]

        diag = tracker._fit_unordered_keypoint_groups()

        self.assertEqual(tracker._unordered_keypoint_groups, [[0, 1, 2]])
        self.assertEqual(diag["reason"], "explicit_override")
        self.assertEqual(diag["active_count"], 1)

    def test_detection_slot_permutation_only_reorders_unordered_groups(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.keypoint_order_fixed = True
        tracker._unordered_keypoint_groups = [[1, 2]]
        det = {
            "keypoints": np.array(
                [[50.0, 50.0], [100.0, 0.0], [0.0, 0.0], [75.0, 50.0]],
                dtype=np.float32,
            ),
            "confidence": np.array([1.0, 0.6, 0.9, 1.0], dtype=np.float32),
        }
        last_slot_pos = np.array(
            [[50.0, 50.0], [0.0, 0.0], [100.0, 0.0], [75.0, 50.0]],
            dtype=np.float32,
        )

        out = tracker._permute_detection_to_slots(det, last_slot_pos)

        np.testing.assert_allclose(out["keypoints"][0], det["keypoints"][0])
        np.testing.assert_allclose(out["keypoints"][1], [0.0, 0.0])
        np.testing.assert_allclose(out["keypoints"][2], [100.0, 0.0])
        np.testing.assert_allclose(out["keypoints"][3], det["keypoints"][3])
        self.assertAlmostEqual(float(out["confidence"][1]), 0.9)
        self.assertAlmostEqual(float(out["confidence"][2]), 0.6)

    def test_anchor_overwrite_matches_objects_but_keeps_keypoint_order(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.keypoint_order_fixed = True

        dense = np.array(
            [
                [
                    [10.0, 10.0],
                    [20.0, 10.0],
                    [100.0, 100.0],
                    [110.0, 100.0],
                ]
            ],
            dtype=np.float32,
        )
        confidence = np.zeros((1, 4), dtype=np.float32)
        anchors = np.array(
            [
                [
                    [100.0, 100.0],
                    [110.0, 100.0],
                    [10.0, 10.0],
                    [20.0, 10.0],
                ]
            ],
            dtype=np.float32,
        )

        tracker._overwrite_aligned_anchors(dense, confidence, anchors, groups=[[0, 1], [2, 3]])

        np.testing.assert_allclose(
            dense,
            np.array([[[10.0, 10.0], [20.0, 10.0], [100.0, 100.0], [110.0, 100.0]]], dtype=np.float32),
            atol=1e-4,
        )
        np.testing.assert_allclose(confidence, np.ones((1, 4), dtype=np.float32))

    def test_linking_uses_anchor_frame_to_reanchor_identity_agnostic_tracks(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.max_fill_gap = 0
        tracker.track_max_step_px = 30.0
        tracker._active_track_max_step_px = 30.0

        detections = [
            [
                {
                    "center": np.array([0.0, 0.0], dtype=np.float32),
                    "keypoints": np.array([[0.0, 0.0]], dtype=np.float32),
                    "confidence": np.array([1.0], dtype=np.float32),
                },
                {
                    "center": np.array([100.0, 0.0], dtype=np.float32),
                    "keypoints": np.array([[100.0, 0.0]], dtype=np.float32),
                    "confidence": np.array([1.0], dtype=np.float32),
                },
            ],
            [],
        ]
        anchors = np.full((2, 2, 2), np.nan, dtype=np.float32)
        # VLM labels are swapped on frame 1. The linker should use geometry and
        # write the physical left mouse back into stable output slot 0.
        anchors[1, 0] = [101.0, 0.0]
        anchors[1, 1] = [1.0, 0.0]

        coords, confidence = tracker._link_detections(
            detections,
            groups=[[0], [1]],
            total_labels=2,
            anchor_coords=anchors,
        )

        expected_frame_1 = np.array([[1.0, 0.0], [101.0, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(coords[1], expected_frame_1, atol=1e-4)
        np.testing.assert_allclose(confidence[1], np.ones(2, dtype=np.float32))

    def test_anchor_motion_gate_uses_sparse_anchor_speed(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.track_max_step_px = 180.0

        coords = np.full((11, 2, 2), np.nan, dtype=np.float32)
        coords[0] = [[0.0, 0.0], [100.0, 0.0]]
        coords[10] = [[20.0, 0.0], [120.0, 0.0]]

        with mock.patch.dict(
            "os.environ",
            {
                "BEHAVEAGENT_POSE_ANCHOR_MOTION_GATE_MULTIPLIER": "4",
                "BEHAVEAGENT_POSE_ANCHOR_MOTION_GATE_FLOOR_PX": "1",
                "BEHAVEAGENT_POSE_ANCHOR_MOTION_GATE_CAP_PX": "80",
            },
            clear=False,
        ):
            gate, diag = tracker._estimate_anchor_motion_gate(coords, [[0], [1]])

        self.assertTrue(diag["enabled"])
        self.assertAlmostEqual(gate, 8.0)
        self.assertAlmostEqual(diag["speed_px_per_frame_p95"], 2.0)

    def test_anchor_nms_distance_uses_object_separation(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker.nms_min_distance_px = 24.0
        tracker.input_size = 512

        coords = np.full((3, 2, 2), np.nan, dtype=np.float32)
        coords[0] = [[0.0, 0.0], [100.0, 0.0]]
        coords[1] = [[0.0, 0.0], [120.0, 0.0]]
        coords[2] = [[0.0, 0.0], [140.0, 0.0]]

        with mock.patch.dict(
            "os.environ",
            {
                "BEHAVEAGENT_POSE_ANCHOR_NMS_SEPARATION_FRAC": "0.35",
                "BEHAVEAGENT_POSE_ANCHOR_NMS_MAX_SEPARATION_FRAC": "0.65",
                "BEHAVEAGENT_POSE_ANCHOR_NMS_CAP_PX": "160",
            },
            clear=False,
        ):
            active, diag = tracker._estimate_anchor_nms_distance(coords, [[0], [1]], (512, 512))

        self.assertTrue(diag["enabled"])
        # 5th percentile of [100, 120, 140] is 102, and 35% of that is 35.7.
        self.assertAlmostEqual(active, 35.7, places=1)
        self.assertAlmostEqual(diag["separation_px_p05"], 102.0)

    def test_anchor_centers_reset_streaming_proposal_state_by_geometry(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)

        proposal_centers = np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float32)
        proposal_velocity = np.zeros((2, 2), dtype=np.float32)
        proposal_active = np.array([True, True])
        proposal_gap = np.array([5, 5], dtype=np.int32)

        resets = tracker._apply_anchor_centers_to_proposals(
            [
                np.array([101.0, 0.0], dtype=np.float32),
                np.array([1.0, 0.0], dtype=np.float32),
            ],
            proposal_centers,
            proposal_velocity,
            proposal_active,
            proposal_gap,
        )

        self.assertEqual(resets, 2)
        np.testing.assert_allclose(proposal_centers, np.array([[1.0, 0.0], [101.0, 0.0]], dtype=np.float32))
        np.testing.assert_allclose(proposal_velocity, np.zeros((2, 2), dtype=np.float32))
        np.testing.assert_array_equal(proposal_gap, np.zeros(2, dtype=np.int32))

    def test_unordered_output_labels_are_stable_slots(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker._unordered_keypoint_groups = [[1, 2]]
        labels = [
            "black_mouse_body_center",
            "black_mouse_left_ear",
            "black_mouse_right_ear",
            "black_mouse_nose",
        ]

        out_labels, diag = tracker._unordered_output_label_order(labels, [[0, 1, 2, 3]])

        self.assertEqual(
            out_labels,
            [
                "black_mouse_body_center",
                "black_mouse_ear_a",
                "black_mouse_ear_b",
                "black_mouse_nose",
            ],
        )
        self.assertTrue(diag["enabled"])
        self.assertEqual(diag["aliases"]["black_mouse_left_ear"], "black_mouse_ear_a")
        self.assertEqual(diag["aliases"]["black_mouse_right_ear"], "black_mouse_ear_b")

    def test_unordered_output_labels_preserve_instance_ids(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker._unordered_keypoint_groups = [[1, 2]]
        labels = [
            "mouse_1_body_center",
            "mouse_1_left_ear",
            "mouse_1_right_ear",
            "mouse_1_nose",
            "mouse_2_body_center",
            "mouse_2_left_ear",
            "mouse_2_right_ear",
            "mouse_2_nose",
        ]

        out_labels, _ = tracker._unordered_output_label_order(
            labels,
            [[0, 1, 2, 3], [4, 5, 6, 7]],
        )

        self.assertEqual(out_labels[1], "mouse_1_ear_a")
        self.assertEqual(out_labels[2], "mouse_1_ear_b")
        self.assertEqual(out_labels[5], "mouse_2_ear_a")
        self.assertEqual(out_labels[6], "mouse_2_ear_b")

    def test_unordered_group_uses_heatmap_candidates_for_stable_slots(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker._unordered_keypoint_groups = [[0, 1]]
        tracker.unordered_candidate_nms_px = 3.0
        tracker._unordered_candidate_assignment_count = 0
        det = {
            "keypoints": np.array([[30.0, 0.0], [30.0, 0.0]], dtype=np.float32),
            "confidence": np.array([0.8, 0.7], dtype=np.float32),
            "center": np.array([20.0, 0.0], dtype=np.float32),
            "score": 0.9,
            "keypoint_candidates": [
                np.array([[30.0, 0.0, 0.9], [10.0, 0.0, 0.75]], dtype=np.float32),
                np.array([[30.0, 0.0, 0.8], [10.0, 0.0, 0.85]], dtype=np.float32),
            ],
        }
        last_slot_pos = np.array([[10.0, 0.0], [30.0, 0.0]], dtype=np.float32)

        out = tracker._permute_unordered_detection_groups_to_slots(det, last_slot_pos)

        np.testing.assert_allclose(out["keypoints"], [[10.0, 0.0], [30.0, 0.0]])
        self.assertGreaterEqual(int(tracker._unordered_candidate_assignment_count), 2)

    def test_unordered_slot_canonicalization_keeps_default_slots_stable(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker._unordered_keypoint_groups = [[1, 2]]
        tracker.debug_unordered_assignment_margin_px = 0.5

        coords = np.array(
            [
                [[0.0, 0.0], [-5.0, 0.0], [5.0, 0.0]],
                [[0.0, 0.0], [-4.0, 0.0], [4.0, 0.0]],
                [[0.0, 0.0], [6.0, 0.0], [-6.0, 0.0]],
                [[0.0, 0.0], [7.0, 0.0], [-7.0, 0.0]],
            ],
            dtype=np.float32,
        )
        confidence = np.ones((coords.shape[0], coords.shape[1]), dtype=np.float32)

        stable, stable_conf, diag = tracker._canonicalize_unordered_slots(
            coords,
            confidence,
            groups=[[0, 1, 2]],
        )

        np.testing.assert_allclose(stable[:, 1, 0], [-5.0, -4.0, -6.0, -7.0])
        np.testing.assert_allclose(stable[:, 2, 0], [5.0, 4.0, 6.0, 7.0])
        np.testing.assert_allclose(stable_conf, confidence)
        self.assertTrue(diag["enabled"])
        self.assertEqual(diag["swapped_frames"], 2)

    def test_saved_model_diagnostics_restore_unordered_geometry(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker._unordered_keypoint_groups = []
        tracker._unordered_group_spacing = {}
        tracker._object_local_axis_by_group = {}
        tracker._unordered_keypoint_group_diag = {}
        tracker._unordered_group_spacing_diag = {}
        tracker._object_local_axis_diag = {}

        diagnostics = {
            "unordered_keypoint_groups": {
                "enabled": True,
                "active": [{"local_indices": [1, 2]}],
                "active_count": 1,
            },
            "unordered_group_spacing": {
                "enabled": True,
                "active": [
                    {
                        "local_indices": [1, 2],
                        "duplicate_distance_px": 6.0,
                        "pair_distance_p50_px": 24.0,
                    }
                ],
                "active_count": 1,
            },
            "object_local_axis": {
                "enabled": True,
                "active": [
                    {
                        "local_indices": [1, 2],
                        "center_index": 3,
                        "reference_index": 0,
                        "side_scale_px": 12.0,
                    }
                ],
                "active_count": 1,
            },
        }

        tracker._load_unordered_state_from_diagnostics(diagnostics)

        self.assertEqual(tracker._unordered_keypoint_groups, [[1, 2]])
        self.assertIn((1, 2), tracker._unordered_group_spacing)
        self.assertEqual(tracker._unordered_group_spacing[(1, 2)]["duplicate_distance_px"], 6.0)
        self.assertIn((1, 2), tracker._object_local_axis_by_group)
        self.assertEqual(tracker._object_local_axis_by_group[(1, 2)]["center_index"], 3)

    def test_model_library_load_defers_unordered_geometry_until_after_raw_linking(self):
        tracker = BehaveAgentPoseTracker(backbone_name="none")
        tracker._configure_debug_detector_output = lambda *_args, **_kwargs: None
        tracker._configure_debug_crop_output = lambda *_args, **_kwargs: None
        tracker._unordered_keypoint_groups = []

        diagnostics = {
            "backbone_name": "none",
            "detector_backbone_name": "none",
            "crop_backbone_name": "none",
            "unordered_keypoint_groups": {
                "enabled": True,
                "active": [{"local_indices": [1, 2]}],
                "active_count": 1,
            },
            "unordered_group_spacing": {
                "enabled": True,
                "active": [{"local_indices": [1, 2], "pair_distance_p50_px": 24.0}],
                "active_count": 1,
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            detector_path = Path(tmp) / "detector.pt"
            from tools.interactive.behaveagent_pose.core import _BehaveAgentPoseModel

            detector = _BehaveAgentPoseModel(
                3, tracker.input_size, tracker.heatmap_size, backbone_name="none"
            )
            torch.save(detector.state_dict(), detector_path)
            ok, load_diag = tracker._load_model_library_group(
                group_card={
                    "files": {"detector_model": str(detector_path)},
                    "diagnostics": diagnostics,
                },
                label_order=["nose", "ear_a", "ear_b"],
                groups=[[0, 1, 2]],
                output_dir=tmp,
                artifact_prefix="deferred_unordered",
            )

        self.assertTrue(ok, load_diag)
        self.assertEqual(tracker._unordered_keypoint_groups, [])
        self.assertTrue(load_diag["unordered_state"]["deferred_until_after_raw_linking"])
        self.assertEqual(load_diag["unordered_state"]["group_count"], 1)

    def test_saved_model_reuse_restores_unordered_slots_after_raw_linking(self):
        tracker = BehaveAgentPoseTracker(backbone_name="none")
        tracker.smooth_window = 1
        tracker.keypoint_min_confidence = 0.0
        tracker.debug_unordered_assignment_margin_px = 0.5
        tracker._emit_ui_progress = lambda *_args, **_kwargs: None
        tracker._log = lambda *_args, **_kwargs: None
        tracker._apply_duplicate_track_guard = lambda *_args, **_kwargs: {"enabled": False}
        tracker._refine_pose_tracks = lambda dense, conf, *_args, **_kwargs: (
            dense,
            conf,
            np.zeros_like(conf, dtype=bool),
            {"enabled": False},
        )

        diagnostics = {
            "unordered_keypoint_groups": {
                "enabled": True,
                "active": [{"local_indices": [1, 2]}],
                "active_count": 1,
            },
            "unordered_group_spacing": {
                "enabled": True,
                "active": [{"local_indices": [1, 2], "pair_distance_p50_px": 24.0}],
                "active_count": 1,
            },
        }
        layout = [
            {
                "group_index": 0,
                "group_card": {"diagnostics": diagnostics},
                "group_labels": ["nose", "ear_a", "ear_b"],
                "groups": [[0, 1, 2]],
                "keypoints_per_object": 3,
                "saved_group_labels": ["nose", "ear_a", "ear_b"],
                "count_flexible": False,
                "saved_tracks": 1,
            }
        ]
        raw_coords = np.array(
            [
                [[0.0, 0.0], [-5.0, 0.0], [5.0, 0.0]],
                [[0.0, 0.0], [-4.0, 0.0], [4.0, 0.0]],
                [[0.0, 0.0], [6.0, 0.0], [-6.0, 0.0]],
                [[0.0, 0.0], [7.0, 0.0], [-7.0, 0.0]],
            ],
            dtype=np.float32,
        )
        raw_conf = np.ones(raw_coords.shape[:2], dtype=np.float32)
        seen = {}

        tracker._model_card_runtime_layout = lambda *_args, **_kwargs: (layout, None)
        tracker._load_model_library_group = lambda **_kwargs: (
            True,
            {
                "diagnostics": diagnostics,
                "detector_model": "detector.pt",
                "crop_pose_model": None,
                "unordered_state": {
                    "deferred_until_after_raw_linking": True,
                    "group_count": 1,
                },
            },
        )
        tracker._stream_detections = lambda *_args, **_kwargs: [None] * raw_coords.shape[0]

        def _link_raw(_detections_by_frame, _groups, _total_labels, **_kwargs):
            seen["unordered_groups_at_link"] = list(getattr(tracker, "_unordered_keypoint_groups", []))
            return raw_coords.copy(), raw_conf.copy()

        tracker._link_detections = _link_raw

        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "mini.mp4"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                5.0,
                (16, 16),
            )
            if not writer.isOpened():
                self.skipTest("cv2 could not create temporary mp4")
            for _ in range(raw_coords.shape[0]):
                writer.write(np.zeros((16, 16, 3), dtype=np.uint8))
            writer.release()

            with mock.patch(
                "tools.interactive.behaveagent_pose.backend._smooth_tracks",
                side_effect=lambda dense, conf, _window: (dense, {"window": _window}),
            ):
                result = tracker.track_from_model_card(
                    str(video_path),
                    model_card={"id": "demo", "bundle_dir": tmp},
                    label_order=["nose", "ear_a", "ear_b"],
                    output_dir=tmp,
                    artifact_prefix="stable_slots",
                )
            group_diag = result.diagnostics["group_diagnostics"][0]
            self.assertTrue(Path(group_diag["raw_unordered_coordinates_path"]).is_file())
            saved_raw = np.load(group_diag["raw_unordered_coordinates_path"]).reshape(raw_coords.shape)

        self.assertTrue(result.success, result.diagnostics.get("message"))
        self.assertEqual(seen["unordered_groups_at_link"], [])
        coords = result.coordinates.reshape(raw_coords.shape)
        np.testing.assert_allclose(coords[:, 1, 0], [-5.0, -4.0, -6.0, -7.0])
        np.testing.assert_allclose(coords[:, 2, 0], [5.0, 4.0, 6.0, 7.0])

        self.assertTrue(group_diag["unordered_state_restore"]["enabled"])
        self.assertTrue(group_diag["unordered_slot_canonicalization"]["pre_smoothing"]["enabled"])
        self.assertEqual(group_diag["unordered_slot_canonicalization"]["pre_smoothing"]["swapped_frames"], 2)
        np.testing.assert_allclose(saved_raw[:, 1, 0], [-5.0, -4.0, 6.0, 7.0])

    def test_unordered_heatmap_quality_flags_ambiguous_extra_candidate(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker._unordered_keypoint_groups = [[0, 1]]
        tracker.unordered_candidate_nms_px = 3.0
        tracker.debug_ambiguous_peak_ratio = 0.75
        candidates = [
            np.array([[10.0, 0.0, 0.95], [20.0, 0.0, 0.78]], dtype=np.float32),
            np.array([[30.0, 0.0, 0.92]], dtype=np.float32),
        ]

        quality = tracker._unordered_heatmap_quality(candidates)

        self.assertTrue(quality["low_quality"])
        self.assertEqual(quality["reason"], "ambiguous_extra_candidate")

    def test_partial_unordered_keypoint_perm_keeps_nose_fixed_but_swaps_ears(self):
        tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
        tracker._unordered_keypoint_groups = [[1, 2]]
        pred = torch.tensor([[[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [20.0, 0.0]]])
        target = torch.tensor([[[0.0, 0.0], [0.0, 10.0], [10.0, 0.0], [20.0, 0.0]]])
        valid = torch.ones((1, 4), dtype=torch.float32)

        perm = tracker._partial_unordered_keypoint_perm(pred, target, valid)

        self.assertEqual(perm.tolist(), [[0, 2, 1, 3]])
