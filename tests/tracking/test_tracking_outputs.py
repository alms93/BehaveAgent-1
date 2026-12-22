"""Identity over time, metrics, overlays and progress."""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest
from langchain_core.runnables.config import ContextThreadPoolExecutor

from behaveagent_qt.widgets.video_overlay import VideoOverlay
from core.tracking_progress import (
    capture_tracking_progress,
    emit_tracking_progress,
    tracking_diagnostic,
    tracking_diagnostics_enabled,
)
from tools.interactive.behaveagent_pose import BehaveAgentPoseTracker
from tools.interactive.behaveagent_pose.assignment import DetectionLinker
from tools.interactive.grounding_tool import GroundingTracking

# Identity over time
# Detection assignment, occlusion and recovery for one or several animals.


def make_tracker():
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
    tracker.lost_track_reacquire_max_gap = 60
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
    tracker.keypoint_motion_gate_floor_px = 400.0
    tracker.keypoint_motion_gate_multiplier = 1.0
    tracker.keypoint_motion_gate_cap_px = 600.0
    tracker.keypoint_motion_gate_gap_cap = 12
    tracker.keypoint_motion_gate_reset_gap = 30
    tracker._keypoint_motion_reject_count = 0
    tracker._multiobject_tracking_diag = {}
    tracker._occlusion_memory_events = []
    tracker.identity_debug_event_limit = 50
    return tracker


def det(x, y, score=1.0):
    center = np.array([x, y], dtype=np.float32)
    return {
        "center": center,
        "keypoints": center.reshape(1, 2).copy(),
        "confidence": np.ones(1, dtype=np.float32) * float(score),
        "score": float(score),
        "fallback": False,
    }


class DetectionAssignmentTest(unittest.TestCase):
    def test_impossible_match_cannot_displace_a_visible_animal(self):
        for order in (1, -1):
            with self.subTest(order=order):
                tracker = make_tracker()
                frames = [[det(200, 50), det(300, 50)], [det(50, 50), det(201, 50)][::order]]
                coords, _ = tracker._link_detections(frames, groups=[[0], [1]], total_labels=2)
                np.testing.assert_allclose(coords[1, 0], [201, 50])
                self.assertTrue(np.isnan(coords[1, 1]).all())

    def test_gated_assignment_prefers_two_valid_pairs_over_one_cheap_pair(self):
        linker = DetectionLinker(make_tracker(), [[0], [1], [2]], 1, 3)
        costs = np.array([[0, 20], [19, np.inf], [np.inf, np.inf]])
        self.assertEqual(linker._ordered_assignments(costs), [(1, 0), (0, 1)])
        self.assertEqual(linker._ordered_assignments(costs.T), [(0, 1), (1, 0)])
        self.assertEqual(linker._ordered_assignments(np.full((3, 2), np.inf)), [])

    def test_competing_detection_cannot_displace_a_closer_match(self):
        tracker = make_tracker()
        tracker.track_match_cap_px = tracker._active_track_max_step_px = 80
        frames = [[det(100, 50), det(160, 50)], [det(70, 50), det(101, 50)]]
        coords, _ = tracker._link_detections(frames, groups=[[0], [1]], total_labels=2)
        np.testing.assert_allclose(coords[1, 0], [101, 50])
        self.assertTrue(np.isnan(coords[1, 1]).all())

    def test_only_actual_competitors_are_parked(self):
        tracker = make_tracker()
        linker = DetectionLinker(tracker, [[0], [1], [2]], 2, 3)
        linker._start_tracks(linker._prepare_frame(0, [det(100, 50), det(120, 50), det(140, 50)]))
        linker._match_active(linker._prepare_frame(1, [det(109, 50)]))
        np.testing.assert_array_equal(linker.parked, [False, True, False])

    def test_impossible_recovery_cannot_displace_a_reachable_detection(self):
        for parked in (False, True):
            with self.subTest(parked=parked):
                tracker = make_tracker()
                linker = DetectionLinker(tracker, [[0], [1]], 4, 2)
                linker._start_tracks(linker._prepare_frame(0, [det(200, 50), det(300, 50)]))
                if parked:
                    for i in range(2):
                        linker._park_track(i, 1 - i, 1, "shared_detection", 5.0)
                frame = linker._prepare_frame(3, [det(50, 50), det(201, 50)])
                linker._recover_parked(frame)
                linker._recover_lost(frame)
                np.testing.assert_allclose(linker.coords[3, 0], [201, 50])
                self.assertTrue(np.isnan(linker.coords[3, 1]).all())

    def test_multiple_recoveries_share_the_same_duplicate_check(self):
        for parked in (False, True):
            for separation in (9, 12):
                with self.subTest(parked=parked, separation=separation):
                    tracker = make_tracker()
                    linker = DetectionLinker(tracker, [[0], [1]], 4, 2)
                    linker._start_tracks(linker._prepare_frame(0, [det(95, 50), det(114, 50)]))
                    if parked:
                        for i in range(2):
                            linker._park_track(i, 1 - i, 1, "shared_detection", 5.0)
                    frame = linker._prepare_frame(3, [det(100, 50), det(100 + separation, 50)])
                    linker._recover_parked(frame)
                    linker._recover_lost(frame)
                    np.testing.assert_allclose(linker.coords[3, 0], [100, 50])
                    if separation < tracker._duplicate_track_distance_px():
                        self.assertTrue(np.isnan(linker.coords[3, 1]).all())
                        self.assertEqual(linker.last_frame_seen[1], 0)
                    else:
                        np.testing.assert_allclose(linker.coords[3, 1], [112, 50])

    def test_two_plausible_recoveries_stay_ambiguous(self):
        linker = DetectionLinker(make_tracker(), [[0], [1]], 4, 2)
        linker._start_tracks(linker._prepare_frame(0, [det(100, 50), det(124, 50)]))
        frame = linker._prepare_frame(3, [det(112, 50)])
        linker._recover_lost(frame)
        self.assertFalse(frame.assigned)
        self.assertTrue(np.isnan(linker.coords[3]).all())

    def test_expiration_forgets_pose_and_side_history(self):
        for parked in (False, True):
            with self.subTest(parked=parked):
                tracker = make_tracker()
                tracker.event_occlusion_reacquire_max_gap = tracker.lost_track_reacquire_max_gap = 5
                linker = DetectionLinker(tracker, [[0], [1]], 7, 2)
                linker._start_tracks(linker._prepare_frame(0, [det(200, 50), det(300, 50)]))
                linker.object_local_side_template[1, 0] = 1.0
                if parked:
                    linker._park_track(1, 0, 1, "shared_detection", 5.0)
                linker._expire_stale_parked(6)
                linker._expire_stale_lost(6)
                self.assertFalse(linker.initialized[1])
                self.assertFalse(linker.parked[1])
                self.assertEqual(linker.last_slot_frame_seen[1, 0], -1)
                self.assertTrue(np.isnan(linker.last_slot_pos[1]).all())
                self.assertTrue(np.isnan(linker.last_slot_center[1]).all())
                self.assertTrue(np.isnan(linker.object_local_side_template[1]).all())

    def test_partial_anchor_resumes_the_matched_track_after_occlusion(self):
        tracker = make_tracker()
        frames = [[det(0, 10), det(20, 10)], [det(9, 10)], [], [det(36, 10)]]
        anchors = np.full((len(frames), 2, 2), np.nan, dtype=np.float32)
        # Only the second animal is visible. Its annotation is first on this frame.
        anchors[2, 0] = [26, 10]
        coords, _ = tracker._link_detections(frames, groups=[[0], [1]], total_labels=2, anchor_coords=anchors)
        first_park = next(e for e in tracker._occlusion_memory_events if e["kind"] == "event_occlusion_park")
        self.assertEqual((first_park["frame"], first_park["track"]), (1, 1))
        np.testing.assert_allclose(coords[2, 1], [26, 10])
        np.testing.assert_allclose(coords[3, 1], [36, 10])
        self.assertTrue(np.isnan(coords[3, 0]).all())

    def test_unmatched_animal_stays_parked_until_eligible_for_recovery(self):
        tracker = make_tracker()
        tracker.event_occlusion_reacquire_min_gap = 6
        frames = [[det(0, 10), det(20, 10)], [det(9, 10)], [], [det(39, 10)]]
        anchors = np.full((len(frames), 2, 2), np.nan, dtype=np.float32)
        anchors[2, 1] = [6, 10]
        coords, _ = tracker._link_detections(frames, groups=[[0], [1]], total_labels=2, anchor_coords=anchors)
        np.testing.assert_allclose(coords[2, 0], [6, 10])
        self.assertTrue(np.isnan(coords[3, 1]).all())

    def test_invalid_candidates_do_not_claim_the_only_track(self):
        for x, score in ((np.nan, 1.0), (np.inf, 1.0), (0.0, np.nan), (0.0, np.inf)):
            with self.subTest(x=x, score=score):
                tracker = make_tracker()
                frames = [[det(x, 10, score), det(20, 10)], [det(21, 10)]]
                coords, confidence = tracker._link_detections(frames, groups=[[0]], total_labels=1)
                np.testing.assert_allclose(coords[:, 0], [[20, 10], [21, 10]])
                np.testing.assert_allclose(confidence[:, 0], [1, 1])

    def test_nonfinite_confidence_cannot_displace_a_valid_match(self):
        tracker = make_tracker()
        frames = [[det(20, 10)], [det(20, 10, np.inf), det(22, 10)]]
        coords, confidence = tracker._link_detections(frames, groups=[[0]], total_labels=1)
        np.testing.assert_allclose(coords[1, 0], [22, 10])
        self.assertEqual(confidence[1, 0], 1)


class SingleTrackReacquireTest(unittest.TestCase):
    def test_single_track_reacquires_far_detection_after_confirmation(self):
        tracker = make_tracker()
        detections = [
            [det(0.0, 0.0)],
            [],
            [],
            [],
            [det(300.0, 0.0)],
            [det(302.0, 0.0)],
            [det(304.0, 0.0)],
            [det(306.0, 0.0)],
        ]
        coords, confidence = tracker._link_detections(detections, groups=[[0]], total_labels=1)
        self.assertTrue(np.isnan(coords[4, 0]).all())
        self.assertTrue(np.isnan(coords[5, 0]).all())
        np.testing.assert_allclose(coords[6, 0], [304.0, 0.0])
        np.testing.assert_allclose(coords[7, 0], [306.0, 0.0])
        self.assertGreater(float(confidence[6, 0]), 0.0)
        self.assertEqual(tracker._multiobject_tracking_diag.get("lost_track_reacquire_confirmed_far"), 1)
        event = [e for e in tracker._occlusion_memory_events if e["kind"] == "lost_track_reacquire"][-1]
        self.assertEqual(event["confirmed_far"], 1)

    def test_single_track_ignores_stray_far_detections(self):
        tracker = make_tracker()
        # Far detections that never repeat at the same place in consecutive frames stay rejected.
        detections = [
            [det(0.0, 0.0)],
            [],
            [],
            [],
            [det(300.0, 0.0)],
            [],
            [det(-300.0, 0.0)],
            [det(300.0, 200.0)],
            [],
        ]
        coords, _ = tracker._link_detections(detections, groups=[[0]], total_labels=1)
        self.assertTrue(np.isnan(coords[4:, 0]).all())
        self.assertNotIn("lost_track_reacquire_confirmed_far", tracker._multiobject_tracking_diag)

    def test_single_track_near_reacquire_unchanged(self):
        tracker = make_tracker()
        detections = [[det(0.0, 0.0)], [], [], [], [det(30.0, 0.0)]]
        coords, _ = tracker._link_detections(detections, groups=[[0]], total_labels=1)
        np.testing.assert_allclose(coords[4, 0], [30.0, 0.0])
        self.assertNotIn("lost_track_reacquire_confirmed_far", tracker._multiobject_tracking_diag)

    def test_two_tracks_keep_the_distance_gate(self):
        tracker = make_tracker()
        # Track 0 is lost at x=0; a far detection repeats for several frames while track 1 stays
        # near x=100. With two individuals the far detection is not given to the lost track.
        detections = [
            [det(0.0, 0.0), det(100.0, 0.0)],
            [det(102.0, 0.0)],
            [det(104.0, 0.0)],
            [det(106.0, 0.0)],
        ]
        detections += [[det(400.0, 0.0), det(108.0 + 2 * i, 0.0)] for i in range(5)]
        coords, _ = tracker._link_detections(detections, groups=[[0], [1]], total_labels=2)
        self.assertTrue(np.isnan(coords[4:, 0]).all())
        np.testing.assert_allclose(coords[4, 1], [108.0, 0.0])
        self.assertNotIn("lost_track_reacquire_confirmed_far", tracker._multiobject_tracking_diag)

    def test_far_detection_at_a_known_non_target_site_is_not_taken(self):
        tracker = make_tracker()
        # Frame 1: the individual is tracked at x=1 and something else is detected at x=300, so
        # x=300 is not the individual. Later the track is lost and only x=300 is detected.
        detections = [[det(0.0, 0.0)], [det(1.0, 0.0), det(300.0, 0.0)], [], [], []]
        detections += [[det(300.0, 0.0)] for _ in range(6)]
        coords, _ = tracker._link_detections(detections, groups=[[0]], total_labels=1)
        np.testing.assert_allclose(coords[1, 0], [1.0, 0.0])
        self.assertTrue(np.isnan(coords[5:, 0]).all())
        self.assertEqual(tracker._multiobject_tracking_diag.get("single_track_non_target_sites"), 1)
        self.assertNotIn("lost_track_reacquire_confirmed_far", tracker._multiobject_tracking_diag)

    def test_weak_far_detections_do_not_confirm(self):
        tracker = make_tracker()
        detections = [[det(0.0, 0.0)], [], [], []] + [[det(300.0 + i, 0.0, score=0.2)] for i in range(6)]
        coords, _ = tracker._link_detections(detections, groups=[[0]], total_labels=1)
        self.assertTrue(np.isnan(coords[4:, 0]).all())

    def test_single_track_starts_only_on_a_confident_detection(self):
        tracker = make_tracker()
        detections = [[det(500.0, 500.0, score=0.1)] for _ in range(3)] + [
            [det(0.0, 0.0, score=0.9)],
            [det(2.0, 0.0, score=0.9)],
        ]
        coords, _ = tracker._link_detections(detections, groups=[[0]], total_labels=1)
        self.assertTrue(np.isnan(coords[:3, 0]).all())
        np.testing.assert_allclose(coords[3, 0], [0.0, 0.0])
        np.testing.assert_allclose(coords[4, 0], [2.0, 0.0])

    def test_can_be_switched_off(self):
        tracker = make_tracker()
        tracker.single_track_far_reacquire_enabled = False
        detections = [
            [det(0.0, 0.0)],
            [],
            [],
            [],
            [det(300.0, 0.0)],
            [det(302.0, 0.0)],
            [det(304.0, 0.0)],
            [det(306.0, 0.0)],
        ]
        coords, _ = tracker._link_detections(detections, groups=[[0]], total_labels=1)
        self.assertTrue(np.isnan(coords[4:, 0]).all())


# Arrays and metadata
# Behavioral checks for the arrays and metadata exposed to the analysis SDK.


@pytest.fixture
def tracker(tmp_path):
    result = GroundingTracking.__new__(GroundingTracking)
    result.long_term_memory_dir = str(tmp_path / "long_term_memory")
    result.pairwise_metrics_max_features = 3
    result.angular_metrics_max_features = 3
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_trajectory_metrics_preserve_missing_frames_and_partial_points(tracker, tmp_path, dtype):
    coords = np.array(
        [
            [0, 0, 3, 4, 6, 0],
            [3, 4, 6, 8, 9, 4],
            [3, 4, 6, 8, 9, 4],
            [np.nan, 5, 0, 0, np.nan, np.nan],
            [np.nan] * 6,
            [6, 8, 3, 4, 6, 0],
        ],
        dtype=dtype,
    )
    paths = tracker.calculate_extensive_metrics(coords, ["a", "b", "c"], 2.0, "sample", "abc", str(tmp_path))
    metrics = {name: np.load(path) for name, path in paths.items()}
    for values in metrics.values():
        assert values.dtype == np.float64
    np.testing.assert_equal(metrics["speed_px_per_frame"][:, 0], [np.nan, 5, 0, np.nan, np.nan, np.nan])
    np.testing.assert_equal(metrics["speed_px_per_sec"][:3, 0], [np.nan, 10, 0])
    np.testing.assert_equal(metrics["acceleration"][:3, 0], [np.nan, np.nan, -20])
    np.testing.assert_equal(metrics["displacement_from_origin"][:, 0], [0, 5, 5, np.nan, np.nan, 10])
    np.testing.assert_equal(metrics["distance_a_to_b"][:3], [5, 5, 5])
    matrix = metrics["inter_feature_distances"]
    np.testing.assert_equal(matrix, matrix.transpose(0, 2, 1))
    assert np.isnan(np.diagonal(matrix, axis1=1, axis2=2)).all()
    np.testing.assert_equal(matrix[:, 0, 1], metrics["distance_a_to_b"])
    np.testing.assert_allclose(metrics["centroids"][0], [3, 4 / 3])
    np.testing.assert_equal(metrics["centroids"][3], [0, 0])
    np.testing.assert_equal(metrics["distance_from_centroid"][3], [np.nan, 0, np.nan])
    np.testing.assert_equal(metrics["bounding_box_metrics"][0], [6, 4, 24])
    assert np.isnan(metrics["bounding_box_metrics"][3:5]).all()
    np.testing.assert_equal(metrics["angular_velocity"][:, 0], [np.nan, 0, 0, np.nan, np.nan, np.nan])


def test_angle_at_coincident_points_is_undefined_without_division_by_zero(tracker, tmp_path):
    points = np.array([[1, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1]], dtype=np.float32)
    with np.errstate(divide="raise", invalid="raise"):
        paths = tracker.calculate_extensive_metrics(
            points, ["a", "b", "c"], 5.0, "sample", "abc", str(tmp_path)
        )
        p1, p2, p3 = points[1].reshape(3, 2)
        assert np.isnan(tracker.calculate_angle(p1, p2, p3))
    assert np.isnan(np.load(paths["angular_velocity"])).all()


def test_metric_limits_preserve_independent_outputs(tracker, tmp_path):
    coords = np.arange(40, dtype=np.float32).reshape(5, 8)
    paths = tracker.calculate_extensive_metrics(coords, list("abcd"), 30, "sample", "all", str(tmp_path))
    assert "inter_feature_distances_skipped" in paths and "inter_feature_distances" not in paths
    assert "angular_velocity_skipped" in paths and "angular_velocity" not in paths
    assert np.load(paths["speed_px_per_sec"]).shape == (5, 4)


def _context(tracker, labels):
    return tracker._resolve_video_output_context("sample.mp4", [(name, name) for name in labels])


def test_group_and_combined_anchors_have_distinct_reproducible_prefixes(tracker):
    labels = ["nose", "ear", "tail"]
    group = _context(tracker, labels)
    combined = _context(tracker, labels + ["foot"])
    assert group["artifact_prefix"] != combined["artifact_prefix"]
    assert group == _context(tracker, labels)
    assert _context(tracker, labels[:2])["artifact_prefix"] == "sample_nose_ear"


def test_distinct_datasets_with_the_same_first_three_labels_remain_retrievable(tracker):
    def track(last_label):
        labels = ["nose", "ear", "tail", last_label]
        context = _context(tracker, labels)
        prefix = Path(context["video_dir"]) / context["artifact_prefix"]
        values = np.arange(16, dtype=np.float32).reshape(2, 8)
        raw = f"{prefix}_raw.npy"
        np.save(raw, values)
        return tracker.finalize_prepared_tracking(
            {
                **context,
                "raw_coords": values,
                "raw_coords_path": raw,
                "anchor_coords_path": f"{prefix}_anchors.npy",
                "dense_tracking": {},
                "label_order": labels,
                "video_path": "sample.mp4",
                "fps": 30,
                "total_frames": 2,
            }
        )

    left = track("left")
    right = track("right")
    assert left["id"] != right["id"]
    assert left["metric_paths"]["centroids"] != right["metric_paths"]["centroids"]
    assert track("right")["id"] == right["id"]
    datasets = json.loads(Path(left["metadata_path"]).read_text(encoding="utf-8"))["datasets"]
    assert len(datasets) == 2
    from core.analysis_sdk import AnalysisSDK

    sdk = AnalysisSDK({"long_term_memory_dir": tracker.long_term_memory_dir})
    entries = sdk.list_tracking_datasets()
    assert len(entries) == 2
    for entry in entries:
        loaded = sdk.load_tracking_dataset(entry["id"])
        assert loaded["path"] == entry["path"]
        assert loaded["labels"] == entry["labels"]
    for result in (left, right):
        assert datasets[result["id"]]["coordinate_paths"]["raw"] == result["coordinate_paths"]["raw"]
        assert datasets[result["id"]]["labels"] == result["labels"]


@pytest.mark.parametrize("label", ["left/right", "a\\b", "🐭" * 72])
def test_labels_remain_single_filename_components_without_losing_their_identity(tracker, label):
    labels = [label, "tail"]
    context = _context(tracker, labels)
    prefix = context["artifact_prefix"]
    assert "/" not in prefix and "\\" not in prefix
    assert len(prefix.encode("utf-8")) < 200
    assert prefix != _context(tracker, [label + "1", "tail"])["artifact_prefix"]
    coordinates = np.ones((3, 4))
    paths = tracker.calculate_extensive_metrics(
        coordinates, labels, 25, context["base"], context["short_features"], context["video_dir"]
    )
    for path in paths.values():
        assert Path(path).is_file()
        assert Path(path).parent == Path(context["video_dir"])


def test_distances_with_matching_display_labels_keep_all_pairs(tracker, tmp_path):
    labels = ["nose", "Ear", "ear"]
    coords = np.array([[0.0, 0.0, 1.0, 0.0, 3.0, 0.0]])
    metrics = tracker.calculate_extensive_metrics(coords, labels, 30, "video", "all", str(tmp_path))
    pairs = [
        np.load(path).item() for key, path in metrics.items() if key.startswith("distance_") and "_to_" in key
    ]
    assert sorted(pairs) == [1.0, 2.0, 3.0]


# Overlays


def test_tracking_overlay_colors_keypoints_by_object():
    with tempfile.TemporaryDirectory() as tmpdir:
        coords_path = os.path.join(tmpdir, "multi_mouse_raw.npy")
        np.save(
            coords_path,
            np.array(
                [[10.0, 10.0, 20.0, 20.0, 40.0, 40.0, 50.0, 50.0]],
                dtype=np.float32,
            ),
        )
        overlay = VideoOverlay()

        overlay.load_from_tracking_results(
            {
                "video_name": "video.mp4",
                "labels": [
                    "mouse_1_nose",
                    "mouse_1_tail",
                    "mouse_2_nose",
                    "mouse_2_tail",
                ],
                "coordinate_paths": {"raw": coords_path},
            }
        )

    colors = overlay._tracking_color_map
    assert colors["mouse_1_nose"] == colors["mouse_1_tail"]
    assert colors["mouse_2_nose"] == colors["mouse_2_tail"]
    assert colors["mouse_1_nose"] != colors["mouse_2_nose"]


def test_tracking_overlay_draws_solid_colored_points():
    with tempfile.TemporaryDirectory() as tmpdir:
        coords_path = os.path.join(tmpdir, "point_raw.npy")
        np.save(coords_path, np.array([[20.0, 20.0]], dtype=np.float32))
        overlay = VideoOverlay()
        overlay.load_from_tracking_results(
            {
                "video_name": "video.mp4",
                "labels": ["mouse_body_center"],
                "coordinate_paths": {"raw": coords_path},
            }
        )

    frame = np.zeros((80, 80, 3), dtype=np.uint8)
    rendered = overlay.apply_overlays(frame, 0)
    rgb = overlay._tracking_color_map["mouse_body_center"]
    expected_bgr = [int(rgb[2]), int(rgb[1]), int(rgb[0])]
    assert rendered[20, 20].tolist() == expected_bgr
    assert rendered[20, 20].tolist() != [255, 255, 255]


def test_tracking_overlay_draws_skeleton_at_sixty_percent_opacity():
    with tempfile.TemporaryDirectory() as tmpdir:
        coords_path = os.path.join(tmpdir, "skeleton_raw.npy")
        np.save(coords_path, np.array([[100.0, 200.0, 300.0, 200.0]], dtype=np.float32))
        overlay = VideoOverlay()
        overlay.set_visibility(show_trails=False)
        overlay.load_from_tracking_results(
            {
                "video_name": "video.mp4",
                "labels": ["mouse_1_nose", "mouse_1_tail"],
                "coordinate_paths": {"raw": coords_path},
            }
        )

    frame = np.zeros((1200, 1200, 3), dtype=np.uint8)
    rendered = overlay.apply_overlays(frame, 0)
    rgb = overlay._tracking_color_map["mouse_1_nose"]
    expected_bgr = np.array([int(rgb[2]), int(rgb[1]), int(rgb[0])], dtype=np.float32) * 0.6
    midpoint = rendered[200, 200].astype(np.float32)
    assert np.all(np.abs(midpoint - expected_bgr) <= 1.0)


# Progress messages


def test_tracking_progress_without_sink_is_silent(capsys):
    emit_tracking_progress(
        "training",
        training_phase="detector",
        current=3,
        total=10,
    )

    assert capsys.readouterr().out == ""


def test_tracking_progress_direct_sink_hides_transport_json(capsys):
    captured = []

    with capture_tracking_progress(captured.append):
        emit_tracking_progress(
            "inference",
            video="mouse.mp4",
            current=20,
            total=100,
        )

    assert capsys.readouterr().out == ""
    assert captured == [
        {
            "type": "tracking_progress",
            "stage": "inference",
            "video": "mouse.mp4",
            "current": 20,
            "total": 100,
        }
    ]


def test_tracking_progress_sink_reaches_langgraph_tool_worker(capsys):
    captured = []

    with capture_tracking_progress(captured.append):
        with ContextThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(
                emit_tracking_progress,
                "training",
                {
                    "training_phase": "crop_pose",
                    "current": 114,
                    "total": 900,
                },
            ).result()

    assert capsys.readouterr().out == ""
    assert captured == [
        {
            "type": "tracking_progress",
            "stage": "training",
            "training_phase": "crop_pose",
            "current": 114,
            "total": 900,
        }
    ]


def test_nested_tracking_progress_capture_restores_outer_sink(capsys):
    outer = []
    inner = []

    with capture_tracking_progress(outer.append):
        emit_tracking_progress("training", current=1, total=3)
        with capture_tracking_progress(inner.append):
            emit_tracking_progress("training", current=2, total=3)
        emit_tracking_progress("training", current=3, total=3)

    assert capsys.readouterr().out == ""
    assert [event["current"] for event in outer] == [1, 3]
    assert [event["current"] for event in inner] == [2]


def test_tracking_diagnostics_are_opt_in_and_context_local(capsys):
    captured = []

    tracking_diagnostic("hidden outside a run")
    with capture_tracking_progress(
        captured.append,
        verbose_diagnostics=False,
    ):
        assert tracking_diagnostics_enabled() is False
        with ContextThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(
                tracking_diagnostic,
                "hidden by default",
            ).result()
    with capture_tracking_progress(
        captured.append,
        verbose_diagnostics=True,
    ):
        assert tracking_diagnostics_enabled() is True
        with ContextThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(
                tracking_diagnostic,
                "raw diagnostic",
            ).result()

    assert capsys.readouterr().out == "raw diagnostic\n"
    assert tracking_diagnostics_enabled() is False
