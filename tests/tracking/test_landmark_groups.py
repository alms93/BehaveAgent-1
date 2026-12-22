"""Identity of interchangeable landmarks."""

import numpy as np
import pytest

from tools.interactive.behaveagent_pose import BehaveAgentPoseTracker
from tools.interactive.behaveagent_pose.core import _bilateral_label_base, _smooth_tracks
from tools.interactive.behaveagent_pose.slot_motion import _align_reference, pair_path


@pytest.fixture
def tracker():
    return BehaveAgentPoseTracker(backbone_name="none")


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("L_ear", "R_ear", "ear"),
        ("animal_1_eyeR", "animal_1_eyeL", "animal_1_eye"),
        ("forelegL4", "forelegR4", "foreleg_4"),
        ("leftFrontTip", "rightFrontTip", "front_tip"),
        ("L_ear", "R_Fr_paw", None),
        ("left_ear", "left_ear", None),
        ("forelegL4", "forelegR2", None),
        ("animal_1_earL", "animal_2_earR", None),
        ("tail_1", "tail_2", None),
        ("head", "abdomen", None),
        ("L", "R", None),
    ],
)
def test_only_bilateral_variants_share_a_base(first, second, expected):
    assert _bilateral_label_base(first, second) == expected


def configure(tracker, labels, declared=None):
    layout = [list(range(len(labels)))]
    tracker._configure_track_layout(
        layout, labels, len(labels), permutation_invariant=True, unordered_keypoint_groups=declared
    )
    return layout


def test_geometry_alone_cannot_join_different_landmarks(tracker, monkeypatch):
    monkeypatch.setenv("BEHAVEAGENT_POSE_UNORDERED_AUTODISCOVER", "1")
    # Three pairs are perfectly symmetric, but only the last pair is homologous.
    xy = [[0, 0], [0, 10], [-3, 4], [3, 4], [-4, -4], [4, -4], [-2, 1], [2, 1]]
    points = np.tile(np.float32(xy), (10, 1, 1))
    labels = ["center", "tip", "L_ear", "R_Fr_paw", "front", "back", "clawL2", "clawR2"]
    layout = configure(tracker, labels)
    result = tracker._fit_unordered_keypoint_groups(points, layout, labels)
    assert result["enabled"]
    assert tracker._unordered_keypoint_groups == [[6, 7]]
    assert tracker._unordered_output_label_order(labels, layout)[0][-2:] == ["claw_2_a", "claw_2_b"]
    layout = configure(tracker, labels, [])
    tracker._fit_unordered_keypoint_groups(points, layout, labels)
    assert tracker._unordered_keypoint_groups == []


def test_types_must_match_in_every_instance(tracker):
    labels = ["center", "head", "earL", "earR", "center", "head", "earL", "pawR"]
    layout = [list(range(4)), list(range(4, 8))]
    tracker._configure_track_layout(
        layout, labels, 4, permutation_invariant=True, unordered_keypoint_groups=None
    )
    xy = np.tile(np.float32([[0, 0], [0, 10], [3, 1], [-3, 1]] * 2), (12, 1, 1))
    assert not tracker._fit_unordered_keypoint_groups(xy, layout, labels)["enabled"]


def test_explicit_anonymous_groups_need_no_side_convention_or_geometry(tracker):
    labels = ["p1", "p2", "p3", "p4"]
    configure(tracker, labels, [{"name": "legs", "indices": [3, 1, 2]}])
    tracker._fit_unordered_keypoint_groups()
    assert tracker._unordered_keypoint_groups == [[1, 2, 3]]
    assert tracker._unordered_group_axis_ref == {}


@pytest.mark.parametrize("groups", [[[0]], [[1, 1]], [[0, 1], [1, 2]], [[0, -1]], [[0, 3]], [[0, 1.5]]])
def test_malformed_or_overlapping_schema_is_rejected_before_training(tracker, groups):
    with pytest.raises(ValueError, match="landmark"):
        configure(tracker, ["point1", "point2", "point3"], groups)


def body():
    return np.float32([[0, 15], [-3, 10], [3, 10], [0, 0], [0, -12]])


@pytest.mark.parametrize("missing", [0, 1, 2, 3, 4])
def test_long_gap_is_invariant_to_flipped_anchor_order(tracker, missing):
    tracker._unordered_keypoint_groups = [[1, 2]]
    reference = body()
    rotated = reference @ np.float32([[0, -1], [1, 0]]) * 1.1 + [28, 29]
    points = np.tile(rotated, (16, 1, 1))
    points[1:14, missing] = np.nan
    conf = np.isfinite(points).all(axis=2).astype(np.float32)
    for order in ([0, 1, 2, 3, 4], [0, 2, 1, 3, 4]):
        anchors = np.full_like(points, np.nan)
        anchors[0] = reference[order]
        fixed, score, flags, report = tracker._refine_pose_tracks(
            points, conf, anchors, [list(range(5))], list("abcde")
        )
        np.testing.assert_allclose(fixed, np.tile(rotated, (16, 1, 1)), atol=1e-5)
        np.testing.assert_allclose(score[1:14, missing], 0.051)
        np.testing.assert_array_equal(flags[1:14, missing], 2)
        assert report["geometry_filled_points"] == 13


def test_geometry_abstains_if_no_member_can_be_identified(tracker):
    tracker._unordered_keypoint_groups = [[1, 2]]
    anchors = body()[None]
    observed = anchors.copy()
    observed[:, 1:3] = np.nan
    score = np.isfinite(observed).all(-1).astype(np.float32)
    fixed, _, flags, _ = tracker._refine_pose_tracks(
        observed, score, anchors, [list(range(5))], list("abcde")
    )
    assert np.isnan(fixed[:, 1:3]).all()
    assert not flags.any()


def test_one_missing_landmark_does_not_use_a_repaired_point_as_evidence(tracker):
    tracker._unordered_keypoint_groups = [[1, 2]]
    anchors = body()[None]
    observed = anchors.copy()
    observed[:, [0, 2, 4]] = np.nan
    score = np.isfinite(observed).all(-1).astype(np.float32)
    fixed, _, _, _ = tracker._refine_pose_tracks(observed, score, anchors, [list(range(5))], list("abcde"))
    assert np.isnan(fixed[:, [0, 2, 4]]).all()


def test_calibration_pools_only_homologous_landmarks(tracker):
    tracker._unordered_keypoint_groups = [[1, 2]]
    tracker._center_keypoint_local_indices = [3]
    anchors = np.tile(body(), (6, 1, 1))
    detections = [[{"center": pose[3], "keypoints": pose, "confidence": np.ones(5)}] for pose in anchors]
    changed = anchors.copy()
    changed[1::2] = changed[1::2, [0, 2, 1, 3, 4]]
    changed[0, 2] = np.nan
    changed[0, 0] += 3
    rows = tracker._anchor_confidence_samples(detections, changed, [list(range(5))], 5, None)
    assert rows[1] == rows[2]
    assert rows[1][1] == 11
    assert all(err == 0 for err, _ in rows[1][0])
    assert rows[0][0][0][0] > 0


def test_smoothing_is_confidence_weighted_and_cannot_bridge_a_gap():
    points = np.float32([[0, 0], [4, 0], [1000, 1], [9, 0], [9, 0]])[:, None]
    conf = np.float32([1, 0.5, 0, 1, 1])[:, None]
    out, _ = _smooth_tracks(points, conf, 5)
    np.testing.assert_allclose(out[:, 0, 0], [1, 6 / 3.5, 1000, 9, 9])
    np.testing.assert_array_equal(points[2], [[1000, 1]])


@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize("candidates", [True, False])
def test_lone_measurement_moves_once_even_when_the_other_channel_is_missing(tracker, slot, candidates):
    tracker._unordered_keypoint_groups = [[0, 1]]
    before = np.float32([[10, 4], [30, 4], [15, 7]])
    scores = np.float32([0, 0, 0.8])
    points = before.copy()
    points[slot] = np.nan
    points[1 - slot] = before[slot]
    scores[1 - slot] = 0.9
    det = {"keypoints": points, "confidence": scores}
    if candidates:
        det["keypoint_candidates"] = [np.float32([[*before[slot], 0.9]])] * 2
    got = tracker._permute_detection_to_slots(det, before)
    np.testing.assert_allclose(got["keypoints"][slot], before[slot])
    assert np.isnan(got["keypoints"][1 - slot]).all()
    assert got["confidence"][1 - slot] == 0
    assert got["confidence"][slot] == pytest.approx(0.9)
    np.testing.assert_array_equal(got["keypoints"][2], before[2])
    assert np.isnan(points[slot]).all()


def test_collapsed_peak_keeps_strongest_and_independent_third_landmark(tracker):
    tracker._unordered_keypoint_groups = [[0, 1, 2]]
    coords = np.float32([[5, 10], [5, 10], [20, 10]])
    scores = np.float32([0.4, 0.9, 0.6])
    for prior in (np.full_like(coords, np.nan), np.float32([[5, 10], [12, 10], [20, 10]])):
        result = tracker._permute_detection_to_slots({"keypoints": coords, "confidence": scores}, prior)
        valid = np.isfinite(result["keypoints"]).all(axis=1)
        assert valid.sum() == 2
        np.testing.assert_allclose(result["keypoints"][valid], [[5, 10], [20, 10]])
        np.testing.assert_allclose(result["confidence"][valid], [0.9, 0.6])
        np.testing.assert_array_equal(result["confidence"][~valid], 0)


def test_equally_good_assignments_maintain_observations_but_flag_identity(tracker):
    tracker._unordered_keypoint_groups = [[0, 1]]
    current = np.float32([[0, 1], [0, -1]])
    result = tracker._permute_detection_to_slots(
        {"keypoints": current, "confidence": np.float32([0.9, 0.8])}, np.float32([[-1, 0], [1, 0]])
    )
    assert result["ambiguous_slot_indices"] == [0, 1]
    np.testing.assert_allclose(result["keypoints"], current)


@pytest.mark.parametrize("factor", [0.1, 1, 40])
def test_spacing_and_side_axis_scale_with_observations(tracker, factor):
    tracker._unordered_keypoint_groups = [[1, 2]]
    tracker._center_keypoint_local_indices = [3]
    pose = body() * factor
    poses = np.tile(pose, (15, 1, 1))
    poses[::2] = poses[::2, [0, 2, 1, 3, 4]]
    layout = [list(range(5))]
    tracker._fit_unordered_group_spacing(poses, layout)
    radius = tracker._unordered_duplicate_distance_px([1, 2])
    assert radius == pytest.approx(2.7 * factor)
    axis = tracker._fit_object_local_axes(poses, layout)["active"][0]
    assert axis["center_index"] == 3
    assert axis["reference_index"] == 0
    assert axis["axis_quality"] == pytest.approx(1)
    linked = tracker._permute_detection_to_slots({"keypoints": poses[0], "confidence": np.ones(5)}, pose)
    np.testing.assert_allclose(linked["keypoints"], pose)


def test_legacy_model_uses_measured_spacing_and_ignores_invalid_geometry_group(tracker):
    saved = {
        "unordered_keypoint_groups": {
            "reason": "geometry_discovery",
            "active": [
                {"labels": ["legL", "legR"], "local_indices": [0, 1]},
                {"labels": ["L_ear", "R_paw"], "local_indices": [2, 3]},
            ],
        },
        "unordered_group_spacing": {
            "active": [
                {
                    "local_indices": [0, 1],
                    "pair_distance_p05_px": 4,
                    "pair_distance_p50_px": 6,
                    "duplicate_distance_px": 10,
                },
                {"local_indices": [2, 3], "duplicate_distance_px": 10},
            ],
        },
    }
    report = tracker._load_unordered_state_from_diagnostics(saved)
    assert report["group_count"] == 1 and report["spacing_count"] == 1
    assert tracker._unordered_keypoint_groups == [[0, 1]]
    assert tracker._unordered_duplicate_distance_px([0, 1]) == pytest.approx(2.7)
    assert saved["unordered_group_spacing"]["active"][0]["duplicate_distance_px"] == 10
    tracker._load_unordered_state_from_diagnostics({})
    assert not tracker._unordered_group_spacing


def test_offline_permutation_preserves_flags_and_reestablishes_singletons(tracker):
    tracker._unordered_keypoint_groups = [[1, 2]]
    frames = np.tile(body(), (9, 1, 1))
    frames[2:5, 2] = np.nan
    scores = np.tile(np.float32([1, 0.8, 0.9, 1, 1]), (9, 1))
    scores[2:5, 2] = 0
    expected_flags = np.zeros_like(scores, dtype=np.uint8)
    expected_flags[1, 2] = 1
    expected_flags[7, 1] = 2
    flags = expected_flags.copy()
    order = [0, 2, 1, 3, 4]
    permuted = frames.copy()
    permuted[1::2] = frames[1::2, order]
    conf = scores.copy()
    conf[1::2] = scores[1::2, order]
    flags[1::2] = flags[1::2, order]
    output, new_scores, _ = tracker._canonicalize_unordered_slots(
        permuted, conf, [list(range(5))], flags=flags
    )
    np.testing.assert_allclose(frames, output, equal_nan=True)
    np.testing.assert_allclose(new_scores, scores)
    np.testing.assert_array_equal(flags, expected_flags)


def test_more_than_two_members_use_one_to_one_assignment_with_partial_visibility(tracker):
    tracker._unordered_keypoint_groups = [[0, 1, 2]]
    initial = np.float32([[0, 0], [5, 0], [10, 0]])
    arr = np.stack([initial, initial[[1, 2, 0]], initial[[2, 0, 1]]])
    arr[1, 1] = np.nan
    result, _, _ = tracker._canonicalize_unordered_slots(arr, None, [[0, 1, 2]])
    np.testing.assert_allclose(result[1, :2], initial[:2])
    assert np.isnan(result[1, 2]).all()
    np.testing.assert_allclose(result[2], initial)


def test_temporal_alignment_handles_rotation_occlusion_and_global_translation(tracker):
    tracker._unordered_keypoint_groups = [[1, 2]]
    tracker._center_keypoint_local_indices = [3]
    layout = [list(range(5))]
    seq = np.tile(body(), (18, 1, 1))
    tracker._fit_unordered_group_spacing(seq, layout)
    tracker._fit_object_local_axes(seq, layout)
    seq[7:] *= -1
    seq += np.arange(len(seq))[:, None, None] * np.float32([15, -2])
    seq[5:8, 1:3] = np.nan
    shuffled = seq.copy()
    shuffled[8:] = seq[8:, [0, 2, 1, 3, 4]]
    result, _, _ = tracker._canonicalize_unordered_slots(shuffled, np.ones((18, 5)), layout)
    np.testing.assert_allclose(result, seq, equal_nan=True)


def test_partial_peak_pool_preserves_other_source_and_logs_actual_destination(tracker):
    tracker._unordered_keypoint_groups = [[0, 1]]
    tracker.debug_unordered_assignment_enabled = True
    tracker._reset_unordered_assignment_debug()
    prior = np.float32([[np.nan, np.nan], [30, 4]])
    det = {
        "keypoints": np.float32([[30, 4], [10, 4]]),
        "confidence": np.float32([0.7, 0.9]),
        "keypoint_candidates": [np.float32([[30, 4, 0.7]]), None],
    }
    got = tracker._permute_detection_to_slots(det, prior)
    np.testing.assert_allclose(got["keypoints"], [[10, 4], [30, 4]])
    np.testing.assert_allclose(got["confidence"], [0.9, 0.7])
    det["keypoints"][1] = np.nan
    tracker._permute_detection_to_slots(det, prior)
    event = tracker._unordered_assignment_events[-1]
    assert event["cost_matrix_slots"] == [1]
    assert event["assignments"] == [{"candidate": 0, "slot": 1, "cost_px": 0.0}]


@pytest.mark.parametrize(
    ("cost", "expected"),
    [
        ([[1.0]], None),
        ([[2.0, 3.0]], 1.0),
        ([[3.0], [1.5]], 1.5),
        ([[2.0, 0.0], [1.0, 2.0]], 3.0),
        ([[2.0, 0.0], [1.0, 2.0], [1.2, 4.0]], 0.2),
    ],
)
def test_assignment_margin_includes_alternative_peaks(tracker, cost, expected):
    margin = tracker._assignment_margin(np.float32(cost))
    assert margin is None if expected is None else margin == pytest.approx(expected)


def test_repair_mask_and_scores_follow_label_permutation(tracker):
    points = np.float32([[[1, 2], [8, 9]], [[2, 2], [np.nan, np.nan]], [[3, 2], [8, 9]]])
    score = np.float32([[1, 1], [1, 0], [1, 1]])
    result = tracker._finish_linked_tracks(points, score, [[0, 1]], ["front", "back"], output_channels=[1, 0])
    np.testing.assert_allclose(result.coordinates[1, 0], [8, 9])
    np.testing.assert_array_equal(result.interpolated_mask, [[0, 0], [1, 0], [0, 0]])
    assert result.confidence[1, 0] == pytest.approx(0.051)
    assert result.refinement["per_feature"]["back"]["temporal_filled"] == 1


def test_dropped_duplicate_cannot_retain_a_repair_flag(tracker):
    tracker._unordered_keypoint_groups = [[0, 1]]
    flags = np.uint8([[1, 0]])
    xy = np.float32([[[5, 8], [5, 8]]])
    out, cf, _ = tracker._canonicalize_unordered_slots(xy, np.float32([[0.051, 1]]), [[0, 1]], flags=flags)
    assert np.isnan(out[0, 0]).all()
    assert cf[0, 0] == 0
    assert not flags.any()


@pytest.mark.parametrize(
    ("labels", "saved", "eligible"),
    [
        (["animal_ear_a", "animal_ear_b"], False, True),
        (["animal_ear_slot_1", "animal_ear_slot_2"], False, True),
        (["animal_ear1", "animal_ear2"], True, True),
        (["animal_ear1", "animal_ear2"], False, False),
        (["animal_ear1", "animal_paw2"], True, False),
        (["animal_ear1", "other_ear2"], True, False),
        (["animal_ear_a", "animal_paw_b"], True, False),
    ],
)
def test_anonymous_pair_naming_is_compatible_with_saved_models(tracker, labels, saved, eligible):
    if saved:
        tracker._load_unordered_state_from_diagnostics(
            {
                "unordered_keypoint_groups": {
                    "reason": "geometry_discovery",
                    "active": [{"local_indices": [2, 3], "labels": labels}],
                }
            }
        )
    else:
        labels = ["center", "head", *labels]
        layout = configure(tracker, labels)
        xy = np.tile(np.float32([[0, 0], [0, 10], [-2, 5], [2, 5]]), (10, 1, 1))
        tracker._fit_unordered_keypoint_groups(xy, layout, labels)
    assert bool(tracker._unordered_keypoint_groups) == eligible


def test_incomplete_saved_metadata_does_not_activate_an_invalid_axis(tracker):
    tracker._load_unordered_state_from_diagnostics(
        {
            "keypoints_per_object": 4,
            "unordered_keypoint_groups": {"active": [{"local_indices": [2, 3]}, {"local_indices": [0, 8]}]},
            "unordered_group_spacing": {
                "active": [
                    {"local_indices": [2, 3], "pair_distance_p50_px": "NaN", "duplicate_distance_px": 10}
                ]
            },
            "object_local_axis": {
                "active": [{"local_indices": [2, 3], "reference_index": 4, "center_index": 2}]
            },
        }
    )
    assert tracker._unordered_keypoint_groups == [[2, 3]]
    assert not tracker._object_local_axis_by_group
    assert tracker._unordered_duplicate_distance_px([2, 3]) == 0


def test_overlapping_object_positions_do_not_move_a_prior_across_an_occlusion(tracker):
    from tools.interactive.behaveagent_pose.assignment import DetectionLinker

    tracker._unordered_keypoint_groups = [[0, 1]]
    tracker._center_keypoint_local_indices = [2]
    tracker._pose_model = object()
    linker = DetectionLinker(tracker, [list(range(3))], 3, 3)
    for frame, points in enumerate(
        (
            [[0, 0], [10, 0], [5, 0]],
            [[12, 0], [np.nan, np.nan], [17, 0]],
            [[np.nan, np.nan], [34, 0], [29, 0]],
        )
    ):
        p = np.float32(points)
        detection = {
            "keypoints": p,
            "confidence": np.isfinite(p).all(-1).astype(np.float32),
            "center": p[2],
            "score": 1.0,
        }
        linker._write_and_update(0, detection, frame)
    assert np.isnan(linker.coords[2, 0]).all()
    np.testing.assert_allclose(linker.coords[2, 1], [34, 0])


def test_shared_calibration_survives_per_video_reset_but_never_crosses_layout_or_size(tracker):
    labels = ["nose", "ear_a", "ear_b", "body_center", "tail"]
    groups = configure(tracker, labels)
    anchors = np.tile(body(), (12, 1, 1))
    short = anchors[:2]
    frame_shape = (240, 320)
    fn = tracker._fit_landmark_calibration
    first = fn(short, groups, labels, frame_shape, pooled=anchors)
    tracker._reset_inference_state()
    second = fn(short, groups, labels, frame_shape, reuse=True)
    assert first == second
    assert all(item["calibration_source"] == "shared_training" for item in second)
    assert second[1]["active"][0]["samples"] == 12
    assert (
        fn(short, groups, labels[::-1], frame_shape, reuse=True)[0]["calibration_source"] == "anchor_coords"
    )
    assert fn(short, groups, labels, (480, 640), reuse=True)[0]["calibration_source"] == "anchor_coords"
    fn(short, groups, labels, frame_shape)
    assert fn(short, groups, labels, frame_shape, reuse=True)[0]["active_count"] == 0


def test_independent_peaks_can_pass_closer_than_secondary_heatmap_peaks(tracker):
    labels = ["nose", "a", "b", "center", "tail"]
    layout = configure(tracker, labels, [[1, 2]])
    tracker._fit_landmark_calibration(np.tile(body(), (10, 1, 1)), layout, labels, (240, 320))
    p = body()
    p[1:3, 0] *= 0.4
    spacing = np.linalg.norm(p[1] - p[2])
    assert (
        tracker._coincident_peak_radius([1, 2]) < spacing < tracker._unordered_duplicate_distance_px([1, 2])
    )
    got = tracker._permute_detection_to_slots({"keypoints": p, "confidence": np.ones(5)}, body())
    np.testing.assert_allclose(got["keypoints"], p)


def test_asymmetric_anchors_cannot_impose_a_slot_specific_collision_radius(tracker):
    tracker._unordered_keypoint_groups = [[1, 2]]
    poses = np.tile(body(), (12, 1, 1))
    poses[:, 1, 0] -= 5
    layout = [list(range(5))]
    tracker._fit_duplicate_keypoint_guard(poses, layout)
    original = tracker._duplicate_keypoint_guard_thresholds
    assert original[0, 1] == original[0, 2]
    poses[::3] = poses[::3, [0, 2, 1, 3, 4]]
    tracker._fit_duplicate_keypoint_guard(poses, layout)
    assert original == tracker._duplicate_keypoint_guard_thresholds


def test_reordered_shared_anchors_are_aligned_before_training(tracker, monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from tools.interactive.behaveagent_pose import backend

    capture = Mock()
    capture.get.return_value = 100
    monkeypatch.setattr(backend, "video_capture", lambda _: nullcontext(capture))
    monkeypatch.setattr(tracker, "_decode_specific_frames", lambda *_: {0: np.zeros((100, 100, 3))})
    labels = ["tip", "heel", "center"]
    layout = configure(tracker, labels)
    payload = {
        "label_order": ["heel", "tip", "center"],
        "anchor_coords_array": np.float32([[30, 30, 10, 10, 20, 20]]),
        "video_path": "example.mp4",
        "n_instances": 1,
        "instance_size": 3,
    }
    _, obs, _ = tracker._shared_training_observations(
        [payload], groups=layout, label_order=labels, num_keypoints=3
    )
    np.testing.assert_array_equal(obs[0][0].keypoints, [[10, 10], [30, 30], [20, 20]])


def test_guards_resolve_nearest_collision_first_without_rejecting_a_third_point(tracker):
    tracker._duplicate_keypoint_guard_thresholds = {(0, 1): 4, (1, 2): 4}
    points = np.float32([[[0, 0], [1, 0], [3, 0]], [[0, 2], [1, 2], [3, 2]]])
    confidence = np.float32([[1, 0.25, 0.06], [0.9, 0.8, 0.7]])
    report = tracker._apply_duplicate_track_guard(points, confidence, [[0, 1, 2]])
    assert report["rejected_points"] == 1
    assert np.isnan(points[0, 1]).all()
    np.testing.assert_allclose(points[0, 2], [3, 0])
    assert np.isfinite(points[1]).all()


@pytest.mark.parametrize("scale", [0.1, 1.0, 20.0])
@pytest.mark.parametrize("calibrated", [True, False])
def test_named_landmark_collision_rejects_only_the_jumping_point_before_smoothing(tracker, scale, calibrated):
    # No anatomical names and an object translating by half its length every frame.
    layout = [[0, 1, 2]]
    x = np.tile(np.float32([[0, 0], [10, 0], [20, 0]]), (40, 1, 1)) * scale
    x[:, :, 0] += scale * np.arange(40, dtype=np.float32)[:, None] * 10
    x[14:17, 0] = x[14:17, 2]
    original = x.copy()
    conf = np.ones((40, 3), np.float32)
    if calibrated:
        tracker._fit_duplicate_keypoint_guard(x[:12], layout)
    guarded, scores, diag = tracker._reject_fixed_collisions(x, conf, layout)
    assert diag["rejected_points"] == 3
    assert np.isnan(guarded[14:17, 0]).all()
    np.testing.assert_array_equal(guarded[:, 1:], x[:, 1:])
    np.testing.assert_array_equal(scores[14:17, 0], 0)
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(conf, 1)
    tracker.keypoint_motion_gate_floor_px = 1000.0
    tracker.keypoint_motion_gate_cap_px = 1000.0
    result = tracker._finish_linked_tracks(x, conf, layout, ["p", "q", "r"])
    assert result.refinement["fixed_landmark_collisions"]["rejected_points"] == 3
    assert result.interpolated_mask[14:17, 0].all()
    assert not result.interpolated_mask[:, 1:].any()


@pytest.mark.parametrize(
    "case", ["cross", "turn", "slow", "long", "edge", "missing_support", "anonymous", "disabled"]
)
def test_fixed_collision_guard_does_not_reject_ambiguous_motion(tracker, case):
    layout = [[0, 1, 2]]
    xy = np.tile(np.float32([[0, 0], [10, 0], [20, 0]]), (30, 1, 1))
    tracker._fit_duplicate_keypoint_guard(xy, layout)
    scores = np.ones((30, 3), np.float32)
    xy[10, 0] = xy[10, 2]
    if case == "cross":
        xy[11:, [0, 2]] = xy[11:, [2, 0]]
    elif case == "turn":
        xy[11:] = xy[11:] @ np.float32([[0, -1], [1, 0]])
    elif case == "slow":
        xy[6:15, 0, 0] = [4, 8, 12, 16, 20, 16, 12, 8, 4]
    elif case == "long":
        xy[10:23, 0] = xy[10:23, 2]
    elif case == "edge":
        xy[:10, 0] = np.nan
    elif case == "missing_support":
        scores[10, 1] = 0
    elif case == "anonymous":
        tracker._unordered_keypoint_groups = [[0, 2]]
    elif case == "disabled":
        tracker.refinement_enabled = False
    valid, conf, report = tracker._reject_fixed_collisions(xy, scores, layout)
    assert report["rejected_points"] == 0
    np.testing.assert_array_equal(valid, xy)
    np.testing.assert_array_equal(conf, scores)


@pytest.mark.parametrize("quality, repair", [(0.051, 2), (0.9, 1), (0.08, 0)])
@pytest.mark.parametrize("singleton", [False, True])
def test_unreliable_pivot_cannot_move_a_stationary_pair(tracker, quality, repair, singleton):
    tracker._unordered_keypoint_groups = [[1, 2]]
    tracker._center_keypoint_local_indices = [3]
    layout = [list(range(5))]
    poses = np.tile(body(), (14, 1, 1))
    tracker._fit_unordered_group_spacing(poses, layout)
    tracker._fit_object_local_axes(poses, layout)
    confidence = np.ones((len(poses), 5), dtype=np.float32)
    flags = np.zeros_like(confidence, dtype=np.uint8)
    # The pivot shifts independently during a dropout while both tips remain stationary.
    poses[6, 3, 0] += 6 if singleton else 12
    confidence[6, 3] = quality
    flags[6, 3] = repair
    if singleton:
        poses[6, 1] = np.nan
        confidence[6, 1] = 0
    result, scores, _ = tracker._canonicalize_unordered_slots(poses, confidence, layout, flags=flags)
    np.testing.assert_allclose(result, poses, equal_nan=True)
    np.testing.assert_allclose(scores, confidence)
    assert flags[6, 3] == repair


def test_fast_translation_without_axis_resolves_pair_by_relative_motion(tracker):
    tracker._unordered_keypoint_groups = [[0, 1]]
    poses = np.tile(np.float32([[0, 0], [0, 4]]), (10, 1, 1))
    poses += np.arange(len(poses))[:, None, None] * np.float32([20, 5])
    shuffled = poses.copy()
    shuffled[1::2] = shuffled[1::2, ::-1]
    result, _, _ = tracker._canonicalize_unordered_slots(shuffled, None, [[0, 1]])
    np.testing.assert_allclose(result, poses)


@pytest.mark.parametrize("kind", ["collapse", "missing", "low_score", "reversed_input"])
def test_axis_reversal_while_landmark_pair_remains_visible(tracker, kind):
    layout = [list(range(5))]
    tracker._unordered_keypoint_groups = [[1, 2]]
    tracker._center_keypoint_local_indices = [3]
    poses = np.tile(body(), (40, 1, 1))
    tracker._fit_unordered_group_spacing(poses, layout)
    tracker._fit_object_local_axes(poses, layout)
    confidence = np.ones(poses.shape[:2], dtype=np.float32)
    # An end-on object can reverse its projected heading without exchanging
    # the positions of two clearly separated landmarks.
    poses[14:26, 0, 1] *= -1
    for t in (14, 26):
        if kind == "missing":
            poses[t, 0] = np.nan
            confidence[t, 0] = 0
        elif kind == "low_score":
            confidence[t, 0] = 0.05
        else:
            poses[t, 0, 1] = 0.01
    shuffled = poses.copy()
    if kind == "reversed_input":
        shuffled[1::2] = poses[1::2, [0, 2, 1, 3, 4]]
    result, _, _ = tracker._canonicalize_unordered_slots(shuffled, confidence, layout)
    np.testing.assert_allclose(result, poses, equal_nan=True)


@pytest.mark.parametrize("angle", [40, 80, 105, 150, 180])
def test_a_turn_supported_by_an_intact_axis_can_move_the_pair(tracker, angle):
    layout = [list(range(5))]
    tracker._unordered_keypoint_groups = [[1, 2]]
    tracker._center_keypoint_local_indices = [3]
    poses = np.tile(body(), (24, 1, 1))
    tracker._fit_unordered_group_spacing(poses, layout)
    tracker._fit_object_local_axes(poses, layout)
    t = np.deg2rad(angle)
    poses[12:] = poses[12:] @ [[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]
    shuffled = poses.copy()
    shuffled[12:] = poses[12:, [0, 2, 1, 3, 4]]
    result, _, _ = tracker._canonicalize_unordered_slots(shuffled, None, layout)
    np.testing.assert_allclose(result, poses)


@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 1], [1, 2, 0]])
def test_three_member_collision_preserves_distinct_endpoints_in_score_order(tracker, order):
    tracker._unordered_keypoint_groups = [[0, 1, 2]]
    tracker._unordered_group_spacing = {(0, 1, 2): {"duplicate_distance_px": 3.0}}
    xy = np.float32([[[0, 4], [2, 4], [4, 4]]])[:, order]
    confidence = np.float32([[0.6, 0.7, 0.8]])[:, order]
    out, scores, diagnostic = tracker._canonicalize_unordered_slots(xy, confidence, [[0, 1, 2]])
    visible = np.isfinite(out[0, :, 0])
    assert diagnostic["duplicates_removed"] == 1
    np.testing.assert_allclose(sorted(out[0, visible, 0]), [0, 4])
    np.testing.assert_allclose(sorted(scores[0]), [0, 0.6, 0.8])


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("order", [[0, 1, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]])
def test_peak_suppression_is_independent_of_tied_channel_order(tracker, vertical, order):
    # The middle point overlaps both endpoints. Letting the first input
    # win a tie could discard two separate measurements.
    points = np.float32([[0, 3], [2, 3], [4, 3]])
    if vertical:
        points = points[:, ::-1]
    scores = np.full(3, 0.8, dtype=np.float32)
    candidates = np.column_stack((points, scores))
    result = tracker._dedupe_unordered_candidates(candidates[order], 3.0)
    np.testing.assert_array_equal(result, candidates[[0, 2]])

    tracker._unordered_keypoint_groups = [[0, 1, 2]]
    tracker._unordered_group_spacing = {(0, 1, 2): {"duplicate_distance_px": 3.0}}
    out, _, _ = tracker._canonicalize_unordered_slots(points[None, order], scores[None], [[0, 1, 2]])
    visible = np.isfinite(out[0]).all(-1)
    np.testing.assert_array_equal(np.sort(out[0, visible, int(vertical)]), [0, 4])


def test_position_cannot_break_a_near_tie_in_confidence(tracker):
    stronger = np.nextafter(np.float32(0.8), np.float32(1))
    peaks = np.float32([[5, 4, 0.8], [6, 4, stronger]])
    kept = tracker._dedupe_unordered_candidates(peaks, 2.0)
    np.testing.assert_array_equal(kept, peaks[1:])
    tracker._unordered_keypoint_groups = [[0, 1]]
    tracker._unordered_group_spacing = {(0, 1): {"duplicate_distance_px": 2.0}}
    out, scores, _ = tracker._canonicalize_unordered_slots(peaks[None, :, :2], peaks[None, :, 2], [[0, 1]])
    assert np.isnan(out[0, 0]).all() and scores[0, 0] == 0
    np.testing.assert_array_equal(out[0, 1], peaks[1, :2])
    assert scores[0, 1] == stronger


@pytest.mark.parametrize("repaired", [True, False])
@pytest.mark.parametrize("vertical", [False, True])
def test_colliding_points_keep_the_same_position_after_an_exchange(tracker, repaired, vertical):
    tracker._unordered_keypoint_groups = [[1, 3]]
    tracker._unordered_group_spacing = {(1, 3): {"duplicate_distance_px": 3.0}}
    confidence = 0.051 if repaired else 0.9
    pair = np.float32([[2, 5], [1, 5]])
    if vertical:
        pair = pair[:, ::-1]
    for first, second in ((0, 1), (1, 0)):
        points = np.float32([[[5, 5], pair[first], [20, 7], pair[second]]])
        scores = np.float32([[1, confidence, 1, confidence]])
        flags = np.uint8([[0, repaired, 0, repaired]])
        out, cf, diag = tracker._canonicalize_unordered_slots(points, scores, [[0, 1, 2, 3]], flags=flags)
        assert diag["duplicates_removed"] == 1
        keep = np.isfinite(out[0, :, 0])
        np.testing.assert_array_equal(out[0, [0, 2]], points[0, [0, 2]])
        np.testing.assert_array_equal(out[0, [1, 3]][keep[[1, 3]]], [pair[1]])
        np.testing.assert_allclose(cf[0, [1, 3]][keep[[1, 3]]], [confidence])
        assert flags[0, keep].sum() == int(repaired)
        assert not flags[0, ~keep].any() and not cf[0, ~keep].any()


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("size", [2, 3, 5])
def test_restarting_anonymous_tracks_does_not_choose_by_channel_index(tracker, size, vertical):
    tracker._unordered_keypoint_groups = [list(range(size))]
    tracker.keypoint_motion_gate_reset_gap = 3
    layout = [list(range(size))]
    values = np.column_stack((np.arange(size) * 10, np.zeros(size))).astype(np.float32)
    if vertical:
        values = values[:, ::-1]
    points = np.tile(values, (12, 1, 1)) + np.arange(12, dtype=np.float32)[:, None, None]
    points[3:8] = np.nan
    cf = np.isfinite(points).all(-1).astype(np.float32)
    reference, _, _ = tracker._canonicalize_unordered_slots(points, cf, layout)
    shuffled = points.copy()
    shuffled[8:] = points[8:, ::-1]
    result, _, diag = tracker._canonicalize_unordered_slots(shuffled, cf, layout)
    np.testing.assert_array_equal(result, reference)
    if size == 2:
        assert diag["ambiguous_frames"] >= 1


@pytest.mark.parametrize("flip_first", [False, True])
def test_equal_motion_costs_do_not_depend_on_incoming_pair_order(tracker, flip_first):
    tracker._unordered_keypoint_groups = [[0, 1]]
    # East/west followed by north/south is an exact tie. The convention
    # at the first frame is arbitrary but later input order is irrelevant.
    raw = np.float32([[[-1, 0], [1, 0]], [[0, -1], [0, 1]], [[0, -2], [0, 2]]])
    if flip_first:
        raw[0] = raw[0, ::-1]
    for mask in [[False, True, False], [False, False, True], [False, True, True]]:
        before, _, _ = tracker._canonicalize_unordered_slots(raw, None, [[0, 1]])
        other = raw.copy()
        other[mask] = raw[mask, ::-1]
        after, _, diagnostics = tracker._canonicalize_unordered_slots(other, None, [[0, 1]])
        np.testing.assert_array_equal(after, before)
        assert diagnostics["ambiguous_frames"] == 1


def test_strong_motion_evidence_overrides_image_order(tracker):
    tracker._unordered_keypoint_groups = [[0, 1]]
    path = np.float32([[[-1, -9], [1, 9]], [[1, -9], [-1, 9]], [[3, -8], [-3, 8]]])
    observed = path.copy()
    observed[1] = path[1, ::-1]
    out, _, _ = tracker._canonicalize_unordered_slots(observed, None, [[0, 1]])
    np.testing.assert_array_equal(out, path)


def test_anonymous_triplet_motion_is_invariant_to_camera_translation(tracker):
    tracker._unordered_keypoint_groups = [[0, 1, 2]]
    landmarks = np.float32([[0, 0], [8, 1], [1, 8]])
    angle = -0.35
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.float32([[c, -s], [s, c]])
    trajectory = np.stack([landmarks, landmarks @ rotation.T + np.float32([100, 0])])
    raw = trajectory.copy()
    raw[1] = raw[1, [2, 1, 0]]
    out, _, _ = tracker._canonicalize_unordered_slots(raw, None, [[0, 1, 2]])
    np.testing.assert_allclose(out, trajectory)


@pytest.mark.parametrize("moved", ["reference", "pivot", "delayed_pivot"])
def test_a_single_jumping_axis_endpoint_cannot_rotate_a_visible_pair(tracker, moved):
    layout = [list(range(5))]
    tracker._unordered_keypoint_groups = [[1, 2]]
    tracker._center_keypoint_local_indices = [3]
    poses = np.tile(body(), (32, 1, 1))
    tracker._fit_unordered_group_spacing(poses, layout)
    tracker._fit_object_local_axes(poses, layout)
    # A confident reference can move independently of two visible landmarks.
    # Only a later observation of the pivot corroborates the new heading.
    if moved == "reference":
        poses[12:, 0, 1] = -15
    elif moved == "pivot":
        poses[12:, 3, 1] = 30
    else:
        poses[12:, 0, 1] = -8
        poses[13:, 3, 1] = 7
    poses += np.arange(len(poses))[:, None, None] * np.float32([4, 2])
    shuffled = poses.copy()
    shuffled[::2] = poses[::2, [0, 2, 1, 3, 4]]
    result, _, _ = tracker._canonicalize_unordered_slots(shuffled, None, layout)
    # Either global anonymous convention is valid. No individual slot may
    # exchange mid-trajectory when no coherent rotation has been observed.
    if np.allclose(result[0, 1], poses[0, 2]):
        result = result[:, [0, 2, 1, 3, 4]]
    np.testing.assert_allclose(result, poses)


@pytest.mark.parametrize("length", [1, 5])
@pytest.mark.parametrize("visible", [1, 2])
@pytest.mark.parametrize("event", ["before", "after", "turn", "change_member"])
def test_partial_pair_keeps_its_path_through_separate_heading_errors(tracker, length, visible, event):
    layout = [list(range(5))]
    tracker._unordered_keypoint_groups = [[1, 2]]
    tracker._center_keypoint_local_indices = [3]
    poses = np.tile(body(), (80, 1, 1))
    tracker._fit_unordered_group_spacing(poses, layout)
    tracker._fit_object_local_axes(poses, layout)
    if event == "turn":
        poses[40:70] *= -1
    elif event == "before":
        poses[:21, 0] *= -1
    else:
        poses[40:70, 0] *= -1
    poses += np.arange(len(poses))[:, None, None] * np.float32([4, 2])
    poses[30 : 30 + length, 3 - visible] = np.nan
    if event == "change_member":
        # The second singleton is the opposite member. It cannot inherit
        # the previous slot solely because it is the only point in view.
        poses[30 + length : 32 + length, visible] = np.nan
    confidence = np.tile(np.float32([1, 0.9, 0.8, 1, 1]), (len(poses), 1))
    confidence[~np.isfinite(poses).all(axis=2)] = 0
    shuffled, scores = poses.copy(), confidence.copy()
    shuffled[1::2, 1:3] = poses[1::2, [2, 1]]
    scores[1::2, 1:3] = confidence[1::2, [2, 1]]
    result, score, _ = tracker._canonicalize_unordered_slots(shuffled, scores, layout)
    if np.allclose(result[0, 1], poses[0, 2]):
        result[:, 1:3] = result[:, [2, 1]]
        score[:, 1:3] = score[:, [2, 1]]
    np.testing.assert_allclose(result, poses)
    np.testing.assert_allclose(score, confidence)


@pytest.mark.parametrize("extra", ["rotates", "translates", "missing", "weak"])
@pytest.mark.parametrize("shuffled", [True, False])
def test_joint_rotation_with_noisy_short_axis(extra, shuffled):
    # Shortening a short reference magnifies its prediction error at the pair.
    # The independent landmark can still support a half turn of the full pose.
    xy = np.tile(np.float32([[0, 0], [0, 8], [-5, 18], [5, 18], [0, -15]]), (40, 1, 1))
    xy[18:] *= -1
    xy[18:, 1, 1] = -6.2
    if extra == "missing":
        xy[18:, 4] = np.nan
    elif extra == "translates":
        xy[18:, 4] = xy[17, 4] + [0, -36]
    xy += np.arange(len(xy))[:, None, None] * np.float32([5, -2])
    score = np.isfinite(xy).all(axis=-1).astype(np.float32)
    if extra == "weak":
        score[18:, 4] = 0.1
    exchange = np.zeros(len(xy), dtype=bool)
    if shuffled:
        exchange[1::2] = True
        xy[exchange, 2:4] = xy[exchange, 2:4][:, ::-1]
    axis = dict(center_index=0, reference_index=1, axis_length_p50_px=8, side_scale_px=5)
    order, ambiguous = pair_path(xy, score, (2, 3), 10, axis, 0, 0.35, 30, (0, 1, 4))
    relative = order ^ exchange
    if extra == "rotates":
        assert not relative.any()
        assert not ambiguous.any()
    else:
        # A heading jump alone does not resolve the turn. Keep the
        # unique image continuation and report the conflict.
        np.testing.assert_array_equal(relative, np.arange(len(xy)) >= 18)
        np.testing.assert_array_equal(ambiguous, relative)


@pytest.mark.parametrize("gap", [False, True])
@pytest.mark.parametrize("length", [1, 4])
def test_persistent_reference_change_needs_motion_support_on_both_sides(gap, length):
    # The detector exchanges channels between every pair of frames.
    n = 10
    vote = (-1.0) ** np.arange(n)
    vote[length:] *= -1
    crossed = np.ones(n - 1, dtype=bool)
    if gap:
        crossed[length - 1] = False
    heading = np.tile([1.0, 0.0], (n, 1))
    heading[length:] *= -1
    adjusted = _align_reference(vote, np.arange(n), np.zeros_like(crossed), crossed, heading, np.arange(n))
    expected = (-1.0) ** np.arange(n) if not gap and length > 1 else vote
    np.testing.assert_array_equal(adjusted, expected)


def test_brief_reference_error_cannot_reverse_all_future_votes():
    vote = np.ones(15)
    vote[3:11] = -1
    reliable = np.array([0, 2, 4, 5, 6, 9, 11, 13, 14])
    same = np.ones(14, dtype=bool)
    same[11] = False
    heading = np.column_stack((vote, np.zeros_like(vote)))
    aligned = _align_reference(vote, reliable, same, np.zeros_like(same), heading, np.arange(len(vote)))
    np.testing.assert_array_equal(aligned[reliable], np.ones(len(reliable)))


@pytest.mark.parametrize("end", [8, 12, 13, 19])
def test_two_heading_reversals_separated_by_a_gap_are_not_handled_independently(end):
    # A heading error starts before the gap and ends either while the
    # pair is absent or after it returns. A one-sided correction would
    # exchange the order for the remainder of the video.
    heading = np.tile([1.0, 0.0], (25, 1))
    heading[4:end] *= -1
    frames = np.r_[0:7, 12:25]
    votes = heading[frames, 0]
    straight = np.diff(frames) == 1
    result = _align_reference(
        votes, np.arange(len(frames)), straight, np.zeros_like(straight), heading, frames
    )
    np.testing.assert_array_equal(result, votes)


@pytest.mark.parametrize("order", [[1, 2], [2, 1]])
def test_a_rapid_turn_can_include_zoom_and_translation(tracker, order):
    layout = [list(range(5))]
    tracker._unordered_keypoint_groups = [[1, 2]]
    tracker._center_keypoint_local_indices = [3]
    poses = np.tile(body(), (32, 1, 1))
    tracker._fit_unordered_group_spacing(poses, layout)
    tracker._fit_object_local_axes(poses, layout)
    poses[12:] = np.float32([90, 54]) - 1.4 * poses[12:]
    shuffled = poses.copy()
    shuffled[12:, 1:3] = poses[12:, order]
    result, _, _ = tracker._canonicalize_unordered_slots(shuffled, None, layout)
    np.testing.assert_allclose(result, poses)


@pytest.mark.parametrize("zoom", [1.0, 1.4])
@pytest.mark.parametrize("extra", ["visible", "missing", "none"])
def test_two_jumping_references_do_not_reverse_a_continuous_pair(tracker, zoom, extra):
    # Two fixed landmarks reverse direction together. The pair stays in place
    # relative to the camera pan and zoom, away from the inferred rotation.
    base = np.float32([[0, -12], [-5, 0], [5, 0], [0, 12], [2, 23]])
    if extra == "none":
        base = base[:-1]
    layout = [list(range(len(base)))]
    poses = np.tile(base, (28, 1, 1))
    tracker._unordered_keypoint_groups = [[1, 2]]
    tracker._center_keypoint_local_indices = [3]
    tracker._fit_unordered_group_spacing(poses, layout)
    tracker._fit_object_local_axes(poses, layout)
    poses[10:, [0, 3]] = [[1, 14], [2, -10]]
    if extra == "missing":
        poses[10:, 4] = np.nan
    poses[10:] = poses[10:] * zoom + [15, -6]
    shuffled = poses.copy()
    shuffled[1::2, 1:3] = poses[1::2, [2, 1]]
    output, _, _ = tracker._canonicalize_unordered_slots(shuffled, None, layout)
    if np.allclose(output[0, 1], poses[0, 2]):
        output[:, 1:3] = output[:, [2, 1]]
    np.testing.assert_allclose(output, poses)


@pytest.mark.parametrize("turn", [True, False])
@pytest.mark.parametrize("zoom", [1.0, 1.5])
def test_an_independent_fixed_landmark_resolves_an_apparent_half_turn(tracker, turn, zoom):
    # Rotating the pair about its midpoint leaves the same set of detections.
    # An additional visible point distinguishes a turn from a reference swap.
    layout = [list(range(5))]
    base = np.float32([[0, -12], [-5, 0], [5, 0], [0, 12], [8, 18]])
    poses = np.tile(base, (24, 1, 1))
    tracker._unordered_keypoint_groups = [[1, 2]]
    tracker._center_keypoint_local_indices = [3]
    tracker._fit_unordered_group_spacing(poses, layout)
    tracker._fit_object_local_axes(poses, layout)
    if turn:
        poses[12:] *= -1
    else:
        poses[12:, [0, 3]] *= -1
    poses[12:] = poses[12:] * zoom + [31, 5]
    shuffled = poses.copy()
    if turn:
        shuffled[12:, 1:3] = poses[12:, [2, 1]]
    output, _, _ = tracker._canonicalize_unordered_slots(shuffled, None, layout)
    if np.allclose(output[0, 1], poses[0, 2]):
        output[:, 1:3] = output[:, [2, 1]]
    np.testing.assert_allclose(output, poses)


@pytest.mark.parametrize("reason", ["low_score", "repaired"])
def test_an_unsupported_third_point_cannot_veto_a_turn(tracker, reason):
    layout = [list(range(5))]
    poses = np.tile(np.float32([[0, -12], [-5, 0], [5, 0], [0, 12], [8, 18]]), (24, 1, 1))
    tracker._unordered_keypoint_groups = [[1, 2]]
    tracker._center_keypoint_local_indices = [3]
    tracker._fit_unordered_group_spacing(poses, layout)
    tracker._fit_object_local_axes(poses, layout)
    poses[12:, :4] *= -1
    shuffled = poses.copy()
    shuffled[12:, 1:3] = poses[12:, [2, 1]]
    scores = np.ones(poses.shape[:2], dtype=np.float32)
    flags = np.zeros_like(scores, dtype=np.uint8)
    if reason == "low_score":
        scores[12:, 4] = 0.1
    else:
        flags[12:, 4] = 1
    output, _, _ = tracker._canonicalize_unordered_slots(shuffled, scores, layout, flags=flags)
    np.testing.assert_allclose(output, poses)


@pytest.mark.parametrize("invalid", ["empty", "partial", "zero_confidence", "missing_center"])
@pytest.mark.filterwarnings("error:Mean of empty slice:RuntimeWarning")
def test_missing_landmarks_cannot_supply_a_center_for_relabeling(tracker, invalid):
    layout = [[0, 1], [2, 3]]
    points = np.tile(np.float32([[0, 0], [1, 0], [100, 0], [101, 0]]), (12, 1, 1))
    scores = np.ones(points.shape[:2], dtype=np.float32)
    points[6] = points[6, [2, 3, 0, 1]]
    if invalid == "empty":
        points[6] = np.nan
    elif invalid == "partial":
        # Separate x and y measurements never identified a single landmark.
        points[6, ::2, 0] = np.nan
        points[6, 1::2, 1] = np.nan
    else:
        if invalid == "missing_center":
            tracker._center_keypoint_local_indices = [0, 0]
        scores[6] = 0
    recovered, cf = tracker._repair_identity_swaps(points, scores, layout)
    np.testing.assert_allclose(recovered, points, equal_nan=True)
    np.testing.assert_allclose(cf, scores)


def test_observed_temporary_identity_swap_moves_coordinates_and_scores_together(tracker):
    layout = [[0, 1], [2, 3]]
    points = np.tile(np.float32([[0, 0], [1, 0], [100, 0], [101, 0]]), (12, 1, 1))
    scores = np.tile(np.float32([0.6, 0.7, 0.8, 0.9]), (12, 1))
    wrong = points.copy()
    wrong_scores = scores.copy()
    wrong[6] = points[6, [2, 3, 0, 1]]
    wrong_scores[6] = scores[6, [2, 3, 0, 1]]
    recovered, cf = tracker._repair_identity_swaps(wrong, wrong_scores, layout)
    np.testing.assert_allclose(recovered, points)
    np.testing.assert_allclose(cf, scores)


@pytest.mark.parametrize("scale", [0.25, 1.0, 8.0])
def test_reappearing_member_cannot_take_a_continuously_visible_slot(tracker, scale):
    tracker._unordered_keypoint_groups = [[0, 1, 2]]
    points = np.tile(np.float32([[0, 0], [10, 0], [30, 8]]), (18, 1, 1)) * scale
    points[2:14, 0] = np.nan
    points[14:, 0] = np.float32([20, 0]) * scale
    inputs = points.copy()
    inputs[1::2] = inputs[1::2, [2, 0, 1]]
    scores = np.isfinite(inputs).all(axis=-1).astype(np.float32)
    out, conf, _ = tracker._canonicalize_unordered_slots(inputs, scores, [[0, 1, 2]])
    np.testing.assert_allclose(out, points, equal_nan=True)
    np.testing.assert_array_equal(conf > 0, np.isfinite(points).all(-1))


@pytest.mark.parametrize("members", [2, 3])
@pytest.mark.parametrize("reverse_samples", [False, True])
def test_complete_group_shape_disambiguates_templates_with_the_same_midpoint(
    tracker, members, reverse_samples
):
    # Both templates have identical fixed references and group centroids.
    # Only the observed group's shape distinguishes the missing nose.
    reference = body()
    if members == 3:
        reference = np.vstack([reference, np.float32([0.0, 13.0])])
    group = [1, 2] if members == 2 else [1, 2, 5]
    tracker._unordered_keypoint_groups = [group]
    wrong = reference.copy()
    wrong[[1, 2], 0] *= 2
    wrong[0, 0] += 8
    anchors = np.stack([wrong, reference])
    if reverse_samples:
        anchors = anchors[::-1].copy()
    angle = 1.34
    rotation = np.float32([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    expected = reference @ rotation * 1.5 + np.float32([52, 33])
    observed = expected.copy()
    observed[0] = np.nan
    observed[group] = observed[group[::-1]]
    valid = np.isfinite(observed).all(axis=1).astype(np.float32)
    cases = [list(range(len(reference)))]
    names = [f"landmark_{i}" for i in cases[0]]
    for order in (group, group[::-1]):
        shuffled = anchors.copy()
        shuffled[:, group] = shuffled[:, order]
        result, scores, flags, report = tracker._refine_pose_tracks(
            observed[None], valid[None], shuffled, cases, names
        )
        np.testing.assert_allclose(result[0, 0], expected[0], atol=1e-4)
        np.testing.assert_array_equal(result[0, 1:], observed[1:])
        assert flags[0, 0] == 2 and report["geometry_filled_points"] == 1
        assert 0 < scores[0, 0] < 0.25


def test_indistinguishable_pair_orientation_gives_only_centroid_support(tracker):
    tracker._unordered_keypoint_groups = [[1, 2]]
    observed = body()
    observed[0] = np.nan
    observed[1:3] = [[0.0, 7.0], [0.0, 13.0]]
    valid = np.isfinite(observed).all(axis=1).astype(np.float32)
    for pair in ([1, 2], [2, 1]):
        anchor = body()
        anchor[1:3] = anchor[pair]
        result, _, _, _ = tracker._refine_pose_tracks(
            observed[None], valid[None], anchor[None], [list(range(5))], list("abcde")
        )
        np.testing.assert_allclose(result[0, 0], body()[0], atol=1e-4)


@pytest.mark.parametrize("count", [2, 3, 4, 5])
def test_repair_of_a_fixed_point_is_independent_of_template_and_input_order(tracker, count):
    rng = np.random.default_rng(13)
    size = count + 4
    tracker._unordered_keypoint_groups = [list(range(count))]
    offset = np.float32([310.0, 525.0])
    samples = rng.normal(0, 8, (10, size, 2)).astype(np.float32) + offset
    poses = rng.normal(0, 8, (20, size, 2)).astype(np.float32) + offset
    poses[::2, -1] = np.nan
    tracker.refinement_temporal_max_gap = 0
    scores = np.isfinite(poses).all(axis=2).astype(np.float32)
    layout = [list(range(size))]
    names = [str(i) for i in range(size)]

    def recover():
        result, _, flags, _ = tracker._refine_pose_tracks(poses, scores, samples, layout, names)
        assert (flags[::2, -1] == 2).any()
        return result[::2, -1]

    expected = recover()
    for _ in range(3):
        for points in (samples, poses):
            for row in points:
                row[:count] = row[rng.permutation(count)]
        np.testing.assert_array_equal(recover(), expected)


def test_a_spurious_near_collision_cannot_choose_the_template_for_a_missing_nose(tracker):
    tracker._unordered_keypoint_groups = [[1, 2]]
    reference = body()
    good = reference.copy()
    good[-1, 0] += 2
    # One mislabeled nose falls almost on top of its tail. A residual dominated
    # by that single point would prefer the wrong template over a slightly flexed tail.
    wrong = np.float32([[0, -11.9], [-5, 10], [5, 10], [0, 5], [0, -12]])
    observed = reference.copy()
    observed[0] = np.nan
    scores = np.float32([[0, 1, 1, 1, 1]])
    for samples in ([good, wrong], [wrong, good]):
        result, _, flags, _ = tracker._refine_pose_tracks(
            observed[None], scores, np.stack(samples), [list(range(5))], list("abcde")
        )
        assert flags[0, 0] == 2
        np.testing.assert_allclose(result[0, 0], reference[0], atol=0.5)
