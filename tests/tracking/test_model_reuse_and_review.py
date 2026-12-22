"""Reuse of saved models, learning from corrections and review."""

import os
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from core.learning_ledger import (
    decision_authority,
    ledger_path,
    read_learning_events,
    record_learning_event,
    review_policy,
)
from core.runtime_settings import apply_runtime_settings, setting_specs
from tools.interactive.behaveagent_pose import BehaveAgentPoseTracker
from tools.interactive.tracking_model_library import resolve_lineage_anchor_sets, save_registry
from tools.interactive.tracking_review import (
    AnchorReviewResumeDependencies,
    AnchorReviewResumeResult,
    resume_tracking_from_anchor_review,
)

# Saved model inference
# Saved-model channel order, preview and per-group tracking artifacts.


SAVED_LABELS = ["nose", "ear_a", "ear_b"]


REQUESTED_LABELS = ["ear_a", "ear_b", "nose"]


RAW_X = np.array([[40, 35, 45], [40, 36, 44], [40, 46, 34], [40, 47, 33]], dtype=np.float32)


def _card(groups=1):
    diagnostics = {
        "tracks": 1,
        "keypoints_per_object": 3,
        "unordered_keypoint_groups": {"enabled": True, "active": [{"local_indices": [1, 2]}]},
        "unordered_group_spacing": {
            "enabled": True,
            "active": [{"local_indices": [1, 2], "pair_distance_p50_px": 24.0}],
        },
    }
    return {
        "id": "model",
        "groups": [{"label_order": SAVED_LABELS, "diagnostics": diagnostics} for _ in range(groups)],
    }


@pytest.fixture
def tracker(monkeypatch):
    """Keep the real layout, channel mapping and canonicalization around known detections."""
    capture = Mock()
    capture.isOpened.return_value = True
    capture.get.side_effect = lambda key: 4 if key == cv2.CAP_PROP_FRAME_COUNT else 96
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: capture)
    model = BehaveAgentPoseTracker(backbone_name="none")
    model.smooth_window = 1
    model.keypoint_min_confidence = 0.0
    model.debug_unordered_assignment_margin_px = 0.5
    model._emit_ui_progress = Mock()
    model._log = Mock()

    def load(group_card, **kwargs):
        model._unordered_keypoint_groups = []
        return True, {"diagnostics": group_card["diagnostics"]}

    model._load_model_library_group = load
    model._decode_specific_frames = lambda *_: {0: np.zeros((96, 96, 3), dtype=np.uint8)}
    model._predict_frame = lambda *args, **kwargs: [
        {"keypoints": [[40, 40], [35, 40], [45, 40]], "confidence": [0.9, 0.8, 0.7]}
    ]
    model._stream_detections = lambda *args, **kwargs: [None] * len(RAW_X)
    model._link_detections = Mock(
        side_effect=[
            (np.stack([RAW_X, np.full_like(RAW_X, y)], axis=2), np.ones_like(RAW_X)) for y in [40, 60]
        ]
    )
    model._apply_duplicate_track_guard = lambda *_: {"enabled": False}
    model._refine_pose_tracks = lambda dense, conf, *_: (dense, conf, np.zeros_like(conf, dtype=bool), {})
    return model


def test_preview_pairs_requested_labels_with_saved_points_and_confidences(tracker, tmp_path):
    preview = tracker.preview_model_card("sample.mp4", _card(), REQUESTED_LABELS, str(tmp_path), "preview")
    assert preview["success"], preview
    detection = preview["predictions_by_frame"][0][0]
    assert detection["keypoint_labels"] == REQUESTED_LABELS
    np.testing.assert_allclose(detection["keypoints"], [[35, 40], [45, 40], [40, 40]])
    np.testing.assert_allclose(detection["confidence"], [0.8, 0.7, 0.9])


def test_unsafe_legacy_pair_is_disclosed_on_preview_and_reuse(tracker, tmp_path, caplog):
    card = _card()
    pairs = card["groups"][0]["diagnostics"]["unordered_keypoint_groups"]
    pairs.update(
        reason="geometry_discovery",
        active=[{"local_indices": [0, 1], "labels": ["nose", "ear_a"]}],
    )
    preview = tracker.preview_model_card("sample.mp4", card, SAVED_LABELS, str(tmp_path), "preview")
    assert preview["success"]
    warning = preview["landmark_warning"]
    assert "Train a fresh model" in warning
    assert "nose" in warning and "ear_a" in warning
    result = tracker.track_from_model_card("sample.mp4", card, SAVED_LABELS, str(tmp_path), "inference")
    assert result.success
    assert result.diagnostics["landmark_warning"] == warning
    assert warning in caplog.text
    state = result.diagnostics["group_diagnostics"][0]["unordered_state_restore"]
    assert state["group_count"] == 0
    assert tracker._link_detections.call_args.kwargs["raw_groups"] == []
    assert state["ignored_saved_groups"][0]["reason"] == "legacy_unverified_types"
    assert pairs["active"][0]["local_indices"] == [0, 1]


@pytest.mark.parametrize(
    "origin,labels",
    [
        ("geometry_discovery", ["mouse_ear1", "mouse_ear2"]),
        ("explicit_override", ["outer", "inner"]),
    ],
)
def test_valid_saved_groups_need_no_retraining_warning(tracker, tmp_path, origin, labels):
    card = _card()
    pairs = card["groups"][0]["diagnostics"]["unordered_keypoint_groups"]
    pairs.update(reason=origin, active=[{"labels": labels, "local_indices": [1, 2]}])
    preview = tracker.preview_model_card("sample.mp4", card, SAVED_LABELS, str(tmp_path), "supported")
    assert preview["success"] and not preview.get("landmark_warning")


def test_preview_reports_failed_image_write(tracker, monkeypatch, tmp_path):
    monkeypatch.setattr(cv2, "imwrite", lambda *_: False)
    preview = tracker.preview_model_card("sample.mp4", _card(), SAVED_LABELS, str(tmp_path), "preview")
    assert not preview["success"]
    assert "preview" in preview["message"].lower()


def test_reordered_channels_keep_unordered_ear_pair_separate_from_nose(tracker, tmp_path):
    result = tracker.track_from_model_card("sample.mp4", _card(), REQUESTED_LABELS, str(tmp_path), "slots")
    assert result.success, result.diagnostics
    mask = np.load(result.diagnostics["interpolated_mask_path"], allow_pickle=False)
    assert mask.shape == (4, 3) and mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, result.interpolated_mask)
    x = result.coordinates[:, ::2]
    np.testing.assert_allclose(x[:, 2], [40, 40, 40, 40])
    np.testing.assert_allclose(x[:, 0], [35, 36, 34, 33])
    np.testing.assert_allclose(x[:, 1], [45, 44, 46, 47])
    raw = np.load(result.diagnostics["group_diagnostics"][0]["raw_unordered_coordinates_path"])
    np.testing.assert_allclose(raw[:, ::2], RAW_X[:, [1, 2, 0]])


def _detection(xs):
    points = np.column_stack((xs, np.full(len(xs), 40))).astype(np.float32)
    return {
        "keypoints": points,
        "confidence": np.where(np.isfinite(points[:, 0]), 0.9, 0).astype(np.float32),
        "center": np.float32([40, 40]),
        "score": 0.95,
    }


@pytest.mark.parametrize("requested", [SAVED_LABELS, REQUESTED_LABELS])
def test_saved_anonymous_motion_is_checked_before_reordering(tracker, tmp_path, requested):
    # The points move by one pixel. The raw channels exchange two locations
    # separated by 60 pixels, three times the motion threshold.
    del tracker._link_detections
    tracker.keypoint_motion_gate_cap_px = 20
    positions = np.float32([[40, 10, 70], [40, 71, 11], [40, 12, 72], [40, 73, 13]])
    tracker._stream_detections = lambda *args, **kwargs: [[_detection(row)] for row in positions]
    result = tracker.track_from_model_card("sample.mp4", _card(), requested, str(tmp_path), "wide")
    assert result.success
    meta = result.diagnostics["group_diagnostics"][0]
    raw = np.load(meta["raw_unordered_coordinates_path"])
    channels = [SAVED_LABELS.index(name) for name in requested]
    np.testing.assert_array_equal(raw[:, ::2], positions[:, channels])
    assert tracker._keypoint_motion_reject_count == 0
    final = result.coordinates.reshape(4, 3, 2)[:, :, 0]
    ordered = np.column_stack(([40] * 4, np.arange(10, 14), np.arange(70, 74)))
    np.testing.assert_allclose(final, ordered[:, channels])


@pytest.mark.parametrize("channel", [1, 2])
def test_partial_set_cannot_erase_a_prior_or_relax_fixed_channel_gate(tracker, channel):
    del tracker._link_detections
    tracker.keypoint_motion_gate_cap_px = 20
    tracker.max_fill_gap = 0
    partial = _detection([40, np.nan, np.nan])
    partial["keypoints"][channel] = [71, 40]
    partial["confidence"][channel] = 0.8
    rows = [_detection([40, 10, 70]), partial, _detection([70, 72, 12]), _detection([41, 13, 200])]
    xy, cf = tracker._link_detections([[r] for r in rows], [[0, 1, 2]], 3, raw_groups=[[1, 2]])
    np.testing.assert_array_equal(xy[1, channel], [71, 40])
    np.testing.assert_array_equal(xy[2, :, 0], [np.nan, 72, 12])
    np.testing.assert_array_equal(xy[3, :, 0], [41, 13, np.nan])
    assert not cf[2, 0] and not cf[3, 2]
    assert tracker._keypoint_motion_reject_count == 2


@pytest.mark.parametrize("incomplete", ["missing", "zero", "coincident"])
def test_unsupported_member_does_not_replace_a_complete_set(tracker, incomplete):
    del tracker._link_detections
    tracker.keypoint_motion_gate_cap_px = 10
    poses = [_detection([40, 10, 80]), _detection([40, 11, 12]), _detection([40, 79, 12])]
    if incomplete == "coincident":
        poses[1]["keypoints"][2] = [11, 40]
    elif incomplete == "zero":
        poses[1]["confidence"][2] = 0
    else:
        poses[1]["keypoints"][2] = np.nan
    xy, _ = tracker._link_detections([[v] for v in poses], [[0, 1, 2]], 3, raw_groups=[[1, 2]])
    np.testing.assert_array_equal(xy[2, :, 0], [40, 79, 12])


def test_complete_set_expires_after_the_motion_timeout(tracker):
    del tracker._link_detections
    tracker.keypoint_motion_gate_cap_px = 5
    tracker.keypoint_motion_gate_reset_gap = 2
    tracker.max_fill_gap = 0
    poses = [
        _detection([40, 10, 80]),
        _detection([40, 11, np.nan]),
        _detection([40, 12, 200]),
        _detection([40, 13, 200]),
    ]
    xy, _ = tracker._link_detections([[v] for v in poses], [[0, 1, 2]], 3, raw_groups=[[1, 2]])
    assert np.isnan(xy[2, 2]).all()
    np.testing.assert_array_equal(xy[3, :, 0], [40, 13, 200])


def test_motion_history_is_local_to_one_track_and_one_group(tracker):
    del tracker._link_detections
    tracker.keypoint_motion_gate_cap_px = 10
    tracker.max_fill_gap = 0
    a = [_detection([40, 10, 70, 100, 130]), _detection([40, 71, 101, 131, 209])]
    b = [_detection([240, 210, 270, 300, 330]), _detection([240, 269, 211, 329, 301])]
    for det in b:
        det["center"] = np.float32([240, 40])
    layout = [list(range(5)), list(range(5, 10))]
    rows = [[a[0], b[0]], [b[1], a[1]]]
    xy, _ = tracker._link_detections(rows, layout, 10, raw_groups=[[1, 2], [3, 4]])
    # Two observations are close only to a different group or another animal.
    np.testing.assert_array_equal(xy[1, :, 0], [40, 71, np.nan, 131, np.nan, 240, 269, 211, 329, 301])


@pytest.mark.parametrize("reverse_previous", [False, True])
@pytest.mark.parametrize("reverse_current", [False, True])
def test_two_channels_cannot_claim_one_reachable_prior(tracker, reverse_previous, reverse_current):
    del tracker._link_detections
    tracker.max_fill_gap = 0
    tracker.keypoint_motion_gate_cap_px = 10
    previous = [10, 80]
    current = [11, 17]
    if reverse_previous:
        previous.reverse()
    if reverse_current:
        current.reverse()
    rows = [[_detection([40, *previous])], [_detection([40, *current])]]
    xy, cf = tracker._link_detections(rows, [[0, 1, 2]], 3, raw_groups=[[1, 2]])
    keep = current.index(11) + 1
    assert xy[1, keep, 0] == 11 and cf[1, keep] > 0
    assert np.isnan(xy[1, 3 - keep]).all() and cf[1, 3 - keep] == 0
    assert tracker._keypoint_motion_reject_count == 1


@pytest.mark.parametrize("size", [2, 3, 5])
def test_motion_filter_is_invariant_to_framewise_permutations(tracker, size):
    del tracker._link_detections
    tracker.max_fill_gap = 0
    tracker.keypoint_motion_gate_cap_px = 10
    layout = [list(range(size + 1))]
    members = [layout[0][1:]]
    rng = np.random.default_rng(91823)
    points = 20 + 30 * np.arange(size) + (np.arange(60) % 5)[:, None]
    points = points.astype(np.float32)
    points[3:6, 0] = np.nan
    points[8, 0] = points[8, 1] + 3
    points[15:17, -1] += 400
    points[30:34] = np.nan
    points[42, 1] = points[42, 0]
    original = [[_detection([40, *row])] for row in points]
    permutations = np.stack([rng.permutation(size) for _ in points])
    changed = [[_detection([40, *row[p]])] for row, p in zip(points, permutations)]
    xy, cf = tracker._link_detections(original, layout, size + 1, raw_groups=members)
    shuffled, scores = tracker._link_detections(changed, layout, size + 1, raw_groups=members)
    # At frame 42 two inputs coincide exactly with the same confidence.
    # Only the surviving location and support can distinguish the outputs.
    distinct = np.arange(len(points)) != 42
    times = np.flatnonzero(distinct)[:, None]
    np.testing.assert_array_equal(shuffled[distinct, 1:], xy[times, 1 + permutations[distinct]])
    np.testing.assert_array_equal(scores[distinct, 1:], cf[times, 1 + permutations[distinct]])
    np.testing.assert_array_equal(np.sort(shuffled[42, :, 0]), np.sort(xy[42, :, 0]))
    np.testing.assert_array_equal(np.sort(scores[42]), np.sort(cf[42]))
    assert np.count_nonzero(cf[42]) == size
    assert np.isnan(xy[15:17, -1]).all()
    assert np.count_nonzero(cf[8]) == size


def test_distinct_reachable_priors_take_precedence_over_nearest(tracker):
    del tracker._link_detections
    tracker.keypoint_motion_gate_cap_px = 10
    # Both points are nearer 10. Only 16 can use 25.
    rows = [[_detection([40, 10, 25])], [_detection([40, 16, 8])]]
    xy, _ = tracker._link_detections(rows, [[0, 1, 2]], 3, raw_groups=[[1, 2]])
    np.testing.assert_array_equal(xy[1, :, 0], [40, 16, 8])


@pytest.mark.parametrize("last", [10, 80])
@pytest.mark.parametrize("by_score", [False, True])
def test_duplicate_primaries_with_distinct_alternatives_are_order_independent(tracker, last, by_score):
    del tracker._link_detections
    tracker.keypoint_motion_gate_cap_px = 10
    # Both channels hit the very same peak. Each has a different, equally
    # reachable alternative near the other prior. Carry the peaks together.
    main = 90 - last
    alternatives = [[last - 1, 40, 0.8], [last - 1 if by_score else last + 1, 40, 0.7 if by_score else 0.8]]
    kept = []
    for peaks in (alternatives, alternatives[::-1]):
        repeated = _detection([40, main, main])
        repeated["keypoint_candidates"] = [[], *[[[main, 40, 0.9], p] for p in peaks]]
        rows = [[_detection([40, 10, 80])], [repeated]]
        xy, cf = tracker._link_detections(rows, [[0, 1, 2]], 3, raw_groups=[[1, 2]])
        order = np.argsort(xy[1, :, 0])
        assert np.isfinite(xy[1]).all() and np.count_nonzero(cf[1]) == 3
        assert np.min(abs(xy[1, :, 0] - last)) == 1
        kept.append(np.column_stack((xy[1], cf[1]))[order])
    np.testing.assert_array_equal(*kept)


def test_spare_peak_cannot_consume_an_already_used_prior(tracker):
    del tracker._link_detections
    tracker.keypoint_motion_gate_cap_px = 10
    failed = _detection([40, 500, 11])
    failed["keypoint_candidates"] = [[], [[12, 40, 0.95], [81, 40, 0.80]], []]
    rows = [[_detection([40, 10, 80])], [failed]]
    xy, cf = tracker._link_detections(rows, [[0, 1, 2]], 3, raw_groups=[[1, 2]])
    np.testing.assert_array_equal(xy[1, :, 0], [40, 81, 11])
    np.testing.assert_allclose(cf[1], [0.9, 0.8, 0.9])


def test_spare_peak_must_be_near_a_member_of_the_same_group(tracker):
    del tracker._link_detections
    tracker.keypoint_motion_gate_cap_px = 10
    raw = _detection([40, 500, 8, 600])
    raw["keypoint_candidates"] = [[], [[38, 40, 0.99], [89, 40, 0.8]], [], []]
    first = _detection([40, 8, 50, 90])
    xy, cf = tracker._link_detections([[first], [raw]], [[0, 1, 2, 3]], 4, raw_groups=[[1, 2, 3]])
    # The point near the fixed reference cannot use its motion history.
    np.testing.assert_array_equal(xy[1, :, 0], [40, 89, 8, np.nan])
    np.testing.assert_allclose(cf[1], [0.9, 0.8, 0.9, 0])


def test_each_group_retains_its_own_raw_unordered_export(tracker, tmp_path):
    labels = [f"{animal}_{name}" for animal in ("mouse", "rat") for name in SAVED_LABELS]
    result = tracker.track_from_model_card("sample.mp4", _card(2), labels, str(tmp_path), "slots")
    assert result.success, result.diagnostics
    paths = [group["raw_unordered_coordinates_path"] for group in result.diagnostics["group_diagnostics"]]
    assert len(set(paths)) == 2
    for path, y in zip(paths, [40, 60], strict=True):
        np.testing.assert_allclose(np.load(path)[:, 1::2], y)


def test_preview_propagates_cancellation(tracker, tmp_path):
    from core.cancellation import ExecutionCancelled

    tracker._predict_frame = Mock(side_effect=ExecutionCancelled("stopped"))
    with pytest.raises(ExecutionCancelled, match="stopped"):
        tracker.preview_model_card("sample.mp4", _card(), SAVED_LABELS, str(tmp_path), "preview")


def test_flexible_instance_preview_projects_each_objects_own_channels(tracker, tmp_path):
    labels = ["a_nose", "a_ear_a", "a_ear_b", "b_ear_b", "b_nose", "b_ear_a"]
    tracker._predict_frame = lambda *args, **kwargs: [
        {"keypoints": [[40, y], [35, y], [45, y]], "confidence": [0.9, 0.8, 0.7]} for y in [40, 60]
    ]
    preview = tracker.preview_model_card("sample.mp4", _card(), labels, str(tmp_path), "preview")
    assert preview["success"], preview
    first, second = preview["predictions_by_frame"][0]
    np.testing.assert_allclose(first["keypoints"], [[40, 40], [35, 40], [45, 40]])
    np.testing.assert_allclose(second["keypoints"], [[45, 60], [40, 60], [35, 60]])
    np.testing.assert_allclose(second["confidence"], [0.7, 0.9, 0.8])


@pytest.mark.parametrize("channels", [3, 4, 6])
@pytest.mark.parametrize("wrapped", [False, True])
def test_crop_checkpoint_selects_matching_channels_in_both_input_paths(
    channels, wrapped, tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    from tools.interactive import tracking_refinement
    from tools.interactive.behaveagent_pose.core import _BehaveAgentPoseModel, _CropPoseModel

    class TinyEncoder(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()

        def extract_backbone_pyramid(self, image):
            return image.mean((2, 3)), None, {"shallow": image[:, :, ::4, ::4]}

    monkeypatch.setattr(tracking_refinement, "_CropEncoder", TinyEncoder)
    model = BehaveAgentPoseTracker(backbone_name="none")
    detector = _BehaveAgentPoseModel(3, 32, 8)
    pose = _CropPoseModel(3, 32, 8, cue_conditioned=channels > 3, relative_cue=channels == 6)
    if channels > 3:
        assert pose.cue_adapter.in_channels == channels
        with torch.no_grad():
            pose.cue_adapter.weight[:, 3:] = 0.25
    det_path, pose_path = tmp_path / "det.pt", tmp_path / "pose.pt"
    if wrapped:
        torch.save({"state_dict": detector.state_dict()}, det_path)
        torch.save({"epoch": 5, "model_state_dict": pose.state_dict()}, pose_path)
    else:
        torch.save(detector.state_dict(), det_path)
        torch.save(pose.state_dict(), pose_path)
    group = {
        "files": {"detector_model": str(det_path), "crop_pose_model": str(pose_path)},
        "diagnostics": {"input_size": 32, "heatmap_size": 8, "crop_size": 32, "crop_heatmap_size": 8},
    }
    ok, diag = model._load_model_library_group(
        group_card=group,
        label_order=SAVED_LABELS,
        groups=[[0, 1, 2]],
        output_dir=str(tmp_path),
        artifact_prefix="legacy",
    )
    assert ok, diag
    assert model._pose_crop_input_channels() == channels
    frame = np.random.default_rng(5).integers(0, 256, (48, 48, 3), dtype=np.uint8)
    crop = (4, 0, 36, 32)
    center = np.array([20.0, 8.0], dtype=np.float32)
    fast = np.empty((channels, 32, 32), dtype=np.float32)
    model._build_pose_crop_input_into(frame, crop, center, fast)
    slow = model._build_pose_crop_input_legacy(frame, crop, center)
    np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-6)
    if channels > 3:
        assert fast[3, 8, 16] == 1
    batch = torch.as_tensor(fast[None], device=model.device)
    with torch.inference_mode():
        expected = pose.to(model.device).eval()(batch)
        actual = model._pose_model(batch)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("shape", [(3, 5, 1, 1), (1, 4, 1, 1), (3, 6, 3, 3), ()])
def test_malformed_pose_adapter_is_not_silently_converted_to_rgb(shape):
    from tools.interactive.behaveagent_pose.model_cards import _saved_crop_channels

    with pytest.raises(ValueError, match="adapter shape"):
        _saved_crop_channels({"cue_adapter.weight": np.empty(shape)})


@pytest.mark.parametrize(
    ("saved", "requested", "expected"),
    [
        (
            ["mouse_nose", "mouse_body_center", "mouse_tail_base"],
            ["rat_centroid", "rat_base_of_tail", "rat_nose"],
            [1, 2, 0],
        ),
        (["item_base_of_tail", "item_body_centre"], ["subject_center", "subject_tail_base"], [1, 0]),
        (
            ["item_front_paw", "item_hind_paw", "item_nose"],
            ["a_Nose", "a_hind-paw", "a_front paw"],
            [2, 1, 0],
        ),
        (["a_center", "a_body_center", "a_tip"], ["a_tip", "a_centre", "a_centroid"], None),
        (
            ["m1_head", "m1_center", "m1_tip"],
            ["obj1_head", "obj1_body_center", "obj1_tip", "obj2_centroid", "obj2_tip", "obj2_head"],
            [0, 1, 2, 4, 5, 3],
        ),
    ],
)
def test_reordered_checkpoint_uses_the_same_landmark_aliases_as_model_lookup(saved, requested, expected):
    assert BehaveAgentPoseTracker._saved_label_permutation(requested, saved, len(saved)) == expected


def test_reordered_synonyms_in_saved_model_keep_their_coordinates(tracker, tmp_path):
    card = _card()
    card["groups"][0]["diagnostics"]["unordered_keypoint_groups"] = {"active": []}
    card["groups"][0]["label_order"] = ["animal_nose", "animal_body_center", "animal_tail_base"]
    requested = ["subject_centroid", "subject_base_of_tail", "subject_nose"]
    result = tracker.track_from_model_card("sample.mp4", card, requested, str(tmp_path), "aliases")
    assert result.success, result.diagnostics
    np.testing.assert_allclose(result.coordinates[:, ::2], RAW_X[:, [1, 2, 0]])


def test_mixed_subject_models_follow_the_requested_object_order(tracker):
    mouse = ["mouse_nose", "mouse_center", "mouse_tail"]
    robot = ["robot_center", "robot_front"]
    card = {
        "groups": [
            {"label_order": mouse, "diagnostics": {"keypoints_per_object": 3, "tracks": 1}},
            {"label_order": robot, "diagnostics": {"keypoints_per_object": 2, "tracks": 1}},
        ]
    }
    requested = robot[::-1] + mouse
    layout, error = tracker._model_card_runtime_layout(card, requested)
    assert not error
    assert [item["group_index"] for item in layout] == [1, 0]
    assert [tracker._model_channel_labels(item) for item in layout] == [robot, mouse]
    assert [item["channel_permutation"] for item in layout] == [[1, 0], None]
    layout, error = tracker._model_card_runtime_layout(card, mouse[:1] + robot + mouse[1:])
    assert not layout and "together" in error["message"]


def test_reordered_models_stay_with_their_own_subject_in_preview_and_dense_exports(tracker, tmp_path):
    card = _card(groups=2)
    for group, name in zip(card["groups"], ["mouse", "rat"], strict=True):
        group["label_order"] = [name + "_" + point for point in SAVED_LABELS]
    requested = [name + "_" + point for name in ["rat", "mouse"] for point in REQUESTED_LABELS]
    preview = tracker.preview_model_card("sample.mp4", card, requested, str(tmp_path), "preview")
    assert preview["success"], preview
    assert [p["group_index"] for p in preview["predictions_by_frame"][0]] == [1, 0]
    assert preview["predictions_by_frame"][0][0]["keypoint_labels"] == requested[:3]
    result = tracker.track_from_model_card("sample.mp4", card, requested, str(tmp_path), "slots")
    assert result.success, result.diagnostics
    groups = result.diagnostics["group_diagnostics"]
    assert [g["source_model_label_order"] for g in groups] == [
        card["groups"][k]["label_order"] for k in (1, 0)
    ]
    assert result.diagnostics["group_label_orders"] == [requested[:3], requested[3:]]


@pytest.mark.parametrize("missing", ["detector_weights", "crop_file", "trained_crop"])
def test_incomplete_saved_model_must_not_report_success(tmp_path, missing):
    torch = pytest.importorskip("torch")
    from tools.interactive.behaveagent_pose.core import _BehaveAgentPoseModel

    tracker = BehaveAgentPoseTracker(backbone_name="none")
    model = _BehaveAgentPoseModel(3, 64, 16, backbone_name="none")
    state = model.state_dict()
    if missing == "detector_weights":
        state.pop("center_head.weight")
    detector = tmp_path / "detector.pt"
    torch.save(state, detector)
    files = {"detector_model": str(detector)}
    diagnostics = {"input_size": 64, "heatmap_size": 16, "backbone_name": "none"}
    if missing == "crop_file":
        files["crop_pose_model"] = str(tmp_path / "lost.pt")
    if missing == "trained_crop":
        diagnostics["training"] = {"crop_pose": {"trained": True}}
    ok, report = tracker._load_model_library_group(
        group_card={"files": files, "diagnostics": diagnostics},
        label_order=SAVED_LABELS,
        groups=[[0, 1, 2]],
        output_dir=str(tmp_path),
        artifact_prefix="missing",
    )
    assert not ok
    assert ("detector" if missing == "detector_weights" else "crop") in report["message"].lower()


# Learning from corrections
# Cumulative fine-tuning, the autonomous review policy and the learning ledger.


LABELS = ["nose", "tail_base"]


def _schema():
    return {
        "object_count": 1,
        "object_names": ["mouse"],
        "phrases": ["the mouse"],
        "phrase_tokens": ["mouse"],
        "keypoint_sequences": [list(LABELS)],
        "keypoint_names": sorted(LABELS),
        "keypoints_per_object": len(LABELS),
    }


def _anchors(path: Path, labels=LABELS, frames=10, rows=(1, 5)) -> Path:
    array = np.full((frames, 2 * len(labels)), np.nan, dtype=np.float32)
    for row in rows:
        array[row] = np.arange(2 * len(labels), dtype=np.float32) + row
    np.save(path, array)
    return path


def _learning_card(model_id, video, anchor, parent=None, groups=None):
    return {
        "id": model_id,
        "enabled": True,
        "created_at": f"2026-11-22T12:00:0{model_id[-1]}",
        "tracking_schema": _schema(),
        "fine_tuned_from": parent,
        "groups": groups or [],
        "training_anchors": {
            "final_merged": [
                {
                    "video_name": Path(video).stem,
                    "video_path": str(video),
                    "label_order": list(LABELS),
                    "path": str(anchor),
                    "total_frames": 10,
                }
            ]
        },
    }


def _lineage_library(tmp_path, count=3):
    data = {"model_library_dir": str(tmp_path / "library")}
    cards = []
    for idx in range(count):
        video = tmp_path / f"mouse{idx}.mp4"
        video.write_bytes(b"")
        anchor = _anchors(tmp_path / f"anchors{idx}.npy")
        cards.append(_learning_card(f"m{idx}", video, anchor, parent=f"m{idx - 1}" if idx else None))
    save_registry({"version": 1, "models": cards}, data)
    return data, cards


def test_learning_settings_default_to_current_behavior_and_reach_analysis_data():
    specs = setting_specs()
    assert specs["review/policy"].default == "ask"
    assert specs["review/policy"].choices == ("ask", "autonomous")
    assert specs["tracking/fine_tune_pool_lineage_anchors"].default is True
    assert specs["tracking/fine_tune_max_lineage_videos"].default == 20
    assert specs["tracking/fine_tune_warm_start_crop_pose"].default is True
    assert specs["skills/auto_enable_drafts"].default is False
    assert specs["learning/ledger_path"].default == ""

    data = apply_runtime_settings(
        {},
        {"review/policy": "autonomous", "tracking/fine_tune_max_lineage_videos": 5},
    )
    assert data["review_policy"] == "autonomous"
    assert data["tracking_fine_tune_max_lineage_videos"] == 5
    assert data["skills_settings"]["skills/auto_enable_drafts"] is False


def test_autonomous_review_policy_removes_the_pause_and_states_the_rules():
    from core.agent_context import build_agent_context_prompt, model_decision_autonomy_allowed

    assert review_policy({}) == "ask"
    assert review_policy({"review_policy": "unknown"}) == "ask"
    assert decision_authority({}) == "user"
    assert decision_authority({"review_policy": "autonomous"}) == "policy"
    assert not model_decision_autonomy_allowed({"experiment_id": "e"}, [])
    assert model_decision_autonomy_allowed({"review_policy": "autonomous"}, [])

    autonomous = build_agent_context_prompt(
        {"experiment_id": "e", "review_policy": "autonomous"}, messages=[]
    )
    asking = build_agent_context_prompt({"experiment_id": "e"}, messages=[])
    assert "Review policy: `autonomous`" in autonomous
    assert "Review policy" not in asking


def test_learning_ledger_appends_one_json_line_per_event(tmp_path):
    path = tmp_path / "ledger" / "events.jsonl"
    data = {"learning_ledger_path": str(path), "experiment_id": "exp1", "review_policy": "autonomous"}

    first = record_learning_event(data, "tracking_model_reused", model_id="m1", score=np.float32(0.5))
    record_learning_event(data, "definition_saved", definition_id="object-interaction")

    assert first["event"] == "tracking_model_reused"
    events = read_learning_events(path)
    assert [event["event"] for event in events] == ["tracking_model_reused", "definition_saved"]
    assert events[0]["experiment_id"] == "exp1"
    assert events[0]["review_policy"] == "autonomous"
    assert events[0]["score"] == 0.5


def test_learning_ledger_defaults_to_experiment_memory_and_never_raises(tmp_path):
    data = {"long_term_memory_dir": str(tmp_path / "ltm")}
    assert ledger_path(data) == (tmp_path / "ltm").resolve() / "learning_ledger.jsonl"
    assert record_learning_event({}, "no_experiment") is None
    blocked = tmp_path / "not_a_directory"
    blocked.write_text("x")
    assert record_learning_event({"learning_ledger_path": str(blocked / "ledger.jsonl")}, "blocked") is None


def test_lineage_anchor_sets_walk_fine_tune_ancestors_newest_first(tmp_path):
    data, cards = _lineage_library(tmp_path)

    lineage = resolve_lineage_anchor_sets(cards[2], data, max_videos=20)
    assert [item["model_id"] for item in lineage["sets"]] == ["m2", "m1", "m0"]
    assert lineage["models"] == ["m2", "m1", "m0"]
    assert lineage["skipped"] == []

    assert [
        item["model_id"] for item in resolve_lineage_anchor_sets(cards[2], data, max_videos=2)["sets"]
    ] == ["m2", "m1"]
    assert resolve_lineage_anchor_sets(cards[2], data, max_videos=0)["sets"] == []


def test_lineage_anchor_sets_report_missing_files_and_ancestors(tmp_path):
    data, cards = _lineage_library(tmp_path)
    Path(cards[1]["training_anchors"]["final_merged"][0]["path"]).unlink()
    save_registry({"version": 1, "models": [cards[1], cards[2]]}, data)

    lineage = resolve_lineage_anchor_sets(cards[2], data)
    assert [item["model_id"] for item in lineage["sets"]] == ["m2"]
    reasons = {item["reason"] for item in lineage["skipped"]}
    assert reasons == {"anchors_missing", "ancestor_not_in_library"}


def test_lineage_payloads_align_labels_by_name_and_skip_unusable_sets(tmp_path):
    from tools.interactive.grounding_tool import _lineage_training_payloads

    old_labels = ["tail_base", "nose", "ear"]
    anchors = _anchors(tmp_path / "old.npy", labels=old_labels, frames=6, rows=(2,))
    current = tmp_path / "current.mp4"
    sets = [
        {
            "video_path": str(tmp_path / "old.mp4"),
            "anchor_path": str(anchors),
            "label_order": old_labels,
            "model_id": "m0",
        },
        {
            "video_path": str(current),
            "anchor_path": str(anchors),
            "label_order": old_labels,
            "model_id": "m1",
        },
        {
            "video_path": str(tmp_path / "corner.mp4"),
            "anchor_path": str(anchors),
            "label_order": ["a", "b", "c"],
        },
    ]

    payloads, diag = _lineage_training_payloads(sets, current_video_path=str(current), label_order=LABELS)

    assert len(payloads) == 1
    aligned = payloads[0]["anchor_coords_array"]
    assert aligned.shape == (6, 4)
    np.testing.assert_allclose(aligned[2], [4.0, 5.0, 2.0, 3.0])
    assert payloads[0]["label_order"] == LABELS
    assert diag["pooled_videos"] == 1
    assert diag["pooled_anchor_frames"] == 1
    assert sorted(item["reason"] for item in diag["skipped"]) == ["current_video", "no_matching_labels"]


def test_fine_tune_phase_receives_crop_warm_start_and_lineage_unless_disabled(tmp_path):
    from interactive_tools import _apply_finetune_warm_start_to_phase

    data, cards = _lineage_library(tmp_path, count=2)
    detector = tmp_path / "detector.pt"
    crop = tmp_path / "crop.pt"
    detector.write_bytes(b"x")
    crop.write_bytes(b"x")
    card = dict(cards[1], groups=[{"files": {"detector_model": str(detector), "crop_pose_model": str(crop)}}])

    phase: dict = {}
    _apply_finetune_warm_start_to_phase(
        phase, {**data, "_tracking_fine_tune_model_card": card}, group_index=0
    )
    assert phase["behaveagent_warm_start_model_path"] == str(detector)
    assert phase["behaveagent_crop_warm_start_model_path"] == str(crop)
    assert [item["model_id"] for item in phase["behaveagent_lineage_training_sets"]] == ["m1", "m0"]

    disabled: dict = {}
    _apply_finetune_warm_start_to_phase(
        disabled,
        {
            **data,
            "_tracking_fine_tune_model_card": card,
            "tracking_fine_tune_pool_lineage_anchors": False,
            "tracking_fine_tune_warm_start_crop_pose": False,
        },
        group_index=0,
    )
    assert disabled["behaveagent_warm_start_model_path"] == str(detector)
    assert "behaveagent_crop_warm_start_model_path" not in disabled
    assert "behaveagent_lineage_training_sets" not in disabled


def test_review_round_trip_keeps_local_landmark_groups(tmp_path):
    from tools.interactive.grounding_tool import GroundingTracking

    tracker = GroundingTracking.__new__(GroundingTracking)
    pair = [{"indices": [1, 2], "name": "tips", "labels": ["x", "y"]}]
    phase = {
        "video_path": "sample.mp4",
        "video_dir": str(tmp_path),
        "artifact_prefix": "sample",
        "label_order": ["a_base", "a_x", "a_y"],
        "unordered_keypoint_groups": pair,
    }

    def restored(bundle):
        return tracker._load_anchor_review_bundle(tracker._write_anchor_review_bundle(bundle))

    assert restored(phase)["unordered_keypoint_groups"] == pair
    del phase["unordered_keypoint_groups"]
    group = {"labels": phase["label_order"], "unordered_keypoint_groups": pair}
    assert restored(dict(phase, training_groups=[group]))["unordered_keypoint_groups"] == pair
    obj = {
        "name": "a",
        "keypoints": [
            {"name": "base"},
            {"name": "x", "unordered_group": "tips"},
            {"name": "y", "unordered_group": "tips"},
        ],
    }
    legacy = dict(phase, tracking_objects=[obj])
    assert restored(legacy)["unordered_keypoint_groups"] == pair
    assert restored(dict(legacy, unordered_keypoint_groups=[]))["unordered_keypoint_groups"] == []
    legacy["label_order"] = ["a_x", "a_y", "a_base"]
    assert not restored(legacy).get("unordered_keypoint_groups")


def test_review_splits_crop_detector_and_landmarks_by_training_group(tmp_path):
    from tools.interactive.grounding_tool import GroundingTracking
    from tools.interactive.model_reuse import _apply_finetune_warm_start_to_phase
    from tools.interactive.shared_tracking import _group_jobs_from_anchor_phase

    tracker = GroundingTracking.__new__(GroundingTracking)
    tracker.long_term_memory_dir = None
    tracker.dense_tracking_backend = "behaveagent_pose"
    tracker._resolve_video_output_context = lambda video, features: {
        "video_dir": str(tmp_path),
        "artifact_prefix": features[0][0],
    }
    labels = ["a_tip", "a_end", "b_tail", "b_nose"]
    anchor_path = tmp_path / "anchors.npy"
    np.save(anchor_path, np.ones((5, 8), dtype=np.float32))
    groups = [
        {
            "col_start": 4 * i,
            "col_end": 4 * i + 4,
            "labels": labels[2 * i : 2 * i + 2],
            "n_instances": 1,
            "instance_size": 2,
            "unordered_keypoint_groups": [{"indices": [0, 1]}] if i == 0 else [],
        }
        for i in range(2)
    ]
    files = []
    for index in range(2):
        paths = {}
        for key in ("detector_model", "crop_pose_model"):
            path = tmp_path / f"{key}_{index}.pt"
            path.touch()
            paths[key] = str(path)
        files.append(paths)
    phase = {
        "video_path": "sample.mp4",
        "video_dir": str(tmp_path),
        "artifact_prefix": "sample",
        "training_groups": groups,
        "label_order": labels,
        "anchor_coords_path": str(anchor_path),
    }
    data = {
        "_tracking_fine_tune_model_card": {"groups": [{"files": f} for f in files]},
        "tracking_fine_tune_pool_lineage_anchors": False,
    }
    _apply_finetune_warm_start_to_phase(phase, data)
    bundle = tracker._load_anchor_review_bundle(tracker._write_anchor_review_bundle(phase))
    phases = []
    tracker._continue_prepared_tracking = lambda p: phases.append(p) or {"error": "stop before fitting"}
    tracker._continue_grouped_tracking_from_review_bundle(bundle)
    shared = [job["phase"] for job in _group_jobs_from_anchor_phase(tracker, bundle)]
    for jobs in (phases, shared):
        assert len(jobs) == 2
        for i, job in enumerate(jobs):
            assert job["behaveagent_warm_start_model_path"] == files[i]["detector_model"]
            assert job["behaveagent_crop_warm_start_model_path"] == files[i]["crop_pose_model"]
            assert job["unordered_keypoint_groups"] == groups[i]["unordered_keypoint_groups"]

    legacy = dict(bundle)
    legacy.pop("behaveagent_crop_warm_start_model_paths_by_group")
    jobs = _group_jobs_from_anchor_phase(tracker, legacy)
    assert jobs[0]["phase"]["behaveagent_crop_warm_start_model_path"] == files[0]["crop_pose_model"]
    assert "behaveagent_crop_warm_start_model_path" not in jobs[1]["phase"]

    for field in ("detector_model", "crop_pose_model"):
        del files[1][field]
    _apply_finetune_warm_start_to_phase(phase, data, group_index=1)
    assert "behaveagent_crop_warm_start_model_path" not in phase
    assert "behaveagent_warm_start_model_path" not in phase
    _apply_finetune_warm_start_to_phase(phase, data, group_index=0)
    data["tracking_fine_tune_warm_start_crop_pose"] = False
    _apply_finetune_warm_start_to_phase(phase, data, group_index=0)
    assert "behaveagent_crop_warm_start_model_path" not in phase
    assert "behaveagent_crop_warm_start_model_paths_by_group" not in phase


def test_refinement_keeps_training_groups_and_uses_merged_grounding_indices(tmp_path):
    from core.tracking_schema import attach_tracking_group_completion, build_tracking_group_completion
    from tools.interactive.grounding_tool import GroundingTracking

    tracker = GroundingTracking.__new__(GroundingTracking)
    tracker._resolve_video_output_context = lambda video, features: {
        "video_dir": str(tmp_path),
        "artifact_prefix": "_".join(item[0] for item in features),
    }
    tracker.get_label_color_map = lambda names: {}
    calls = []
    pair = [{"name": "tips", "indices": [1, 2]}]
    state = {
        "enabled": True,
        "max_rounds": 1,
        "completed_detector_rounds": 1,
        "pending_stage": "keypoint",
        "pending_round": 1,
    }
    labels = [["dot"], ["a_base", "a_x", "a_y", "b_base", "b_x", "b_y"]]
    groups = []
    for i, names in enumerate(labels):
        pts = np.full((5, 2 * len(names)), 5 + i, np.float32)
        boxes = tmp_path / f"boxes{i}.npy"
        np.save(boxes, np.full((5, i + 1, 4), i, np.float32))
        groups.append(
            {
                "video_path": "clip.mp4",
                "label_order": names,
                "n_instances": i + 1,
                "instance_size": len(names) // (i + 1),
                "permutation_invariant": bool(i),
                "unordered_keypoint_groups": pair if i else [],
                "anchor_coords": pts,
                "raw_coords": pts.copy(),
                "object_boxes_path": str(boxes),
                "sampled_frame_indices": [0],
                "iterative_refinement_state": state,
                "behaveagent_crop_warm_start_model_path": f"model_{i}",
            }
        )
    merged = tracker._merge_prepared_tracking_groups("clip.mp4", groups)
    assert tracker._groups_for_refinement_phase(merged, 7) == [[0], [1, 2, 3], [4, 5, 6]]
    flat = tracker._refinement_grounding_groups(merged)
    assert [g["indices"] for g in flat] == [[2, 3], [5, 6]]
    assert pair == [{"name": "tips", "indices": [1, 2]}]
    legacy = {**groups[1], "training_groups": [{"n_instances": 2}]}
    old_pairs = tracker._refinement_grounding_groups(legacy)
    assert [g["indices"] for g in old_pairs] == [[1, 2], [4, 5]]
    extra = np.full((5, 14), np.nan, np.float32)
    extra[3, -2:] = [100, 110]
    new_path = tmp_path / "points.npy"
    np.save(new_path, extra)
    request = tracker._iterative_refinement_request(merged, str(new_path), [3], state)

    def continue_group(phase):
        calls.append(phase)
        return {**phase, "raw_coords": phase["anchor_coords"].copy()}

    tracker._continue_prepared_tracking = continue_group
    tracker.finalize_prepared_tracking = lambda phase, output_path: phase
    result = tracker.continue_tracking_from_review_bundle(request["entries"][0]["review_bundle_path"])
    assert [p["label_order"] for p in calls] == labels
    for i, p in enumerate(calls):
        assert p["behaveagent_crop_warm_start_model_path"] == f"model_{i}"
        assert np.load(p["object_boxes_path"]).shape == (5, i + 1, 4)
        assert p["unordered_keypoint_groups"] == (pair if i else [])
        assert p["n_instances"] == i + 1
    assert result["tracking_complete"]
    np.testing.assert_array_equal(result["anchor_coords"][3, -2:], [100, 110])
    np.testing.assert_array_equal(result["anchor_coords"][0], merged["anchor_coords"][0])

    original = [{"labels": labels[0]}, {"labels": ["marker"]}, {"labels": labels[1]}]
    partial = build_tracking_group_completion(original, [0, 2], {1: "initial failure"})
    attach_tracking_group_completion(merged, partial)
    request = tracker._iterative_refinement_request(merged, str(new_path), [3], state)
    path = request["entries"][0]["review_bundle_path"]
    resumed = tracker.continue_tracking_from_review_bundle(path)
    assert not resumed["tracking_complete"]
    assert request["partial_success"] and "marker" in request["message"]
    assert resumed["group_completion"] == partial

    tracker._continue_prepared_tracking = lambda p: (
        {"error": "later failure"} if p["label_order"] == labels[1] else continue_group(p)
    )
    again = tracker.continue_tracking_from_review_bundle(path)
    assert again["partial_success"]
    failures = again["group_completion"]["failed_groups"]
    assert [(f["group_index"], f["error"]) for f in failures] == [
        (1, "initial failure"),
        (2, "later failure"),
    ]
    assert again["group_completion"]["successful_group_count"] == 1


def test_crop_pose_warm_start_copies_only_matching_tensors(tmp_path):
    import torch

    from tools.interactive.behaveagent_pose.core import load_compatible_state_dict

    class Net(torch.nn.Module):
        def __init__(self, keypoints):
            super().__init__()
            self.encoder = torch.nn.Linear(4, 8)
            self.head = torch.nn.Linear(8, keypoints)

    source = Net(3)
    torch.nn.init.constant_(source.encoder.weight, 0.25)
    checkpoint = tmp_path / "crop.pt"
    torch.save(source.state_dict(), checkpoint)

    target = Net(5)
    diag = load_compatible_state_dict(target, str(checkpoint))
    assert diag["loaded"] is True
    assert diag["matched_tensors"] == 2
    assert diag["skipped_tensors"] == 2
    assert torch.allclose(target.encoder.weight, torch.full_like(target.encoder.weight, 0.25))
    for field in ("model_state_dict", "state_dict"):
        torch.save({field: source.state_dict(), "epoch": 3}, checkpoint)
        target = Net(5)
        result = load_compatible_state_dict(target, str(checkpoint))
        assert result["loaded"] and result["matched_tensors"] == 2
        assert torch.equal(target.encoder.weight, source.encoder.weight)
    assert load_compatible_state_dict(target, None)["reason"] == "not_requested"
    assert load_compatible_state_dict(target, str(tmp_path / "missing.pt"))["reason"] == "checkpoint_missing"


def test_definition_tool_records_search_and_policy_acceptance(tmp_path):
    from tools.registry import operational_definition_library

    ledger = tmp_path / "ledger.jsonl"
    analysis_data = {
        "operational_definition_library_dir": str(tmp_path / "defs"),
        "learning_ledger_path": str(ledger),
        "review_policy": "autonomous",
    }
    accepted = operational_definition_library.func(
        {"analysis_data": analysis_data},
        "call_accept",
        action="accept",
        term="Object interaction",
        definition="Nose within 10 px of the object outline while the head points toward it.",
    )
    operational_definition_library.func(
        {"analysis_data": accepted.update["analysis_data"]},
        "call_search",
        action="search",
        query="object interaction",
    )

    events = read_learning_events(ledger)
    assert [event["event"] for event in events] == ["definition_saved", "definition_search"]
    assert events[0]["authority"] == "policy"
    assert events[1]["match_ids"] == [events[0]["definition_id"]]

    from core.operational_definitions import get_definition

    stored = get_definition(events[0]["definition_id"], analysis_data=analysis_data)
    assert "autonomous review policy" in stored.get("notes", "")


def test_drafted_skills_are_enabled_only_under_the_autonomous_policy(tmp_path):
    from core.skill_learning import _write_draft

    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    ledger = tmp_path / "ledger.jsonl"

    def draft(title, policy):
        data = {
            "learning_ledger_path": str(ledger),
            "review_policy": policy,
            "skills_settings": {"skills/auto_enable_drafts": True},
        }
        candidate = {
            "title": title,
            "description": "d",
            "when_to_use": "w",
            "content": "1. step",
            "tags": ["t"],
        }
        return _write_draft(
            candidate, data, target_dir=str(skills_dir), kind="skill", overlap=None, revises=None
        )

    asked = draft("Calibrate a threshold", "ask")
    autonomous = draft("Check an overlay", "autonomous")

    assert asked["enabled"] is False
    assert autonomous["enabled"] is True
    events = read_learning_events(ledger)
    assert [(event["event"], event["enabled"]) for event in events] == [
        ("skill_drafted", False),
        ("skill_drafted", True),
    ]


def test_autonomous_policy_requires_storing_adopted_definitions():
    from core.agent_context import build_agent_context_prompt

    text = build_agent_context_prompt({"experiment_id": "e", "review_policy": "autonomous"}, messages=[])
    assert "must be stored before you compare groups" in text
    assert "operational_definition_library(action='accept'" in text
    assert "operational_definition_library(action='use', definition_id=...)" in text
    assert "change_reason" in text
    assert "provided_by='user'" in text and "binding" in text
    ask = build_agent_context_prompt({"experiment_id": "e", "review_policy": "ask"}, messages=[])
    assert "must be stored before you compare groups" not in ask


# Resuming after review


class _Tracker:
    def __init__(self, result=None, bundle=None):
        self.result = result or {}
        self.bundle = bundle or {}
        self.init_kwargs = None
        self.continue_calls = []

    def continue_tracking_from_review_bundle(
        self,
        bundle_path,
        reviewed_anchor_path=None,
        output_path=None,
    ):
        self.continue_calls.append((bundle_path, reviewed_anchor_path, output_path))
        return dict(self.result)

    def _load_anchor_review_bundle(self, _bundle_path):
        return dict(self.bundle)


def _ensure_tracking_state(analysis_data):
    return analysis_data.setdefault(
        "tracking_state",
        {
            "processed_videos": [],
            "current_video": None,
            "next_video": None,
            "next_video_path": None,
            "tracking_status": {},
            "tracking_results": {},
        },
    )


def _advance_video_queue(videos_map, status_dict, status_key):
    for video_name in sorted(videos_map):
        if status_dict.get(video_name) != "completed" and not videos_map[video_name].get(status_key, False):
            return video_name, videos_map[video_name].get("path")
    return None, None


def _unexpected(*_args, **_kwargs):
    raise AssertionError("Unexpected dependency call")


def _dependencies(tracker, registrations=None, **overrides):
    registrations = registrations if registrations is not None else []

    def tracker_factory(**kwargs):
        tracker.init_kwargs = kwargs
        return tracker

    def register(result, tracking_objects, analysis_data, *, scope):
        registrations.append(
            {
                "result": result,
                "tracking_objects": tracking_objects,
                "analysis_data": analysis_data,
                "scope": scope,
            }
        )
        return {
            "id": f"{scope}-model",
            "bundle_dir": f"/models/{scope}",
        }

    values = {
        "tracker_factory": tracker_factory,
        "continue_experiment_shared": _unexpected,
        "continue_experiment_shared_refinement": _unexpected,
        "continue_paintpoint_manual_examples": _unexpected,
        "advance_video_queue": _advance_video_queue,
        "ensure_tracking_state": _ensure_tracking_state,
        "slice_sparse_object_masks_file": _unexpected,
        "register_tracking_model_card": register,
    }
    values.update(overrides)
    return AnchorReviewResumeDependencies(**values)


def _analysis_data(tmp_path, *, videos=("clip.mp4",)):
    return {
        "long_term_memory_dir": str(tmp_path / "memory"),
        "roi_pose_backbone": "centernet",
        "grounding_backend": "paintpoint",
        "pending_actions": {"anchor_review": {"anchor_review_required": True}},
        "analysis_context": {"tracking_objects": [{"object_name": "mouse"}]},
        "video_metadata": {
            "videos": {
                name: {
                    "path": str(tmp_path / name),
                    "processed": False,
                    "tracking_status": "pending",
                }
                for name in videos
            }
        },
    }


def test_single_video_resume_updates_state_registers_model_and_clears_gate(
    tmp_path,
):
    tracker = _Tracker(
        result={
            "labels": ["nose", "tail"],
            "coordinate_paths": {"raw": str(tmp_path / "coords.npy")},
            "tracking_mode": "behaveagent_pose",
        }
    )
    registrations = []
    analysis_data = _analysis_data(
        tmp_path,
        videos=("clip.mp4", "next.mp4"),
    )
    review_request = {
        "mode": "single_video_tracking",
        "raw_video_path": str(tmp_path / "clip.mp4"),
        "entries": [
            {
                "video_path": str(tmp_path / "clip.mp4"),
                "review_bundle_path": str(tmp_path / "review.json"),
                "reviewed_anchor_path": str(tmp_path / "reviewed.npy"),
            }
        ],
    }

    outcome = resume_tracking_from_anchor_review(
        analysis_data,
        review_request,
        dependencies=_dependencies(tracker, registrations),
    )

    assert outcome.disposition == "completed"
    assert outcome.status_message == "✅ Analysis complete"
    assert outcome.tool_details == "Tracking resumed from reviewed anchors."
    assert "clip.mp4" in outcome.assistant_message
    assert "nose, tail" in outcome.assistant_message
    assert tracker.continue_calls == [
        (
            str(tmp_path / "review.json"),
            str(tmp_path / "reviewed.npy"),
            None,
        )
    ]
    assert tracker.init_kwargs["grounding_backend"] == "paintpoint"
    assert tracker.init_kwargs["training_validation_folds"] == 5
    assert registrations[0]["scope"] == "single_video"
    assert registrations[0]["tracking_objects"] == [{"object_name": "mouse"}]
    assert registrations[0]["result"]["model_library_card"] == {
        "id": "single_video-model",
        "bundle_dir": "/models/single_video",
    }

    state = outcome.analysis_data
    assert "anchor_review" not in state["pending_actions"]
    assert state["tracking_state"]["processed_videos"] == ["clip.mp4"]
    assert state["tracking_state"]["tracking_status"]["clip.mp4"] == "completed"
    assert state["tracking_state"]["next_video"] == "next.mp4"
    assert state["video_metadata"]["videos"]["clip.mp4"]["processed"] is True
    assert state["analysis_context"]["tracking_results"]["scope"] == "single_video"


@pytest.mark.parametrize(
    ("mode", "expected_call"),
    [
        ("experiment_shared", "shared"),
        ("experiment_shared_refinement", "refinement"),
    ],
)
def test_experiment_shared_modes_preserve_completed_and_skipped_video_state(
    tmp_path,
    mode,
    expected_call,
):
    tracker = _Tracker()
    calls = []
    registrations = []
    experiment_result = {
        "results_by_video": {
            "a.mp4": {"labels": ["nose"], "skipped": False},
            "b.mp4": {"labels": ["nose"], "skipped": True},
        },
        "labels": ["nose"],
        "tracking_mode": "experiment_shared_behaveagent_pose",
        "output_videos": [],
    }

    def shared(_tracker, _analysis_data, _request):
        calls.append("shared")
        return dict(experiment_result)

    def refinement(_tracker, _analysis_data, _request):
        calls.append("refinement")
        return dict(experiment_result)

    outcome = resume_tracking_from_anchor_review(
        _analysis_data(tmp_path, videos=("a.mp4", "b.mp4")),
        {
            "mode": mode,
            "entries": [{"review_bundle_path": "review.json"}],
        },
        dependencies=_dependencies(
            tracker,
            registrations,
            continue_experiment_shared=shared,
            continue_experiment_shared_refinement=refinement,
        ),
    )

    assert calls == [expected_call]
    assert outcome.disposition == "completed"
    assert outcome.tool_details == ("Experiment-shared tracking resumed from reviewed anchors.")
    assert registrations[0]["scope"] == "experiment_shared"
    state = outcome.analysis_data
    assert state["tracking_state"]["processed_videos"] == ["a.mp4"]
    assert state["tracking_state"]["tracking_status"] == {
        "a.mp4": "completed",
        "b.mp4": "skipped",
    }
    assert state["video_metadata"]["videos"]["a.mp4"]["processed"] is True
    assert state["video_metadata"]["videos"]["b.mp4"]["processed"] is False
    assert state["analysis_context"]["tracking_results"]["scope"] == ("experiment_shared")


def test_experiment_refinement_can_request_another_review(tmp_path):
    tracker = _Tracker()
    pending = {
        "anchor_review_required": True,
        "mode": "experiment_shared_refinement",
        "entries": [{"review_bundle_path": "round-2.json"}],
    }

    outcome = resume_tracking_from_anchor_review(
        _analysis_data(tmp_path),
        {
            "mode": "experiment_shared_refinement",
            "entries": [{"review_bundle_path": "round-1.json"}],
        },
        dependencies=_dependencies(
            tracker,
            continue_experiment_shared_refinement=(lambda *_args: dict(pending)),
        ),
    )

    assert outcome.review_required
    assert outcome.status_message == ("📝 Experiment-shared refinement review required")
    assert outcome.tool_details is None
    assert outcome.assistant_message is None
    stored = outcome.analysis_data["pending_actions"]["anchor_review"]
    assert {key: stored[key] for key in pending} == pending
    assert stored["pending_action_type"] == "anchor_review"


def test_paintpoint_manual_examples_uses_returned_state_and_preserves_new_gate(
    tmp_path,
):
    tracker = _Tracker()
    replacement_state = _analysis_data(tmp_path)
    replacement_state["pending_actions"]["anchor_review"] = {
        "anchor_review_required": True,
        "mode": "single_video_tracking",
        "entries": [{"review_bundle_path": "generated.json"}],
    }

    outcome = resume_tracking_from_anchor_review(
        _analysis_data(tmp_path),
        {
            "mode": "paintpoint_manual_examples",
            "entries": [{"reviewed_anchor_path": "manual.npy"}],
        },
        dependencies=_dependencies(
            tracker,
            continue_paintpoint_manual_examples=(
                lambda *_args: {
                    "message": "PaintPoint requested sparse anchor review.",
                    "analysis_data": replacement_state,
                }
            ),
        ),
    )

    assert outcome.review_required
    assert outcome.status_message == "📝 Anchor review required"
    assert outcome.analysis_data is replacement_state
    assert outcome.analysis_data["pending_actions"]["anchor_review"]["anchor_review_required"]


def test_paintpoint_manual_examples_complete_with_backend_message(tmp_path):
    tracker = _Tracker()
    replacement_state = _analysis_data(tmp_path)
    replacement_state["pending_actions"] = {}

    outcome = resume_tracking_from_anchor_review(
        _analysis_data(tmp_path),
        {
            "mode": "paintpoint_manual_examples",
            "entries": [{"reviewed_anchor_path": "manual.npy"}],
        },
        dependencies=_dependencies(
            tracker,
            continue_paintpoint_manual_examples=(
                lambda *_args: {
                    "message": "PaintPoint tracking completed.",
                    "analysis_data": replacement_state,
                }
            ),
        ),
    )

    assert outcome.disposition == "completed"
    assert outcome.analysis_data is replacement_state
    assert outcome.tool_details == ("Tracking resumed with PaintPoint manual examples.")
    assert outcome.assistant_message == "PaintPoint tracking completed."


def test_single_video_active_learning_result_sets_next_review_gate(tmp_path):
    pending = {
        "anchor_review_required": True,
        "entries": [{"review_bundle_path": "active-round.json"}],
    }
    tracker = _Tracker(result=pending)
    registrations = []

    outcome = resume_tracking_from_anchor_review(
        _analysis_data(tmp_path),
        {
            "mode": "single_video_tracking",
            "entries": [{"review_bundle_path": "initial.json"}],
        },
        dependencies=_dependencies(tracker, registrations),
    )

    assert outcome.review_required
    assert outcome.status_message == ("📝 Active-learning anchor review required")
    assert registrations == []
    stored = outcome.analysis_data["pending_actions"]["anchor_review"]
    assert stored["entries"] == pending["entries"]
    assert stored["pending_action_type"] == "anchor_review"


def test_sparse_iterative_refinement_bundle_can_pause_for_next_round(tmp_path):
    pending = {
        "anchor_review_required": True,
        "review_stage": "behaveagent_iterative_refinement",
        "entries": [{"review_bundle_path": "round-2.json"}],
    }
    tracker = _Tracker(
        result=pending,
        bundle={"review_stage": "behaveagent_iterative_refinement"},
    )

    outcome = resume_tracking_from_anchor_review(
        _analysis_data(tmp_path),
        {
            "mode": "sparse_multi_object",
            "raw_video_path": str(tmp_path / "clip.mp4"),
            "entries": [
                {
                    "review_bundle_path": "round-1.json",
                    "reviewed_anchor_path": "round-1.npy",
                }
            ],
        },
        dependencies=_dependencies(tracker),
    )

    assert outcome.review_required
    assert outcome.status_message == ("📝 Iterative refinement anchor review required")
    stored = outcome.analysis_data["pending_actions"]["anchor_review"]
    assert {key: stored[key] for key in pending} == pending
    assert stored["pending_action_type"] == "anchor_review"
    assert tracker.continue_calls == [("round-1.json", "round-1.npy", None)]


def test_sparse_multi_object_trains_and_merges_each_declared_group(tmp_path):
    anchor_path = tmp_path / "anchors.npy"
    np.save(
        anchor_path,
        np.arange(16, dtype=np.float32).reshape(2, 8),
    )

    class GroupTracker(_Tracker):
        def __init__(self, *, fail_labels=None):
            super().__init__(
                bundle={
                    "anchor_coords_path": str(anchor_path),
                    "label_order": ["a", "b", "c", "d"],
                    "behaveagent_warm_start_model_paths_by_group": ["det_a", "det_b"],
                    "behaveagent_crop_warm_start_model_paths_by_group": ["pose_a", "pose_b"],
                }
            )
            self.fail_labels = list(fail_labels or [])
            self.output_index = 0
            self.prepared_calls = []
            self.merged = None
            self.iterative_input = None

        def _resolve_video_output_context(self, _video_path, _features):
            self.output_index += 1
            return {
                "video_dir": str(tmp_path),
                "artifact_prefix": f"group_{self.output_index}",
            }

        @staticmethod
        def get_label_color_map(labels):
            return {label: [1, 2, 3] for label in labels}

        def _continue_prepared_tracking(
            self,
            bundle,
            reviewed_anchor_path=None,
        ):
            self.prepared_calls.append((bundle, reviewed_anchor_path))
            if list(bundle["label_order"]) == self.fail_labels:
                return {"error": "synthetic group failure"}
            return {"prepared_group": list(bundle["label_order"])}

        def _merge_prepared_tracking_groups(
            self,
            video_path,
            prepared_groups,
        ):
            self.merged = (video_path, prepared_groups)
            return {"merged_groups": prepared_groups}

        def continue_or_request_iterative_refinement(
            self,
            prepared,
            output_path=None,
        ):
            self.iterative_input = (prepared, output_path)
            return None

        @staticmethod
        def finalize_prepared_tracking(prepared, output_path=None):
            return {
                "labels": ["a", "b", "c", "d"],
                "prepared": prepared,
                "output_path": output_path,
            }

    tracker = GroupTracker()
    events = []
    raw_video_path = str(tmp_path / "clip.mp4")
    review_request = {
        "mode": "sparse_multi_object",
        "raw_video_path": raw_video_path,
        "entries": [
            {
                "review_bundle_path": "review.json",
                "training_groups": [
                    {
                        "labels": ["a", "b"],
                        "col_start": 0,
                        "col_end": 4,
                        "instance_names": ["mouse_1", "mouse_2"],
                        "permutation_invariant": True,
                        "n_instances": 2,
                    },
                    {
                        "labels": ["c", "d"],
                        "col_start": 4,
                        "col_end": 8,
                        "instance_names": ["arena"],
                        "unordered_keypoint_groups": [{"indices": [0, 1]}],
                        "permutation_invariant": False,
                        "n_instances": 1,
                    },
                ],
            }
        ],
    }
    outcome = resume_tracking_from_anchor_review(
        _analysis_data(tmp_path),
        review_request,
        dependencies=_dependencies(tracker),
        event_callback=events.append,
    )

    assert outcome.disposition == "completed"
    assert len(tracker.prepared_calls) == 2
    first_bundle, first_anchor_path = tracker.prepared_calls[0]
    second_bundle, second_anchor_path = tracker.prepared_calls[1]
    assert first_bundle["label_order"] == ["a", "b"]
    assert first_bundle["permutation_invariant"] is True
    assert first_bundle["n_instances"] == 2
    assert first_bundle["instance_size"] == 1
    assert second_bundle["label_order"] == ["c", "d"]
    assert second_bundle["permutation_invariant"] is False
    assert second_bundle["unordered_keypoint_groups"] == [{"indices": [0, 1]}]
    assert first_bundle["behaveagent_crop_warm_start_model_path"] == "pose_a"
    assert second_bundle["behaveagent_crop_warm_start_model_path"] == "pose_b"
    assert second_bundle["behaveagent_warm_start_model_path"] == "det_b"
    np.testing.assert_array_equal(
        np.load(first_anchor_path),
        np.load(anchor_path)[:, 0:4],
    )
    np.testing.assert_array_equal(
        np.load(second_anchor_path),
        np.load(anchor_path)[:, 4:8],
    )
    assert tracker.merged[0] == raw_video_path
    assert len(tracker.merged[1]) == 2
    assert tracker.iterative_input[0]["merged_groups"] == tracker.merged[1]
    assert tracker.iterative_input[0]["tracking_complete"] is True
    assert tracker.iterative_input[0]["group_completion"]["failed_group_count"] == 0
    assert [event.stage for event in events].count("training_group") == 2
    assert events[-1].stage == "completed"

    partial_tracker = GroupTracker(fail_labels=["c", "d"])
    partial_events = []
    registrations = []
    partial = resume_tracking_from_anchor_review(
        _analysis_data(tmp_path),
        review_request,
        dependencies=_dependencies(partial_tracker, registrations),
        event_callback=partial_events.append,
    )

    assert partial.disposition == "completed"
    assert partial.status_message == "⚠️ Analysis finished with incomplete tracking"
    assert partial.tracking_result["tracking_complete"] is False
    assert partial.tracking_result["partial_success"] is True
    completion = partial.tracking_result["group_completion"]
    assert completion["successful_group_count"] == 1
    assert completion["failed_group_count"] == 1
    assert completion["missing_objects"] == ["arena"]
    assert completion["missing_labels"] == ["c", "d"]
    assert "synthetic group failure" in completion["failed_groups"][0]["error"]
    assert "incomplete" in partial.assistant_message.lower()
    assert partial.analysis_data["tracking_state"]["tracking_status"]["clip.mp4"] == "incomplete"
    assert partial.analysis_data["video_metadata"]["videos"]["clip.mp4"]["processed"] is True
    assert registrations == []
    assert "training_group_failed" in [event.stage for event in partial_events]
    assert partial_events[-1].stage == "incomplete"


def test_missing_entries_fails_before_tracking_continuation(tmp_path):
    tracker = _Tracker()

    with pytest.raises(
        RuntimeError,
        match="Anchor review resume payload is missing entries",
    ):
        resume_tracking_from_anchor_review(
            _analysis_data(tmp_path),
            {"mode": "single_video_tracking", "entries": []},
            dependencies=_dependencies(tracker),
        )

    # The legacy worker constructed the tracker before validating the payload;
    # retain that ordering for configuration/error compatibility.
    assert tracker.init_kwargs is not None


def test_tracking_review_service_has_no_qt_dependency():
    source = (Path(__file__).resolve().parents[2] / "tools" / "interactive" / "tracking_review.py").read_text(
        encoding="utf-8"
    )

    assert "PyQt" not in source
    assert "pyqtSignal" not in source


def test_graph_worker_translates_completed_resume_outcome_to_existing_signals(
    monkeypatch,
):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import behaveagent_qt.workers.graph_worker as worker_module
    import tools.interactive.tracking_review as review_module

    worker = worker_module.GraphWorker()
    worker.analysis_data = {"pending_actions": {}}
    worker._anchor_review_resume = {"entries": [{"review_bundle_path": "x"}]}
    expected_state = {"pending_actions": {}, "finished": True}
    outcome = AnchorReviewResumeResult(
        analysis_data=expected_state,
        disposition="completed",
        status_message="✅ Analysis complete",
        mode="single_video_tracking",
        tool_details="Tracking resumed from reviewed anchors.",
        assistant_message="Done from reviewed anchors.",
        tracking_result={"labels": ["nose"]},
        video_name="clip.mp4",
    )
    monkeypatch.setattr(
        review_module,
        "resume_tracking_from_anchor_review",
        lambda *_args, **_kwargs: outcome,
    )

    statuses = []
    tool_events = []
    states = []
    messages = []
    finished = []
    worker.status_update.connect(statuses.append)
    worker.tool_status.connect(lambda name, status, details: tool_events.append((name, status, details)))
    worker.analysis_data_updated.connect(states.append)
    worker.message_received.connect(messages.append)
    worker.run_finished.connect(lambda: finished.append(True))

    worker.run()

    assert statuses == [
        "Resuming tracking from reviewed anchors",
        "✅ Analysis complete",
    ]
    assert tool_events == [
        (
            "tracking_and_pose_estimation",
            "running",
            "Continuing from reviewed anchors...",
        ),
        (
            "tracking_and_pose_estimation",
            "completed",
            "Tracking resumed from reviewed anchors.",
        ),
    ]
    assert states[-1] == expected_state
    assert messages[0].content == "Done from reviewed anchors."
    assert finished == [True]
    assert worker.last_status == "success"
    assert worker._active_tools == set()


def test_graph_worker_keeps_tool_uncompleted_when_another_review_is_required(
    monkeypatch,
):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import behaveagent_qt.workers.graph_worker as worker_module
    import tools.interactive.tracking_review as review_module

    worker = worker_module.GraphWorker()
    worker.analysis_data = {"pending_actions": {}}
    worker._anchor_review_resume = {"entries": [{"review_bundle_path": "x"}]}
    outcome = AnchorReviewResumeResult(
        analysis_data={"pending_actions": {"anchor_review": {"anchor_review_required": True}}},
        disposition="review_required",
        status_message="📝 Active-learning anchor review required",
        mode="single_video_tracking",
    )
    monkeypatch.setattr(
        review_module,
        "resume_tracking_from_anchor_review",
        lambda *_args, **_kwargs: outcome,
    )

    statuses = []
    tool_events = []
    messages = []
    worker.status_update.connect(statuses.append)
    worker.tool_status.connect(lambda name, status, details: tool_events.append((name, status, details)))
    worker.message_received.connect(messages.append)

    worker.run()

    assert statuses[-1] == "📝 Active-learning anchor review required"
    assert [event[1] for event in tool_events] == ["running", "blocked"]
    assert messages == []
    assert worker.last_status == "blocked"
    assert worker._active_tools == set()
