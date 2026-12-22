"""Saved tracking models and their selection."""

import fcntl
import json
import multiprocessing
import queue
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from langchain_core.messages import HumanMessage

from core.state_utils import set_pending_action
from graph import _pending_tracking_model_decision_message
from tools.interactive import tracking_model_library
from tools.interactive.tracking_model_library import (
    TrackingModelRegistryCorruptionError,
    TrackingModelSnapshotError,
    delete_model_card,
    find_compatible_model_cards,
    format_model_candidates,
    get_model_card,
    lease_model_card,
    list_model_cards,
    load_registry,
    register_tracking_model_bundle,
    save_registry,
    snapshot_model_card_bundle,
    update_model_card,
)

# Model library


def _tracking_model_decision_payload(text: str) -> dict:
    prefix = "[tracking-model-decision]"
    for line in str(text or "").splitlines():
        if line.startswith(prefix):
            return json.loads(line[len(prefix) :].strip())
    return {}


def _tracking_objects():
    return [
        {
            "name": "obj_1",
            "phrase": "a test object",
            "keypoints": [{"name": "body_center", "description": "center"}],
        },
        {
            "name": "obj_2",
            "phrase": "a test object",
            "keypoints": [{"name": "body_center", "description": "center"}],
        },
    ]


def _tracking_objects_n(count: int):
    return [
        {
            "name": f"obj_{idx + 1}",
            "phrase": "a test object",
            "keypoints": [{"name": "body_center", "description": "center"}],
        }
        for idx in range(int(count))
    ]


def test_model_preview_uses_semantic_labels_for_permutation_invariant_instances():
    from interactive_tools import _model_preview_display_label_map

    labels = _model_preview_display_label_map(_tracking_objects())

    assert labels == {
        "obj_1_body_center": "body_center",
        "obj_2_body_center": "body_center",
    }


def test_tail_base_alias_matches_saved_model_schema(tmp_path):
    analysis_data = {"model_library_dir": str(tmp_path / "model_library")}
    save_registry(
        {
            "version": 1,
            "models": [
                {
                    "id": "mouse-four-point",
                    "enabled": True,
                    "created_at": "2026-07-01T12:00:00",
                    "tracking_schema": {
                        "object_count": 1,
                        "object_names": ["mouse"],
                        "phrases": ["the mouse"],
                        "phrase_tokens": ["mouse"],
                        "keypoint_sequences": [
                            [
                                "nose",
                                "head_center",
                                "body_center",
                                "tail_base",
                            ]
                        ],
                        "keypoint_names": [
                            "body_center",
                            "head_center",
                            "nose",
                            "tail_base",
                        ],
                        "keypoints_per_object": 4,
                    },
                }
            ],
        },
        analysis_data,
    )
    request = [
        {
            "name": "mouse",
            "phrase": "the mouse",
            "keypoints": [
                {"name": "nose"},
                {"name": "head_center"},
                {"name": "body_center"},
                {"name": "base_of_tail"},
            ],
        }
    ]

    matches = find_compatible_model_cards(request, analysis_data)

    assert [item["id"] for item in matches] == ["mouse-four-point"]
    assert matches[0]["match_score"] == 95


def _legacy_unordered_ear_card() -> dict:
    return {
        "id": "mouse-unordered-ears",
        "enabled": True,
        "created_at": "2026-07-21T15:00:43",
        "tracking_schema": {
            "object_count": 1,
            "object_names": ["mouse"],
            "phrases": ["the mouse"],
            "phrase_tokens": ["mouse"],
            "keypoint_sequences": [["nose", "ear1", "ear2", "body_center", "tail_base"]],
            "keypoint_names": ["body_center", "ear1", "ear2", "nose", "tail_base"],
            "keypoints_per_object": 5,
        },
        "groups": [
            {
                "label_order": [
                    "mouse_nose",
                    "mouse_ear1",
                    "mouse_ear2",
                    "mouse_body_center",
                    "mouse_tail_base",
                ],
                "diagnostics": {
                    "unordered_keypoint_groups": {
                        "enabled": True,
                        "active": [
                            {
                                "labels": ["mouse_ear1", "mouse_ear2"],
                                "local_indices": [1, 2],
                            }
                        ],
                    },
                },
            }
        ],
    }


def _neutral_ear_request(*, explicit_unordered: bool = True) -> list[dict]:
    ear_group = {"unordered_group": "ears"} if explicit_unordered else {}
    return [
        {
            "name": "mouse",
            "phrase": "the mouse",
            "keypoints": [
                {"name": "nose"},
                {"name": "ear_a", **ear_group},
                {"name": "ear_b", **ear_group},
                {"name": "body_center"},
                {"name": "tail_base"},
            ],
        }
    ]


def test_legacy_model_matches_canonical_explicit_unordered_group(tmp_path):
    analysis_data = {"model_library_dir": str(tmp_path / "model_library")}
    save_registry(
        {"version": 1, "models": [_legacy_unordered_ear_card()]},
        analysis_data,
    )

    matches = find_compatible_model_cards(_neutral_ear_request(), analysis_data)

    assert [item["id"] for item in matches] == ["mouse-unordered-ears"]
    assert matches[0]["match_score"] == 90
    assert "same canonical unordered keypoint groups" in matches[0]["match_reasons"]
    request_schema = tracking_model_library._tracking_schema_from_objects(_neutral_ear_request())
    assert request_schema["unordered_keypoint_groups"] == [
        {
            "name": "ears",
            "semantic": "ear",
            "indices": [1, 2],
            "labels": ["ear_a", "ear_b"],
        }
    ]


def test_unordered_alias_match_requires_explicit_matching_group(tmp_path):
    analysis_data = {"model_library_dir": str(tmp_path / "model_library")}
    save_registry(
        {"version": 1, "models": [_legacy_unordered_ear_card()]},
        analysis_data,
    )

    assert (
        find_compatible_model_cards(
            _neutral_ear_request(explicit_unordered=False),
            analysis_data,
        )
        == []
    )

    different_anatomy = _neutral_ear_request()
    different_anatomy[0]["keypoints"][1] = {
        "name": "paw_a",
        "unordered_group": "paws",
    }
    different_anatomy[0]["keypoints"][2] = {
        "name": "paw_b",
        "unordered_group": "paws",
    }
    assert find_compatible_model_cards(different_anatomy, analysis_data) == []


def _process_register_model(
    library_dir: str,
    detector_path: str,
    ready,
    output,
) -> None:
    try:
        ready.set()
        card = register_tracking_model_bundle(
            {
                "video_path": str(Path(detector_path).with_suffix(".mp4")),
                "video_name": "concurrent.mp4",
                "labels": ["obj_1_body_center", "obj_2_body_center"],
                "dense_tracking": {
                    "method": "behaveagent_pose",
                    "model_path": detector_path,
                    "features": 2,
                    "tracks": 2,
                    "keypoints_per_object": 1,
                    "max_objects": 2,
                },
            },
            _tracking_objects(),
            {"model_library_dir": library_dir},
        )
        output.put(("register", card["id"] if card else None))
    except BaseException as exc:
        output.put(("register-error", repr(exc)))


def _process_update_model(
    library_dir: str,
    model_id: str,
    ready,
    output,
) -> None:
    try:
        ready.set()
        card = update_model_card(
            model_id,
            {"description": "updated concurrently"},
            model_library_dir=library_dir,
        )
        output.put(("update", card["description"] if card else None))
    except BaseException as exc:
        output.put(("update-error", repr(exc)))


def _process_delete_model(
    library_dir: str,
    model_id: str,
    ready,
    output,
) -> None:
    try:
        ready.set()
        output.put(
            (
                "delete",
                delete_model_card(model_id, model_library_dir=library_dir),
            )
        )
    except BaseException as exc:
        output.put(("delete-error", repr(exc)))


def _process_hold_model_lease(
    library_dir: str,
    model_id: str,
    ready,
    release,
    output,
) -> None:
    try:
        with lease_model_card(model_id, model_library_dir=library_dir) as card:
            ready.set()
            release.wait(timeout=10)
            output.put(("lease", card["id"] if card else None))
    except BaseException as exc:
        output.put(("lease-error", repr(exc)))


def _process_snapshot_model(
    library_dir: str,
    model_id: str,
    destination_root: str,
    ready,
    start,
    output,
) -> None:
    try:
        ready.set()
        start.wait(timeout=10)
        card = snapshot_model_card_bundle(
            model_id,
            destination_root,
            model_library_dir=library_dir,
        )
        output.put(("snapshot", card["bundle_dir"] if card else None))
    except BaseException as exc:
        output.put(("snapshot-error", repr(exc)))


def _seed_snapshot_model(library_dir: Path, *, model_id: str = "snapshot-model") -> dict:
    bundle_dir = library_dir / "models" / model_id
    bundle_dir.mkdir(parents=True)
    detector = bundle_dir / "detector.pt"
    summary = bundle_dir / "summary.json"
    detector.write_bytes(b"checkpoint")
    summary.write_text(json.dumps({"ok": True}), encoding="utf-8")
    card = {
        "id": model_id,
        "description": "snapshot source",
        "enabled": True,
        "bundle_dir": str(bundle_dir),
        "groups": [
            {
                "files": {
                    "detector_model": str(detector),
                    "summary": str(summary),
                }
            }
        ],
    }
    (bundle_dir / "model_card.json").write_text(
        json.dumps(card, indent=2),
        encoding="utf-8",
    )
    save_registry(
        {"version": 1, "models": [card]},
        model_library_dir=str(library_dir),
    )
    return card


@pytest.mark.parametrize("grouped", [False, True])
def test_retraining_at_the_same_path_preserves_distinct_model_bundles(tmp_path, grouped):
    detector, crop = tmp_path / "detector.pt", tmp_path / "crop.pt"
    detector.write_bytes(b"detector-a")
    crop.write_bytes(b"crop-a")
    dense = {"model_path": str(detector), "crop_pose_model_path": str(crop)}
    result = {
        "video_path": str(tmp_path / "clip.mp4"),
        "labels": ["obj_1_body_center", "obj_2_body_center"],
        "dense_tracking": {"group_diagnostics": [dense]} if grouped else dense,
    }
    data = {"model_library_dir": str(tmp_path / "library")}

    def register():
        return register_tracking_model_bundle(result, _tracking_objects(), data)

    first = register()
    assert register()["id"] == first["id"]
    crop.write_bytes(b"crop-b")
    second = register()
    detector.write_bytes(b"detector-b")
    third = register()
    assert len({card["id"] for card in (first, second, third)}) == 3
    assert Path(first["groups"][0]["files"]["crop_pose_model"]).read_bytes() == b"crop-a"
    assert Path(second["groups"][0]["files"]["crop_pose_model"]).read_bytes() == b"crop-b"
    assert Path(third["groups"][0]["files"]["detector_model"]).read_bytes() == b"detector-b"


def test_legacy_result_bundles_the_accepted_review_and_keeps_grouped_columns(tmp_path):
    initial = tmp_path / "original.npy"
    reviewed = tmp_path / "review.npy"
    np.save(initial, np.zeros((4, 2)))
    np.save(reviewed, np.ones((4, 2)))
    paths = {"anchors": str(initial), "reviewed_anchors": str(reviewed)}
    result = {"labels": ["nose"], "coordinate_paths": paths}
    records = tracking_model_library._copy_final_anchor_artifacts(result, tmp_path / "single")
    (accepted,) = records["final_merged"]
    assert accepted["source_anchor_path"] == str(reviewed)
    np.testing.assert_equal(np.load(accepted["path"]), np.ones((4, 2)))

    # Older merged results can still point to a review of just their first group.
    merged = tmp_path / "merged.npy"
    np.save(merged, np.arange(16).reshape(4, 4))
    result = {
        "labels": ["nose", "tip"],
        "dense_tracking": {"group_diagnostics": [{}, {}]},
        "coordinate_paths": {**paths, "anchors": str(merged)},
    }
    records = tracking_model_library._copy_final_anchor_artifacts(result, tmp_path / "multiple")
    (group,) = records["final_merged"]
    np.testing.assert_equal(np.load(group["path"]), np.load(merged))


def test_missing_review_is_not_replaced_by_the_discarded_initial_points(tmp_path, caplog):
    initial = tmp_path / "automatic.npy"
    np.save(initial, np.zeros((4, 2)))
    result = {
        "coordinate_paths": {"anchors": str(initial), "reviewed_anchors": str(tmp_path / "missing.npy")}
    }
    assert not tracking_model_library._copy_final_anchor_artifacts(result, tmp_path / "model")
    assert "reviewed" in caplog.text.lower()


def test_compact_result_recovers_model_layout_on_registration_and_reopen(tmp_path):
    from core.state_utils import compact_tracking_result_for_state
    from tools.interactive.behaveagent_pose import BehaveAgentPoseTracker

    detector = tmp_path / "detector.pt"
    detector.write_bytes(b"model")
    labels = ["obj_1_body_center", "obj_2_body_center"]
    summary = tmp_path / "summary.json"
    dense = {
        "method": "behaveagent_pose",
        "model_path": str(detector),
        "summary_path": str(summary),
        "tracks": 2,
        "keypoints_per_object": 1,
        "output_label_order": labels,
        "input_size": 256,
        "permutation_invariant": True,
        "message": "kept outside the model card",
    }
    summary.write_text(json.dumps(dense))
    result = compact_tracking_result_for_state(
        {"video_path": str(tmp_path / "test.mp4"), "labels": labels, "dense_tracking": dense}
    )
    data = {"model_library_dir": str(tmp_path / "library")}
    card = register_tracking_model_bundle(result, _tracking_objects(), data)
    (group,) = card["groups"]
    assert group["diagnostics"]["tracks"] == 2
    assert group["diagnostics"]["input_size"] == 256
    assert "message" not in group["diagnostics"]

    # A legacy card saved after state compaction has paths but no layout.
    compact = {**group, "diagnostics": {"method": "behaveagent_pose", "tracks": None}}
    legacy = {**card, "groups": [compact]}
    tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
    layout, error = tracker._model_card_runtime_layout(legacy, labels)
    assert not error and layout[0]["groups"] == [[0], [1]]
    assert layout[0]["group_card"]["diagnostics"]["permutation_invariant"]
    assert compact["diagnostics"]["tracks"] is None

    # The original session remains outside the copied bundle, even with identical metadata.
    compact["files"] = {**compact["files"], "summary": str(summary)}
    assert tracking_model_library.restore_model_groups([compact]) == [compact]
    compact["files"] = group["files"]
    compact["diagnostics"]["tracks"] = 1
    assert tracking_model_library.restore_model_groups([compact]) == [compact]


def test_legacy_bundle_recovers_landmark_bounds_without_renaming_channels(tmp_path):
    detector = tmp_path / "group0_detector_mouse.pt"
    detector.write_bytes(b"example")
    summary = tmp_path / "group0_summary_mouse.json"
    saved = ["ear1", "ear2", "tail"]
    output = ["a", "b", "tail"]
    bounds = {"active": [{"local_indices": [0, 1], "threshold_px": 2.5}]}
    settings = {"tracks": 1, "keypoints_per_object": 3, "input_size": 256, "output_label_order": output}
    dense = {
        **settings,
        "method": "behaveagent_pose",
        "model_path": "mouse.pt",
        "output_label_aliases": {"aliases": {"ear1": "a", "ear2": "b"}},
        "duplicate_keypoint_guard": bounds,
    }
    summary.write_text(json.dumps(dense))
    group = {
        "label_order": saved,
        "diagnostics": settings,
        "files": {"detector_model": str(detector), "summary": str(summary)},
    }
    (recovered,) = tracking_model_library.restore_model_groups([group])
    assert recovered["diagnostics"] == {**settings, "duplicate_keypoint_guard": bounds}
    assert recovered["label_order"] == saved
    assert "duplicate_keypoint_guard" not in settings
    assert tracking_model_library._compact_diagnostics(dense)["duplicate_keypoint_guard"] == bounds
    other = {**group, "label_order": ["ear2", "ear1", "tail"]}
    assert tracking_model_library.restore_model_groups([other]) == [other]
    disabled = {**group, "diagnostics": {**settings, "duplicate_keypoint_guard": {"enabled": False}}}
    assert tracking_model_library.restore_model_groups([disabled]) == [disabled]


def test_compact_state_retains_label_order_for_mixed_models():
    from core.state_utils import compact_tracking_result_for_state

    orders = [["dot"], ["nose", "tail"]]
    groups = [{"model_path": "first"}, {"model_path": "second"}]
    compact = compact_tracking_result_for_state(
        {"dense_tracking": {"group_label_orders": orders, "group_diagnostics": groups}}
    )
    recovered = tracking_model_library._model_groups_from_dense(
        compact["dense_tracking"], ["dot", "nose", "tail"]
    )
    assert [g["label_order"] for g in recovered] == orders


def test_compacted_group_labels_require_a_complete_matching_partition(tmp_path):
    from tools.interactive.behaveagent_pose import BehaveAgentPoseTracker
    from tools.interactive.behaveagent_pose.unordered_slots import saved_landmark_warning

    labels = ["spot", "eye", "paw"]
    groups = []
    for i, names in enumerate((labels[:1], labels[1:])):
        weights = tmp_path / f"model{i}.pt"
        weights.write_bytes(b"example")
        summary = tmp_path / f"summary{i}.json"
        data = {
            "method": "behaveagent_pose",
            "tracks": 1,
            "keypoints_per_object": len(names),
            "output_label_order": names,
            "model_path": str(weights),
        }
        if i:
            data["unordered_keypoint_groups"] = {
                "reason": "geometry_discovery",
                "active": [{"labels": names, "local_indices": [0, 1]}],
            }
        summary.write_text(json.dumps(data))
        groups.append(
            {
                "index": i,
                "label_order": labels,
                "files": {"detector_model": str(weights), "summary": str(summary)},
            }
        )
    card = {"groups": groups}
    tracker = BehaveAgentPoseTracker.__new__(BehaveAgentPoseTracker)
    layout, error = tracker._model_card_runtime_layout(card, labels[1:] + labels[:1])
    assert not error
    assert [entry["group_index"] for entry in layout] == [1, 0]
    assert "eye and paw" in saved_landmark_warning(card)
    assert all(g["label_order"] == labels for g in groups)

    for wrong in (
        {"output_label_order": ["paw", "eye"]},
        {"tracks": 2},
        {"model_path": "model0.pt"},
    ):
        summary.write_text(json.dumps({**data, **wrong}))
        layout, error = tracker._model_card_runtime_layout(card, labels)
        assert not layout and error
        assert not saved_landmark_warning(card)
    summary.write_text("{")
    assert tracker._model_card_runtime_layout(card, labels)[1]


def test_tracking_model_library_registers_and_retrieves_compatible_card(tmp_path):
    detector_path = tmp_path / "detector.pt"
    summary_path = tmp_path / "summary.json"
    anchors_path = tmp_path / "final_anchors.npy"
    detector_path.write_bytes(b"fake-model")
    summary_path.write_text(json.dumps({"ok": True}), encoding="utf-8")
    np.save(anchors_path, np.zeros((12, 4), dtype=np.float32))

    result = {
        "video_path": str(tmp_path / "video.mp4"),
        "video_name": "video.mp4",
        "labels": ["obj_1_body_center", "obj_2_body_center"],
        "coordinate_paths": {"anchors": str(anchors_path)},
        "total_frames": 12,
        "fps": 30.0,
        "dense_tracking": {
            "method": "behaveagent_pose",
            "model_path": str(detector_path),
            "summary_path": str(summary_path),
            "features": 2,
            "tracks": 2,
            "keypoints_per_object": 1,
            "max_objects": 2,
            "detector_backbone_name": "resnet18",
            "crop_backbone_name": "efficientnet_v2_s",
            "input_size": 512,
            "heatmap_size": 128,
            "crop_size": 384,
            "crop_heatmap_size": 192,
        },
    }
    analysis_data = {
        "model_library_dir": str(tmp_path / "models"),
        "long_term_memory_dir": str(tmp_path / "long_term_memory"),
    }

    card = register_tracking_model_bundle(result, _tracking_objects(), analysis_data, scope="single_video")

    assert card is not None
    assert Path(card["bundle_dir"]).exists()
    assert "video" in card["id"]
    assert "2x-test-object" in card["id"]
    assert "body-center" in card["id"]
    assert card["display_name"]
    assert card["description"] == "This model can track body center for 2 test objects."
    assert "trained with" not in card["description"]
    assert card["training_mode"] == "fresh"
    assert card["fine_tuned_from"] is None
    assert card["tracking_schema"]["object_count"] == 2
    assert card["tracking_schema"]["keypoint_names"] == ["body_center"]
    assert Path(card["groups"][0]["files"]["detector_model"]).exists()
    assert card["training_anchors"]["final_merged"][0]["video_name"] == "video.mp4"
    copied_anchor_path = Path(card["training_anchors"]["final_merged"][0]["path"])
    assert copied_anchor_path.exists()
    assert copied_anchor_path.parent.name == "anchors"
    assert np.load(copied_anchor_path).shape == (12, 4)
    assert Path(card["training_anchors"]["manifest"]).exists()

    registry = load_registry(analysis_data)
    assert len(registry["models"]) == 1
    assert registry["models"][0]["training_anchors"]["final_merged"][0]["path"] == str(copied_anchor_path)

    matches = find_compatible_model_cards(_tracking_objects(), analysis_data)
    assert len(matches) == 1
    assert matches[0]["id"] == card["id"]
    assert matches[0]["match_score"] >= 55

    centroid_query = _tracking_objects()
    for obj in centroid_query:
        obj["keypoints"][0]["name"] = "body_centroid"
    centroid_matches = find_compatible_model_cards(centroid_query, analysis_data)
    assert len(centroid_matches) == 1
    assert centroid_matches[0]["id"] == card["id"]

    center_query = _tracking_objects()
    for obj in center_query:
        obj["keypoints"][0]["name"] = "center"
    center_matches = find_compatible_model_cards(center_query, analysis_data)
    assert len(center_matches) == 1
    assert center_matches[0]["id"] == card["id"]

    count_flexible_matches = find_compatible_model_cards(_tracking_objects_n(4), analysis_data)
    assert len(count_flexible_matches) == 1
    assert count_flexible_matches[0]["id"] == card["id"]
    assert any(
        "runtime object count differs" in reason for reason in count_flexible_matches[0]["match_reasons"]
    )

    loaded = get_model_card(card["id"], analysis_data)
    assert loaded is not None
    assert loaded["id"] == card["id"]
    assert loaded["card_path"].endswith("model_card.json")

    prefix_loaded = get_model_card(card["id"][:12], analysis_data)
    assert prefix_loaded is not None
    assert prefix_loaded["id"] == card["id"]

    from interactive_tools import (
        _apply_finetune_warm_start_to_phase,
        _load_requested_tracking_model_card,
        _set_tracking_fine_tune_context,
    )

    requested_card, error = _load_requested_tracking_model_card(
        analysis_data=analysis_data,
        tracking_objects=_tracking_objects(),
        reuse_action="use_existing",
        model_id=card["id"],
        video_path=str(tmp_path / "video.mp4"),
        scope="single_video",
    )
    assert error is None
    assert requested_card is not None
    assert requested_card["id"] == card["id"]
    snapshot_bundle = Path(requested_card["bundle_dir"])
    snapshot_detector = Path(requested_card["groups"][0]["files"]["detector_model"])
    assert snapshot_bundle.parent == (Path(analysis_data["long_term_memory_dir"]) / "model_inputs")
    assert snapshot_detector.is_file()
    assert snapshot_bundle != Path(card["bundle_dir"])

    assert delete_model_card(card["id"], analysis_data)
    assert not Path(card["bundle_dir"]).exists()
    assert snapshot_detector.read_bytes() == b"fake-model"

    _set_tracking_fine_tune_context(analysis_data, requested_card)
    phase = {}
    _apply_finetune_warm_start_to_phase(phase, analysis_data, group_index=0)
    assert phase["behaveagent_warm_start_model_path"] == str(snapshot_detector)
    assert Path(phase["behaveagent_warm_start_model_path"]).is_file()


def test_model_reuse_contract_uses_explicit_action_and_id_only():
    from interactive_tools import (
        _clean_explicit_tracking_model_id,
        _normalize_tracking_model_reuse_action,
        _resolve_tracking_model_reuse_request,
    )

    assert _resolve_tracking_model_reuse_request(
        model_reuse_action="use_previewed",
        model_id=None,
    ) == ("use_previewed", None, None)
    assert _resolve_tracking_model_reuse_request(
        model_reuse_action="use_existing",
        model_id="custom-model-id",
    ) == ("use_existing", "custom-model-id", None)
    assert _resolve_tracking_model_reuse_request(
        model_reuse_action="fine_tune_existing",
        model_id="custom-model-id",
    ) == ("fine_tune_existing", "custom-model-id", None)
    assert _resolve_tracking_model_reuse_request(
        model_reuse_action="fine_tune_previewed",
        model_id=None,
    ) == ("fine_tune_previewed", None, None)
    assert _resolve_tracking_model_reuse_request(
        model_reuse_action=None,
        model_id="custom-model-id",
    ) == ("use_existing", "custom-model-id", None)
    assert _resolve_tracking_model_reuse_request(
        model_reuse_action="train_fresh",
        model_id=None,
    ) == ("train_fresh", None, None)
    action, model_id, error = _resolve_tracking_model_reuse_request(
        model_reuse_action="train_fresh",
        model_id="custom-model-id",
    )
    assert action == "train_fresh"
    assert model_id == "custom-model-id"
    assert error is not None

    assert _normalize_tracking_model_reuse_action("use_previewed") == "use_previewed"
    assert _normalize_tracking_model_reuse_action("fine_tune_previewed") == "fine_tune_previewed"
    assert _normalize_tracking_model_reuse_action("use saved model") is None
    assert _normalize_tracking_model_reuse_action("use_model") is None
    assert _clean_explicit_tracking_model_id("`custom-model-id`") == "custom-model-id"


def test_suggest_reuse_records_fresh_training_reason_when_no_model_matches(tmp_path):
    from core import state_store
    from interactive_tools import _maybe_prompt_for_tracking_model_reuse

    analysis_data = {
        "model_library_dir": str(tmp_path / "models"),
        "discovery": {"active": True},
    }
    state = {"analysis_data": analysis_data}

    response = _maybe_prompt_for_tracking_model_reuse(
        state=state,
        analysis_data=analysis_data,
        tracking_objects=_tracking_objects(),
        reuse_action="suggest",
    )

    assert response is None
    memory = state_store.memory(analysis_data)
    assert memory["tracking_model_reuse_decision"]["action"] == "train_fresh"
    assert memory["tracking_model_reuse_decision"]["reason"] == "no_compatible_saved_model"
    assert "No compatible saved tracking model" in memory["tracking_model_reuse_decision"]["message"]


def test_manual_suggest_waits_when_no_model_matches(tmp_path):
    from langchain_core.messages import HumanMessage

    from core.state_utils import get_pending_action
    from interactive_tools import _maybe_prompt_for_tracking_model_reuse

    analysis_data = {"model_library_dir": str(tmp_path / "models")}
    state = {
        "analysis_data": analysis_data,
        "messages": [HumanMessage(content="track the animals")],
    }

    response = _maybe_prompt_for_tracking_model_reuse(
        state=state,
        analysis_data=analysis_data,
        tracking_objects=_tracking_objects(),
        reuse_action="suggest",
    )

    assert response is not None
    assert "confirm whether you want to train a fresh model" in response[0]
    assert _tracking_model_decision_payload(response[0]) == {
        "actions": ["train_fresh", "other"],
        "candidates": [],
        "frame_indices": [],
        "reason": "no_compatible_saved_model",
        "scope": "single_video",
        "type": "tracking_model_decision",
        "video_name": "video",
    }
    pending = get_pending_action(analysis_data, "tracking_training_required")
    assert pending["requires_user_confirmation"] is True
    assert pending["user_message_count_at_creation"] == 1


def test_pending_model_choice_rejects_same_turn_train_fresh_and_accepts_later_confirmation():
    from langchain_core.messages import HumanMessage

    from core.state_utils import set_pending_action
    from interactive_tools import _pending_model_action_authorized

    analysis_data = {}
    set_pending_action(
        analysis_data,
        "tracking_model_preview",
        {
            "candidates": [{"id": "model-alpha"}],
            "requires_user_confirmation": True,
            "user_message_count_at_creation": 1,
        },
    )

    same_turn_state = {
        "messages": [HumanMessage(content="track the animals")],
    }
    assert not _pending_model_action_authorized(
        analysis_data=analysis_data,
        state=same_turn_state,
        reuse_action="train_fresh",
        model_id=None,
    )

    confirmed_state = {
        "messages": [
            HumanMessage(content="track the animals"),
            HumanMessage(content="train fresh"),
        ],
    }
    assert _pending_model_action_authorized(
        analysis_data=analysis_data,
        state=confirmed_state,
        reuse_action="train_fresh",
        model_id=None,
    )


def test_pending_fresh_training_accepts_affirmative_reply_but_preview_does_not():
    from langchain_core.messages import HumanMessage

    from core.state_utils import clear_pending_action, set_pending_action
    from interactive_tools import _pending_model_action_authorized

    analysis_data = {}
    pending = {
        "requires_user_confirmation": True,
        "user_message_count_at_creation": 1,
    }
    state = {
        "messages": [
            HumanMessage(content="track the animals"),
            HumanMessage(content="yes please"),
        ],
    }
    set_pending_action(analysis_data, "tracking_training_required", pending)

    assert _pending_model_action_authorized(
        analysis_data=analysis_data,
        state=state,
        reuse_action="train_fresh",
        model_id=None,
    )

    clear_pending_action(analysis_data, "tracking_training_required")
    set_pending_action(analysis_data, "tracking_model_preview", pending)
    assert not _pending_model_action_authorized(
        analysis_data=analysis_data,
        state=state,
        reuse_action="train_fresh",
        model_id=None,
    )


def test_pending_model_choice_authorizes_unambiguous_number_or_name_fragment():
    from langchain_core.messages import HumanMessage

    from core.state_utils import set_pending_action
    from interactive_tools import _pending_model_action_authorized

    run_08 = "20260524-run-08-mouse-body-center"
    model_two = "20260522-condition-a-mouse-body-center"
    analysis_data = {}
    set_pending_action(
        analysis_data,
        "tracking_model_preview",
        {
            "candidates": [
                {"id": run_08},
                {"id": model_two},
            ],
            "requires_user_confirmation": True,
            "user_message_count_at_creation": 1,
        },
    )

    numbered = {
        "messages": [
            HumanMessage(content="track the animal"),
            HumanMessage(content="1"),
        ],
    }
    assert _pending_model_action_authorized(
        analysis_data=analysis_data,
        state=numbered,
        reuse_action="use_existing",
        model_id=run_08,
    )
    assert not _pending_model_action_authorized(
        analysis_data=analysis_data,
        state=numbered,
        reuse_action="use_existing",
        model_id=model_two,
    )

    named = {
        "messages": [
            HumanMessage(content="track the animal"),
            HumanMessage(content="use the one with run-08 in the name"),
        ],
    }
    assert _pending_model_action_authorized(
        analysis_data=analysis_data,
        state=named,
        reuse_action="use_existing",
        model_id=run_08,
    )


def test_approved_model_choice_allows_same_retry_but_not_silent_model_change(tmp_path):
    from langchain_core.messages import HumanMessage

    from core.state_utils import get_pending_action, set_pending_action
    from interactive_tools import (
        _pending_model_action_authorized,
        _record_approved_tracking_model_selection,
        _sparse_tracking_group_layout,
        _tracking_request_fingerprint,
    )

    video_path = str(tmp_path / "mouse.mp4")
    tracking_objects = _tracking_objects()
    label_order, _ranges, _groups, _unordered = _sparse_tracking_group_layout(tracking_objects)
    tracking_request = {
        "tracking_objects": tracking_objects,
        "video_path": video_path,
        "tracking_scope": "single_video",
        "target_video_paths": [],
        "selected_video_paths": [video_path],
        "all_videos": False,
        "per_video_object_counts": None,
    }
    analysis_data = {}
    set_pending_action(
        analysis_data,
        "tracking_model_preview",
        {
            "scope": "single_video",
            "video_path": video_path,
            "label_order": label_order,
            "tracking_request": tracking_request,
            "request_fingerprint": _tracking_request_fingerprint(
                video_path=video_path,
                tracking_objects=tracking_objects,
                scope="single_video",
                tracking_request=tracking_request,
            ),
            "candidates": [{"id": "model-alpha"}, {"id": "model-beta"}],
            "requires_user_confirmation": True,
            "user_message_count_at_creation": 1,
        },
    )
    selection_state = {
        "messages": [
            HumanMessage(content="track the mouse"),
            HumanMessage(content="use model-alpha"),
        ]
    }

    assert _pending_model_action_authorized(
        analysis_data=analysis_data,
        state=selection_state,
        reuse_action="use_existing",
        model_id="model-alpha",
    )
    assert (
        _record_approved_tracking_model_selection(
            analysis_data=analysis_data,
            state=selection_state,
            reuse_action="use_existing",
            model_id="model-alpha",
            video_path=video_path,
            tracking_objects=tracking_objects,
            scope="single_video",
            tracking_request=tracking_request,
        )
        is None
    )

    retry_state = {
        "messages": [
            *selection_state["messages"],
            HumanMessage(content="I fixed CUDA, continue please"),
        ]
    }
    assert _pending_model_action_authorized(
        analysis_data=analysis_data,
        state=retry_state,
        reuse_action="use_existing",
        model_id="model-alpha",
    )
    assert not _pending_model_action_authorized(
        analysis_data=analysis_data,
        state=retry_state,
        reuse_action="use_existing",
        model_id="model-beta",
    )
    pending = get_pending_action(analysis_data, "tracking_model_preview")
    assert pending["requires_user_confirmation"] is False
    assert pending["approved_selection"]["model_id"] == "model-alpha"

    changed_request = dict(tracking_request)
    changed_request["selected_video_paths"] = [str(tmp_path / "other.mp4")]
    error = _record_approved_tracking_model_selection(
        analysis_data=analysis_data,
        state=retry_state,
        reuse_action="use_existing",
        model_id="model-alpha",
        video_path=video_path,
        tracking_objects=tracking_objects,
        scope="single_video",
        tracking_request=changed_request,
    )
    assert "tracking request changed" in str(error).lower()


@pytest.mark.parametrize("unsafe_pair", [False, True])
def test_model_reuse_returns_decision_card_even_when_preview_render_fails(tmp_path, monkeypatch, unsafe_pair):
    import interactive_tools
    from core.state_utils import get_pending_action
    from interactive_tools import _TRACKING_MODEL_DECISION_PREFIX, _maybe_prompt_for_tracking_model_reuse

    lease_active = False

    class FailingPreviewDenseTracker:
        def preview_model_card(self, **_kwargs):
            assert lease_active
            return {"success": False, "message": "preview backend unavailable"}

    class FailingPreviewTracker:
        dense_tracker = FailingPreviewDenseTracker()

    detector_path = tmp_path / "detector.pt"
    detector_path.write_bytes(b"model")
    result = {
        "video_path": str(tmp_path / "video.mp4"),
        "video_name": "video.mp4",
        "labels": ["obj_1_body_center", "obj_2_body_center"],
        "dense_tracking": {
            "method": "behaveagent_pose",
            "model_path": str(detector_path),
            "features": 2,
            "tracks": 2,
            "keypoints_per_object": 1,
            "max_objects": 2,
        },
    }
    video_path = tmp_path / "video.mp4"
    video_path.write_bytes(b"not a real video")
    analysis_data = {
        "model_library_dir": str(tmp_path / "models"),
        "long_term_memory_dir": str(tmp_path / "ltm"),
    }
    card = register_tracking_model_bundle(result, _tracking_objects(), analysis_data)
    assert card is not None
    monkeypatch.setattr(interactive_tools, "_model_preview_frame_indices", lambda *_args, **_kwargs: [0, 5])
    real_lease_model_card = interactive_tools.lease_model_card

    @contextmanager
    def tracked_lease(*args, **kwargs):
        nonlocal lease_active
        with real_lease_model_card(*args, **kwargs) as leased_card:
            if unsafe_pair:
                leased_card["groups"][0]["diagnostics"]["unordered_keypoint_groups"] = {
                    "reason": "geometry_discovery",
                    "active": [{"labels": ["ear", "paw"], "local_indices": [0, 1]}],
                }
            lease_active = True
            try:
                yield leased_card
            finally:
                lease_active = False

    monkeypatch.setattr(interactive_tools, "lease_model_card", tracked_lease)

    response = _maybe_prompt_for_tracking_model_reuse(
        state={"analysis_data": analysis_data},
        analysis_data=analysis_data,
        tracking_objects=_tracking_objects(),
        reuse_action="suggest",
        tracker=FailingPreviewTracker(),
        preview_video_path=str(video_path),
        preview_scope="single_video",
    )

    assert response is not None
    text, artifacts = response
    assert artifacts == []
    assert _TRACKING_MODEL_DECISION_PREFIX in text
    assert "preview backend unavailable" in text
    assert "distinct bright color" in text
    assert "Neutral gray boxes are detector extents" in text
    pending = get_pending_action(analysis_data, "tracking_model_preview")
    assert pending["candidates"][0]["id"] == card["id"]
    assert pending["candidates"][0]["preview_path"] == ""
    assert bool(pending["candidates"][0].get("landmark_warning")) == unsafe_pair
    assert ("Train a fresh model" in text.split(_TRACKING_MODEL_DECISION_PREFIX)[0]) == unsafe_pair
    assert pending["requires_user_confirmation"] is True
    assert lease_active is False


def test_tracking_model_library_records_fine_tuned_parent(tmp_path):
    detector_path = tmp_path / "detector.pt"
    detector_path.write_bytes(b"fine-tuned-model")
    result = {
        "video_path": str(tmp_path / "video.mp4"),
        "video_name": "video.mp4",
        "labels": ["obj_1_body_center", "obj_2_body_center"],
        "dense_tracking": {
            "method": "behaveagent_pose",
            "model_path": str(detector_path),
            "features": 2,
            "tracks": 2,
            "keypoints_per_object": 1,
            "max_objects": 2,
        },
    }
    analysis_data = {"model_library_dir": str(tmp_path / "models")}

    card = register_tracking_model_bundle(
        result,
        _tracking_objects(),
        analysis_data,
        scope="single_video",
        training_mode="fine_tune",
        fine_tuned_from="parent-model",
    )

    assert card is not None
    assert card["training_mode"] == "fine_tune"
    assert card["fine_tuned_from"] == "parent-model"
    assert "parent-model" in card["description"]
    assert "trained with" not in card["description"]


def test_tracking_model_library_updates_and_deletes_card(tmp_path):
    detector_path = tmp_path / "detector.pt"
    detector_path.write_bytes(b"model")
    result = {
        "video_path": str(tmp_path / "video.mp4"),
        "video_name": "video.mp4",
        "labels": ["obj_1_body_center", "obj_2_body_center"],
        "dense_tracking": {
            "method": "behaveagent_pose",
            "model_path": str(detector_path),
            "features": 2,
            "tracks": 2,
            "keypoints_per_object": 1,
            "max_objects": 2,
        },
    }
    analysis_data = {"model_library_dir": str(tmp_path / "models")}

    card = register_tracking_model_bundle(result, _tracking_objects(), analysis_data)
    assert card is not None
    bundle_dir = Path(card["bundle_dir"])

    updated = update_model_card(
        card["id"],
        {
            "display_name": "Reusable open-field mouse tracker",
            "description": "Good for top-view mouse centroid tracking.",
            "when_to_use": "Use on similar top-view arena videos.",
            "reuse_notes": "Preview before full inference.",
            "enabled": False,
        },
        analysis_data,
    )
    assert updated is not None
    assert updated["display_name"] == "Reusable open-field mouse tracker"
    assert updated["enabled"] is False

    cards = list_model_cards(analysis_data)
    assert len(cards) == 1
    assert cards[0]["description"] == "Good for top-view mouse centroid tracking."

    updated = update_model_card(card["id"], {"enabled": True}, analysis_data)
    assert updated is not None

    assert delete_model_card(card["id"], analysis_data)
    assert not bundle_dir.exists()
    assert load_registry(analysis_data)["models"] == []
    assert get_model_card(card["id"], analysis_data) is None


def test_registry_fields_win_over_missing_or_mismatched_bundle_cards(tmp_path):
    library_dir = tmp_path / "library"
    bundle_dir = library_dir / "models" / "model-one"
    bundle_dir.mkdir(parents=True)
    registry_card = {
        "id": "model-one",
        "description": "canonical description",
        "enabled": True,
        "bundle_dir": str(bundle_dir),
        "tracking_schema": {"keypoint_names": ["body_center"]},
        "groups": [{"files": {"detector_model": "/canonical/model.pt"}}],
    }
    save_registry(
        {"version": 1, "models": [registry_card]},
        model_library_dir=str(library_dir),
    )
    card_path = bundle_dir / "model_card.json"

    for bundle_payload in (
        {},
        {"id": "different-model", "description": "wrong identity"},
        {
            "id": "model-one",
            "description": "stale description",
            "enabled": False,
            "tracking_schema": {"keypoint_names": ["wrong"]},
            "groups": [{"files": {"detector_model": "/wrong/model.pt"}}],
        },
    ):
        card_path.write_text(json.dumps(bundle_payload), encoding="utf-8")
        loaded = get_model_card("model-one", model_library_dir=str(library_dir))
        assert loaded is not None
        assert loaded["id"] == "model-one"
        assert loaded["description"] == "canonical description"
        assert loaded["enabled"] is True
        assert loaded["tracking_schema"] == {"keypoint_names": ["body_center"]}
        assert loaded["groups"] == [{"files": {"detector_model": "/canonical/model.pt"}}]


def test_ambiguous_model_prefix_is_no_match_for_get_update_and_delete(tmp_path):
    library_dir = tmp_path / "library"
    save_registry(
        {
            "version": 1,
            "models": [
                {"id": "shared-one", "description": "one"},
                {"id": "shared-two", "description": "two"},
            ],
        },
        model_library_dir=str(library_dir),
    )

    assert get_model_card("shared", model_library_dir=str(library_dir)) is None
    assert (
        update_model_card(
            "shared",
            {"description": "must not update either"},
            model_library_dir=str(library_dir),
        )
        is None
    )
    assert delete_model_card("shared", model_library_dir=str(library_dir)) is False
    assert get_model_card("shared-one", model_library_dir=str(library_dir))["description"] == "one"
    assert {card["id"] for card in load_registry(model_library_dir=str(library_dir))["models"]} == {
        "shared-one",
        "shared-two",
    }


def test_model_card_write_failure_leaves_registry_and_bundle_unchanged(
    tmp_path,
    monkeypatch,
):
    library_dir = tmp_path / "library"
    bundle_dir = library_dir / "models" / "model-one"
    bundle_dir.mkdir(parents=True)
    card = {
        "id": "model-one",
        "description": "before",
        "enabled": True,
        "bundle_dir": str(bundle_dir),
    }
    card_path = bundle_dir / "model_card.json"
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    save_registry(
        {"version": 1, "models": [card]},
        model_library_dir=str(library_dir),
    )
    registry_before = (library_dir / "registry.json").read_bytes()
    bundle_before = card_path.read_bytes()
    real_atomic_json_write = tracking_model_library._atomic_json_write

    def fail_bundle_card(path, payload):
        if Path(path).name == "model_card.json":
            raise OSError("simulated bundle-card write failure")
        return real_atomic_json_write(path, payload)

    monkeypatch.setattr(
        tracking_model_library,
        "_atomic_json_write",
        fail_bundle_card,
    )
    with pytest.raises(OSError, match="simulated bundle-card write failure"):
        update_model_card(
            "model-one",
            {"description": "must not commit"},
            model_library_dir=str(library_dir),
        )

    assert (library_dir / "registry.json").read_bytes() == registry_before
    assert card_path.read_bytes() == bundle_before
    assert get_model_card("model-one", model_library_dir=str(library_dir))["description"] == "before"


def test_post_replace_bundle_fsync_failure_restores_previous_card(
    tmp_path,
    monkeypatch,
):
    library_dir = tmp_path / "library"
    bundle_dir = library_dir / "models" / "model-one"
    bundle_dir.mkdir(parents=True)
    card = {
        "id": "model-one",
        "description": "before",
        "bundle_dir": str(bundle_dir),
    }
    card_path = bundle_dir / "model_card.json"
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    save_registry(
        {"version": 1, "models": [card]},
        model_library_dir=str(library_dir),
    )
    registry_before = (library_dir / "registry.json").read_bytes()
    bundle_before = card_path.read_bytes()
    real_fsync_directory = tracking_model_library._fsync_directory
    failed = False

    def fail_first_bundle_directory_fsync(path):
        nonlocal failed
        if Path(path) == bundle_dir and not failed:
            failed = True
            raise OSError("simulated post-replace fsync failure")
        return real_fsync_directory(path)

    monkeypatch.setattr(
        tracking_model_library,
        "_fsync_directory",
        fail_first_bundle_directory_fsync,
    )
    with pytest.raises(OSError, match="simulated post-replace fsync failure"):
        update_model_card(
            "model-one",
            {"description": "must roll back"},
            model_library_dir=str(library_dir),
        )

    assert failed is True
    assert (library_dir / "registry.json").read_bytes() == registry_before
    assert card_path.read_bytes() == bundle_before


def test_registry_commit_failure_rolls_back_updated_bundle_card(
    tmp_path,
    monkeypatch,
):
    library_dir = tmp_path / "library"
    bundle_dir = library_dir / "models" / "model-one"
    bundle_dir.mkdir(parents=True)
    card = {
        "id": "model-one",
        "description": "before",
        "bundle_dir": str(bundle_dir),
    }
    card_path = bundle_dir / "model_card.json"
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    save_registry(
        {"version": 1, "models": [card]},
        model_library_dir=str(library_dir),
    )
    registry_before = (library_dir / "registry.json").read_bytes()
    bundle_before = card_path.read_bytes()
    real_save_registry_path = tracking_model_library._save_registry_path

    def fail_updated_registry(registry, path):
        description = registry["models"][0].get("description")
        if description == "must roll back":
            raise OSError("simulated registry commit failure")
        return real_save_registry_path(registry, path)

    monkeypatch.setattr(
        tracking_model_library,
        "_save_registry_path",
        fail_updated_registry,
    )
    with pytest.raises(OSError, match="simulated registry commit failure"):
        update_model_card(
            "model-one",
            {"description": "must roll back"},
            model_library_dir=str(library_dir),
        )

    assert (library_dir / "registry.json").read_bytes() == registry_before
    assert card_path.read_bytes() == bundle_before
    assert get_model_card("model-one", model_library_dir=str(library_dir))["description"] == "before"


def test_registry_save_is_fsynced_atomic_and_preserves_previous_file_on_replace_failure(
    tmp_path,
    monkeypatch,
):
    library_dir = tmp_path / "library"
    initial = {"version": 1, "models": [{"id": "initial"}]}
    path = save_registry(initial, model_library_dir=str(library_dir))
    initial_bytes = path.read_bytes()

    real_fsync = tracking_model_library.os.fsync
    fsync_calls: list[int] = []

    def record_fsync(descriptor: int) -> None:
        fsync_calls.append(descriptor)
        real_fsync(descriptor)

    monkeypatch.setattr(tracking_model_library.os, "fsync", record_fsync)
    save_registry(
        {"version": 1, "models": [{"id": "replacement"}]},
        model_library_dir=str(library_dir),
    )
    assert len(fsync_calls) >= 2
    assert load_registry(model_library_dir=str(library_dir))["models"][0]["id"] == "replacement"

    def fail_replace(_source, _destination) -> None:
        raise OSError("simulated replace failure")

    before_failure = path.read_bytes()
    monkeypatch.setattr(tracking_model_library.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        save_registry(
            {"version": 1, "models": [{"id": "must-not-publish"}]},
            model_library_dir=str(library_dir),
        )

    assert path.read_bytes() == before_failure
    assert path.read_bytes() != initial_bytes
    assert list(library_dir.glob(f".{path.name}.*.tmp")) == []


@pytest.mark.parametrize(
    "corrupt_text",
    [
        "{not valid JSON",
        json.dumps(["not", "an", "object"]),
        json.dumps({"version": 1, "models": {"not": "a list"}}),
        json.dumps({"version": 1, "models": ["not a card"]}),
    ],
)
def test_corrupt_registry_raises_and_is_never_overwritten_by_registration(
    tmp_path,
    corrupt_text,
):
    library_dir = tmp_path / "library"
    library_dir.mkdir()
    (library_dir / "models").mkdir()
    registry_path = library_dir / "registry.json"
    registry_path.write_text(corrupt_text, encoding="utf-8")
    original_bytes = registry_path.read_bytes()

    with pytest.raises(TrackingModelRegistryCorruptionError, match="left unchanged"):
        load_registry(model_library_dir=str(library_dir))

    detector_path = tmp_path / "detector.pt"
    detector_path.write_bytes(b"model")
    with pytest.raises(TrackingModelRegistryCorruptionError, match="left unchanged"):
        register_tracking_model_bundle(
            {
                "video_path": str(tmp_path / "video.mp4"),
                "video_name": "video.mp4",
                "labels": ["obj_1_body_center", "obj_2_body_center"],
                "dense_tracking": {
                    "method": "behaveagent_pose",
                    "model_path": str(detector_path),
                    "features": 2,
                    "tracks": 2,
                    "keypoints_per_object": 1,
                    "max_objects": 2,
                },
            },
            _tracking_objects(),
            {"model_library_dir": str(library_dir)},
        )

    assert registry_path.read_bytes() == original_bytes
    assert list((library_dir / "models").iterdir()) == []


def test_registry_mutations_share_an_interprocess_lock_and_preserve_both_edits(tmp_path):
    library_dir = tmp_path / "library"
    existing_bundle = library_dir / "models" / "existing"
    existing_bundle.mkdir(parents=True)
    save_registry(
        {
            "version": 1,
            "models": [
                {
                    "id": "existing",
                    "created_at": "2026-01-01T00:00:00",
                    "description": "before",
                    "bundle_dir": str(existing_bundle),
                }
            ],
        },
        model_library_dir=str(library_dir),
    )
    detector_path = tmp_path / "concurrent-detector.pt"
    detector_path.write_bytes(b"model")

    context = multiprocessing.get_context("spawn")
    output = context.Queue()
    register_ready = context.Event()
    update_ready = context.Event()
    lock_path = library_dir / tracking_model_library.REGISTRY_LOCK_FILENAME
    with lock_path.open("a+b") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        register_process = context.Process(
            target=_process_register_model,
            args=(str(library_dir), str(detector_path), register_ready, output),
        )
        update_process = context.Process(
            target=_process_update_model,
            args=(str(library_dir), "existing", update_ready, output),
        )
        register_process.start()
        update_process.start()
        assert register_ready.wait(timeout=10)
        assert update_ready.wait(timeout=10)
        with pytest.raises(queue.Empty):
            output.get(timeout=0.25)
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    register_process.join(timeout=10)
    update_process.join(timeout=10)
    assert register_process.exitcode == 0
    assert update_process.exitcode == 0
    results = dict(output.get(timeout=2) for _ in range(2))
    assert results["register"]
    assert results["update"] == "updated concurrently"

    registry = load_registry(model_library_dir=str(library_dir))
    cards = {card["id"]: card for card in registry["models"]}
    assert len(cards) == 2
    assert cards["existing"]["description"] == "updated concurrently"

    delete_ready = context.Event()
    with lock_path.open("a+b") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        delete_process = context.Process(
            target=_process_delete_model,
            args=(str(library_dir), "existing", delete_ready, output),
        )
        delete_process.start()
        assert delete_ready.wait(timeout=10)
        with pytest.raises(queue.Empty):
            output.get(timeout=0.25)
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    delete_process.join(timeout=10)
    assert delete_process.exitcode == 0
    assert output.get(timeout=2) == ("delete", True)
    assert {card["id"] for card in load_registry(model_library_dir=str(library_dir))["models"]} == {
        results["register"]
    }


def test_bundle_lease_blocks_cross_process_delete_until_checkpoint_use_finishes(
    tmp_path,
):
    library_dir = tmp_path / "library"
    bundle_dir = library_dir / "models" / "leased-model"
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "checkpoint.pt").write_bytes(b"checkpoint")
    save_registry(
        {
            "version": 1,
            "models": [
                {
                    "id": "leased-model",
                    "bundle_dir": str(bundle_dir),
                }
            ],
        },
        model_library_dir=str(library_dir),
    )

    context = multiprocessing.get_context("spawn")
    lease_ready = context.Event()
    release_lease = context.Event()
    lease_output = context.Queue()
    lease_process = context.Process(
        target=_process_hold_model_lease,
        args=(
            str(library_dir),
            "leased-model",
            lease_ready,
            release_lease,
            lease_output,
        ),
    )
    lease_process.start()
    assert lease_ready.wait(timeout=10)

    delete_ready = context.Event()
    delete_output = context.Queue()
    delete_process = context.Process(
        target=_process_delete_model,
        args=(
            str(library_dir),
            "leased-model",
            delete_ready,
            delete_output,
        ),
    )
    delete_process.start()
    assert delete_ready.wait(timeout=10)
    with pytest.raises(queue.Empty):
        delete_output.get(timeout=0.25)
    assert bundle_dir.is_dir()

    release_lease.set()
    lease_process.join(timeout=10)
    delete_process.join(timeout=10)
    assert lease_process.exitcode == 0
    assert delete_process.exitcode == 0
    assert lease_output.get(timeout=2) == ("lease", "leased-model")
    assert delete_output.get(timeout=2) == ("delete", True)
    assert not bundle_dir.exists()


def test_snapshot_is_idempotent_rewrites_artifacts_and_survives_library_delete(
    tmp_path,
):
    library_dir = tmp_path / "library"
    source_card = _seed_snapshot_model(library_dir)
    snapshot_root = tmp_path / "experiment" / "model_inputs"

    first = snapshot_model_card_bundle(
        source_card["id"],
        snapshot_root,
        model_library_dir=str(library_dir),
    )
    second = snapshot_model_card_bundle(
        source_card["id"],
        snapshot_root,
        model_library_dir=str(library_dir),
    )
    assert first == second
    assert first is not None
    first_bundle = Path(first["bundle_dir"])
    first_detector = Path(first["groups"][0]["files"]["detector_model"])
    first_summary = Path(first["groups"][0]["files"]["summary"])
    assert first_bundle.parent == snapshot_root
    assert Path(first["card_path"]) == first_bundle / "model_card.json"
    assert first_detector.parent == first_bundle
    assert first_summary.parent == first_bundle
    assert first_detector.read_bytes() == b"checkpoint"
    assert json.loads(first_summary.read_text(encoding="utf-8")) == {"ok": True}

    updated = update_model_card(
        source_card["id"],
        {"description": "new authoritative metadata"},
        model_library_dir=str(library_dir),
    )
    assert updated is not None
    refreshed = snapshot_model_card_bundle(
        source_card["id"],
        snapshot_root,
        model_library_dir=str(library_dir),
    )
    assert refreshed is not None
    assert refreshed["description"] == "new authoritative metadata"
    assert refreshed["bundle_dir"] != first["bundle_dir"]

    assert delete_model_card(
        source_card["id"],
        model_library_dir=str(library_dir),
    )
    assert first_detector.read_bytes() == b"checkpoint"
    assert Path(refreshed["groups"][0]["files"]["detector_model"]).read_bytes() == b"checkpoint"


def test_concurrent_snapshot_callers_publish_one_generation(tmp_path):
    library_dir = tmp_path / "library"
    source_card = _seed_snapshot_model(library_dir)
    snapshot_root = tmp_path / "experiment" / "model_inputs"
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    output = context.Queue()
    processes = []
    ready_events = []
    for _ in range(2):
        ready = context.Event()
        process = context.Process(
            target=_process_snapshot_model,
            args=(
                str(library_dir),
                source_card["id"],
                str(snapshot_root),
                ready,
                start,
                output,
            ),
        )
        process.start()
        processes.append(process)
        ready_events.append(ready)
    assert all(ready.wait(timeout=10) for ready in ready_events)
    start.set()
    for process in processes:
        process.join(timeout=15)
        assert process.exitcode == 0

    results = [output.get(timeout=2) for _ in processes]
    assert all(kind == "snapshot" for kind, _value in results)
    assert len({value for _kind, value in results}) == 1
    published_dirs = [
        path for path in snapshot_root.iterdir() if path.is_dir() and not path.name.startswith(".")
    ]
    assert len(published_dirs) == 1
    assert list(snapshot_root.glob(".*.tmp")) == []


def test_snapshot_rejects_artifact_escape_symlinks_and_source_destinations(
    tmp_path,
):
    library_dir = tmp_path / "library"
    source_card = _seed_snapshot_model(library_dir)
    bundle_dir = Path(source_card["bundle_dir"])
    nested_destination = bundle_dir / "must-not-create"

    with pytest.raises(TrackingModelSnapshotError, match="destination"):
        snapshot_model_card_bundle(
            source_card["id"],
            nested_destination,
            model_library_dir=str(library_dir),
        )
    assert not nested_destination.exists()

    external_checkpoint = tmp_path / "external.pt"
    external_checkpoint.write_bytes(b"external")
    escaped_card = json.loads(json.dumps(source_card))
    escaped_card["groups"][0]["files"]["detector_model"] = str(external_checkpoint)
    save_registry(
        {"version": 1, "models": [escaped_card]},
        model_library_dir=str(library_dir),
    )
    escaped_destination = tmp_path / "escaped-snapshot"
    with pytest.raises(TrackingModelSnapshotError, match="escapes"):
        snapshot_model_card_bundle(
            source_card["id"],
            escaped_destination,
            model_library_dir=str(library_dir),
        )
    assert not escaped_destination.exists()

    detector_path = Path(source_card["groups"][0]["files"]["detector_model"])
    detector_path.unlink()
    detector_path.symlink_to(external_checkpoint)
    symlink_card = json.loads(json.dumps(source_card))
    save_registry(
        {"version": 1, "models": [symlink_card]},
        model_library_dir=str(library_dir),
    )
    symlink_destination = tmp_path / "symlink-snapshot"
    with pytest.raises(TrackingModelSnapshotError, match=r"escapes|unsafe"):
        snapshot_model_card_bundle(
            source_card["id"],
            symlink_destination,
            model_library_dir=str(library_dir),
        )
    assert not symlink_destination.exists()


def test_snapshot_falls_back_to_copy_when_hardlinks_are_unavailable(
    tmp_path,
    monkeypatch,
):
    library_dir = tmp_path / "library"
    source_card = _seed_snapshot_model(library_dir)
    source_detector = Path(source_card["groups"][0]["files"]["detector_model"])

    def fail_hardlink(_source, _destination):
        raise OSError("hardlinks unavailable")

    monkeypatch.setattr(tracking_model_library.os, "link", fail_hardlink)
    snapshot = snapshot_model_card_bundle(
        source_card["id"],
        tmp_path / "experiment" / "model_inputs",
        model_library_dir=str(library_dir),
    )
    assert snapshot is not None
    snapshot_detector = Path(snapshot["groups"][0]["files"]["detector_model"])
    assert snapshot_detector.read_bytes() == source_detector.read_bytes()
    assert snapshot_detector.stat().st_ino != source_detector.stat().st_ino


def test_delete_registry_commit_failure_leaves_indexed_bundle_untouched(
    tmp_path,
    monkeypatch,
):
    library_dir = tmp_path / "library"
    bundle_dir = library_dir / "models" / "model-one"
    bundle_dir.mkdir(parents=True)
    sentinel = bundle_dir / "checkpoint.pt"
    sentinel.write_bytes(b"checkpoint")
    card = {"id": "model-one", "bundle_dir": str(bundle_dir)}
    save_registry(
        {"version": 1, "models": [card]},
        model_library_dir=str(library_dir),
    )
    real_save_registry_path = tracking_model_library._save_registry_path

    def fail_delete_commit(registry, path):
        if registry.get("models") == []:
            raise OSError("simulated registry commit failure")
        return real_save_registry_path(registry, path)

    monkeypatch.setattr(
        tracking_model_library,
        "_save_registry_path",
        fail_delete_commit,
    )
    with pytest.raises(OSError, match="simulated registry commit failure"):
        delete_model_card("model-one", model_library_dir=str(library_dir))

    assert sentinel.read_bytes() == b"checkpoint"
    assert load_registry(model_library_dir=str(library_dir))["models"] == [card]
    assert list((library_dir / "models").glob(".model-one.deleting-*")) == []


def test_delete_commits_to_tombstone_even_if_background_cleanup_fails(
    tmp_path,
    monkeypatch,
):
    library_dir = tmp_path / "library"
    bundle_dir = library_dir / "models" / "model-one"
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "checkpoint.pt").write_bytes(b"checkpoint")
    save_registry(
        {
            "version": 1,
            "models": [{"id": "model-one", "bundle_dir": str(bundle_dir)}],
        },
        model_library_dir=str(library_dir),
    )

    def fail_cleanup(_path):
        raise OSError("simulated cleanup failure")

    monkeypatch.setattr(tracking_model_library.shutil, "rmtree", fail_cleanup)
    assert delete_model_card("model-one", model_library_dir=str(library_dir)) is True
    assert load_registry(model_library_dir=str(library_dir))["models"] == []
    assert not bundle_dir.exists()
    tombstones = list((library_dir / "models").glob(".model-one.deleting-*"))
    assert len(tombstones) == 1
    assert (tombstones[0] / "checkpoint.pt").read_bytes() == b"checkpoint"


def test_delete_tombstone_failure_leaves_only_an_unindexed_bundle(
    tmp_path,
    monkeypatch,
):
    library_dir = tmp_path / "library"
    bundle_dir = library_dir / "models" / "model-one"
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "checkpoint.pt").write_bytes(b"checkpoint")
    save_registry(
        {
            "version": 1,
            "models": [{"id": "model-one", "bundle_dir": str(bundle_dir)}],
        },
        model_library_dir=str(library_dir),
    )
    real_replace = tracking_model_library.os.replace

    def fail_bundle_rename(source, destination):
        if Path(source) == bundle_dir:
            raise OSError("simulated tombstone rename failure")
        return real_replace(source, destination)

    monkeypatch.setattr(tracking_model_library.os, "replace", fail_bundle_rename)
    assert delete_model_card("model-one", model_library_dir=str(library_dir)) is True
    assert load_registry(model_library_dir=str(library_dir))["models"] == []
    assert (bundle_dir / "checkpoint.pt").read_bytes() == b"checkpoint"


def test_delete_never_removes_a_bundle_outside_the_library_models_root(tmp_path):
    library_dir = tmp_path / "library"
    external_bundle = tmp_path / "external-bundle"
    external_bundle.mkdir()
    sentinel = external_bundle / "keep.txt"
    sentinel.write_text("do not delete", encoding="utf-8")
    save_registry(
        {
            "version": 1,
            "models": [{"id": "unsafe", "bundle_dir": str(external_bundle)}],
        },
        model_library_dir=str(library_dir),
    )

    assert delete_model_card("unsafe", model_library_dir=str(library_dir)) is False
    assert sentinel.read_text(encoding="utf-8") == "do not delete"
    assert external_bundle.is_dir()
    assert load_registry(model_library_dir=str(library_dir))["models"] == [
        {"id": "unsafe", "bundle_dir": str(external_bundle)}
    ]

    symlink_bundle = library_dir / "models" / "external-link"
    symlink_bundle.symlink_to(external_bundle, target_is_directory=True)
    save_registry(
        {
            "version": 1,
            "models": [{"id": "unsafe-link", "bundle_dir": str(symlink_bundle)}],
        },
        model_library_dir=str(library_dir),
    )
    assert delete_model_card("unsafe-link", model_library_dir=str(library_dir)) is False
    assert symlink_bundle.is_symlink()
    assert sentinel.read_text(encoding="utf-8") == "do not delete"


def test_model_candidate_text_is_concise_and_hides_training_metadata(tmp_path):
    detector_path = tmp_path / "detector.pt"
    detector_path.write_bytes(b"model")
    result = {
        "video_path": str(tmp_path / "video.mp4"),
        "video_name": "video.mp4",
        "labels": ["obj_1_body_center", "obj_2_body_center"],
        "dense_tracking": {
            "method": "behaveagent_pose",
            "model_path": str(detector_path),
            "features": 2,
            "tracks": 2,
            "keypoints_per_object": 1,
            "max_objects": 2,
        },
    }
    analysis_data = {"model_library_dir": str(tmp_path / "models")}

    card = register_tracking_model_bundle(result, _tracking_objects(), analysis_data)
    assert card is not None
    candidates = find_compatible_model_cards(_tracking_objects(), analysis_data)
    text = format_model_candidates(candidates)

    assert card["display_name"] in text
    assert card["description"] in text
    assert "Source videos" not in text
    assert "Count flexible" not in text
    assert "trained count" not in text
    assert str(tmp_path) not in text


def test_successful_model_reuse_clears_pending_state_and_keeps_short_memory():
    from core.state_utils import set_pending_action
    from interactive_tools import _remember_successful_tracking_model_reuse

    analysis_data = {"analysis_context": {"tracking_model_previews": [{"id": "old-model"}]}}
    set_pending_action(
        analysis_data,
        "tracking_model_preview",
        {
            "candidates": [{"id": "old-model"}],
        },
    )
    set_pending_action(
        analysis_data,
        "tracking_model_reuse",
        {
            "candidates": [{"id": "old-model"}],
        },
    )
    set_pending_action(
        analysis_data,
        "anchor_review",
        {
            "anchor_review_required": True,
        },
    )

    _remember_successful_tracking_model_reuse(
        analysis_data,
        {
            "id": "model-alpha",
            "display_name": "Reusable mouse body-center tracker",
        },
    )

    assert "tracking_model_preview" not in analysis_data["pending_actions"]
    assert "tracking_model_reuse" not in analysis_data["pending_actions"]
    assert "anchor_review" in analysis_data["pending_actions"]
    assert "tracking_model_previews" not in analysis_data["analysis_context"]
    assert analysis_data["analysis_context"]["tracking_model_reuse_memory"] == (
        "Reusable tracking model used in this chat: `Reusable mouse body-center tracker` "
        "(`model-alpha`). If the user asks to analyze or track more videos, ask whether "
        "to use this model again or check other saved models."
    )


def test_tracking_scope_infers_this_video_as_single_video():
    from interactive_tools import _infer_tracking_scope_from_user_text

    assert (
        _infer_tracking_scope_from_user_text("track body center for this mouse in this video")
        == "single_video"
    )
    assert (
        _infer_tracking_scope_from_user_text("please use the same model for all videos")
        == "experiment_shared"
    )


def test_graph_collapses_exact_repeated_response_text():
    from graph import _collapse_exact_repeated_text

    block = (
        "Which tracking scope should I use: single_video or experiment_shared?\n\n"
        "If this is just this one video, say single_video."
    )
    assert _collapse_exact_repeated_text(f"{block}\n\n{block}") == block


def test_pending_model_preview_uses_canonical_pending_actions(tmp_path):
    from core.state_utils import set_pending_action
    from interactive_tools import (
        _pending_tracking_model_preview_ids,
        _tracking_request_fingerprint,
    )

    video_path = str(tmp_path / "video.mp4")
    tracking_objects = _tracking_objects()
    analysis_data = {}
    set_pending_action(
        analysis_data,
        "tracking_model_preview",
        {
            "scope": "single_video",
            "video_path": video_path,
            "label_order": ["obj_1_body_center", "obj_2_body_center"],
            "request_fingerprint": _tracking_request_fingerprint(
                video_path=video_path,
                tracking_objects=tracking_objects,
                scope="single_video",
            ),
            "candidates": [{"id": "model-a"}],
        },
    )
    ids = _pending_tracking_model_preview_ids(
        analysis_data,
        video_path=video_path,
        tracking_objects=tracking_objects,
        scope="single_video",
    )
    assert ids == ["model-a"]


def test_pending_model_preview_is_bound_to_exact_video_and_request(tmp_path):
    from core.state_utils import set_pending_action
    from interactive_tools import (
        _pending_tracking_model_preview_ids,
        _tracking_request_fingerprint,
    )

    first_video = str(tmp_path / "first" / "video.mp4")
    same_basename_other_path = str(tmp_path / "second" / "video.mp4")
    tracking_objects = _tracking_objects()
    analysis_data = {}
    set_pending_action(
        analysis_data,
        "tracking_model_preview",
        {
            "scope": "single_video",
            "label_order": ["obj_1_body_center", "obj_2_body_center"],
            "request_fingerprint": _tracking_request_fingerprint(
                video_path=first_video,
                tracking_objects=tracking_objects,
                scope="single_video",
            ),
            "candidates": [{"id": "model-a"}],
        },
    )

    assert (
        _pending_tracking_model_preview_ids(
            analysis_data,
            video_path=same_basename_other_path,
            tracking_objects=tracking_objects,
            scope="single_video",
        )
        == []
    )
    assert (
        _pending_tracking_model_preview_ids(
            analysis_data,
            video_path=first_video,
            tracking_objects=tracking_objects,
            scope="experiment_shared",
        )
        == []
    )


def test_fine_tune_context_attaches_group_detector_checkpoint(tmp_path):
    from interactive_tools import (
        _apply_finetune_warm_start_to_phase,
        _set_tracking_fine_tune_context,
    )

    detector_a = tmp_path / "detector_a.pt"
    detector_b = tmp_path / "detector_b.pt"
    detector_a.write_bytes(b"a")
    detector_b.write_bytes(b"b")
    model_card = {
        "id": "parent-model",
        "display_name": "Parent model",
        "groups": [
            {"files": {"detector_model": str(detector_a)}},
            {"files": {"detector_model": str(detector_b)}},
        ],
    }
    analysis_data = {}
    _set_tracking_fine_tune_context(analysis_data, model_card)
    phase = {}

    _apply_finetune_warm_start_to_phase(phase, analysis_data, group_index=1)

    assert phase["fine_tune_from_model_id"] == "parent-model"
    assert phase["behaveagent_warm_start_model_path"] == str(detector_b)
    assert phase["behaveagent_warm_start_model_paths_by_group"] == [str(detector_a), str(detector_b)]


# Copied libraries
# A copied model library (e.g. a forked learning lineage) reuses its own bundles.


def _seed(library_dir: Path, model_id: str = "fork-model") -> dict:
    bundle = library_dir / "models" / model_id
    bundle.mkdir(parents=True)
    (bundle / "detector.pt").write_bytes(b"checkpoint")
    card = {
        "id": model_id,
        "enabled": True,
        "bundle_dir": str(bundle),
        "groups": [{"files": {"detector_model": str(bundle / "detector.pt")}}],
    }
    (bundle / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    save_registry({"version": 1, "models": [card]}, model_library_dir=str(library_dir))
    return card


def test_copied_library_cards_point_at_their_own_bundles(tmp_path):
    parent = tmp_path / "E1" / "library" / "models"
    _seed(parent)
    child = tmp_path / "E2" / "library" / "models"
    shutil.copytree(parent, child)
    shutil.rmtree(parent)  # the copy must not depend on the parent

    cards = list_model_cards(model_library_dir=str(child))
    assert len(cards) == 1
    bundle = Path(cards[0]["bundle_dir"])
    assert bundle == (child / "models" / "fork-model").resolve()
    assert Path(cards[0]["groups"][0]["files"]["detector_model"]).parent == bundle
    assert cards[0]["relocated_from_bundle_dir"].startswith(str(tmp_path / "E1"))

    snap = snapshot_model_card_bundle(
        "fork-model", tmp_path / "E2" / "run" / "model_inputs", model_library_dir=str(child)
    )
    assert snap is not None
    assert Path(snap["groups"][0]["files"]["detector_model"]).read_bytes() == b"checkpoint"


def test_cards_inside_their_library_are_unchanged(tmp_path):
    library = tmp_path / "library" / "models"
    card = _seed(library)
    loaded = load_registry(model_library_dir=str(library))["models"][0]
    assert loaded["bundle_dir"] == card["bundle_dir"]
    assert "relocated_from_bundle_dir" not in loaded


# Model choice


def _pending_preview(created_count: int = 1) -> dict:
    analysis_data = {}
    set_pending_action(
        analysis_data,
        "tracking_model_preview",
        {
            "candidates": [{"id": "model-alpha"}],
            "requires_user_confirmation": True,
            "user_message_count_at_creation": created_count,
        },
    )
    return analysis_data


def test_same_turn_preview_forces_graph_to_wait():
    message = _pending_tracking_model_decision_message(
        _pending_preview(),
        [HumanMessage(content="track the animals")],
    )

    assert message is not None
    assert "paused before grounding or training" in message


def test_later_user_turn_releases_graph_boundary_for_choice_processing():
    message = _pending_tracking_model_decision_message(
        _pending_preview(),
        [
            HumanMessage(content="track the animals"),
            HumanMessage(content="use the previewed model"),
        ],
    )

    assert message is None


def test_explicit_automatic_analysis_and_discovery_bypass_manual_boundary():
    automatic = _pending_tracking_model_decision_message(
        _pending_preview(),
        [HumanMessage(content="analyze automatically and choose for me")],
    )
    discovery_data = _pending_preview()
    discovery_data["discovery"] = {"active": True}
    discovery = _pending_tracking_model_decision_message(
        discovery_data,
        [HumanMessage(content="start discovery")],
    )

    assert automatic is None
    assert discovery is None


def test_autonomous_analysis_without_user_input_bypasses_manual_boundary():
    message = _pending_tracking_model_decision_message(
        _pending_preview(),
        [
            HumanMessage(
                content=(
                    "Run extensive autonomous analysis without my input, "
                    "compare groups, plot, and give scientific conclusions."
                )
            )
        ],
    )

    assert message is None
