"""Point requests, masks and quality checks."""

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from tools.interactive.overlay_style import MASK_QA_LAYOUT, mask_qa_panel
from tools.interactive.pointing_presentation import (
    _pointing_qa_plan,
    _pointing_tool_details_payload,
    _pointing_visual_qa_prompt,
)
from tools.interactive.pointing_tool import (
    POINT_QA_PALETTE_RGB,
    PointingTool,
    _component_mask_containing_points,
    _draw_mask_overlay,
    _draw_points_overlay,
    _normalize_target_list,
    _normalize_target_specs,
    _point_overlay_slots,
    _sam_mask_candidates,
    _score_mask_candidate,
    _segmentation_points_for_overlay,
    _segmentation_result_from_candidate,
    _selected_sam_candidate_metadata,
    _validated_segmentation_specs,
    merge_pointing_summary_store,
    summarize_pointing_result_for_state,
)
from tools.interactive.video_segment_tool import VideoSegmenter


@pytest.mark.parametrize("placement", ["target", "absent", "wrong_target"])
def test_mask_qa_panel_preserves_source_and_mask_geometry(placement):
    source = np.full((80, 100, 3), (20, 50, 170), dtype=np.uint8)
    original = source.copy()
    mask = np.zeros((80, 100), dtype=np.uint8)
    if placement == "target":
        mask[30:45, 70:85] = 1
    elif placement == "wrong_target":
        mask[30:45, 10:25] = 1
    saved_mask = mask.copy()
    overlay = _draw_mask_overlay(source, mask)
    panel = mask_qa_panel(source, mask, overlay)
    assert panel.shape == (116, 324, 3)
    np.testing.assert_array_equal(panel[36:, :100], source)
    np.testing.assert_array_equal(panel[36:, 112:212, 0], mask * 255)
    np.testing.assert_array_equal(panel[36:, 224:], overlay)
    np.testing.assert_array_equal(source, original)
    np.testing.assert_array_equal(mask, saved_mask)
    if placement == "absent":
        np.testing.assert_array_equal(overlay, source)


def test_panel_qa_plan_has_one_candidate_and_one_verdict():
    plan = _pointing_qa_plan(
        {
            "segmentations": [
                {"segmentation_overlay": "/tmp/panel.png", "segmentation_overlay_layout": MASK_QA_LAYOUT}
            ]
        },
        point_labels=[],
        segmentation_labels=["object"],
    )
    assert plan["image_paths"] == ["/tmp/panel.png"]
    assert "source/mask/overlay QA panel" in plan["image_roles"][0]
    assert "ONE verdict for the entire image" in plan["custom_prompt"]


class _FakePointGrounder:
    def __init__(self, frame_points):
        self.frame_points = frame_points
        self.feature_tuples = None

    def _ground_standard_frames(self, frames, feature_tuples):
        self.feature_tuples = feature_tuples
        return [self.frame_points]


def test_segmentation_qa_prompt_uses_semantic_not_pixel_perfect_standard():
    prompt = _pointing_visual_qa_prompt(
        qa_kind="masks",
        point_labels=[],
        segmentation_labels=["mouse torso"],
    )

    assert "semantic scope" in prompt
    assert "Minor contour roughness" in prompt
    assert "do not require pixel-perfect boundaries" in prompt
    assert "correct target with a material but non-blocking limitation is PARTIAL" in prompt
    assert "tightly covers" not in prompt


def test_point_qa_prompt_maps_compact_ids_and_grades_material_impact():
    prompt = _pointing_visual_qa_prompt(
        qa_kind="points",
        point_labels=[
            "extreme top-left corner of the accessible arena floor",
            "mouse nose tip",
        ],
        segmentation_labels=[],
    )

    assert "P1 = extreme top-left corner of the accessible arena floor" in prompt
    assert "P2 = mouse nose tip" in prompt
    assert "do not require pixel-perfect placement" in prompt
    assert "PASS harmless localization imprecision" in prompt
    assert "outermost visible rim" in prompt


class _FakeBatchPointGrounder:
    def __init__(self, points_by_frame):
        self.points_by_frame = points_by_frame
        self.calls = 0
        self.frame_count = None
        self.feature_tuples = None

    def _ground_standard_frames(self, frames, feature_tuples):
        self.calls += 1
        self.frame_count = len(frames)
        self.feature_tuples = feature_tuples
        return self.points_by_frame


def test_pointing_normalizes_explicit_multi_object_targets():
    assert _normalize_target_list("the red house and the white ball") == [
        "the red house",
        "the white ball",
    ]
    assert _normalize_target_list(["the red house", "the white ball"], "the red house") == [
        "the red house",
        "the white ball",
    ]
    assert _normalize_target_list("black and white ball") == ["black and white ball"]
    assert _normalize_target_specs(
        {
            "name": "left_object",
            "description": "small white square fixture with dark side tabs",
        }
    ) == [
        {
            "name": "left_object",
            "description": "small white square fixture with dark side tabs",
        }
    ]


def test_generic_spatial_object_target_is_made_stable_without_inventing_traits():
    specs = _normalize_target_specs("left object")

    assert specs[0]["name"] == "left_object"
    assert specs[0]["description"].startswith("left object; the complete physical target")
    assert "visible color, shape, texture" in specs[0]["description"]


def test_segmentation_role_requires_same_id_literal_visual_description():
    with pytest.raises(RuntimeError, match="experimental role"):
        _validated_segmentation_specs(
            [{"name": "novel", "description": "novel"}],
            [],
        )

    validated = _validated_segmentation_specs(
        [{"name": "novel", "description": "novel"}],
        [
            {
                "name": "novel",
                "description": "right yellow round object inside the chamber",
            }
        ],
    )
    assert validated == [
        {
            "name": "novel",
            "description": "right yellow round object inside the chamber",
        }
    ]


def test_pointing_matches_requested_target_to_grounder_canonical_label():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    grounder = _FakePointGrounder([("top_left_outer_corner_of_arena_box", [20.0, 30.0])])
    tool = PointingTool()
    tool._grounder = grounder

    points, returned_points = tool._ground_points(
        image,
        ["top-left outer corner of the arena box"],
    )

    assert grounder.feature_tuples == [
        ("top_left_outer_corner_of_arena_box", "top-left outer corner of the arena box")
    ]
    assert points[0]["missing"] is False
    assert points[0]["label"] == "top_left_outer_corner_of_arena_box"
    assert points[0]["description"] == "top-left outer corner of the arena box"
    assert points[0]["requested_target"] == "top_left_outer_corner_of_arena_box"
    assert points[0]["requested_description"] == "top-left outer corner of the arena box"
    assert points[0]["returned_label"] == "top_left_outer_corner_of_arena_box"
    assert points[0]["label_match"]["method"] == "exact"
    assert returned_points[0]["matched_requested_label"] == "top_left_outer_corner_of_arena_box"


def test_pointing_keeps_stable_id_separate_from_visual_description():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    grounder = _FakePointGrounder([("left_object", [20.0, 30.0])])
    tool = PointingTool()
    tool._grounder = grounder

    points, _ = tool._ground_points(
        image,
        [
            {
                "name": "left_object",
                "description": "small white square fixture with dark side tabs",
            }
        ],
    )

    assert grounder.feature_tuples == [("left_object", "small white square fixture with dark side tabs")]
    assert points[0]["label"] == "left_object"
    assert points[0]["description"] == "small white square fixture with dark side tabs"
    assert points[0]["requested_target"] == "left_object"


def test_pointing_keeps_ambiguous_returned_label_unmatched():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    grounder = _FakePointGrounder([("object", [20.0, 30.0])])
    tool = PointingTool()
    tool._grounder = grounder

    points, returned_points = tool._ground_points(
        image,
        ["left object", "right object"],
    )

    assert [point["missing"] for point in points] == [True, True]
    assert [point["label"] for point in points] == ["left_object", "right_object"]
    assert returned_points[0]["label"] == "object"
    assert "matched_requested_label" not in returned_points[0]


def test_pointing_batches_same_targets_across_video_frames(monkeypatch, tmp_path):
    grounder = _FakeBatchPointGrounder(
        [
            [
                ("mouse_nose", [10.0, 20.0]),
                ("mouse_body_center", [30.0, 40.0]),
            ],
            [
                ("mouse_nose", [110.0, 120.0]),
                ("mouse_body_center", [130.0, 140.0]),
            ],
        ]
    )
    tool = PointingTool()
    tool._grounder = grounder

    def fake_load_frame(media_path, frame_index=0):
        return np.zeros((200, 300, 3), dtype=np.uint8), {
            "source_type": "video_frame",
            "source_path": str(tmp_path / "mouse.mp4"),
            "frame_index": int(frame_index),
            "derived_frame_path": None,
        }

    monkeypatch.setattr(
        tool, "_resolve_media_path", lambda image_path, analysis_data: str(tmp_path / "mouse.mp4")
    )
    monkeypatch.setattr(tool, "_load_image_or_frame", fake_load_frame)
    monkeypatch.setattr(
        tool,
        "_prepare_output_dir",
        lambda analysis_data, source_path: tmp_path / "pointing" / Path(source_path).stem,
    )

    result = tool.run(
        analysis_data={"experiment_root": str(tmp_path)},
        image_path="mouse.mp4",
        targets=["mouse nose", "mouse body center"],
        frame_indices=[0, 153],
    )

    assert grounder.calls == 1
    assert grounder.frame_count == 2
    assert grounder.feature_tuples == [
        ("mouse_nose", "mouse nose"),
        ("mouse_body_center", "mouse body center"),
    ]
    assert result["batch"] is True
    assert result["metadata"]["request"]["frame_indices"] == [0, 153]
    assert result["metadata"]["frames"][1]["targets"][0]["x_px"] == 110.0

    points_path = Path(result["points_path"])
    assert points_path.exists()
    points_payload = json.loads(points_path.read_text())
    assert points_payload["points_by_frame"]["0"]["mouse_nose"]["x_px"] == 10.0
    assert points_payload["points_by_frame"]["153"]["mouse_body_center"]["y_px"] == 140.0


def test_pointing_tool_wrapper_stores_batch_without_overwriting_single_frame_points(monkeypatch, tmp_path):
    import interactive_tools as interactive_tools_module

    points_path = tmp_path / "batch_points.json"
    metadata_path = tmp_path / "batch_metadata.json"
    overlay_path = tmp_path / "batch_overlay.png"
    points_path.write_text("{}", encoding="utf-8")
    metadata_path.write_text("{}", encoding="utf-8")
    overlay_path.write_bytes(b"overlay")
    captured = {}

    class _FakePointingTool:
        def __init__(self, **kwargs):
            captured["init"] = kwargs

        def run(
            self,
            *,
            analysis_data,
            image_path,
            targets=None,
            segmentation_target=None,
            segmentation_targets=None,
            frame_index=0,
            frame_indices=None,
        ):
            captured["frame_indices"] = frame_indices
            return {
                "batch": True,
                "media_path": str(tmp_path / "mouse.mp4"),
                "points_path": str(points_path),
                "metadata_path": str(metadata_path),
                "artifacts": [str(points_path), str(metadata_path), str(overlay_path)],
                "metadata": {
                    "batch": True,
                    "batch_id": "sampled_mouse_keypoints",
                    "request": {
                        "image_path": image_path,
                        "resolved_media_path": str(tmp_path / "mouse.mp4"),
                        "frame_indices": [0, 153],
                        "targets": list(targets or []),
                        "segmentation_target": segmentation_target,
                        "segmentation_targets": list(segmentation_targets or []),
                    },
                    "media": {
                        "source_type": "video_frame",
                        "source_path": str(tmp_path / "mouse.mp4"),
                        "frame_indices": [0, 153],
                    },
                    "grounding_backend": "seedvl",
                    "frames": [
                        {"frame_index": 0, "targets": [{"label": "mouse_nose", "missing": False}]},
                        {"frame_index": 153, "targets": [{"label": "mouse_nose", "missing": False}]},
                    ],
                    "artifacts": {
                        "points_json": str(points_path),
                        "points_overlay": str(overlay_path),
                    },
                },
            }

    monkeypatch.setattr(interactive_tools_module, "PointingTool", _FakePointingTool)
    state = {
        "analysis_data": {
            "grounding_backend": "seedvl",
            "analysis_context": {
                "pointing_points": {
                    "mouse_nose": {
                        "label": "mouse_nose",
                        "x_px": 1.0,
                        "y_px": 2.0,
                    }
                }
            },
        }
    }

    command = interactive_tools_module.pointing_tool.func(
        state=state,
        tool_call_id="point-call",
        image_path="mouse.mp4",
        targets=["mouse nose"],
        frame_indices=[0, 153],
    )

    analysis_context = command.update["analysis_data"]["analysis_context"]
    batch = analysis_context["pointing_frame_points"]["sampled_mouse_keypoints"]
    assert captured["frame_indices"] == [0, 153]
    assert analysis_context["pointing_points"]["mouse_nose"]["x_px"] == 1.0
    assert batch["coordinates_path"] == str(points_path)
    assert batch["frame_indices"] == [0, 153]
    assert batch["point_count"] == 2
    qa_gate = analysis_context["pointing_visual_qa"]
    assert qa_gate["kind"] == "points"
    assert qa_gate["analysis_goal"] == "qa_pointing_landmarks"
    assert qa_gate["image_paths"] == [str(overlay_path)]
    assert command.update["messages"][0].name == "pointing_tool"
    assert "Points: 2 total" in command.update["messages"][0].content
    assert 'analysis_goal="qa_pointing_landmarks"' in command.update["messages"][0].content
    assert '"x_px"' not in command.update["messages"][0].content


def test_pointing_tool_wrapper_stores_mask_only_qa_for_segmentation(monkeypatch, tmp_path):
    import interactive_tools as interactive_tools_module

    points_overlay = tmp_path / "points.png"
    prompt_overlay = tmp_path / "segmentation_prompts.png"
    combined_mask_overlay = tmp_path / "masks.png"
    left_mask_overlay = tmp_path / "left_mask.png"
    right_mask_overlay = tmp_path / "right_mask.png"
    for path in (
        points_overlay,
        prompt_overlay,
        combined_mask_overlay,
        left_mask_overlay,
        right_mask_overlay,
    ):
        path.write_bytes(b"overlay")

    class _FakePointingTool:
        def __init__(self, **_kwargs):
            pass

        def run(self, **_kwargs):
            segmentations = [
                {
                    "target": "left object",
                    "label": "left_object",
                    "area_px": 40,
                    "artifacts": {
                        "segmentation_overlay": str(left_mask_overlay),
                    },
                },
                {
                    "target": "right object",
                    "label": "right_object",
                    "area_px": 45,
                    "artifacts": {
                        "segmentation_overlay": str(right_mask_overlay),
                    },
                },
            ]
            return {
                "media_path": str(tmp_path / "frame.png"),
                "metadata_path": str(tmp_path / "metadata.json"),
                "artifacts": [],
                "metadata": {
                    "media": {
                        "source_type": "image",
                        "source_path": str(tmp_path / "frame.png"),
                        "frame_index": 0,
                    },
                    "grounding_backend": "seedvl",
                    "targets": [
                        {
                            "label": "left_object",
                            "requested_target": "left object",
                            "x_px": 20.0,
                            "y_px": 30.0,
                            "x_norm_999": 200.0,
                            "y_norm_999": 300.0,
                            "missing": False,
                        },
                        {
                            "label": "right_object",
                            "requested_target": "right object",
                            "x_px": 70.0,
                            "y_px": 30.0,
                            "x_norm_999": 700.0,
                            "y_norm_999": 300.0,
                            "missing": False,
                        },
                    ],
                    "returned_points": [],
                    "segmentations": segmentations,
                    "segmentation": segmentations[0],
                    "artifacts": {
                        "points_overlay": str(points_overlay),
                        "segmentation_prompt_overlay": str(prompt_overlay),
                        "segmentation_overlay": str(combined_mask_overlay),
                        "segmentations": [
                            {"segmentation_overlay": str(left_mask_overlay)},
                            {"segmentation_overlay": str(right_mask_overlay)},
                        ],
                    },
                },
            }

    monkeypatch.setattr(interactive_tools_module, "PointingTool", _FakePointingTool)
    state = {"analysis_data": {"analysis_context": {}}}

    command = interactive_tools_module.pointing_tool.func(
        state=state,
        tool_call_id="mask-call",
        image_path="frame.png",
        targets=["left object", "right object"],
        segmentation_targets=["left object", "right object"],
    )

    qa_gate = command.update["analysis_data"]["analysis_context"]["pointing_visual_qa"]
    assert qa_gate["kind"] == "masks"
    assert qa_gate["analysis_goal"] == "qa_segmentation_masks"
    assert qa_gate["targets"] == []
    assert qa_gate["segmentation_targets"] == ["left object", "right object"]
    assert qa_gate["image_paths"] == [
        str(left_mask_overlay),
        str(right_mask_overlay),
    ]
    assert qa_gate["image_roles"] == [
        (
            "single-mask overlay for `left object` only; other targets must remain "
            "uncolored; file `left_mask.png`"
        ),
        (
            "single-mask overlay for `right object` only; other targets must remain "
            "uncolored; file `right_mask.png`"
        ),
    ]
    assert str(points_overlay) not in qa_gate["image_paths"]
    assert str(prompt_overlay) not in qa_gate["image_paths"]
    assert 'analysis_goal="qa_segmentation_masks"' in command.update["messages"][0].content
    assert "raw HDF5 files" in command.update["messages"][0].content


def test_pointing_state_summary_skips_matched_returned_point_duplicates():
    result = {
        "metadata": {
            "media": {"frame_index": 0},
            "media_path": "/tmp/frame.png",
            "metadata_path": "/tmp/frame_metadata.json",
            "targets": [
                {
                    "label": "top_left_outer_corner_of_arena_box",
                    "description": "top-left outer corner of the arena box",
                    "x_px": 20.0,
                    "y_px": 30.0,
                    "missing": False,
                    "source": "requested_target",
                    "requested_target": "top-left outer corner of the arena box",
                    "returned_label": "top_left_outer_corner_of_arena_box",
                    "label_match": {"method": "exact", "score": 1.0},
                }
            ],
            "returned_points": [
                {
                    "label": "top_left_outer_corner_of_arena_box",
                    "description": "top_left_outer_corner_of_arena_box",
                    "x_px": 20.0,
                    "y_px": 30.0,
                    "missing": False,
                    "source": "returned",
                    "matched_requested_label": "top_left_outer_corner_of_arena_box",
                }
            ],
        }
    }

    summary = summarize_pointing_result_for_state(result)
    store = merge_pointing_summary_store(None, summary)

    assert [point["label"] for point in summary["points"]] == ["top_left_outer_corner_of_arena_box"]
    assert sorted(store["pointing_points"]) == ["top_left_outer_corner_of_arena_box"]


def test_pointing_preserves_unmatched_returned_points_in_state():
    summary = {
        "media_path": "/tmp/frame.png",
        "metadata_path": "/tmp/frame_metadata.json",
        "media": {"frame_index": 0},
        "points": [
            {
                "label": "requested_landmark",
                "description": "requested landmark",
                "x_px": float("nan"),
                "y_px": float("nan"),
                "missing": True,
                "source": "requested_target",
            },
            {
                "label": "returned_landmark",
                "description": "returned landmark",
                "x_px": 12.0,
                "y_px": 34.0,
                "x_norm_999": 18.8,
                "y_norm_999": 66.4,
                "missing": False,
                "source": "returned",
            },
        ],
        "segmentations": [],
    }

    store = merge_pointing_summary_store(None, summary)

    assert store["pointing_points"]["requested_landmark"]["missing"] is True
    assert store["pointing_points"]["returned_landmark"]["missing"] is False
    assert store["pointing_points"]["returned_landmark"]["x_px"] == 12.0
    assert store["pointing_points"]["returned_landmark"]["source"] == "returned"
    assert "points_by_label" not in store
    assert "by_label" not in store


def test_pointing_merge_preserves_previous_canonical_points_after_compaction():
    existing_store = {
        "pointing_results": {
            "metadata_path": "/tmp/old_metadata.json",
            "point_count": 1,
            "history_stored_in_metadata_files": True,
        },
        "pointing_points": {
            "old_landmark": {
                "label": "old_landmark",
                "x_px": 10.0,
                "y_px": 20.0,
                "missing": False,
            }
        },
    }
    summary = {
        "media_path": "/tmp/frame.png",
        "metadata_path": "/tmp/new_metadata.json",
        "media": {"frame_index": 0},
        "points": [
            {
                "label": "new_landmark",
                "x_px": 30.0,
                "y_px": 40.0,
                "missing": False,
            }
        ],
        "segmentations": [],
    }

    store = merge_pointing_summary_store(existing_store, summary)

    assert set(store["pointing_points"]) == {"old_landmark", "new_landmark"}
    assert store["pointing_points"]["old_landmark"]["x_px"] == 10.0
    assert store["pointing_points"]["new_landmark"]["x_px"] == 30.0
    assert store["pointing_results"]["point_count"] == 2


def test_pointing_merge_supersedes_stale_same_frame_corner_correction():
    existing_store = {
        "pointing_points": {
            "bottom_left_outer_corner_of_open_field_arena": {
                "label": "bottom_left_outer_corner_of_open_field_arena",
                "x_px": 45.0,
                "y_px": 712.0,
                "missing": False,
                "media_path": "/tmp/open_field.mp4",
                "frame_index": 10,
                "metadata_path": "/tmp/old_metadata.json",
            },
            "top_left_outer_corner_of_open_field_arena": {
                "label": "top_left_outer_corner_of_open_field_arena",
                "x_px": 50.0,
                "y_px": 22.0,
                "missing": False,
                "media_path": "/tmp/open_field.mp4",
                "frame_index": 10,
            },
        },
    }
    summary = {
        "media_path": "/tmp/open_field.mp4",
        "metadata_path": "/tmp/new_metadata.json",
        "media": {"frame_index": 10},
        "points": [
            {
                "label": "exact_bottom_left_outer_corner_where_left_outer_wall_meets_bottom_outer_wall_of_open_field_arena",
                "x_px": 62.0,
                "y_px": 748.0,
                "missing": False,
            }
        ],
        "segmentations": [],
    }

    store = merge_pointing_summary_store(existing_store, summary)

    assert "bottom_left_outer_corner_of_open_field_arena" not in store["pointing_points"]
    assert "top_left_outer_corner_of_open_field_arena" in store["pointing_points"]
    assert (
        "exact_bottom_left_outer_corner_where_left_outer_wall_meets_bottom_outer_wall_of_open_field_arena"
        in store["pointing_points"]
    )
    superseded = store["pointing_points_superseded"]["bottom_left_outer_corner_of_open_field_arena"]
    assert superseded["superseded_by"] == (
        "exact_bottom_left_outer_corner_where_left_outer_wall_meets_bottom_outer_wall_of_open_field_arena"
    )
    assert superseded["superseded_by_metadata_path"] == "/tmp/new_metadata.json"
    assert store["pointing_results"]["superseded_point_count"] == 1


def test_pointing_merge_explicitly_supersedes_requested_labels():
    existing_store = {
        "pointing_points": {
            "old_label": {
                "label": "old_label",
                "x_px": 10.0,
                "y_px": 20.0,
                "missing": False,
            }
        },
    }
    summary = {
        "media_path": "/tmp/frame.png",
        "metadata_path": "/tmp/new_metadata.json",
        "media": {"frame_index": 0},
        "supersedes_labels": ["old_label"],
        "points": [
            {
                "label": "new_label",
                "x_px": 30.0,
                "y_px": 40.0,
                "missing": False,
            }
        ],
        "segmentations": [],
    }

    store = merge_pointing_summary_store(existing_store, summary)

    assert set(store["pointing_points"]) == {"new_label"}
    assert store["pointing_points_superseded"]["old_label"]["superseded_by"] == "new_label"


def test_segmentation_seed_prompt_is_object_agnostic():
    segmenter = VideoSegmenter.__new__(VideoSegmenter)
    prompt = segmenter._seed_vl_build_prompt("the red shelter", expected_count=1, seeds_per_object=2)
    lowered = prompt.lower()

    assert re.search(r"\b(tail|ears?|paws?)\b", lowered) is None
    assert "visible surface" in lowered


def test_segmentation_groups_multiple_positive_points_for_one_target():
    points = [[1092, 335], [1202, 310]]

    groups = VideoSegmenter._coerce_seed_point_groups(points)

    assert groups == [[[1092, 335], [1202, 310]]]


def test_segmentation_preserves_explicit_seed_groups():
    groups = VideoSegmenter._coerce_seed_point_groups(
        None,
        seed_pos_groups=[[[10, 20], [30, 40]], [[50, 60]]],
    )

    assert groups == [[[10, 20], [30, 40]], [[50, 60]]]


def test_pointing_mask_selection_keeps_component_with_positive_prompt():
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[2:8, 2:8] = 1
    mask[10:18, 20:28] = 1

    cleaned = _component_mask_containing_points(mask, [[4, 4]])

    assert cleaned[4, 4] == 1
    assert cleaned[12, 22] == 0


def test_pointing_mask_scoring_prefers_prompt_consistent_candidate():
    wrong = np.zeros((30, 30), dtype=np.uint8)
    wrong[20:28, 20:28] = 1
    right = np.zeros((30, 30), dtype=np.uint8)
    right[4:12, 4:12] = 1

    wrong_score, wrong_stats, _ = _score_mask_candidate(wrong, 0.99, [[7, 7]], [[24, 24]])
    right_score, right_stats, _ = _score_mask_candidate(right, 0.80, [[7, 7]], [[24, 24]])

    assert right_score > wrong_score
    assert right_stats["positive_hit_fraction"] == 1.0
    assert wrong_stats["positive_hit_fraction"] == 0.0


def test_pointing_overlay_includes_all_negative_points():
    points = _segmentation_points_for_overlay(
        "object",
        {
            "seed_points": [[5, 6]],
            "negative_points": [[1, 2], [3, 4]],
        },
    )

    labels = [item["label"] for item in points]
    assert "object_negative_1" in labels
    assert "object_negative_2" in labels


def test_pointing_qa_palette_uses_saturated_rgb_primaries():
    assert POINT_QA_PALETTE_RGB[:3] == (
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
    )
    assert set(POINT_QA_PALETTE_RGB[3:]) == {
        (0, 255, 255),
        (255, 0, 255),
        (255, 255, 0),
    }


def test_pointing_qa_plan_checks_only_points_for_point_requests():
    plan = _pointing_qa_plan(
        {
            "points_overlay": "/tmp/points.png",
            "segmentation_prompt_overlay": "/tmp/debug.png",
        },
        point_labels=["top-left corner", "bottom-right corner"],
        segmentation_labels=[],
    )

    assert plan["kind"] == "points"
    assert plan["analysis_goal"] == "qa_pointing_landmarks"
    assert plan["image_paths"] == ["/tmp/points.png"]
    assert "saturated colored point markers" in plan["custom_prompt"]
    assert "/tmp/debug.png" not in plan["image_paths"]


def test_pointing_qa_plan_checks_only_clean_masks_when_masks_exist():
    plan = _pointing_qa_plan(
        {
            "points_overlay": "/tmp/points.png",
            "segmentation_prompt_overlay": "/tmp/debug.png",
            "segmentation_overlay": "/tmp/masks.png",
            "segmentations": [
                {"segmentation_overlay": "/tmp/left-mask.png"},
                {"segmentation_overlay": "/tmp/right-mask.png"},
            ],
        },
        point_labels=["left object", "right object"],
        segmentation_labels=["left object", "right object"],
    )

    assert plan["kind"] == "masks"
    assert plan["analysis_goal"] == "qa_segmentation_masks"
    assert plan["image_paths"] == [
        "/tmp/left-mask.png",
        "/tmp/right-mask.png",
    ]
    assert plan["image_roles"] == [
        (
            "single-mask overlay for `left object` only; other targets must remain "
            "uncolored; file `left-mask.png`"
        ),
        (
            "single-mask overlay for `right object` only; other targets must remain "
            "uncolored; file `right-mask.png`"
        ),
    ]
    assert plan["point_labels"] == []
    assert "/tmp/points.png" not in plan["image_paths"]
    assert "/tmp/debug.png" not in plan["image_paths"]
    assert "Point prompts are internal grounding details" in plan["custom_prompt"]
    assert "Image 1: single-mask overlay for `left object` only" in plan["custom_prompt"]
    assert "all other requested targets being uncolored is expected" in plan["custom_prompt"]


def test_pointing_qa_plan_uses_combined_mask_only_without_per_target_overlays():
    plan = _pointing_qa_plan(
        {"segmentation_overlay": "/tmp/masks.png"},
        point_labels=[],
        segmentation_labels=["left object", "right object"],
    )

    assert plan["image_paths"] == ["/tmp/masks.png"]
    assert plan["image_roles"] == [
        ("combined-mask overlay containing all requested masks (left object, right object); file `masks.png`")
    ]


def test_pointing_details_hide_raw_masks_until_qa():
    details = _pointing_tool_details_payload(
        image_path="frame.png",
        frame_index=0,
        targets=[],
        segmentation_target=None,
        segmentation_targets=["object"],
        backend="paintpoint",
        result={"media_path": "/tmp/frame.png", "metadata_path": "/tmp/meta.json"},
        metadata={
            "media": {"source_type": "image", "frame_index": 0},
            "artifacts": {
                "source_image": "/tmp/source.png",
                "segmentation_overlay": "/tmp/combined_overlay.png",
                "segmentation_mask_h5d": "/tmp/first_object.h5d",
                "segmentation_mask_png": "/tmp/first_object.png",
            },
            "segmentations": [
                {
                    "label": "object",
                    "target": "object",
                    "artifacts": {
                        "segmentation_mask_h5d": "/tmp/object.h5d",
                        "segmentation_mask_png": "/tmp/object.png",
                        "segmentation_overlay": "/tmp/object_overlay.png",
                    },
                }
            ],
        },
    )

    encoded = json.dumps(details)
    assert "/tmp/object.h5d" not in encoded
    assert "/tmp/object.png" not in encoded
    assert "/tmp/first_object.h5d" not in encoded
    assert "/tmp/first_object.png" not in encoded
    assert details["artifacts"] == {
        "source_image": "/tmp/source.png",
        "segmentation_overlay": "/tmp/combined_overlay.png",
    }
    assert details["segmentations"][0]["qa_artifacts"] == {"segmentation_overlay": "/tmp/object_overlay.png"}
    assert details["segmentations"][0]["analysis_access"]["loader"] == ('load_pointing_mask("object")')


def test_pointing_qa_plan_can_validate_explicit_mixed_outputs():
    plan = _pointing_qa_plan(
        {
            "points_overlay": "/tmp/points.png",
            "segmentation_prompt_overlay": "/tmp/debug.png",
            "segmentation_overlay": "/tmp/masks.png",
        },
        point_labels=["object center"],
        segmentation_labels=["object"],
        qa_mode="both",
    )

    assert plan["kind"] == "both"
    assert plan["analysis_goal"] == "qa_pointing_outputs"
    assert plan["image_paths"] == ["/tmp/points.png", "/tmp/masks.png"]
    assert "/tmp/debug.png" not in plan["image_paths"]


def test_pointing_run_separates_requested_points_from_segmentation_prompts(
    monkeypatch,
    tmp_path,
):
    tool = PointingTool()
    source_path = tmp_path / "frame.png"
    source_path.write_bytes(b"source")
    output_root = tmp_path / "pointing" / "frame"
    output_root.parent.mkdir(parents=True)

    monkeypatch.setattr(
        tool,
        "_resolve_media_path",
        lambda _image_path, _analysis_data: str(source_path),
    )
    monkeypatch.setattr(
        tool,
        "_load_image_or_frame",
        lambda _media_path, frame_index=0: (
            np.zeros((100, 100, 3), dtype=np.uint8),
            {
                "source_type": "image",
                "source_path": str(source_path),
                "frame_index": int(frame_index),
            },
        ),
    )
    monkeypatch.setattr(
        tool,
        "_prepare_output_dir",
        lambda _analysis_data, _source_path: output_root,
    )
    requested_point = {
        "label": "corner",
        "description": "corner",
        "x_px": 20.0,
        "y_px": 20.0,
        "x_norm_999": 200.0,
        "y_norm_999": 200.0,
        "missing": False,
    }
    monkeypatch.setattr(
        tool,
        "_ground_points",
        lambda _image, _targets: ([requested_point], []),
    )
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[35:46, 35:46] = 1
    monkeypatch.setattr(
        tool,
        "_segment_image_targets",
        lambda _image, _targets: [
            {
                "target": "object",
                "label": "object",
                "mask": mask,
                "area_px": int(mask.sum()),
                "bbox_xyxy": [35, 35, 45, 45],
                "centroid_px": [40.0, 40.0],
                "iou": 0.95,
                "seed_points": [[40, 40]],
                "negative_points": [[90, 90]],
                "sam_selection": {},
            }
        ],
    )

    result = tool.run(
        analysis_data={"experiment_root": str(tmp_path)},
        image_path=str(source_path),
        targets=["corner"],
        segmentation_targets=["object"],
    )

    artifacts = result["metadata"]["artifacts"]
    point_overlay = cv2.imread(artifacts["points_overlay"])
    prompt_overlay = cv2.imread(artifacts["segmentation_prompt_overlay"])
    assert point_overlay is not None
    assert prompt_overlay is not None
    assert np.any(point_overlay[20, 20] != 0)
    assert np.all(point_overlay[90, 90] == 0)
    assert np.any(prompt_overlay[90, 90] != 0)


def test_pointing_overlay_marker_radius_scales_with_frame_size(monkeypatch):
    import tools.interactive.pointing_tool as pointing_tool_module

    radii = []

    def record_circle(image, center, radius, color, thickness, line_type=None):
        radii.append(int(radius))
        return image

    monkeypatch.setattr(pointing_tool_module.cv2, "circle", record_circle)
    point = {"label": "mouse_nose", "x_px": 50, "y_px": 50}

    _draw_points_overlay(np.zeros((100, 100, 3), dtype=np.uint8), [point])
    small_outer_radius = radii[0]
    radii.clear()

    _draw_points_overlay(np.zeros((1000, 1000, 3), dtype=np.uint8), [point])
    large_outer_radius = radii[0]

    assert small_outer_radius < large_outer_radius


def test_pointing_overlay_moves_long_label_inside_right_edge(monkeypatch):
    import tools.interactive.pointing_tool as pointing_tool_module

    origins = []
    original_put_text = pointing_tool_module.cv2.putText

    def record_put_text(image, text, origin, *args, **kwargs):
        origins.append((text, origin))
        return original_put_text(image, text, origin, *args, **kwargs)

    monkeypatch.setattr(pointing_tool_module.cv2, "putText", record_put_text)
    image = np.zeros((120, 220, 3), dtype=np.uint8)
    label = "novel_right_object_center"

    _draw_points_overlay(
        image,
        [{"label": label, "x_px": 210, "y_px": 60, "missing": False}],
    )

    assert origins
    text, (x, _y) = origins[0]
    assert {item[0] for item in origins} == {"P1"}
    style = pointing_tool_module.point_overlay_style(image)
    (width, _height), _baseline = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        style.font_scale,
        style.text_outline_thickness,
    )
    assert x >= 0
    assert x + width <= image.shape[1]


def test_pointing_overlay_preserves_requested_ordinals_when_first_point_is_missing(monkeypatch):
    import tools.interactive.pointing_tool as pointing_tool_module

    labels = []
    original_put_text = pointing_tool_module.cv2.putText

    def record_put_text(image, text, origin, *args, **kwargs):
        labels.append(text)
        return original_put_text(image, text, origin, *args, **kwargs)

    monkeypatch.setattr(pointing_tool_module.cv2, "putText", record_put_text)
    slots = _point_overlay_slots(
        [
            {"label": "top_left", "missing": True},
            {"label": "top_right", "x_px": 80, "y_px": 20, "missing": False},
        ],
        [],
    )

    _draw_points_overlay(np.zeros((100, 100, 3), dtype=np.uint8), slots)

    assert set(labels) == {"P2"}


def test_image_predictor_works_before_video_tracking_in_a_clean_interpreter(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    checkpoint = tmp_path / "sam2.1_hiera_large.pt"
    checkpoint.touch()
    code = """
import sys
from tools.interactive.pointing_tool import PointingTool
from unittest.mock import patch

tool = PointingTool(checkpoint=sys.argv[1])
# Intercept the checkpoint read only. Import the bundled SAM modules for real.
with patch("torch.load", side_effect=RuntimeError("checkpoint read")):
    try:
        tool._ensure_image_predictor()
    except RuntimeError as exc:
        assert "checkpoint read" in str(exc), exc
    else:
        raise AssertionError("the image predictor did not read the checkpoint")
"""
    subprocess.run(
        [sys.executable, "-c", code, str(checkpoint)],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        timeout=90,
    )


def test_pointing_image_predictor_uses_pixel_coordinate_normalization():
    class FakePredictor:
        def __init__(self):
            self.normalize_values = []

        def set_image(self, image):
            self.image = image

        def predict(self, **kwargs):
            self.normalize_values.append(kwargs.get("normalize_coords"))
            mask = np.zeros((12, 12), dtype=bool)
            mask[4:8, 4:8] = True
            return np.asarray([mask]), np.asarray([0.9]), None

    fake = FakePredictor()
    tool = PointingTool()
    tool._image_predictor = fake
    image = np.zeros((12, 12, 3), dtype=np.uint8)

    result = tool._segment_image(
        image,
        "object",
        positive_points=[[5, 5]],
        negative_points=[[1, 1]],
    )

    assert result["area_px"] == 16
    assert fake.normalize_values == [True, True]


def test_multi_object_segmentation_reuses_matching_grounded_points(monkeypatch):
    tool = PointingTool()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    calls = []

    monkeypatch.setattr(
        tool,
        "_segmentation_seed_points",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("matching points must avoid independent SeedVL grounding")
        ),
    )

    def fake_segment(
        _image,
        target,
        *,
        target_label=None,
        positive_points=None,
        negative_points=None,
        raw_message="",
    ):
        calls.append(
            {
                "target": target,
                "target_label": target_label,
                "positive_points": positive_points,
                "negative_points": negative_points,
                "raw_message": raw_message,
            }
        )
        return {"target": target}

    monkeypatch.setattr(tool, "_segment_image", fake_segment)

    results = tool._segment_image_targets(
        image,
        ["familiar", "novel"],
        grounded_points={
            "familiar": [[20, 30]],
            "novel": [[70, 60]],
        },
    )

    assert [item["seed_source"] for item in results] == [
        "matching_point",
        "matching_point",
    ]
    assert calls[0]["positive_points"] == [[20, 30]]
    assert calls[0]["negative_points"] == [[70, 60]]
    assert calls[1]["positive_points"] == [[70, 60]]
    assert calls[1]["negative_points"] == [[20, 30]]


def test_role_only_segmentation_without_matching_point_fails_before_seedvl(monkeypatch):
    tool = PointingTool()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    monkeypatch.setattr(
        tool,
        "_segmentation_seed_points",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("role-only labels must not be sent to SeedVL")
        ),
    )

    with pytest.raises(RuntimeError, match="experimental role"):
        tool._segment_image_targets(image, ["novel"])


def test_matching_segmentation_points_uses_exact_requested_roles():
    matched = PointingTool._matching_segmentation_points(
        ["familiar", "novel"],
        [
            {
                "label": "familiar",
                "requested_target": "familiar",
                "x_px": 20.4,
                "y_px": 30.6,
                "missing": False,
            },
            {
                "label": "novel",
                "requested_target": "novel",
                "x_px": 70.2,
                "y_px": 60.1,
                "missing": False,
            },
            {
                "label": "mouse",
                "requested_target": "mouse",
                "x_px": 50,
                "y_px": 10,
                "missing": False,
            },
        ],
    )

    assert matched == {
        "familiar": [[20, 31]],
        "novel": [[70, 60]],
    }


def test_multi_object_segmentation_rejects_collapsed_overlapping_masks():
    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[5:20, 5:20] = 1

    with pytest.raises(RuntimeError, match="grounding collapsed"):
        PointingTool._reject_conflicting_multi_masks(
            [
                {
                    "target": "left object",
                    "mask": mask,
                    "sam_selection": {"negative_hit_fraction": 0.5},
                },
                {
                    "target": "right object",
                    "mask": mask.copy(),
                    "sam_selection": {"negative_hit_fraction": 0.5},
                },
            ]
        )


def test_multi_object_segmentation_accepts_separate_masks():
    left = np.zeros((30, 30), dtype=np.uint8)
    right = np.zeros((30, 30), dtype=np.uint8)
    left[5:12, 5:12] = 1
    right[18:25, 18:25] = 1

    PointingTool._reject_conflicting_multi_masks(
        [
            {
                "target": "left object",
                "mask": left,
                "sam_selection": {"negative_hit_fraction": 0.0},
            },
            {
                "target": "right object",
                "mask": right,
                "sam_selection": {"negative_hit_fraction": 0.0},
            },
        ]
    )


def test_pointing_sam_candidate_helper_preserves_prompt_and_selection():
    class FakePredictor:
        def __init__(self):
            self.calls = []

        def predict(self, **kwargs):
            self.calls.append(kwargs)
            wrong = np.zeros((30, 30), dtype=bool)
            wrong[20:28, 20:28] = True
            right = np.zeros((30, 30), dtype=bool)
            right[4:12, 4:12] = True
            if kwargs["multimask_output"]:
                return np.asarray([wrong, right]), np.asarray([0.99, 0.80]), None
            return np.asarray([wrong]), np.asarray([0.75]), None

    fake = FakePredictor()

    candidates = _sam_mask_candidates(fake, [[7, 7]], [[24, 24], None, [1]])
    best, metadata = _selected_sam_candidate_metadata(candidates)

    assert len(candidates) == 3
    assert [call["normalize_coords"] for call in fake.calls] == [True, True]
    assert [call["multimask_output"] for call in fake.calls] == [True, False]
    for call in fake.calls:
        assert call["point_labels"].tolist() == [1, 0]
    assert best["source"] == "multimask"
    assert best["candidate_index"] == 1
    assert [item["selected"] for item in metadata].count(True) == 1


def test_pointing_segmentation_result_helper_preserves_metadata_shape():
    mask = np.zeros((12, 14), dtype=np.uint8)
    mask[3:7, 4:10] = 1
    best = {
        "mask": mask,
        "stats": {
            "iou": 0.81,
            "positive_hit_fraction": 0.5,
            "negative_hit_fraction": 0.25,
        },
    }
    candidates = [{"selected": True, "source": "multimask"}]

    result = _segmentation_result_from_candidate(
        segmentation_target="Red House",
        best=best,
        candidate_meta=candidates,
        positive_points=[[5, 4]],
        negative_points=[[1, 1]],
        raw_message="seed trace",
    )

    assert result["label"] == "red_house"
    assert result["area_px"] == 24
    assert result["bbox_xyxy"] == [4, 3, 9, 6]
    assert result["centroid_px"] == [6.5, 4.5]
    assert result["iou"] == 0.81
    assert result["sam_candidates"] is candidates
    assert result["quality_warning"] == "Selected mask overlaps one or more negative prompt points."
    assert result["negative_point"] == [1, 1]
    assert result["seed_message"] == "seed trace"


def test_pointing_paintpoint_uses_one_hybrid_pass_for_points_and_masks(
    monkeypatch,
    tmp_path,
):
    image = np.zeros((24, 30, 3), dtype=np.uint8)
    mask = np.zeros((24, 30), dtype=np.uint8)
    mask[5:12, 7:18] = 1

    class FakePaintPointGrounder:
        calls = []

        def set_stage_output_dir(self, output_dir):
            self.stage_output_dir = Path(output_dir)

        def ground_hybrid_annotations_batch(
            self,
            frames,
            targets,
            target_names=None,
            region_modes=None,
            region_targets=None,
            input_layout="montage",
        ):
            self.calls.append(
                {
                    "frame_count": len(frames),
                    "targets": targets,
                    "target_names": target_names,
                    "region_modes": region_modes,
                    "region_targets": region_targets,
                    "input_layout": input_layout,
                    "stage_output_dir": self.stage_output_dir,
                }
            )
            return [
                [
                    {
                        "valid": True,
                        "point": np.asarray([4.0, 6.0], dtype=np.float32),
                        "region": {
                            "mask": np.eye(24, 30, dtype=np.uint8),
                            "bbox": [0.0, 0.0, 23.0, 23.0],
                        },
                        "region_mode": "landmark",
                    },
                    {
                        "valid": True,
                        "point": np.asarray([12.0, 8.0], dtype=np.float32),
                        "region": {
                            "mask": mask.copy(),
                            "bbox": [7.0, 5.0, 17.0, 11.0],
                        },
                        "region_mode": "full_target",
                    },
                ]
            ]

    monkeypatch.setattr(
        "tools.interactive.paintpoint_grounder.PaintPointGrounder",
        FakePaintPointGrounder,
    )
    tool = PointingTool(grounding_backend="paintpoint")
    monkeypatch.setattr(
        tool,
        "_ensure_image_predictor",
        lambda: (_ for _ in ()).throw(AssertionError("PaintPoint must not use NeuroSAM image predictor")),
    )

    points, returned_points, segmentations = tool._paintpoint_hybrid_outputs(
        image,
        ["mouse nose"],
        ["black subject"],
        stage_output_dir=tmp_path / "paintpoint_stages",
    )

    assert len(FakePaintPointGrounder.calls) == 1
    assert FakePaintPointGrounder.calls[0]["targets"] == [
        "mouse nose",
        "a representative interior point of black subject",
    ]
    assert FakePaintPointGrounder.calls[0]["region_modes"] == [
        "landmark",
        "full_target",
    ]
    assert FakePaintPointGrounder.calls[0]["region_targets"] == [
        "mouse nose",
        "black subject",
    ]
    assert FakePaintPointGrounder.calls[0]["input_layout"] == "single_image"
    assert points[0]["x_px"] == 4.0
    assert returned_points[0]["matched_requested_label"] == "mouse_nose"
    assert len(segmentations) == 1
    result = segmentations[0]
    assert result["label"] == "black_subject"
    assert result["area_px"] == int(mask.sum())
    assert result["seed_points"] == []
    np.testing.assert_array_equal(result["mask"], mask)
    assert result["bbox_xyxy"] == [7, 5, 17, 11]
    assert result["sam_candidates"][0]["source"] == "paintpoint_paired_mask"
    assert result["seed_message"] == "native PaintPoint paired mask-plus-association-point grounding"
    assert not hasattr(tool, "_paintpoint_segment_image")


def test_pointing_paintpoint_reports_every_missing_hybrid_target(tmp_path):
    class MissingPaintPointGrounder:
        def set_stage_output_dir(self, output_dir):
            self.stage_output_dir = Path(output_dir)

        def ground_hybrid_annotations_batch(
            self,
            frames,
            targets,
            target_names=None,
            region_modes=None,
            region_targets=None,
            input_layout="montage",
        ):
            return [[None for _target in targets]]

    tool = PointingTool(grounding_backend="paintpoint")
    tool._paintpoint_grounder = MissingPaintPointGrounder()

    with pytest.raises(RuntimeError) as exc_info:
        tool._paintpoint_hybrid_outputs(
            np.zeros((24, 30, 3), dtype=np.uint8),
            [],
            [
                {"name": "familiar_object", "description": "the white fixture"},
                {"name": "novel_object", "description": "the yellow disk"},
            ],
            stage_output_dir=tmp_path / "paintpoint_stages",
        )

    message = str(exc_info.value)
    assert "2 target request(s)" in message
    assert "`familiar_object` paired mask/point (the white fixture)" in message
    assert "`novel_object` paired mask/point (the yellow disk)" in message


def test_pointing_paintpoint_shares_point_and_mask_for_same_target(tmp_path):
    mask = np.zeros((24, 30), dtype=np.uint8)
    mask[5:12, 7:18] = 1

    class CapturingPaintPointGrounder:
        call = None

        def set_stage_output_dir(self, output_dir):
            self.stage_output_dir = Path(output_dir)

        def ground_hybrid_annotations_batch(self, frames, targets, **kwargs):
            self.call = {"targets": targets, **kwargs}
            return [
                [
                    {
                        "valid": True,
                        "point": np.asarray([12.0, 8.0], dtype=np.float32),
                        "region": {"mask": mask.copy(), "bbox": [7, 5, 17, 11]},
                    },
                ]
            ]

    grounder = CapturingPaintPointGrounder()
    tool = PointingTool(grounding_backend="paintpoint")
    tool._paintpoint_grounder = grounder

    points, _returned, segmentations = tool._paintpoint_hybrid_outputs(
        np.zeros((24, 30, 3), dtype=np.uint8),
        [{"name": "object", "description": "the yellow object center"}],
        [{"name": "object", "description": "the complete yellow object"}],
        stage_output_dir=tmp_path / "paintpoint_stages",
    )

    assert grounder.call["target_names"] == ["object"]
    assert grounder.call["targets"] == ["the yellow object center"]
    assert grounder.call["region_targets"] == ["the complete yellow object"]
    assert grounder.call["region_modes"] == ["full_target"]
    assert grounder.call["input_layout"] == "single_image"
    assert points[0]["x_px"] == 12.0
    assert segmentations[0]["seed_points"] == []
    np.testing.assert_array_equal(segmentations[0]["mask"], mask)


@pytest.mark.parametrize("backend", ["seedvl", "molmo", "paintpoint"])
def test_pointing_point_grounder_preserves_selected_backend(backend):
    tool = PointingTool(grounding_backend=backend)

    assert tool._grounding_helper().grounding_backend == backend


@pytest.mark.parametrize("backend", ["seedvl", "molmo"])
def test_pointing_segmentation_seed_preserves_selected_backend(monkeypatch, backend):
    seen = []

    def fake_resolve(self, _image, target):
        seen.append((self.grounding_backend, target))
        return [[5, 6]], [1, 1], "seed"

    monkeypatch.setattr(VideoSegmenter, "resolve_seed_points", fake_resolve)
    tool = PointingTool(grounding_backend=backend)

    result = tool._segmentation_seed_points(
        np.zeros((12, 12, 3), dtype=np.uint8),
        "visible object",
    )

    assert seen == [(backend, "visible object")]
    assert result == ([[5, 6]], [1, 1], "seed")


def test_pointing_state_summary_exposes_binary_mask_paths():
    result = {
        "media_path": "/tmp/frame.png",
        "metadata_path": "/tmp/frame_metadata.json",
        "metadata": {
            "media": {"source_type": "image", "source_path": "/tmp/frame.png"},
            "targets": [
                {
                    "label": "left_ladder_line_point",
                    "description": "left ladder reference",
                    "x_px": 142,
                    "y_px": 548,
                    "x_norm_999": 111,
                    "y_norm_999": 760,
                    "missing": False,
                }
            ],
            "segmentations": [
                {
                    "target": "red house",
                    "label": "red_house",
                    "area_px": 42,
                    "bbox_xyxy": [1, 2, 3, 4],
                    "centroid_px": [2.0, 3.0],
                    "artifacts": {
                        "segmentation_mask_h5d": "/tmp/red_house_mask.h5d",
                        "segmentation_mask_png": "/tmp/red_house_mask.png",
                        "segmentation_overlay": "/tmp/red_house_overlay.png",
                    },
                }
            ],
            "artifacts": {"source_image": "/tmp/frame_source.png"},
        },
    }

    summary = summarize_pointing_result_for_state(result)
    store = merge_pointing_summary_store(None, summary)

    assert summary["segmentations"][0]["mask_h5d"] == "/tmp/red_house_mask.h5d"
    assert store["pointing_results"]["latest_metadata_path"] == "/tmp/frame_metadata.json"
    assert store["pointing_masks"]["red_house"]["mask_png"] == "/tmp/red_house_mask.png"
    assert store["pointing_points"]["left_ladder_line_point"]["x_px"] == 142
    assert "points_by_label" not in store["pointing_results"]
    assert "by_label" not in store["pointing_results"]
