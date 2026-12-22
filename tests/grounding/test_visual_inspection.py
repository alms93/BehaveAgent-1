"""Visual inspection requests, frames and verdicts."""

import json
import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from langchain_core.messages import ToolMessage

from core.message_utils import (
    prepare_messages_for_context,
    visual_inspect_qa_status,
    visual_inspect_qa_statuses,
)
from tools.interactive import visual_inspect as inspection
from tools.interactive import visual_inspect as visual_inspect_module
from tools.interactive.visual_inspect import (
    QA_RUBRICS,
    _apply_pending_pointing_qa_plan,
    _apply_stage_rubric,
    _grounding_anchor_qa_input_error,
    _newest_paths,
    _promote_visual_inspection_context_summary,
    _representative_subset,
    _tracking_overlay_qa_input_error,
    _update_pointing_visual_qa_after_inspection,
    analyze_visual_content,
)

# Inspection tool


@pytest.mark.parametrize("goal", ["general_inspection", "qa_tracking_model_preview", "qa_plot"])
@pytest.mark.parametrize("path_style", ["absolute", "relative", "dot_relative"])
def test_image_only_request_infers_images_before_qa_validation(tmp_path, monkeypatch, goal, path_style):
    image = tmp_path / "preview.png"
    image.write_bytes(b"image")
    seen = []
    monkeypatch.setattr(visual_inspect_module, "get_vlm_for_visual_inspection", lambda *args: object())

    def analyze(vlm, images, prompt):
        seen.extend(images)
        return "QA_STATUS: PASS\nREASON: test image inspected"

    monkeypatch.setattr(visual_inspect_module, "analyze_visual_content", analyze)

    def unexpected_video(*args, **kwargs):
        pytest.fail("Image-only inspection must not resolve or extract video frames")

    monkeypatch.setattr(visual_inspect_module, "resolve_video_reference", unexpected_video)
    data = {
        "experiment_root": str(tmp_path),
        "analysis_context": {
            "tracking_model_previews": [{"preview_path": str(image)}]
            if goal == "qa_tracking_model_preview"
            else [],
        },
    }
    result = visual_inspect_module.visual_inspect_tool.func(
        state={"analysis_data": data},
        tool_call_id="images",
        image_paths=[
            {"absolute": str(image), "relative": "preview.png", "dot_relative": "./preview.png"}[path_style]
        ],
        analysis_goal=goal,
    )
    assert result.update["messages"][0].status == "success"
    assert seen == [str(image)]
    assert result.update["analysis_data"]["visual_inspection_results"]["inspection_type"] == "images"


def test_relative_unregistered_preview_remains_rejected(tmp_path, monkeypatch):
    registered = tmp_path / "preview.png"
    other = tmp_path / "other.png"
    for path in (registered, other):
        path.write_bytes(b"image")
    monkeypatch.setattr(
        visual_inspect_module,
        "get_vlm_for_visual_inspection",
        lambda *args: pytest.fail("Unregistered previews must not reach the model"),
    )
    result = visual_inspect_module.visual_inspect_tool.func(
        state={
            "analysis_data": {
                "experiment_root": str(tmp_path),
                "analysis_context": {
                    "tracking_model_previews": [{"preview_path": str(registered)}],
                },
            }
        },
        tool_call_id="unregistered",
        image_paths=["other.png"],
        analysis_goal="qa_tracking_model_preview",
    )
    message = result.update["messages"][0]
    assert message.status == "error"
    assert "only registered" in message.content


@pytest.mark.parametrize(
    "kwargs,expected_frames,expected_mode",
    [
        ({}, True, "video_frames"),
        ({"image_paths": []}, True, "video_frames"),
        ({"inspection_type": "images", "video_path": "video.mp4"}, False, "images"),
        ({"inspection_type": "plots"}, False, "plots"),
        ({"inspection_type": "video_frames"}, True, "video_frames"),
        ({"inspection_type": "combined"}, True, "combined"),
    ],
)
def test_visual_input_modes_preserve_video_default_and_explicit_choice(
    tmp_path, monkeypatch, kwargs, expected_frames, expected_mode
):
    image = tmp_path / "image.png"
    frame = tmp_path / "frame.png"
    image.write_bytes(b"image")
    frame.write_bytes(b"frame")
    extracted = []
    seen = []
    monkeypatch.setattr(visual_inspect_module, "resolve_video_reference", lambda *args: "video.mp4")

    def extract(*args):
        extracted.append(True)
        return [(0, str(frame))]

    monkeypatch.setattr(visual_inspect_module, "extract_video_frames", extract)
    monkeypatch.setattr(visual_inspect_module, "get_vlm_for_visual_inspection", lambda *args: object())

    def analyze(vlm, images, prompt):
        seen.extend(images)
        return "QA_STATUS: PASS\nREASON: test inputs inspected"

    monkeypatch.setattr(visual_inspect_module, "analyze_visual_content", analyze)
    args = dict(kwargs)
    if "inspection_type" in args:
        args["image_paths"] = [str(image)]
    result = visual_inspect_module.visual_inspect_tool.func(
        state={"analysis_data": {"experiment_root": str(tmp_path)}},
        tool_call_id="mode",
        **args,
    )
    assert result.update["messages"][0].status == "success"
    assert bool(extracted) == expected_frames
    assert result.update["analysis_data"]["visual_inspection_results"]["inspection_type"] == expected_mode
    record = result.update["analysis_data"]["visual_inspection_results"]
    assert record["frame_indices"] == ([0] if expected_frames else [])
    assert record["video_path"] == ("video.mp4" if expected_frames else None)
    assert (str(image) in seen) == (expected_mode in {"images", "plots", "combined"})


@pytest.mark.parametrize(
    "extra,expected",
    [
        ({"video_path": "video.mp4"}, "Both image and video inputs"),
        ({"frame_indices": [0]}, "Both image and video inputs"),
        ({"inspection_type": "invalid"}, "Unknown inspection_type"),
    ],
)
def test_ambiguous_or_invalid_mode_fails_before_any_vision_call(monkeypatch, extra, expected):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid inputs must fail before model creation")

    monkeypatch.setattr(visual_inspect_module, "get_vlm_for_visual_inspection", unexpected)
    result = visual_inspect_module.visual_inspect_tool.func(
        state={"analysis_data": {}},
        tool_call_id="invalid",
        image_paths=["image.png"],
        **extra,
    )
    message = result.update["messages"][0]
    assert message.status == "error"
    assert expected in message.content
    assert '"images"' in message.content


def test_inferred_images_still_require_registered_previews(monkeypatch):
    result = visual_inspect_module.visual_inspect_tool.func(
        state={"analysis_data": {}},
        tool_call_id="unregistered",
        image_paths=["unregistered.png"],
        analysis_goal="qa_tracking_model_preview",
    )
    assert result.update["messages"][0].status == "error"
    assert "only registered" in result.update["messages"][0].content


def test_preview_wrong_explicit_mode_reports_mode_not_missing_paths():
    result = visual_inspect_module.visual_inspect_tool.func(
        state={"analysis_data": {}},
        tool_call_id="wrong-mode",
        image_paths=["preview.png"],
        inspection_type="video_frames",
        analysis_goal="qa_tracking_model_preview",
    )
    message = result.update["messages"][0]
    assert message.status == "error"
    assert 'Set `inspection_type="images"`' in message.content
    assert "requires explicit registered preview" not in message.content


def test_grounding_anchor_qa_rejects_unannotated_video_frames():
    error = _grounding_anchor_qa_input_error(
        inspection_type="video_frames",
        image_paths=None,
        analysis_goal="qa_grounding_anchors",
    )

    assert "rendered anchor-overlay" in error
    assert (
        _grounding_anchor_qa_input_error(
            inspection_type="images",
            image_paths=["anchors_overlay.png"],
            analysis_goal="qa_grounding_anchors",
        )
        is None
    )


def test_grounding_anchor_qa_rejects_raw_frame_image_paths():
    error = _grounding_anchor_qa_input_error(
        inspection_type="images",
        image_paths=["derived_artifacts/frame_001399.png"],
        analysis_goal="qa_grounding_anchors",
    )

    assert "qa_source_frame_selection" in error
    assert "frame_001399.png" in error


def test_source_frame_selection_rubric_does_not_expect_annotations():
    rubric = visual_inspect_module.QA_RUBRICS["qa_source_frame_selection"]

    assert "unannotated source frames" in rubric
    assert "Do not expect or evaluate anchor dots" in rubric


def test_tracking_qa_does_not_confuse_total_path_length_with_teleportation():
    rubric = visual_inspect_module.QA_RUBRICS["qa_tracking_overlay"]

    assert "long total path" in rubric
    assert "frame-to-frame discontinuity" in rubric
    assert "missing samples" in rubric


def test_geometry_qa_does_not_reopen_accepted_mask_contours():
    rubric = visual_inspect_module.QA_RUBRICS["qa_geometry_landmarks"]

    assert "already passed mask QA" in rubric
    assert "Do not reopen mask-contour completeness" in rubric


def test_plot_qa_rubric_accepts_unambiguous_direct_labels():
    rubric = visual_inspect_module.QA_RUBRICS["qa_plot"]

    assert "Direct labels" in rubric
    assert "equivalent to a legend" in rubric


def test_representative_subset_keeps_temporal_endpoints_and_midpoint():
    assert _representative_subset(list(range(9)), 3) == [0, 4, 8]


def test_discovery_visual_budget_is_global_and_caps_images(tmp_path, monkeypatch):
    images = []
    for index in range(5):
        path = tmp_path / f"frame_{index}.png"
        path.write_bytes(f"image-{index}".encode())
        images.append(str(path))

    class FakeVLM:
        calls = 0

        def invoke(self, _messages):
            self.calls += 1
            return type(
                "Response",
                (),
                {
                    "content": (
                        "QA_STATUS: PASS\nFAILURE_MODE: none\n"
                        "REASON: representative setup is visible\n"
                        "EVIDENCE: arena and animal are visible\n"
                        "WOULD_CHANGE_VERDICT: none"
                    )
                },
            )()

    fake = FakeVLM()
    monkeypatch.setattr(
        visual_inspect_module,
        "get_vlm_for_visual_inspection",
        lambda *_args, **_kwargs: fake,
    )
    analysis_data = {
        "discovery": {"active": True},
        "discovery_budget": {
            "max_vlm_calls": 1,
            "max_images_per_visual_call": 3,
        },
        "analysis_context": {},
    }

    first = visual_inspect_module.visual_inspect_tool.func(
        state={"analysis_data": analysis_data},
        tool_call_id="discovery-visual-1",
        inspection_type="images",
        image_paths=images,
        analysis_goal="qa_paradigm_setup",
        custom_prompt="Inspect representative setup frames.",
    )
    first_message = first.update["messages"][0]

    assert "**Images Analyzed:** 3" in first_message.content
    assert "Limited to 3 representative images" in first_message.content
    assert [os.path.basename(path) for path in first_message.artifact] == [
        "frame_0.png",
        "frame_2.png",
        "frame_4.png",
    ]
    assert analysis_data["discovery_budget_usage"]["visual_inspect_calls"] == 1
    assert fake.calls == 1

    second = visual_inspect_module.visual_inspect_tool.func(
        state={"analysis_data": analysis_data},
        tool_call_id="discovery-visual-2",
        inspection_type="images",
        image_paths=[images[0]],
        analysis_goal="qa_paradigm_setup",
        custom_prompt="Inspect another setup frame.",
    )
    second_message = second.update["messages"][0]

    assert second_message.status == "error"
    assert "budget is exhausted (1/1 calls)" in second_message.content
    assert fake.calls == 1


def test_discovery_visual_budget_recovers_prior_calls_from_run_metrics(
    tmp_path,
    monkeypatch,
):
    image = tmp_path / "frame.png"
    image.write_bytes(b"image")

    class FakeVLM:
        def invoke(self, _messages):
            raise AssertionError("VLM must not run after the global budget is exhausted")

    monkeypatch.setattr(
        visual_inspect_module,
        "get_vlm_for_visual_inspection",
        lambda *_args, **_kwargs: FakeVLM(),
    )
    analysis_data = {
        "discovery": {"active": True},
        "discovery_budget": {
            "max_vlm_calls": 4,
            "max_images_per_visual_call": 3,
        },
        "run_metrics": {
            "tools": {"batch_records": [{"tool_names": ["visual_inspect_tool"]} for _index in range(4)]}
        },
        "analysis_context": {},
    }

    command = visual_inspect_module.visual_inspect_tool.func(
        state={"analysis_data": analysis_data},
        tool_call_id="discovery-visual-resume",
        inspection_type="images",
        image_paths=[str(image)],
        analysis_goal="qa_paradigm_setup",
        custom_prompt="Inspect setup.",
    )
    message = command.update["messages"][0]

    assert message.status == "error"
    assert "budget is exhausted (4/4 calls)" in message.content
    assert analysis_data["discovery_budget_usage"]["visual_inspect_calls"] == 4


def test_discovery_visual_policy_uses_run_scoped_live_override(tmp_path):
    (tmp_path / "budget_overrides.json").write_text(
        json.dumps({"max_vlm_calls": 120}),
        encoding="utf-8",
    )
    analysis_data = {
        "discovery": {"active": True, "run_dir": str(tmp_path)},
        "discovery_budget": {
            "max_vlm_calls": 80,
            "max_images_per_visual_call": 3,
        },
    }

    assert visual_inspect_module._discovery_visual_policy(analysis_data) == (120, 3)


def test_cached_discovery_visual_qa_does_not_consume_vlm_budget(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from core.analysis_sdk import AnalysisSDK
    from core.derived_artifact_registry import apply_visual_qa_to_derived_artifacts

    image = tmp_path / "registered_plot.png"
    cv2.imwrite(str(image), np.zeros((8, 8, 3), dtype=np.uint8))
    analysis_data = {
        "experiment_root": str(tmp_path),
        "discovery": {"active": True},
        "discovery_budget": {
            "max_vlm_calls": 1,
            "max_images_per_visual_call": 3,
        },
        "analysis_context": {},
    }
    AnalysisSDK(analysis_data).register_derived_artifact(
        "registered_plot",
        paths={"plot": str(image)},
    )
    apply_visual_qa_to_derived_artifacts(
        analysis_data,
        inspected_paths=[str(image)],
        qa_status="PASS",
        details={
            "analysis_goal": "qa_plot",
            "intended_use": "Group Effect Summary",
            "result_excerpt": "labels and uncertainty are legible",
        },
    )

    monkeypatch.setattr(
        visual_inspect_module,
        "get_vlm_for_visual_inspection",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("cached QA must not initialize or call the VLM")
        ),
    )
    command = visual_inspect_module.visual_inspect_tool.func(
        state={"analysis_data": analysis_data},
        tool_call_id="cached-discovery-qa",
        inspection_type="plots",
        image_paths=[str(image)],
        analysis_goal="QA_PLOT",
        intended_use="  group   effect summary ",
    )
    message = command.update["messages"][0]

    assert "REUSED_UNCHANGED_QA: true" in message.content
    assert analysis_data.get("discovery_budget_usage") is None


def test_pointing_visual_qa_remains_pending_until_all_images_reviewed(tmp_path):
    first = tmp_path / "points.png"
    second = tmp_path / "mask.png"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    context = {
        "pointing_visual_qa": {
            "status": "pending",
            "image_paths": [str(first), str(second)],
        }
    }

    _update_pointing_visual_qa_after_inspection(
        context,
        images_to_analyze=[str(first)],
        response_data={"timestamp": "2026-05-24T00:00:00"},
        prompt_source="custom_prompt",
        analysis_goal="qa",
        analysis_result="QA_STATUS: PASS",
    )

    qa = context["pointing_visual_qa"]
    assert qa["status"] == "pending"
    assert qa["image_paths"] == [str(second)]
    assert str(first.resolve()) in qa["reviewed_image_paths"]

    _update_pointing_visual_qa_after_inspection(
        context,
        images_to_analyze=[str(second)],
        response_data={"timestamp": "2026-05-24T00:01:00"},
        prompt_source="custom_prompt",
        analysis_goal="qa",
        analysis_result="QA_STATUS: PASS",
    )

    assert context["pointing_visual_qa"]["status"] == "reviewed"


def test_terminal_visual_point_qa_automatically_promotes_geometry(tmp_path):
    overlay = tmp_path / "long_term_memory" / "pointing" / "arena_points.png"
    overlay.parent.mkdir(parents=True)
    overlay.write_bytes(b"overlay")
    metadata = overlay.with_name("arena_metadata.json")
    labels = ["top_left_corner", "top_right_corner", "bottom_right_corner", "bottom_left_corner"]
    points = [[10, 10], [90, 10], [90, 90], [10, 90]]
    metadata.write_text(
        json.dumps(
            {
                "media": {"source_path": str(tmp_path / "videos" / "arena.mp4"), "frame_index": 5},
                "targets": [
                    {
                        "label": label,
                        "description": label.replace("_", " "),
                        "x_px": xy[0],
                        "y_px": xy[1],
                        "missing": False,
                    }
                    for label, xy in zip(labels, points)
                ],
                "artifacts": {"points_overlay": str(overlay)},
            }
        )
    )
    context = {
        "pointing_points": {
            label: {
                "label": label,
                "x_px": xy[0],
                "y_px": xy[1],
                "metadata_path": str(metadata),
                "qa_status": "PENDING",
                "usable": False,
            }
            for label, xy in zip(labels, points)
        },
        "pointing_visual_qa": {
            "status": "pending",
            "kind": "points",
            "targets": labels,
            "image_paths": [str(overlay)],
            "metadata_path": str(metadata),
        },
    }
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": context}

    disposition = _update_pointing_visual_qa_after_inspection(
        context,
        analysis_data=analysis_data,
        images_to_analyze=[str(overlay)],
        response_data={"timestamp": "2026-08-19T00:00:00"},
        prompt_source="rubric",
        analysis_goal="qa_geometry_landmarks",
        analysis_result="QA_STATUS: PASS",
    )

    assert disposition["accepted_geometry_ids"] == ["arena__arena_corners"]
    accepted = context["accepted_geometries"]["arena__arena_corners"]
    assert accepted["kind"] == "arena_corners"
    assert accepted["video"] == "arena.mp4"


def test_partial_point_qa_remains_usable_with_caveat(tmp_path):
    overlay = tmp_path / "points.png"
    overlay.write_bytes(b"generated")
    context = {
        "pointing_visual_qa": {
            "status": "pending",
            "kind": "points",
            "targets": ["arena corner", "mouse nose"],
            "image_paths": [str(overlay)],
        }
    }

    _update_pointing_visual_qa_after_inspection(
        context,
        images_to_analyze=[str(overlay)],
        response_data={"timestamp": "2026-07-30T00:00:00"},
        prompt_source="custom_prompt",
        analysis_goal="qa_pointing_landmarks",
        analysis_result=(
            "QA_STATUS: PARTIAL\n"
            "FAILURE_MODE: offset\n"
            "REASON: Correct targets with a non-blocking visible limitation."
        ),
    )

    gate = context["pointing_visual_qa"]
    assert gate["status"] == "partial"
    assert gate["usable"] is True
    assert gate["verdict"] == "PARTIAL"


def test_point_qa_pass_persists_and_is_recoverable_after_state_reload(tmp_path):
    from core.analysis_sdk import AnalysisSDK

    video = tmp_path / "videos" / "mouse.mp4"
    video.parent.mkdir()
    video.write_bytes(b"video")
    overlay = tmp_path / "long_term_memory" / "pointing" / "mouse_points.png"
    metadata = overlay.parent / "mouse_metadata.json"
    overlay.parent.mkdir(parents=True)
    overlay.write_bytes(b"overlay")
    metadata.write_text(
        json.dumps(
            {
                "media": {"source_path": str(video), "frame_index": 0},
                "targets": [
                    {
                        "label": "mouse_nose",
                        "description": "mouse nose",
                        "xy_px": [12, 18],
                        "qa_status": "PENDING",
                        "usable": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    context = {
        "pointing_points": {
            "mouse_nose": {
                "label": "mouse_nose",
                "xy_px": [12, 18],
                "metadata_path": str(metadata),
                "qa_status": "PENDING",
                "usable": False,
            }
        },
        "pointing_visual_qa": {
            "status": "pending",
            "kind": "points",
            "targets": ["mouse_nose"],
            "image_paths": [str(overlay)],
            "metadata_path": str(metadata),
        },
    }

    _update_pointing_visual_qa_after_inspection(
        context,
        images_to_analyze=[str(overlay)],
        response_data={"timestamp": "2026-08-08T00:00:00"},
        prompt_source="custom_prompt",
        analysis_goal="qa_pointing_landmarks",
        analysis_result="QA_STATUS: PASS\nFAILURE_MODE: none",
    )

    assert context["pointing_points"]["mouse_nose"]["usable"] is True
    persisted = json.loads(metadata.read_text(encoding="utf-8"))
    assert persisted["targets"][0]["qa_status"] == "PASS"
    assert persisted["targets"][0]["usable"] is True

    reloaded = AnalysisSDK(
        {"experiment_root": str(tmp_path), "analysis_context": {}}
    ).load_pointing_points_for_video(str(video))
    assert reloaded["mouse_nose"]["xy_px"] == [12.0, 18.0]


def test_mask_qa_pass_promotes_exact_pending_masks(tmp_path):
    overlay = tmp_path / "object_overlay.png"
    mask_png = tmp_path / "object_mask.png"
    mask_h5d = tmp_path / "object_mask.h5d"
    metadata = tmp_path / "object_metadata.json"
    for path in (overlay, mask_png, mask_h5d):
        path.write_bytes(b"generated")
    metadata.write_text(json.dumps({"segmentations": [{"label": "object"}]}))
    context = {
        "pointing_masks": {
            "object": {
                "label": "object",
                "metadata_path": str(metadata),
                "mask_png": str(mask_png),
                "mask_h5d": str(mask_h5d),
                "overlay": str(overlay),
                "qa_status": "PENDING",
                "usable": False,
            }
        },
        "pointing_visual_qa": {
            "status": "pending",
            "kind": "masks",
            "image_paths": [str(overlay)],
            "metadata_path": str(metadata),
            "mask_records": [
                {
                    "labels": ["object"],
                    "paths": [str(mask_png), str(mask_h5d), str(overlay)],
                }
            ],
            "generated_mask_paths": [str(mask_png), str(mask_h5d), str(overlay)],
        },
    }

    _update_pointing_visual_qa_after_inspection(
        context,
        images_to_analyze=[str(overlay)],
        response_data={"timestamp": "2026-05-24T00:00:00"},
        prompt_source="custom_prompt",
        analysis_goal="qa_segmentation_masks",
        analysis_result="QA_STATUS: PASS",
    )

    assert context["pointing_masks"]["object"]["qa_status"] == "PASS"
    assert context["pointing_masks"]["object"]["usable"] is True
    assert overlay.exists()
    assert mask_png.exists()
    assert mask_h5d.exists()


def test_partial_mask_qa_retains_usable_outputs_with_caveat(tmp_path):
    overlay = tmp_path / "object_overlay.png"
    mask_png = tmp_path / "object_mask.png"
    mask_h5d = tmp_path / "object_mask.h5d"
    metadata = tmp_path / "object_metadata.json"
    for path in (overlay, mask_png, mask_h5d):
        path.write_bytes(b"generated")
    metadata.write_text(
        json.dumps(
            {
                "segmentations": [{"label": "object"}],
                "segmentation": {"label": "object"},
            }
        )
    )
    context = {
        "pointing_masks": {
            "object": {
                "label": "object",
                "metadata_path": str(metadata),
                "mask_png": str(mask_png),
                "mask_h5d": str(mask_h5d),
                "overlay": str(overlay),
                "qa_status": "PENDING",
                "usable": False,
            }
        },
        "pointing_results": {"mask_count": 1},
        "pointing_visual_qa": {
            "status": "pending",
            "kind": "masks",
            "image_paths": [str(overlay)],
            "metadata_path": str(metadata),
            "mask_records": [
                {
                    "labels": ["object"],
                    "paths": [str(mask_png), str(mask_h5d), str(overlay)],
                }
            ],
            "generated_mask_paths": [str(mask_png), str(mask_h5d), str(overlay)],
        },
    }

    disposition = _update_pointing_visual_qa_after_inspection(
        context,
        images_to_analyze=[str(overlay)],
        response_data={"timestamp": "2026-07-30T00:00:00"},
        prompt_source="custom_prompt",
        analysis_goal="qa_segmentation_masks",
        analysis_result=(
            "QA_STATUS: PARTIAL\n"
            "FAILURE_MODE: mask_bleed\n"
            "REASON: correct object with modest spill that may slightly affect area"
        ),
    )

    assert disposition["retained_masks"] == ["object"]
    assert disposition["limited_masks"] == ["object"]
    assert disposition["deleted_masks"] == []
    assert context["pointing_masks"]["object"]["qa_status"] == "PARTIAL"
    assert context["pointing_masks"]["object"]["usable"] is True
    assert context["pointing_visual_qa"]["status"] == "partial"
    assert context["pointing_visual_qa"]["usable"] is True
    assert context["pointing_visual_qa"]["limited_mask_labels"] == ["object"]
    assert context["pointing_results"]["mask_count"] == 1
    assert overlay.exists()
    assert mask_png.exists()
    assert mask_h5d.exists()
    sanitized = json.loads(metadata.read_text())
    assert sanitized["segmentations"] == [{"label": "object"}]
    assert sanitized["segmentation_qa"]["per_mask"] == {"object": "PARTIAL"}
    assert sanitized["segmentation_qa"]["generated_artifacts_deleted"] is False


def test_failed_mask_qa_deletes_outputs_and_reusable_state(tmp_path):
    overlay = tmp_path / "object_overlay.png"
    mask_png = tmp_path / "object_mask.png"
    mask_h5d = tmp_path / "object_mask.h5d"
    metadata = tmp_path / "object_metadata.json"
    for path in (overlay, mask_png, mask_h5d):
        path.write_bytes(b"generated")
    metadata.write_text(
        json.dumps(
            {
                "segmentations": [{"label": "object"}],
                "segmentation": {"label": "object"},
                "artifacts": {
                    "segmentation_overlay": str(overlay),
                    "segmentation_mask_png": str(mask_png),
                    "segmentation_mask_h5d": str(mask_h5d),
                    "segmentations": [{"segmentation_mask_png": str(mask_png)}],
                },
            }
        )
    )
    context = {
        "pointing_masks": {
            "object": {
                "label": "object",
                "metadata_path": str(metadata),
                "mask_png": str(mask_png),
                "mask_h5d": str(mask_h5d),
                "overlay": str(overlay),
                "qa_status": "PENDING",
                "usable": False,
            }
        },
        "pointing_results": {"mask_count": 1},
        "artifacts": [
            {"kind": "pointing_mask", "path": str(mask_h5d)},
            {"kind": "pointing_overlay", "path": str(overlay)},
        ],
        "pointing_visual_qa": {
            "status": "pending",
            "kind": "masks",
            "image_paths": [str(overlay)],
            "metadata_path": str(metadata),
            "mask_records": [
                {
                    "labels": ["object"],
                    "paths": [str(mask_png), str(mask_h5d), str(overlay)],
                }
            ],
            "generated_mask_paths": [str(mask_png), str(mask_h5d), str(overlay)],
        },
    }

    _update_pointing_visual_qa_after_inspection(
        context,
        images_to_analyze=[str(overlay)],
        response_data={"timestamp": "2026-05-24T00:00:00"},
        prompt_source="custom_prompt",
        analysis_goal="qa_segmentation_masks",
        analysis_result="QA_STATUS: FAIL\nFAILURE_MODE: wrong_object",
    )

    assert context["pointing_masks"] == {}
    assert context["pointing_results"]["mask_count"] == 0
    assert context["artifacts"] == []
    assert context["pointing_visual_qa"]["image_paths"] == []
    assert context["pointing_visual_qa"]["generated_artifacts_deleted"] is True
    assert not overlay.exists()
    assert not mask_png.exists()
    assert not mask_h5d.exists()
    sanitized = json.loads(metadata.read_text())
    assert sanitized["segmentations"] == []
    assert sanitized["artifacts"]["segmentations"] == []
    assert sanitized["segmentation_qa"]["status"] == "FAIL"


def test_mixed_mask_qa_retains_pass_and_deletes_only_failed_mask(tmp_path):
    combined = tmp_path / "combined_overlay.png"
    prompt_overlay = tmp_path / "prompt_overlay.png"
    left_overlay = tmp_path / "left_overlay.png"
    left_png = tmp_path / "left_mask.png"
    left_h5d = tmp_path / "left_mask.h5d"
    right_overlay = tmp_path / "right_overlay.png"
    right_png = tmp_path / "right_mask.png"
    right_h5d = tmp_path / "right_mask.h5d"
    metadata = tmp_path / "metadata.json"
    generated = (
        combined,
        prompt_overlay,
        left_overlay,
        left_png,
        left_h5d,
        right_overlay,
        right_png,
        right_h5d,
    )
    for path in generated:
        path.write_bytes(b"generated")

    def segmentation(label, overlay, mask_png, mask_h5d):
        return {
            "label": label,
            "target": label,
            "artifacts": {
                "segmentation_overlay": str(overlay),
                "segmentation_mask_png": str(mask_png),
                "segmentation_mask_h5d": str(mask_h5d),
            },
        }

    left_segmentation = segmentation(
        "familiar_left_object",
        left_overlay,
        left_png,
        left_h5d,
    )
    right_segmentation = segmentation(
        "novel_right_object",
        right_overlay,
        right_png,
        right_h5d,
    )
    metadata.write_text(
        json.dumps(
            {
                "segmentations": [left_segmentation, right_segmentation],
                "segmentation": left_segmentation,
                "artifacts": {
                    "segmentation_prompt_overlay": str(prompt_overlay),
                    "segmentation_overlay": str(combined),
                    "segmentation_mask_png": str(left_png),
                    "segmentation_mask_h5d": str(left_h5d),
                    "segmentations": [
                        left_segmentation["artifacts"],
                        right_segmentation["artifacts"],
                    ],
                },
            }
        )
    )
    context = {
        "pointing_masks": {
            "familiar_left_object": {
                "label": "familiar_left_object",
                "metadata_path": str(metadata),
                "mask_png": str(left_png),
                "mask_h5d": str(left_h5d),
                "overlay": str(left_overlay),
                "qa_status": "PENDING",
                "usable": False,
            },
            "novel_right_object": {
                "label": "novel_right_object",
                "metadata_path": str(metadata),
                "mask_png": str(right_png),
                "mask_h5d": str(right_h5d),
                "overlay": str(right_overlay),
                "qa_status": "PENDING",
                "usable": False,
            },
        },
        "pointing_results": {"mask_count": 2},
        "pointing_visual_qa": {
            "status": "pending",
            "kind": "masks",
            "image_paths": [
                str(combined),
                str(left_overlay),
                str(right_overlay),
            ],
            "metadata_path": str(metadata),
            "mask_records": [
                {
                    "labels": ["familiar_left_object"],
                    "paths": [str(left_png), str(left_h5d), str(left_overlay)],
                },
                {
                    "labels": ["novel_right_object"],
                    "paths": [str(right_png), str(right_h5d), str(right_overlay)],
                },
            ],
            "generated_mask_paths": [str(path) for path in generated],
        },
    }

    disposition = _update_pointing_visual_qa_after_inspection(
        context,
        images_to_analyze=[
            str(combined),
            str(left_overlay),
            str(right_overlay),
        ],
        response_data={"timestamp": "2026-07-30T00:00:00"},
        prompt_source="custom_prompt",
        analysis_goal="qa_segmentation_masks",
        analysis_result=(
            "Image 1:\nQA_STATUS: PARTIAL\nFAILURE_MODE: mask_bleed\n"
            "Image 2:\nQA_STATUS: FAIL\nFAILURE_MODE: mask_bleed\n"
            "Image 3:\nQA_STATUS: PASS\nFAILURE_MODE: none"
        ),
    )

    assert disposition["retained_masks"] == ["novel_right_object"]
    assert disposition["deleted_masks"] == ["familiar_left_object"]
    assert set(context["pointing_masks"]) == {"novel_right_object"}
    assert context["pointing_masks"]["novel_right_object"]["qa_status"] == "PASS"
    assert context["pointing_masks"]["novel_right_object"]["usable"] is True
    assert context["pointing_results"]["mask_count"] == 1
    assert context["pointing_visual_qa"]["status"] == "partial"
    assert context["pointing_visual_qa"]["retained_mask_labels"] == ["novel_right_object"]
    assert context["pointing_visual_qa"]["deleted_mask_labels"] == ["familiar_left_object"]

    for path in (combined, prompt_overlay, left_overlay, left_png, left_h5d):
        assert not path.exists()
    for path in (right_overlay, right_png, right_h5d):
        assert path.exists()

    sanitized = json.loads(metadata.read_text())
    assert [item["label"] for item in sanitized["segmentations"]] == ["novel_right_object"]
    assert sanitized["segmentation"]["label"] == "novel_right_object"
    assert sanitized["artifacts"]["segmentation_mask_png"] == str(right_png)
    assert sanitized["segmentation_qa"]["status"] == "PARTIAL"
    assert sanitized["segmentation_qa"]["per_mask"] == {
        "familiar_left_object": "FAIL",
        "novel_right_object": "PASS",
    }


def test_both_qa_keeps_passing_masks_when_point_overlay_fails(tmp_path):
    points_overlay = tmp_path / "points_overlay.png"
    left_overlay = tmp_path / "left_overlay.png"
    right_overlay = tmp_path / "right_overlay.png"
    left_mask = tmp_path / "left_mask.h5d"
    right_mask = tmp_path / "right_mask.h5d"
    for path in (
        points_overlay,
        left_overlay,
        right_overlay,
        left_mask,
        right_mask,
    ):
        path.write_bytes(b"generated")

    context = {
        "pointing_masks": {
            "left_object": {
                "label": "left_object",
                "mask_h5d": str(left_mask),
                "overlay": str(left_overlay),
                "qa_status": "PENDING",
                "usable": False,
            },
            "right_object": {
                "label": "right_object",
                "mask_h5d": str(right_mask),
                "overlay": str(right_overlay),
                "qa_status": "PENDING",
                "usable": False,
            },
        },
        "pointing_visual_qa": {
            "status": "pending",
            "kind": "both",
            "targets": ["arena_center"],
            "segmentation_targets": ["left_object", "right_object"],
            "image_paths": [
                str(points_overlay),
                str(left_overlay),
                str(right_overlay),
            ],
            "mask_records": [
                {
                    "labels": ["left_object"],
                    "paths": [str(left_mask), str(left_overlay)],
                },
                {
                    "labels": ["right_object"],
                    "paths": [str(right_mask), str(right_overlay)],
                },
            ],
            "generated_mask_paths": [
                str(left_mask),
                str(left_overlay),
                str(right_mask),
                str(right_overlay),
            ],
        },
    }

    disposition = _update_pointing_visual_qa_after_inspection(
        context,
        images_to_analyze=[
            str(points_overlay),
            str(left_overlay),
            str(right_overlay),
        ],
        response_data={"timestamp": "2026-07-30T00:00:00"},
        prompt_source="custom_prompt",
        analysis_goal="qa_pointing_outputs",
        analysis_result=(
            "Image 1:\nQA_STATUS: FAIL\nFAILURE_MODE: offset\n"
            "Image 2:\nQA_STATUS: PASS\nFAILURE_MODE: none\n"
            "Image 3:\nQA_STATUS: PASS\nFAILURE_MODE: none"
        ),
    )

    assert disposition["retained_masks"] == ["left_object", "right_object"]
    assert disposition["blocked_points"] == ["arena_center"]
    assert disposition["retained_points"] == []
    assert context["pointing_visual_qa"]["status"] == "partial"
    assert context["pointing_visual_qa"]["point_qa_status"] == "FAIL"
    assert all(mask["qa_status"] == "PASS" and mask["usable"] for mask in context["pointing_masks"].values())
    assert left_mask.exists()
    assert right_mask.exists()


def test_both_qa_retains_partial_points_with_passing_masks(tmp_path):
    points_overlay = tmp_path / "points_overlay.png"
    mask_overlay = tmp_path / "mask_overlay.png"
    mask_h5d = tmp_path / "object_mask.h5d"
    for path in (points_overlay, mask_overlay, mask_h5d):
        path.write_bytes(b"generated")

    context = {
        "pointing_masks": {
            "object": {
                "label": "object",
                "mask_h5d": str(mask_h5d),
                "overlay": str(mask_overlay),
                "qa_status": "PENDING",
                "usable": False,
            },
        },
        "pointing_visual_qa": {
            "status": "pending",
            "kind": "both",
            "targets": ["arena corner"],
            "segmentation_targets": ["object"],
            "image_paths": [str(points_overlay), str(mask_overlay)],
            "mask_records": [
                {
                    "labels": ["object"],
                    "paths": [str(mask_h5d), str(mask_overlay)],
                }
            ],
            "generated_mask_paths": [str(mask_h5d), str(mask_overlay)],
        },
    }

    disposition = _update_pointing_visual_qa_after_inspection(
        context,
        images_to_analyze=[str(points_overlay), str(mask_overlay)],
        response_data={"timestamp": "2026-07-30T00:00:00"},
        prompt_source="custom_prompt",
        analysis_goal="qa_pointing_outputs",
        analysis_result=(
            "Image 1:\nQA_STATUS: PARTIAL\nFAILURE_MODE: offset\n"
            "Image 2:\nQA_STATUS: PASS\nFAILURE_MODE: none"
        ),
    )

    assert disposition["retained_points"] == ["arena_corner"]
    assert disposition["limited_points"] == ["arena_corner"]
    assert disposition["blocked_points"] == []
    assert disposition["retained_masks"] == ["object"]
    gate = context["pointing_visual_qa"]
    assert gate["status"] == "partial"
    assert gate["usable"] is True
    assert gate["limited_point_labels"] == ["arena_corner"]


def test_visual_inspect_response_reports_selective_mask_cleanup(
    tmp_path,
    monkeypatch,
):
    left_overlay = tmp_path / "left_overlay.png"
    left_mask = tmp_path / "left_mask.h5d"
    right_overlay = tmp_path / "right_overlay.png"
    right_mask = tmp_path / "right_mask.h5d"
    for path in (left_overlay, left_mask, right_overlay, right_mask):
        path.write_bytes(b"generated")

    class FakeVLM:
        def invoke(self, _messages):
            return type(
                "Response",
                (),
                {
                    "content": (
                        "Image 1:\nQA_STATUS: FAIL\nFAILURE_MODE: mask_bleed\n"
                        "Image 2:\nQA_STATUS: PASS\nFAILURE_MODE: none"
                    )
                },
            )()

    monkeypatch.setattr(
        visual_inspect_module,
        "get_vlm_for_visual_inspection",
        lambda *_args, **_kwargs: FakeVLM(),
    )
    analysis_context = {
        "pointing_masks": {
            "left_object": {
                "label": "left_object",
                "mask_h5d": str(left_mask),
                "overlay": str(left_overlay),
                "qa_status": "PENDING",
                "usable": False,
            },
            "right_object": {
                "label": "right_object",
                "mask_h5d": str(right_mask),
                "overlay": str(right_overlay),
                "qa_status": "PENDING",
                "usable": False,
            },
        },
        "pointing_visual_qa": {
            "status": "pending",
            "kind": "masks",
            "image_paths": [str(left_overlay), str(right_overlay)],
            "mask_records": [
                {
                    "labels": ["left_object"],
                    "paths": [str(left_mask), str(left_overlay)],
                },
                {
                    "labels": ["right_object"],
                    "paths": [str(right_mask), str(right_overlay)],
                },
            ],
            "generated_mask_paths": [
                str(left_mask),
                str(left_overlay),
                str(right_mask),
                str(right_overlay),
            ],
            "custom_prompt": "Check each object mask.",
        },
    }

    command = visual_inspect_module.visual_inspect_tool.func(
        state={"analysis_data": {"analysis_context": analysis_context}},
        tool_call_id="selective-mask-qa",
        inspection_type="images",
        image_paths=[str(left_overlay), str(right_overlay)],
        analysis_goal="qa_segmentation_masks",
        custom_prompt="Check each object mask.",
    )
    message = command.update["messages"][0]

    assert "Retained usable mask(s): `right_object`" in message.content
    assert "Deleted failed mask(s): `left_object`" in message.content
    assert "rerun pointing only for the deleted mask(s)" in message.content
    assert message.artifact == [str(right_overlay)]
    assert not left_overlay.exists()
    assert right_overlay.exists()


def test_pending_pointing_qa_plan_overrides_agent_selected_rubric(tmp_path):
    mask_overlay = tmp_path / "mask.png"
    mask_overlay.write_bytes(b"mask")
    stored_prompt = "Check only the requested clean masks."
    analysis_data = {
        "analysis_context": {
            "pointing_visual_qa": {
                "status": "pending",
                "kind": "masks",
                "analysis_goal": "qa_segmentation_masks",
                "image_paths": [str(mask_overlay)],
                "custom_prompt": stored_prompt,
            }
        }
    }

    goal, prompt = _apply_pending_pointing_qa_plan(
        analysis_data,
        [str(mask_overlay)],
        "qa_grounding_anchors",
        "Check body-part anchors.",
    )

    assert goal == "qa_segmentation_masks"
    assert prompt == stored_prompt


def test_newest_paths_deduplicates_and_limits(tmp_path):
    old = tmp_path / "old.png"
    new = tmp_path / "new.png"
    old.write_bytes(b"old")
    new.write_bytes(b"new")

    os.utime(old, (1, 1))
    os.utime(new, (2, 2))
    selected = _newest_paths([str(old), str(new), str(new.resolve())], max_count=1)

    assert selected == [str(new)]


def test_analyze_visual_content_labels_multiple_images(tmp_path):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    first.write_bytes(b"first")
    second.write_bytes(b"second")

    class FakeVLM:
        def __init__(self):
            self.message = None

        def invoke(self, messages):
            self.message = messages[0]
            return type("Response", (), {"content": "ok"})()

    fake = FakeVLM()

    assert analyze_visual_content(fake, [str(first), str(second)], "Inspect these") == "ok"
    text_parts = [
        part["text"] for part in fake.message.content if isinstance(part, dict) and part.get("type") == "text"
    ]

    assert "Image 1: first.png" in text_parts
    assert "Image 2: second.png" in text_parts
    assert "report findings separately" in text_parts[0]


def test_analyze_visual_content_normalizes_structured_response_blocks(tmp_path):
    image = tmp_path / "overlay.png"
    image.write_bytes(b"image")
    reply = "QA_STATUS: PASS\nFAILURE_MODE: none\nREASON: points are aligned"

    class FakeVLM:
        def invoke(self, _messages):
            return type(
                "Response",
                (),
                {
                    "content": [
                        {
                            "type": "text",
                            "text": reply,
                            "annotations": [],
                        }
                    ]
                },
            )()

    assert (
        analyze_visual_content(
            FakeVLM(),
            [str(image)],
            "Inspect the overlay",
        )
        == reply
    )


def test_promote_visual_inspection_summary_uses_analysis_context():
    analysis_data = {
        "visual_inspection_context_summary": "old top-level duplicate",
        "analysis_context": {},
    }
    response_content = """## Visual Inspection Results

### Analysis Results:
The setup contains one albino mouse on a large white spherical treadmill inside a dark chamber.
The main visual cues are a bright white circle on the left and a bright white square on the right.

### Images Analyzed:
- frame_000000.png
"""

    _promote_visual_inspection_context_summary(analysis_data, response_content)

    assert "visual_inspection_context_summary" not in analysis_data
    assert "spherical treadmill" in analysis_data["analysis_context"]["visual_inspection_context_summary"]
    assert (
        "bright white circle on the left"
        in analysis_data["analysis_context"]["visual_inspection_context_summary"]
    )


def test_tracking_overlay_qa_rejects_unannotated_source_video(tmp_path):
    raw_video = tmp_path / "raw.mp4"
    raw_video.write_bytes(b"raw")

    error = _tracking_overlay_qa_input_error(
        {"video_path": str(raw_video), "analysis_context": {}},
        inspection_type="video_frames",
        video_path=str(raw_video),
        image_paths=None,
        analysis_goal="qa_tracking_overlay",
    )

    assert "Raw source frames cannot verify predicted keypoints" in error


def test_tracking_overlay_qa_allows_registered_rendered_video(tmp_path):
    rendered_video = tmp_path / "tracked_overlay.mp4"
    rendered_video.write_bytes(b"overlay")
    analysis_data = {
        "tracking_state": {"tracking_results": {"mouse.mp4": {"output_video": str(rendered_video)}}},
        "analysis_context": {},
    }

    error = _tracking_overlay_qa_input_error(
        analysis_data,
        inspection_type="video_frames",
        video_path=str(rendered_video),
        image_paths=None,
        analysis_goal="qa_tracking_overlay",
    )

    assert error is None


def test_saved_model_preview_rejects_temporal_tracking_qa(tmp_path):
    from tools.interactive.visual_inspect import _tracking_model_preview_qa_input_error

    preview = tmp_path / "saved_model_preview.jpg"
    preview.write_bytes(b"preview")
    analysis_data = {"analysis_context": {"tracking_model_previews": [{"preview_path": str(preview)}]}}

    error = _tracking_model_preview_qa_input_error(
        analysis_data,
        inspection_type="images",
        image_paths=[str(preview)],
        analysis_goal="qa_tracking_overlay",
    )

    assert "identity-free sparse predictions" in error
    assert "qa_tracking_model_preview" in error


def test_saved_model_preview_accepts_registered_identity_free_qa(tmp_path):
    from tools.interactive.visual_inspect import _tracking_model_preview_qa_input_error

    preview = tmp_path / "saved_model_preview.jpg"
    preview.write_bytes(b"preview")
    analysis_data = {"analysis_context": {"tracking_model_previews": [{"preview_path": str(preview)}]}}

    error = _tracking_model_preview_qa_input_error(
        analysis_data,
        inspection_type="images",
        image_paths=[str(preview)],
        analysis_goal="qa_tracking_model_preview",
    )

    assert error is None


# Frames
# Frame provenance and media errors in visual inspection.


@pytest.fixture
def capture(tmp_path, monkeypatch):
    monkeypatch.setattr(inspection, "__file__", str(tmp_path / "tools" / "interactive" / "visual_inspect.py"))
    video = tmp_path / "clip.avi"
    video.touch()
    decoder = Mock()
    decoder.isOpened.return_value = True
    decoder.get.side_effect = lambda key: 10 if key == cv2.CAP_PROP_FRAME_COUNT else 5
    decoder.read.return_value = (True, np.zeros((8, 8, 3), dtype=np.uint8))
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: decoder)
    return str(video), decoder


def test_frame_extraction_skips_out_of_range_requests(capture):
    video, decoder = capture
    frames = inspection.extract_video_frames(video, frame_indices=[-1, 2, 8, 10])
    assert [index for index, _ in frames] == [2, 8]
    assert decoder.read.call_count == 2
    decoder.release.assert_called_once()


def test_encoder_failure_releases_input_and_leaves_no_empty_image(capture, tmp_path, monkeypatch):
    video, decoder = capture
    monkeypatch.setattr(cv2, "imwrite", lambda *args: False)
    with pytest.raises(OSError, match="frame"):
        inspection.extract_video_frames(video, frame_indices=[1])
    decoder.release.assert_called_once()
    assert not list(tmp_path.rglob("*.png"))


def test_read_exception_releases_input(capture):
    video, decoder = capture
    decoder.read.side_effect = RuntimeError("cannot decode")
    with pytest.raises(RuntimeError, match="cannot decode"):
        inspection.extract_video_frames(video)
    decoder.release.assert_called_once()


def test_same_named_videos_keep_distinct_frame_files(capture, monkeypatch):
    video, _ = capture
    monkeypatch.setattr(inspection, "datetime", SimpleNamespace(now=lambda: datetime(2000, 1, 1)))
    dark = np.zeros((8, 8, 3), dtype=np.uint8)
    light = np.full_like(dark, 255)
    first = inspection.save_frame(dark, 2, video)
    second = inspection.save_frame(light, 2, str(Path(video).parent / "another" / "clip.avi"))
    assert first != second
    np.testing.assert_array_equal(cv2.imread(first), dark)
    np.testing.assert_array_equal(cv2.imread(second), light)


@pytest.fixture
def inspection_calls(tmp_path, monkeypatch):
    images = []
    for i in range(4):
        image = tmp_path / f"image_{i}.png"
        assert cv2.imwrite(str(image), np.zeros((16, 16, 3), dtype=np.uint8))
        images.append(str(image))
    analyze = Mock(return_value="QA_STATUS: PASS\nREASON: visible")
    monkeypatch.setattr(inspection, "resolve_video_reference", lambda *args: "clip.avi")
    monkeypatch.setattr(inspection, "extract_video_frames", lambda *args: [(2, images[0]), (7, images[1])])
    monkeypatch.setattr(inspection, "get_vlm_for_visual_inspection", lambda *args: object())
    monkeypatch.setattr(inspection, "analyze_visual_content", analyze)
    return images, analyze


def test_combined_discovery_records_only_frames_actually_sent(inspection_calls):
    images, analyze = inspection_calls
    data = {
        "discovery": {"active": True},
        "discovery_budget": {"max_vlm_calls": 1, "max_images_per_visual_call": 2},
    }
    result = inspection.visual_inspect_tool.func(
        state={"analysis_data": data},
        tool_call_id="limited",
        inspection_type="combined",
        frame_indices=[2, 7],
        image_paths=images[2:],
    )
    inspected = result.update["analysis_data"]["visual_inspection_results"]
    assert inspected["image_paths"] == analyze.call_args.args[1] == [images[0], images[-1]]
    assert inspected["frame_indices"] == [2]


def test_plot_lookup_accepts_single_artifact_path(inspection_calls):
    images, analyze = inspection_calls
    result = inspection.visual_inspect_tool.func(
        state={"analysis_data": {}, "messages": [SimpleNamespace(artifact=images[0], content="")]},
        tool_call_id="plot",
        inspection_type="plots",
    )
    assert result.update["messages"][0].status == "success"
    assert analyze.call_args.args[1] == [images[0]]


def test_image_resolution_does_not_accept_a_directory(tmp_path):
    directory = tmp_path / "missing.png"
    directory.mkdir()
    assert inspection.resolve_image_path(str(directory)) is None


@pytest.mark.parametrize("failure", ["encode", "provider", "empty"])
def test_failed_inspection_does_not_store_a_review(tmp_path, monkeypatch, failure):
    from core.analysis_sdk import AnalysisSDK
    from core.derived_artifact_registry import list_derived_artifacts

    image = tmp_path / "plot.png"
    assert cv2.imwrite(str(image), np.zeros((16, 16, 3), dtype=np.uint8))
    data = {"experiment_root": str(tmp_path)}
    AnalysisSDK(data).register_derived_artifact("plot", paths={"plot": str(image)})
    model = Mock()
    model.invoke.return_value = SimpleNamespace(content="QA_STATUS: PASS")
    if failure == "encode":
        monkeypatch.setattr(inspection, "encode_image_to_base64", Mock(side_effect=OSError("read failed")))
    elif failure == "provider":
        model.invoke.side_effect = RuntimeError("request failed")
    else:
        model.invoke.return_value = SimpleNamespace(content=[])
    monkeypatch.setattr(inspection, "get_vlm_for_visual_inspection", lambda *_: model)
    result = inspection.visual_inspect_tool.func(
        state={"analysis_data": data},
        tool_call_id="review",
        inspection_type="plots",
        image_paths=[str(image)],
        analysis_goal="qa_plot",
    )
    assert result.update["messages"][0].status == "error"
    assert "visual_inspection_results" not in result.update.get("analysis_data", {})
    (stored,) = list_derived_artifacts(data)
    assert not (stored.get("qa") or {}).get("history")
    if failure == "encode":
        model.invoke.assert_not_called()


def test_cached_review_is_specific_to_the_question(tmp_path, inspection_calls):
    from core.analysis_sdk import AnalysisSDK

    images, analyze = inspection_calls
    data = {"experiment_root": str(tmp_path)}
    AnalysisSDK(data).register_derived_artifact("plot", paths={"plot": images[0]})

    def review(question):
        return (
            inspection.visual_inspect_tool.func(
                state={"analysis_data": data},
                tool_call_id="review",
                inspection_type="plots",
                image_paths=images[:1],
                analysis_goal="qa_plot",
                custom_prompt=question,
            )
            .update["messages"][0]
            .content
        )

    assert "REUSED_UNCHANGED_QA" not in review("Are axes labeled?")
    assert "REUSED_UNCHANGED_QA" in review("Are axes labeled?")
    assert "REUSED_UNCHANGED_QA" not in review("Are error bars present?")
    assert analyze.call_count == 2


# Verdicts
# The visual-inspection QA contract: verdict emission, parsing, and the gate.
#
# Covers the producer (the contract appended to every VLM prompt), the parser
# shared with context compaction, and the pointing gate that now keys off the
# verdict instead of merely counting inspected images.


class FakeVLM:
    def __init__(self, reply="QA_STATUS: PASS\nREASON: looks right"):
        self.reply = reply
        self.message = None

    def invoke(self, messages):
        self.message = messages[0]
        return type("Response", (), {"content": self.reply})()


def _prompt_sent(vlm):
    return next(
        part["text"] for part in vlm.message.content if isinstance(part, dict) and part.get("type") == "text"
    )


def _gate(*paths, **extra):
    return {"pointing_visual_qa": {"status": "pending", "image_paths": [str(p) for p in paths], **extra}}


def _inspect(context, images, result, timestamp="2026-07-27T00:00:00"):
    _update_pointing_visual_qa_after_inspection(
        context,
        images_to_analyze=[str(i) for i in images],
        response_data={"timestamp": timestamp},
        prompt_source="custom_prompt",
        analysis_goal="qa_tracking_overlay",
        analysis_result=result,
    )
    return context["pointing_visual_qa"]


# The contract reaches the model
def test_every_prompt_carries_the_verdict_contract(tmp_path):
    image = tmp_path / "overlay.png"
    image.write_bytes(b"x")
    vlm = FakeVLM()

    analyze_visual_content(vlm, [str(image)], "Check the tracking overlay.")

    sent = _prompt_sent(vlm)
    assert "QA_STATUS: PASS | PARTIAL | FAIL | UNCERTAIN" in sent
    assert "FAILURE_MODE:" in sent
    assert "UNCERTAIN is a correct and preferred answer" in sent


def test_contract_is_not_duplicated_when_already_present(tmp_path):
    image = tmp_path / "overlay.png"
    image.write_bytes(b"x")
    vlm = FakeVLM()

    analyze_visual_content(vlm, [str(image)], "Reply with QA_STATUS: PASS or FAIL and nothing else.")

    assert _prompt_sent(vlm).count("WOULD_CHANGE_VERDICT") == 0


# Stage rubrics
def test_named_rubric_is_prepended_to_a_custom_prompt():
    out = _apply_stage_rubric("Check the left ear specifically.", "qa_tracking_overlay", None)

    assert "identity colour stays with the same animal" in out
    assert out.strip().endswith("Check the left ear specifically.")


def test_model_preview_rubric_overrides_temporal_identity_request():
    out = _apply_stage_rubric(
        "Check whether identities swap between these frames.",
        "qa_tracking_model_preview",
        "body-center localization",
    )

    assert "Identity does not exist in this preview" in out
    assert "Ignore any custom request to compare instance identity" in out
    assert out.strip().endswith("judge only per-frame detection coverage and semantic placement.")


def test_intended_use_makes_the_verdict_about_fitness():
    out = _apply_stage_rubric("base", "qa_tracking_overlay", "grooming bouts from nose-paw distance")

    assert "grooming bouts from nose-paw distance" in out
    assert "Judge fitness for that specific use" in out


def test_unknown_goal_leaves_the_prompt_untouched():
    assert _apply_stage_rubric("base prompt", "general_inspection", None) == "base prompt"


def test_every_rubric_states_requirements_and_failures():
    for name, text in QA_RUBRICS.items():
        assert "Must be true:" in text, name
        assert "Look for:" in text, name


def test_pointing_rubrics_reject_pixel_perfect_grading():
    pointing = QA_RUBRICS["qa_pointing_landmarks"]
    geometry = QA_RUBRICS["qa_geometry_landmarks"]

    assert "Do not require pixel-perfect placement" in pointing
    assert "materially affect" in pointing
    assert "accessible-surface boundary" in geometry
    assert "visual inset alone" in geometry


# Parsing
def test_verdict_is_parsed_from_the_contract_line():
    assert visual_inspect_qa_status("QA_STATUS: FAIL\nREASON: mask covers the wall") == "FAIL"


def test_worst_verdict_wins_across_multiple_images():
    reply = "Image 1:\nQA_STATUS: PASS\nImage 2:\nQA_STATUS: FAIL\nImage 3:\nQA_STATUS: PARTIAL"

    assert visual_inspect_qa_status(reply) == "FAIL"
    assert visual_inspect_qa_statuses(reply) == ["PASS", "FAIL", "PARTIAL"]


def test_bare_verdict_line_is_still_recognised():
    assert visual_inspect_qa_status("PARTIAL - the tail point drifts") == "PARTIAL"


def test_prose_without_a_verdict_is_unknown():
    assert visual_inspect_qa_status("The mouse appears to be well tracked throughout.") == "UNKNOWN"


# The gate
def test_gate_clears_only_when_every_image_passes(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    context = _gate(a, b)

    qa = _inspect(context, [a], "QA_STATUS: PASS")
    assert qa["status"] == "pending"
    assert qa["usable"] is False

    qa = _inspect(context, [b], "QA_STATUS: PASS")
    assert qa["status"] == "reviewed"
    assert qa["usable"] is True
    assert qa["verdict"] == "PASS"


def test_a_failed_inspection_does_not_clear_the_gate(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(b"a")

    qa = _inspect(_gate(image), [image], "QA_STATUS: FAIL\nFAILURE_MODE: mask_bleed")

    assert qa["status"] == "fail"
    assert qa["usable"] is False
    assert qa["verdict"] == "FAIL"


def test_an_earlier_failure_is_not_buried_by_a_later_pass(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    context = _gate(a, b)

    _inspect(context, [a], "QA_STATUS: FAIL\nFAILURE_MODE: wrong_object")
    qa = _inspect(context, [b], "QA_STATUS: PASS")

    assert qa["verdict"] == "FAIL"
    assert qa["status"] == "fail"
    assert qa["usable"] is False


def test_unreadable_verdict_is_treated_as_uncertain_not_as_a_pass(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(b"a")

    qa = _inspect(_gate(image), [image], "The tracking looks broadly reasonable to me.")

    assert qa["status"] == "uncertain"
    assert qa["usable"] is False


def test_verdict_is_recorded_on_the_inspection_record(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(b"a")

    qa = _inspect(_gate(image), [image], "QA_STATUS: PARTIAL\nREASON: tail point drifts late in the clip")

    assert qa["last_visual_inspection"]["verdict"] == "PARTIAL"
    assert "tail point drifts" in qa["last_visual_inspection"]["result_excerpt"]


# The verdict survives context compaction
@pytest.mark.parametrize(
    "statuses", [("PASS", "FAIL"), ("FAIL", "PASS"), ("PASS", "PARTIAL"), ("PASS", "PASS")]
)
def test_multi_image_context_keeps_identity_verdict_and_reason_together(statuses):
    content = (
        "### Analysis Results:\n"
        + "\n".join(
            f"### **Image {i}: candidate_{i}.png**\nQA_STATUS: {status}\n"
            f"FAILURE_MODE: {'wrong_part' if status == 'FAIL' else 'none'}\n"
            f"REASON: Explanation for candidate {i}.\nEVIDENCE: detail {i}.\n"
            for i, status in enumerate(statuses, 1)
        )
        + "\n### Images Analyzed:\n- candidate_1.png\n- candidate_2.png\n"
    )
    message = ToolMessage(content=content, tool_call_id="batch", name="visual_inspect_tool")
    rendered = prepare_messages_for_context([message])[0].content
    assert "mode=per_image_qa" in rendered
    for i, status in enumerate(statuses, 1):
        section = rendered.split(f"image=Image {i}: candidate_{i}.png\n", 1)[1].split("\nimage=", 1)[0]
        assert f"status={status}" in section
        assert f"reason=Explanation for candidate {i}." in section
        assert f"candidate {3 - i}." not in section
        assert ("failure_mode=wrong_part" in section) == (status == "FAIL")
    assert visual_inspect_qa_status(content) == visual_inspect_qa_status(message.content)
    assert message.content == content  # Prompt compaction cannot mutate the tool record.


def test_multi_image_missing_reason_does_not_borrow_next_image_explanation():
    message = ToolMessage(
        content=(
            "Frame 1\nQA_STATUS: FAIL\nFAILURE_MODE: occluded\n"
            "Frame 2\nQA_STATUS: PASS\nREASON: The second frame is clear.\n"
        ),
        tool_call_id="batch",
        name="visual_inspect_tool",
    )
    rendered = prepare_messages_for_context([message])[0].content
    first, second = rendered.split("image=Frame 2")
    assert "No REASON provided for this QA block." in first
    assert "second frame is clear" not in first
    assert "reason=The second frame is clear." in second


def test_older_active_turn_digest_preserves_both_candidate_verdicts():
    from core.message_utils import _midturn_visual_detail

    details = _midturn_visual_detail(
        "Image 1: a.png\nQA_STATUS: PASS\nREASON: Correct landmarks.\n"
        "Image 2: b.png\nQA_STATUS: FAIL\nREASON: Missing nose.\n"
    )
    assert "Image 1: a.png: QA_STATUS: PASS; REASON: Correct landmarks." in details[0]
    assert "Image 2: b.png: QA_STATUS: FAIL; REASON: Missing nose." in details[1]


def test_unlabelled_multi_image_verdicts_are_not_assigned_invented_image_identities():
    message = ToolMessage(
        content=("QA_STATUS: FAIL\nREASON: Off target.\nQA_STATUS: PASS\nREASON: On target.\n"),
        tool_call_id="batch",
        name="visual_inspect_tool",
    )
    rendered = prepare_messages_for_context([message])[0].content
    assert "image=Unlabelled QA block 1\nstatus=FAIL\nreason=Off target." in rendered
    assert "image=Unlabelled QA block 2\nstatus=PASS\nreason=On target." in rendered


def test_multi_image_compaction_retains_last_candidate_and_bounds_each_reason():
    message = ToolMessage(
        content="\n".join(
            f"Image {i}: candidate_{i}.png\nQA_STATUS: PASS\nREASON: " + "detail " * 200 for i in range(1, 17)
        ),
        tool_call_id="batch",
        name="visual_inspect_tool",
    )
    rendered = prepare_messages_for_context([message])[0].content
    assert rendered.count("\nimage=") == 16
    assert "image=Image 16: candidate_16.png" in rendered
    assert all(len(line) <= 270 for line in rendered.splitlines() if line.startswith("reason="))


def test_tool_error_is_not_downgraded_to_per_image_success():
    message = ToolMessage(
        content=("Image 1\nQA_STATUS: PASS\nREASON: A\nImage 2\nQA_STATUS: PASS\nREASON: B"),
        status="error",
        tool_call_id="batch",
        name="visual_inspect_tool",
    )
    rendered = prepare_messages_for_context([message])[0].content
    assert "status=ERROR" in rendered
    assert "mode=per_image_qa" not in rendered


def test_verdict_survives_into_the_model_context():
    message = ToolMessage(
        content="QA_STATUS: FAIL\nFAILURE_MODE: identity_swap\nREASON: the two mice exchange colours at the contact\n"
        + "filler detail. " * 400,
        tool_call_id="call-1",
        name="visual_inspect_tool",
    )

    prepared = prepare_messages_for_context([message])

    rendered = prepared[0].content
    assert "VISUAL_INSPECTION_RESULT" in rendered
    assert "status=FAIL" in rendered
    assert len(rendered) < 400


def test_compaction_carries_failure_mode_and_the_real_reason():
    from core.message_utils import visual_inspect_failure_mode

    message = ToolMessage(
        content=(
            "QA_STATUS: FAIL\n"
            "FAILURE_MODE: identity_swap\n"
            "REASON: The two animals exchange marker colours during the contact bout.\n"
            "EVIDENCE: The blue nose marker sits on the larger animal afterwards.\n"
            "WOULD_CHANGE_VERDICT: Frames showing each colour back on its original animal.\n"
        )
        + "incidental description. " * 300,
        tool_call_id="call-1",
        name="visual_inspect_tool",
    )

    rendered = prepare_messages_for_context([message])[0].content

    assert "failure_mode=identity_swap" in rendered
    assert "exchange marker colours" in rendered
    # EVIDENCE / WOULD_CHANGE_VERDICT are for the human record, not the prompt.
    assert "WOULD_CHANGE_VERDICT" not in rendered
    assert len(rendered) < 400
    assert visual_inspect_failure_mode("QA_STATUS: PASS\nFAILURE_MODE: none") == ""
