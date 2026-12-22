"""Point review and pointing in several videos."""

import copy
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

import behaveagent_qt.main_window as main_window_module
from core.mask_store import open_mask_array, save_mask_h5d
from core.pointing_review import (
    REVIEWED_POINTING_ROLE,
    PointingReviewError,
    apply_pointing_review_approval,
    build_multi_pointing_review_request,
    build_pointing_review_bundle,
    build_pointing_review_request,
    extract_mask_polygon,
    load_pointing_review_bundle,
    load_pointing_review_dialog_entries,
    rasterize_polygon_mask,
)
from core.review_queue import ReviewQueue
from core.state_utils import get_pending_action, pending_action_requires_review
from tools.interactive.corner_geometry import build_corner_contact_sheets, check_corner_quads, corner_key
from tools.interactive.pointing_tool import PointingTool, _normalize_target_specs

# Point review


_APP = None


def _app():
    global _APP
    from PyQt6.QtWidgets import QApplication

    _APP = QApplication.instance() or QApplication([])
    return _APP


def _mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    intersection = np.logical_and(first > 0, second > 0).sum()
    union = np.logical_or(first > 0, second > 0).sum()
    return float(intersection) / float(max(union, 1))


def _fake_pointing_result(tmp_path: Path) -> tuple[dict, np.ndarray]:
    """Write a realistic single-frame pointing artifact set to disk."""
    frame = np.full((60, 80, 3), 30, dtype=np.uint8)
    source_png = tmp_path / "frame_source.png"
    cv2.imwrite(str(source_png), frame)

    mask = np.zeros((60, 80), dtype=np.uint8)
    cv2.circle(mask, (40, 30), 12, 1, -1)
    mask_png = tmp_path / "frame_left_object_mask.png"
    mask_h5d = tmp_path / "frame_left_object_mask.h5d"
    overlay_png = tmp_path / "frame_left_object_segmentation_overlay.png"
    combined_png = tmp_path / "frame_segmentation_overlay.png"
    points_overlay = tmp_path / "frame_points_overlay.png"
    cv2.imwrite(str(mask_png), mask * 255)
    save_mask_h5d(str(mask_h5d), masks=mask)
    for path in (overlay_png, combined_png, points_overlay):
        cv2.imwrite(str(path), frame)

    segmentation = {
        "target": "left object",
        "label": "left_object",
        "area_px": int(mask.sum()),
        "bbox_xyxy": [28, 18, 52, 42],
        "centroid_px": [40.0, 30.0],
        "artifacts": {
            "segmentation_overlay": str(overlay_png),
            "segmentation_mask_png": str(mask_png),
            "segmentation_mask_h5d": str(mask_h5d),
        },
    }
    metadata = {
        "request": {
            "image_path": str(source_png),
            "resolved_media_path": str(source_png),
            "frame_index": 0,
            "targets": [{"name": "left_object", "description": "left object"}],
            "segmentation_targets": [{"name": "left_object", "description": "left object"}],
        },
        "media": {
            "source_type": "image",
            "source_path": str(source_png),
            "frame_index": 0,
        },
        "grounding_backend": "seedvl",
        "targets": [
            {
                "label": "left_object",
                "description": "left object",
                "requested_target": "left_object",
                "x_px": 40.0,
                "y_px": 30.0,
                "x_norm_999": 505.0,
                "y_norm_999": 508.0,
                "missing": False,
            }
        ],
        "returned_points": [],
        "segmentations": [segmentation],
        "segmentation": dict(segmentation),
        "artifacts": {
            "source_image": str(source_png),
            "points_overlay": str(points_overlay),
            "segmentation_prompt_overlay": None,
            "segmentation_overlay": str(combined_png),
            "segmentation_mask_png": str(mask_png),
            "segmentation_mask_h5d": str(mask_h5d),
            "segmentations": [dict(segmentation["artifacts"])],
        },
    }
    metadata_path = tmp_path / "frame_metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    result = {
        "media_path": str(source_png),
        "metadata": metadata,
        "metadata_path": str(metadata_path),
        "artifacts": [str(source_png), str(metadata_path)],
    }
    return result, mask


def _analysis_context_for(result: dict) -> dict:
    metadata_path = result["metadata_path"]
    media_path = result["media_path"]
    return {
        "pointing_points": {
            "left_object": {
                "label": "left_object",
                "x_px": 40.0,
                "y_px": 30.0,
                "missing": False,
                "qa_status": "PENDING",
                "usable": False,
                "metadata_path": metadata_path,
                "media_path": media_path,
            }
        },
        "pointing_masks": {
            "left_object": {
                "label": "left_object",
                "target": "left object",
                "area_px": 400,
                "qa_status": "PENDING",
                "usable": False,
                "metadata_path": metadata_path,
                "media_path": media_path,
            }
        },
        "pointing_visual_qa": {
            "status": "pending",
            "kind": "both",
            "analysis_goal": "qa_segmentation_masks",
            "image_paths": [],
            "metadata_path": metadata_path,
            "media_path": media_path,
            "targets": ["left_object"],
            "segmentation_targets": ["left object"],
            "image_roles": [],
            "mask_records": [
                {
                    "labels": ["left_object"],
                    "paths": [
                        result["metadata"]["artifacts"]["segmentation_mask_h5d"],
                        result["metadata"]["artifacts"]["segmentation_mask_png"],
                    ],
                }
            ],
            "generated_mask_paths": [],
            "custom_prompt": "",
        },
    }


def test_polygon_roundtrip_preserves_synthetic_blob_iou():
    mask = np.zeros((120, 160), dtype=np.uint8)
    cv2.ellipse(mask, (80, 60), (40, 25), 30, 0, 360, 1, -1)
    cv2.circle(mask, (55, 45), 14, 1, -1)

    polygon = extract_mask_polygon(mask)
    restored = rasterize_polygon_mask(polygon, width=160, height=120)

    assert len(polygon) >= 3
    assert _mask_iou(mask, restored) > 0.95


def test_pending_action_type_is_review_class():
    assert pending_action_requires_review("pointing_review") is True


def test_pointing_tool_creates_review_bundle_when_setting_on(monkeypatch, tmp_path):
    import interactive_tools as interactive_tools_module

    result, _mask = _fake_pointing_result(tmp_path)

    class _FakePointingTool:
        def __init__(self, **_kwargs):
            pass

        def run(self, **_kwargs):
            return result

    monkeypatch.setattr(interactive_tools_module, "PointingTool", _FakePointingTool)
    state = {
        "analysis_data": {
            "review_anchors_before_tracking": True,
            "analysis_context": {},
        }
    }

    command = interactive_tools_module.pointing_tool.func(
        state=state,
        tool_call_id="point-call",
        image_path=str(tmp_path / "frame_source.png"),
        targets=["left object"],
        segmentation_targets=["left object"],
    )

    analysis_data = command.update["analysis_data"]
    pending = get_pending_action(analysis_data, "pointing_review")
    assert isinstance(pending, dict)
    assert pending["pointing_review_required"] is True
    assert pending["mode"] == "pointing"
    bundle = load_pointing_review_bundle(pending["review_bundle_path"])
    assert bundle["metadata_path"] == result["metadata_path"]
    assert bundle["points"][0]["label"] == "left_object"
    assert bundle["points"][0]["x_px"] == 40.0
    assert bundle["points"][0]["missing"] is False
    assert len(bundle["polygons"]) == 1
    assert bundle["polygons"][0]["label"] == "left_object"
    assert len(bundle["polygons"][0]["points"]) >= 3

    content = command.update["messages"][0].content
    assert "Manual review: required" in content
    assert "do NOT run `visual_inspect_tool`" in content
    assert 'inspection_type="images"' not in content


def test_pointing_tool_skips_review_bundle_when_setting_off(monkeypatch, tmp_path):
    import interactive_tools as interactive_tools_module

    result, _mask = _fake_pointing_result(tmp_path)

    class _FakePointingTool:
        def __init__(self, **_kwargs):
            pass

        def run(self, **_kwargs):
            return result

    monkeypatch.setattr(interactive_tools_module, "PointingTool", _FakePointingTool)
    state = {"analysis_data": {"analysis_context": {}}}

    command = interactive_tools_module.pointing_tool.func(
        state=state,
        tool_call_id="point-call",
        image_path=str(tmp_path / "frame_source.png"),
        targets=["left object"],
        segmentation_targets=["left object"],
    )

    analysis_data = command.update["analysis_data"]
    assert get_pending_action(analysis_data, "pointing_review") is None
    assert not (tmp_path / "frame_review_bundle.json").exists()
    assert "Manual review: required" not in command.update["messages"][0].content


def test_pointing_tool_blocks_new_runs_while_review_pending(monkeypatch):
    import interactive_tools as interactive_tools_module

    state = {
        "analysis_data": {
            "pending_actions": {
                "pointing_review": {
                    "pointing_review_required": True,
                    "pending_action_type": "pointing_review",
                    "message": "Pointing review is waiting.",
                }
            }
        }
    }

    command = interactive_tools_module.pointing_tool.func(
        state=state,
        tool_call_id="point-call",
        image_path="frame.png",
        targets=["left object"],
    )

    assert command.update["messages"][0].content == "Pointing review is waiting."


@pytest.mark.parametrize("from_editor", [False, True])
def test_accepting_an_unedited_polygon_keeps_holes_and_all_components(tmp_path, from_editor):
    result, mask = _fake_pointing_result(tmp_path)
    mask[29:32, 39:42] = 0
    mask[10:15, 10:15] = 1
    files = result["metadata"]["artifacts"]
    cv2.imwrite(files["segmentation_mask_png"], mask * 255)
    save_mask_h5d(files["segmentation_mask_h5d"], masks=mask)
    bundle, path = build_pointing_review_bundle(result)
    request = build_pointing_review_request(bundle, path)
    corrected = {"polygons": bundle["polygons"]} if from_editor else None

    apply_pointing_review_approval({"experiment_root": str(tmp_path)}, request, corrected)

    png = cv2.imread(files["segmentation_mask_png"], cv2.IMREAD_GRAYSCALE)
    np.testing.assert_array_equal(png, mask * 255)
    with open_mask_array(files["segmentation_mask_h5d"]) as saved:
        np.testing.assert_array_equal(saved[:], mask)
    metadata = json.loads(Path(result["metadata_path"]).read_text())
    assert metadata["segmentation"]["area_px"] == int(mask.sum())


def test_corrected_point_is_redrawn_on_the_saved_preview(tmp_path):
    from tools.interactive.pointing_tool import _draw_points_overlay

    result, _ = _fake_pointing_result(tmp_path)
    bundle, path = build_pointing_review_bundle(result)
    request = build_pointing_review_request(bundle, path)
    point = {"label": "left_object", "x_px": 12.0, "y_px": 23.0}
    apply_pointing_review_approval({"experiment_root": str(tmp_path)}, request, {"points": [point]})

    frame = cv2.imread(bundle["image_path"])
    actual = cv2.imread(result["metadata"]["artifacts"]["points_overlay"])
    np.testing.assert_array_equal(actual, _draw_points_overlay(frame, [point]))


def test_review_updates_matched_model_label_and_preserves_the_qa_layout(tmp_path):
    from tools.interactive.overlay_style import MASK_QA_LAYOUT

    result, _ = _fake_pointing_result(tmp_path)
    metadata = result["metadata"]
    metadata["returned_points"] = [
        {"label": "left_mug", "matched_requested_label": "left_object", "x_px": 40.0, "y_px": 30.0}
    ]
    metadata["segmentations"][0]["artifacts"]["segmentation_overlay_layout"] = MASK_QA_LAYOUT
    path = Path(result["metadata_path"])
    path.write_text(json.dumps(metadata))
    bundle, bundle_path = build_pointing_review_bundle(result)
    request = build_pointing_review_request(bundle, bundle_path)
    point = {"label": "left_object", "x_px": 12.0, "y_px": 23.0}
    context = _analysis_context_for(result)
    apply_pointing_review_approval(
        {"experiment_root": str(tmp_path), "analysis_context": context},
        request,
        {"points": [point]},
    )

    reviewed = json.loads(path.read_text())["returned_points"][0]
    assert (reviewed["x_px"], reviewed["y_px"]) == (12.0, 23.0)
    assert reviewed["qa_status"] == "PASS"
    panel = cv2.imread(bundle["polygons"][0]["overlay"])
    assert panel.shape[1] >= 3 * bundle["image_width"]


def test_failed_review_mask_write_keeps_previous_image_and_pending_state(tmp_path, monkeypatch):
    from core.media_review import MediaReviewError

    result, _ = _fake_pointing_result(tmp_path)
    bundle, bundle_path = build_pointing_review_bundle(result)
    request = build_pointing_review_request(bundle, bundle_path)
    context = _analysis_context_for(result)
    state = {"experiment_root": str(tmp_path), "analysis_context": context}
    original = copy.deepcopy(context)
    mask_path = Path(bundle["polygons"][0]["mask_png"])
    preserved = mask_path.read_bytes()
    corrected = {"points": [{"label": "left_object", "x_px": 15.0, "y_px": 6.0}]}

    def failed_write(path, image):
        Path(path).write_bytes(b"incomplete")
        return False

    monkeypatch.setattr(cv2, "imwrite", failed_write)
    with pytest.raises(MediaReviewError):
        apply_pointing_review_approval(state, request, corrected)

    assert mask_path.read_bytes() == preserved
    assert context == original
    assert not list(mask_path.parent.glob(f".{mask_path.stem}.*.png"))


def test_apply_approval_updates_points_masks_and_qa(tmp_path):
    result, _original_mask = _fake_pointing_result(tmp_path)
    bundle, bundle_path = build_pointing_review_bundle(result)
    request = build_pointing_review_request(bundle, bundle_path)
    analysis_data = {
        "experiment_root": str(tmp_path),
        "analysis_context": _analysis_context_for(result),
    }

    rectangle = [[10.0, 10.0], [60.0, 10.0], [60.0, 50.0], [10.0, 50.0]]
    corrected = {
        "image_width": 80,
        "image_height": 60,
        "points": [{"label": "left_object", "x_px": 11.0, "y_px": 22.0, "missing": False}],
        "polygons": [
            {
                "label": "left_object",
                "points": rectangle,
                "mask_png": bundle["polygons"][0]["mask_png"],
                "mask_h5d": bundle["polygons"][0]["mask_h5d"],
                "overlay": bundle["polygons"][0]["overlay"],
            }
        ],
    }

    summary = apply_pointing_review_approval(analysis_data, request, corrected)

    assert summary["points_updated"] == 1
    assert summary["masks_updated"] == 1
    assert len(summary["accepted_geometry_ids"]) == 2

    context = analysis_data["analysis_context"]
    point = context["pointing_points"]["left_object"]
    assert point["x_px"] == 11.0
    assert point["y_px"] == 22.0
    assert point["missing"] is False
    assert point["qa_status"] == "PASS"
    assert point["usable"] is True

    mask_entry = context["pointing_masks"]["left_object"]
    assert mask_entry["usable"] is True
    assert mask_entry["qa_status"] == "PASS"

    gate = context["pointing_visual_qa"]
    assert gate["status"] == "reviewed"
    assert gate["verdict"] == "PASS"
    assert gate["usable"] is True
    assert gate["method"] == "manual_review"
    accepted = context["accepted_geometries"]
    assert {item["kind"] for item in accepted.values()} == {
        "reviewed_point_set",
        "region_mask",
    }

    expected_mask = rasterize_polygon_mask(rectangle, width=80, height=60)
    with open_mask_array(bundle["polygons"][0]["mask_h5d"]) as stored:
        stored_mask = (np.asarray(stored) > 0).astype(np.uint8)
    assert _mask_iou(stored_mask, expected_mask) > 0.99
    png_mask = cv2.imread(bundle["polygons"][0]["mask_png"], cv2.IMREAD_GRAYSCALE)
    assert _mask_iou((png_mask > 0).astype(np.uint8), expected_mask) > 0.99

    metadata = json.loads(Path(result["metadata_path"]).read_text())
    assert metadata["manually_reviewed"] is True
    assert metadata["manual_review"]["method"] == "manual_review"
    assert metadata["manual_review"]["revision"] == 1
    target_row = metadata["targets"][0]
    assert target_row["x_px"] == 11.0
    assert target_row["missing"] is False
    assert target_row["qa_status"] == "PASS"
    assert target_row["usable"] is True
    seg_row = metadata["segmentations"][0]
    assert seg_row["manually_reviewed"] is True
    assert seg_row["area_px"] == int(expected_mask.sum())


def test_pointing_review_queue_transitions(tmp_path):
    result, _mask = _fake_pointing_result(tmp_path)
    bundle, bundle_path = build_pointing_review_bundle(result)
    request = build_pointing_review_request(bundle, bundle_path)
    queue = ReviewQueue(tmp_path / "reviews")

    review = queue.enqueue("pointing_review", request, actor="test")
    assert review["status"] == "pending"
    source_paths = {item["path"] for item in review["source_artifacts"]}
    assert str(Path(bundle_path).resolve()) in source_paths

    duplicate = queue.enqueue("pointing_review", request, actor="test")
    assert duplicate["id"] == review["id"]

    lease = queue.claim_edit(review["id"], expected_revision=review["revision"], actor="editor")
    assert lease is not None
    corrected_path = tmp_path / "corrected.json"
    corrected_path.write_text(json.dumps({"points": [], "polygons": []}), encoding="utf-8")
    approved = queue.approve(
        review["id"],
        expected_revision=lease.manifest["revision"],
        corrected_artifacts=[
            {
                "path": corrected_path,
                "role": REVIEWED_POINTING_ROLE,
                "metadata": {},
            }
        ],
        actor="editor",
    )
    lease.release()
    correction = approved["corrected_artifacts"][0]
    assert correction["role"] == REVIEWED_POINTING_ROLE
    assert Path(correction["path"]).is_relative_to(queue.review_dir(review["id"]))

    resume = queue.claim_resume(review["id"], expected_revision=approved["revision"], actor="agent")
    assert resume is not None
    resumed = queue.mark_resumed(
        review["id"],
        expected_revision=resume.manifest["revision"],
        actor="agent",
        result={"status": "applied"},
    )
    resume.release()
    assert resumed["status"] == "resumed"


def _pointing_dialog(tmp_path):
    _app()
    from behaveagent_qt.widgets.anchor_review_dialog import AnchorReviewDialog

    frame = np.full((60, 80, 3), 25, dtype=np.uint8)
    image_path = tmp_path / "review_frame.png"
    cv2.imwrite(str(image_path), frame)
    dialog = AnchorReviewDialog(
        video_path=str(image_path),
        frame_indices=[0],
        label_order=[],
        anchor_coords_path=None,
        mode="pointing",
        image_path=str(image_path),
        points=[
            {"label": "left_object", "x_px": 10.0, "y_px": 12.0, "missing": False},
            {"label": "gone", "x_px": None, "y_px": None, "missing": True},
        ],
        polygons=[
            {
                "label": "left_object",
                "points": [[10, 10], [50, 10], [50, 40], [10, 40]],
                "mask_png": str(tmp_path / "mask.png"),
            }
        ],
    )
    dialog.view.resetTransform()
    return dialog


def test_pointing_dialog_polygon_vertex_editing(tmp_path):
    from PyQt6.QtCore import QPointF

    dialog = _pointing_dialog(tmp_path)

    assert dialog.mode == "pointing"
    assert dialog.polygon_hint_label is not None
    assert "Double-click" in dialog.polygon_hint_label.text()
    assert len(dialog.polygon_vertex_items[0]) == 4

    dialog.polygon_vertex_items[0][0].setPos(QPointF(5.0, 6.0))
    assert dialog.edited_polygons[0]["points"][0] == [5.0, 6.0]

    assert dialog.insert_polygon_vertex(30.0, 10.0) is True
    assert len(dialog.edited_polygons[0]["points"]) == 5
    assert len(dialog.polygon_vertex_items[0]) == 5

    assert dialog.insert_polygon_vertex(75.0, 58.0) is False

    dialog.delete_nearest_point(30.0, 10.0)
    assert len(dialog.edited_polygons[0]["points"]) == 4

    polygons = dialog.reviewed_polygons()
    assert polygons[0]["label"] == "left_object"
    assert polygons[0]["mask_png"] == str(tmp_path / "mask.png")


def test_pointing_dialog_points_and_saved_corrections(tmp_path):
    dialog = _pointing_dialog(tmp_path)

    initial = {item["label"]: item for item in dialog.reviewed_points()}
    assert initial["left_object"]["x_px"] == 10.0
    assert initial["gone"]["missing"] is True

    dialog.set_active_label("gone")
    dialog.place_or_move_active_label(70.0, 55.0)
    reviewed = {item["label"]: item for item in dialog.reviewed_points()}
    assert reviewed["gone"]["missing"] is False
    assert reviewed["gone"]["x_px"] == 70.0

    saved_path = dialog.save_reviewed_pointing(tmp_path / "nested" / "corrections.json")
    payload = json.loads(Path(saved_path).read_text())
    assert payload["kind"] == "pointing_review_corrections"
    assert payload["image_width"] == 80
    assert payload["image_height"] == 60
    assert {item["label"] for item in payload["points"]} == {
        "left_object",
        "gone",
    }
    assert len(payload["polygons"][0]["points"]) == 4


def test_pointing_dialog_does_not_change_anchor_mode_defaults(tmp_path, monkeypatch):
    _app()
    from behaveagent_qt.widgets.anchor_review_dialog import AnchorReviewDialog

    coords_path = tmp_path / "anchors.npy"
    np.save(coords_path, np.full((1, 2), np.nan, dtype=np.float32))
    monkeypatch.setattr(
        AnchorReviewDialog,
        "_load_sampled_frames",
        lambda self: [np.zeros((80, 100, 3), dtype=np.uint8)],
    )
    dialog = AnchorReviewDialog(
        video_path=str(tmp_path / "fake.mp4"),
        frame_indices=[0],
        label_order=["nose"],
        anchor_coords_path=str(coords_path),
    )

    assert dialog.mode == "anchor"
    assert dialog.edited_polygons == []
    assert dialog.polygon_hint_label is None
    assert dialog.windowTitle() == "Review anchors"


class _GuiStatusBar:
    def __init__(self):
        self.messages = []

    def showMessage(self, message):
        self.messages.append(message)


class _GuiWorker:
    def isRunning(self):
        return False


def _window_with_pointing_review(tmp_path):
    MainWindow = main_window_module.MainWindow

    experiment_root = tmp_path / "experiment"
    ltm = experiment_root / "long_term_memory"
    ltm.mkdir(parents=True)
    artifact_dir = experiment_root / "pointing"
    artifact_dir.mkdir()
    result, _mask = _fake_pointing_result(artifact_dir)
    bundle, bundle_path = build_pointing_review_bundle(result)
    request = build_pointing_review_request(bundle, bundle_path)

    window = MainWindow.__new__(MainWindow)
    window.current_experiment_id = "experiment"
    window.final_state = {
        "messages": [],
        "analysis_data": {
            "experiment_id": "experiment",
            "experiment_root": str(experiment_root),
            "long_term_memory_dir": str(ltm),
            "pending_actions": {"pointing_review": copy.deepcopy(request)},
            "analysis_context": _analysis_context_for(result),
        },
    }
    window.graph_worker = _GuiWorker()
    window.status_bar = _GuiStatusBar()
    window._handling_anchor_review = False
    window._handling_pointing_review = False
    window._accept_worker_signals = True
    window._persist_anchor_review_session_checkpoint = lambda _reason: None
    return window, request, result, bundle


class _AcceptedPointingDialog:
    def deleteLater(self):
        self.released = True

    def __init__(self, **kwargs):
        self._points = list(kwargs.get("points") or [])
        self._polygons = list(kwargs.get("polygons") or [])

    def exec(self):
        from PyQt6.QtWidgets import QDialog

        return QDialog.DialogCode.Accepted

    def save_reviewed_pointing(self, output_path):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        corrected_polygons = []
        for polygon in self._polygons:
            entry = dict(polygon)
            entry["points"] = [[15.0, 15.0], [55.0, 15.0], [55.0, 45.0], [15.0, 45.0]]
            corrected_polygons.append(entry)
        payload = {
            "version": 1,
            "kind": "pointing_review_corrections",
            "image_width": 80,
            "image_height": 60,
            "points": [
                {
                    "label": "left_object",
                    "x_px": 5.0,
                    "y_px": 6.0,
                    "missing": False,
                }
            ],
            "polygons": corrected_polygons,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)


class _RejectedPointingDialog(_AcceptedPointingDialog):
    def exec(self):
        from PyQt6.QtWidgets import QDialog

        return QDialog.DialogCode.Rejected


def test_gui_pointing_review_approval_applies_and_marks_resumed(tmp_path, monkeypatch):
    MainWindow = main_window_module.MainWindow
    window, _request, _result, bundle = _window_with_pointing_review(tmp_path)
    monkeypatch.setattr(main_window_module, "AnchorReviewDialog", _AcceptedPointingDialog)

    MainWindow._maybe_run_pointing_review(window)

    analysis_data = window.final_state["analysis_data"]
    queue = ReviewQueue.from_analysis_data(analysis_data)
    manifests = queue.list_reviews(action_type="pointing_review")
    assert len(manifests) == 1
    assert manifests[0]["status"] == "resumed"

    assert get_pending_action(analysis_data, "pointing_review") is None
    assert analysis_data.get("review_manifest_bindings", {}).get("pointing_review") is None
    commit = analysis_data["review_continuation_commits"][manifests[0]["id"]]
    assert commit["action_type"] == "pointing_review"
    assert commit["resolved"] is True

    context = analysis_data["analysis_context"]
    point = context["pointing_points"]["left_object"]
    assert point["x_px"] == 5.0
    assert point["usable"] is True
    assert point["qa_status"] == "PASS"
    gate = context["pointing_visual_qa"]
    assert gate["status"] == "reviewed"
    assert gate["verdict"] == "PASS"
    assert gate["method"] == "manual_review"
    assert gate["usable"] is True

    expected_mask = rasterize_polygon_mask(
        [[15.0, 15.0], [55.0, 15.0], [55.0, 45.0], [15.0, 45.0]],
        width=80,
        height=60,
    )
    with open_mask_array(bundle["polygons"][0]["mask_h5d"]) as stored:
        stored_mask = (np.asarray(stored) > 0).astype(np.uint8)
    assert _mask_iou(stored_mask, expected_mask) > 0.99


def test_gui_pointing_review_rejection_clears_gate_and_keeps_outputs_blocked(tmp_path, monkeypatch):
    MainWindow = main_window_module.MainWindow
    window, _request, _result, _bundle = _window_with_pointing_review(tmp_path)
    monkeypatch.setattr(main_window_module, "AnchorReviewDialog", _RejectedPointingDialog)
    from PyQt6.QtWidgets import QMessageBox

    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_args, **_kwargs: QMessageBox.StandardButton.Yes,
    )

    MainWindow._maybe_run_pointing_review(window)

    analysis_data = window.final_state["analysis_data"]
    queue = ReviewQueue.from_analysis_data(analysis_data)
    manifest = queue.list_reviews(action_type="pointing_review")[0]
    assert manifest["status"] == "rejected"
    assert get_pending_action(analysis_data, "pointing_review") is None
    assert analysis_data.get("review_manifest_bindings", {}).get("pointing_review") is None

    context = analysis_data["analysis_context"]
    assert context["pointing_points"]["left_object"]["usable"] is False
    assert context["pointing_masks"]["left_object"]["usable"] is False
    assert context["pointing_visual_qa"]["status"] == "pending"


def _write_minimal_bundle(tmp_path: Path, name: str) -> str:
    image_path = tmp_path / f"{name}.png"
    cv2.imwrite(str(image_path), np.zeros((8, 8, 3), dtype=np.uint8))
    bundle_path = tmp_path / f"{name}_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "kind": "pointing_review",
                "image_path": str(image_path),
                "media_path": str(image_path),
                "points": [{"label": "corner", "x_px": 2.0, "y_px": 3.0}],
                "polygons": [],
            }
        ),
        encoding="utf-8",
    )
    return str(bundle_path)


def test_dialog_entries_skip_unloadable_videos(tmp_path):
    from core.pointing_review import load_pointing_review_dialog_entries

    good = _write_minimal_bundle(tmp_path, "good")
    request = {
        "entries": [
            {"display_name": "good.mp4", "review_bundle_path": good},
            {"display_name": "broken.mp4", "review_bundle_path": str(tmp_path / "missing.json")},
            {"_truncated_items": 18},
        ]
    }

    entries = load_pointing_review_dialog_entries(request)

    assert [e["display_name"] for e in entries] == ["good.mp4"]
    assert entries[0]["points"][0]["label"] == "corner"


def test_dialog_entries_raise_when_nothing_loads(tmp_path):
    from core.pointing_review import (
        PointingReviewError,
        load_pointing_review_dialog_entries,
    )

    request = {
        "entries": [
            {"display_name": "broken.mp4", "review_bundle_path": str(tmp_path / "gone.json")},
        ]
    }

    with pytest.raises(PointingReviewError, match=r"broken\.mp4"):
        load_pointing_review_dialog_entries(request)


# Several videos


_VIDEO_FRAME_SEED = {"vid_a.mp4": 10, "vid_b.mp4": 20, "vid_c.mp4": 30}


def _install_fake_pointing_backend(monkeypatch, failing_videos=()):
    failing = {str(name) for name in failing_videos}

    def fake_resolve_media_path(self, image_path, analysis_data):
        name = os.path.basename(str(image_path))
        if name in failing:
            raise RuntimeError(f"Could not resolve media path: {image_path}")
        return f"/fake/videos/{name}"

    def fake_load_image_or_frame(self, media_path, frame_index=0):
        seed = _VIDEO_FRAME_SEED.get(os.path.basename(str(media_path)), 0)
        frame = np.full((60, 80, 3), seed, dtype=np.uint8)
        return frame, {
            "source_type": "video_frame",
            "source_path": str(media_path),
            "frame_index": int(frame_index),
            "derived_frame_path": None,
        }

    def fake_ground_points(self, image_bgr, target_specs):
        specs = _normalize_target_specs(target_specs)
        offset = float(image_bgr[0, 0, 0])
        frame_points = [
            (spec["name"], [offset + index, offset + index + 1.0]) for index, spec in enumerate(specs)
        ]
        height, width = image_bgr.shape[:2]
        return self._points_from_grounding_frame(frame_points, specs, width=width, height=height)

    monkeypatch.setattr(PointingTool, "_resolve_media_path", fake_resolve_media_path)
    monkeypatch.setattr(PointingTool, "_load_image_or_frame", fake_load_image_or_frame)
    monkeypatch.setattr(PointingTool, "_ground_points", fake_ground_points)


def _multi_video_state(tmp_path, review=False):
    experiment_root = tmp_path / "experiment"
    (experiment_root / "long_term_memory").mkdir(parents=True, exist_ok=True)
    analysis_data = {
        "experiment_root": str(experiment_root),
        "analysis_context": {},
    }
    if review:
        analysis_data["review_anchors_before_tracking"] = True
    return {"analysis_data": analysis_data}


def _run_multi_video_pointing(state, video_paths):
    import interactive_tools as interactive_tools_module

    return interactive_tools_module.pointing_tool.func(
        state=state,
        tool_call_id="point-call",
        video_paths=video_paths,
        targets=["arena top left corner", "arena bottom right corner"],
    )


def test_multi_video_pointing_stores_per_video_points_and_metadata(monkeypatch, tmp_path):
    _install_fake_pointing_backend(monkeypatch)
    state = _multi_video_state(tmp_path)

    command = _run_multi_video_pointing(state, ["vid_a.mp4", "vid_b.mp4"])

    content = command.update["messages"][0].content
    assert "Multi-video pointing complete: 2/2" in content
    assert "`vid_a.mp4`: 2/2 points" in content
    assert "`vid_b.mp4`: 2/2 points" in content
    assert "Totals: 4/4 points grounded, 0 mask(s), 0 failed video(s)" in content
    assert "ONCE" in content
    assert "image_paths" in content

    pointing_dir = Path(state["analysis_data"]["experiment_root"]) / "long_term_memory" / "pointing"
    metadata_paths = sorted(pointing_dir.glob("*_metadata.json"))
    assert len(metadata_paths) == 2
    by_video = {}
    for metadata_path in metadata_paths:
        metadata = json.loads(metadata_path.read_text())
        by_video[os.path.basename(metadata["media"]["source_path"])] = metadata
    assert set(by_video) == {"vid_a.mp4", "vid_b.mp4"}
    assert by_video["vid_a.mp4"]["targets"][0]["x_px"] == 10.0
    assert by_video["vid_b.mp4"]["targets"][0]["x_px"] == 20.0

    context = state["analysis_data"]["analysis_context"]
    assert "arena_top_left_corner" in context["pointing_points"]
    assert "arena_bottom_right_corner" in context["pointing_points"]
    gate = context["pointing_visual_qa"]
    assert gate["status"] == "pending"
    assert len(gate["metadata_paths"]) == 2
    assert len(gate["image_paths"]) == 2

    details = json.loads(content.split("POINTING_TOOL_DETAILS", 1)[1])
    assert details["multi_video"] is True
    assert len(details["videos"]) == 2
    assert details["failed_videos"] == []
    assert get_pending_action(state["analysis_data"], "pointing_review") is None


def test_single_inspection_promotes_points_for_every_video(monkeypatch, tmp_path):
    _install_fake_pointing_backend(monkeypatch)
    state = _multi_video_state(tmp_path)
    _run_multi_video_pointing(state, ["vid_a.mp4", "vid_b.mp4"])

    from tools.interactive.pointing_qa import update_pointing_visual_qa_after_inspection

    context = state["analysis_data"]["analysis_context"]
    gate = context["pointing_visual_qa"]
    disposition = update_pointing_visual_qa_after_inspection(
        context,
        images_to_analyze=list(gate["image_paths"]),
        response_data={"timestamp": "2026-01-01T00:00:00"},
        prompt_source="test",
        analysis_goal="qa_pointing_landmarks",
        analysis_result="QA_STATUS: PASS\nQA_STATUS: PASS",
    )

    assert disposition is not None
    gate = context["pointing_visual_qa"]
    assert gate["status"] == "reviewed"
    assert gate["usable"] is True
    for metadata_path in gate["metadata_paths"]:
        metadata = json.loads(Path(metadata_path).read_text())
        assert metadata["targets"][0]["qa_status"] == "PASS"
        assert metadata["targets"][0]["usable"] is True

    from core.analysis_sdk import AnalysisSDK

    sdk = AnalysisSDK(state["analysis_data"])
    assert sdk.load_pointing_points_for_video("vid_a.mp4")["arena_top_left_corner"]["x_px"] == 10.0
    assert sdk.load_pointing_points_for_video("vid_b.mp4")["arena_top_left_corner"]["x_px"] == 20.0


def test_multi_video_pointing_partial_failure_keeps_successes(monkeypatch, tmp_path):
    _install_fake_pointing_backend(monkeypatch, failing_videos=["vid_b.mp4"])
    state = _multi_video_state(tmp_path)

    command = _run_multi_video_pointing(state, ["vid_a.mp4", "vid_b.mp4", "vid_c.mp4"])

    content = command.update["messages"][0].content
    assert "Multi-video pointing complete: 2/3" in content
    assert "`vid_b.mp4`: FAILED" in content
    assert "1 failed video(s)" in content

    pointing_dir = Path(state["analysis_data"]["experiment_root"]) / "long_term_memory" / "pointing"
    metadata_names = {
        json.loads(path.read_text())["media"]["source_path"] for path in pointing_dir.glob("*_metadata.json")
    }
    assert metadata_names == {"/fake/videos/vid_a.mp4", "/fake/videos/vid_c.mp4"}

    details = json.loads(content.split("POINTING_TOOL_DETAILS", 1)[1])
    assert [item["video_path"] for item in details["failed_videos"]] == ["vid_b.mp4"]
    assert len(details["videos"]) == 2


def test_multi_video_pointing_rejects_conflicting_arguments(monkeypatch, tmp_path):
    _install_fake_pointing_backend(monkeypatch)
    import interactive_tools as interactive_tools_module

    state = _multi_video_state(tmp_path)
    command = interactive_tools_module.pointing_tool.func(
        state=state,
        tool_call_id="point-call",
        image_path="vid_a.mp4",
        video_paths=["vid_a.mp4"],
        targets=["arena top left corner"],
    )
    message = command.update["messages"][0]
    assert message.status == "error"
    assert "not both" in message.content

    command = interactive_tools_module.pointing_tool.func(
        state=_multi_video_state(tmp_path),
        tool_call_id="point-call",
        video_paths=["vid_a.mp4"],
        frame_indices=[0, 5],
        targets=["arena top left corner"],
    )
    message = command.update["messages"][0]
    assert message.status == "error"
    assert "frame_index" in message.content

    command = interactive_tools_module.pointing_tool.func(
        state=_multi_video_state(tmp_path),
        tool_call_id="point-call",
        targets=["arena top left corner"],
    )
    message = command.update["messages"][0]
    assert message.status == "error"
    assert "video_paths" in message.content


def test_multi_video_review_on_creates_one_pending_action_with_entries(monkeypatch, tmp_path):
    _install_fake_pointing_backend(monkeypatch)
    state = _multi_video_state(tmp_path, review=True)

    command = _run_multi_video_pointing(state, ["vid_a.mp4", "vid_b.mp4", "vid_c.mp4"])

    content = command.update["messages"][0].content
    assert "Manual review: required" in content
    assert "pages between" in content
    assert "do NOT run `visual_inspect_tool`" in content

    pending = get_pending_action(command.update["analysis_data"], "pointing_review")
    assert isinstance(pending, dict)
    assert pending["pointing_review_required"] is True
    entries = pending["entries"]
    assert len(entries) == 3
    assert {entry["display_name"] for entry in entries} == {
        "vid_a.mp4",
        "vid_b.mp4",
        "vid_c.mp4",
    }
    for entry in entries:
        bundle = load_pointing_review_bundle(entry["review_bundle_path"])
        assert len(bundle["points"]) == 2
        assert bundle["metadata_path"] == entry["metadata_path"]

    dialog_entries = load_pointing_review_dialog_entries(pending)
    assert len(dialog_entries) == 3
    assert all(entry["points"] for entry in dialog_entries)


def test_pointing_rejects_unwritten_source_frame(monkeypatch, tmp_path):
    from core.media_review import MediaReviewError

    _install_fake_pointing_backend(monkeypatch)
    monkeypatch.setattr(cv2, "imwrite", lambda *_: False)

    with pytest.raises(MediaReviewError, match=r"source\.png"):
        PointingTool().run(
            analysis_data={"experiment_root": str(tmp_path)},
            image_path="vid_a.mp4",
            targets=["arena top left corner"],
        )

    assert not list(tmp_path.rglob("*_metadata.json"))


def test_run_videos_reports_partial_failures_without_raising(monkeypatch, tmp_path):
    _install_fake_pointing_backend(monkeypatch, failing_videos=["vid_b.mp4"])
    tool = PointingTool()
    (tmp_path / "pointing").mkdir()
    monkeypatch.setattr(
        PointingTool,
        "_prepare_output_dir",
        lambda self, analysis_data, source_path: tmp_path / "pointing" / Path(source_path).stem,
    )

    outcome = tool.run_videos(
        analysis_data={"experiment_root": str(tmp_path)},
        video_paths=["vid_a.mp4", "vid_b.mp4"],
        targets=["arena top left corner"],
    )

    assert outcome["multi_video"] is True
    assert [item["video_path"] for item in outcome["video_results"]] == ["vid_a.mp4"]
    assert [item["video_path"] for item in outcome["failures"]] == ["vid_b.mp4"]
    assert "Could not resolve" in outcome["failures"][0]["error"]


def _fake_video_pointing_result(pointing_dir: Path, video_name: str) -> dict:
    stem = Path(video_name).stem
    frame = np.full((60, 80, 3), _VIDEO_FRAME_SEED[video_name], dtype=np.uint8)
    source_png = pointing_dir / f"{stem}_source.png"
    cv2.imwrite(str(source_png), frame)

    from core.mask_store import save_mask_h5d

    mask = np.zeros((60, 80), dtype=np.uint8)
    cv2.circle(mask, (40, 30), 12, 1, -1)
    mask_png = pointing_dir / f"{stem}_zone_mask.png"
    mask_h5d = pointing_dir / f"{stem}_zone_mask.h5d"
    overlay_png = pointing_dir / f"{stem}_zone_segmentation_overlay.png"
    combined_png = pointing_dir / f"{stem}_segmentation_overlay.png"
    points_overlay = pointing_dir / f"{stem}_points_overlay.png"
    cv2.imwrite(str(mask_png), mask * 255)
    save_mask_h5d(str(mask_h5d), masks=mask)
    for path in (overlay_png, combined_png, points_overlay):
        cv2.imwrite(str(path), frame)

    segmentation = {
        "target": "zone",
        "label": "zone",
        "area_px": int(mask.sum()),
        "bbox_xyxy": [28, 18, 52, 42],
        "centroid_px": [40.0, 30.0],
        "artifacts": {
            "segmentation_overlay": str(overlay_png),
            "segmentation_mask_png": str(mask_png),
            "segmentation_mask_h5d": str(mask_h5d),
        },
    }
    metadata = {
        "request": {
            "image_path": video_name,
            "resolved_media_path": f"/data/{video_name}",
            "frame_index": 0,
            "targets": [{"name": "corner", "description": "arena corner"}],
            "segmentation_targets": [{"name": "zone", "description": "zone"}],
        },
        "media": {
            "source_type": "video_frame",
            "source_path": f"/data/{video_name}",
            "frame_index": 0,
        },
        "grounding_backend": "seedvl",
        "targets": [
            {
                "label": "corner",
                "description": "arena corner",
                "requested_target": "corner",
                "x_px": 40.0,
                "y_px": 30.0,
                "x_norm_999": 505.0,
                "y_norm_999": 508.0,
                "missing": False,
            }
        ],
        "returned_points": [],
        "segmentations": [segmentation],
        "segmentation": dict(segmentation),
        "artifacts": {
            "source_image": str(source_png),
            "points_overlay": str(points_overlay),
            "segmentation_prompt_overlay": None,
            "segmentation_overlay": str(combined_png),
            "segmentation_mask_png": str(mask_png),
            "segmentation_mask_h5d": str(mask_h5d),
            "segmentations": [dict(segmentation["artifacts"])],
        },
    }
    metadata_path = pointing_dir / f"{stem}_metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    return {
        "media_path": f"/data/{video_name}",
        "metadata": metadata,
        "metadata_path": str(metadata_path),
        "artifacts": [str(source_png), str(metadata_path)],
    }


def _two_video_review(tmp_path):
    experiment_root = tmp_path / "experiment"
    pointing_dir = experiment_root / "long_term_memory" / "pointing"
    pointing_dir.mkdir(parents=True)
    results = [
        _fake_video_pointing_result(pointing_dir, "vid_a.mp4"),
        _fake_video_pointing_result(pointing_dir, "vid_b.mp4"),
    ]
    bundle_items = [build_pointing_review_bundle(result) for result in results]
    request = build_multi_pointing_review_request(bundle_items)
    return experiment_root, results, bundle_items, request


def test_corrections_follow_the_source_image_across_reordered_pages(tmp_path):
    root, results, bundles, request = _two_video_review(tmp_path)
    corrections = [
        {
            "image_path": bundle["image_path"],
            "points": [{"label": "corner", "x_px": 15.0 + index, "y_px": 25.0}],
        }
        for index, (bundle, _) in enumerate(bundles)
    ]
    apply_pointing_review_approval({"experiment_root": str(root)}, request, {"entries": corrections[::-1]})
    for index, result in enumerate(results):
        metadata = json.loads(Path(result["metadata_path"]).read_text())
        assert metadata["targets"][0]["x_px"] == 15.0 + index


@pytest.mark.parametrize("failure", ["missing", "different_frame", "wrong_size", "write_error"])
def test_failed_second_entry_preserves_first_video_and_pending_review(tmp_path, monkeypatch, failure):
    from core.media_review import MediaReviewError

    root, results, bundles, request = _two_video_review(tmp_path)
    analysis = {
        "experiment_root": str(root),
        "analysis_context": {"pointing_visual_qa": {"status": "pending"}},
    }
    corrections = [
        {"image_path": bundle["image_path"], "points": [{"label": "corner", "x_px": 15.0, "y_px": 25.0}]}
        for bundle, _ in bundles
    ]
    directory = Path(results[0]["metadata_path"]).parent
    if failure == "missing":
        Path(bundles[1][1]).unlink()
    elif failure == "different_frame":
        corrections[1]["image_path"] = str(tmp_path / "unrelated.png")
    elif failure == "wrong_size":
        corrections[1]["image_width"] = 10
    else:
        real_write = cv2.imwrite

        def fail_on_second_source(path, frame):
            if frame.ndim == 3 and np.array_equal(frame[0, 0], second_pixel):
                return False
            return real_write(path, frame)

        second_pixel = cv2.imread(bundles[1][0]["image_path"])[0, 0]
        monkeypatch.setattr(cv2, "imwrite", fail_on_second_source)

    before = {path: path.read_bytes() for path in directory.iterdir() if path.is_file()}
    with pytest.raises((PointingReviewError, MediaReviewError)):
        apply_pointing_review_approval(analysis, request, {"entries": corrections})

    assert analysis["analysis_context"] == {"pointing_visual_qa": {"status": "pending"}}
    assert {path: path.read_bytes() for path in directory.iterdir() if path.is_file()} == before


def test_multi_entry_approval_applies_corrections_to_every_video(tmp_path):
    experiment_root, results, bundle_items, request = _two_video_review(tmp_path)
    assert len(request["entries"]) == 2
    assert request["point_count"] == 2
    assert request["polygon_count"] == 2

    analysis_data = {
        "experiment_root": str(experiment_root),
        "analysis_context": {
            "pointing_points": {
                "corner": {
                    "label": "corner",
                    "x_px": 40.0,
                    "y_px": 30.0,
                    "missing": False,
                    "qa_status": "PENDING",
                    "usable": False,
                    "metadata_path": results[1]["metadata_path"],
                    "media_path": results[1]["media_path"],
                }
            },
            "pointing_masks": {
                "zone": {
                    "label": "zone",
                    "target": "zone",
                    "area_px": 400,
                    "qa_status": "PENDING",
                    "usable": False,
                    "metadata_path": results[1]["metadata_path"],
                    "media_path": results[1]["media_path"],
                }
            },
        },
    }

    rectangle = [[10.0, 10.0], [60.0, 10.0], [60.0, 50.0], [10.0, 50.0]]
    corrected = {
        "version": 1,
        "kind": "pointing_review_corrections",
        "entries": [
            {
                "image_width": 80,
                "image_height": 60,
                "points": [{"label": "corner", "x_px": 11.0, "y_px": 21.0, "missing": False}],
                "polygons": [
                    {
                        "label": "zone",
                        "points": rectangle,
                        "mask_png": bundle_items[0][0]["polygons"][0]["mask_png"],
                        "mask_h5d": bundle_items[0][0]["polygons"][0]["mask_h5d"],
                        "overlay": bundle_items[0][0]["polygons"][0]["overlay"],
                    }
                ],
            },
            {
                "image_width": 80,
                "image_height": 60,
                "points": [{"label": "corner", "x_px": 12.0, "y_px": 22.0, "missing": False}],
                "polygons": [
                    {
                        "label": "zone",
                        "points": rectangle,
                        "mask_png": bundle_items[1][0]["polygons"][0]["mask_png"],
                        "mask_h5d": bundle_items[1][0]["polygons"][0]["mask_h5d"],
                        "overlay": bundle_items[1][0]["polygons"][0]["overlay"],
                    }
                ],
            },
        ],
    }

    summary = apply_pointing_review_approval(analysis_data, request, corrected)

    assert summary["points_updated"] == 2
    assert summary["masks_updated"] == 2
    assert len(summary["entries"]) == 2
    assert len(summary["accepted_geometry_ids"]) == 4

    for index, expected_x in enumerate([11.0, 12.0]):
        metadata = json.loads(Path(results[index]["metadata_path"]).read_text())
        assert metadata["manually_reviewed"] is True
        target_row = metadata["targets"][0]
        assert target_row["x_px"] == expected_x
        assert target_row["qa_status"] == "PASS"
        assert target_row["usable"] is True

    context = analysis_data["analysis_context"]
    gate = context["pointing_visual_qa"]
    assert gate["status"] == "reviewed"
    assert gate["verdict"] == "PASS"
    assert gate["usable"] is True
    assert gate["method"] == "manual_review"
    assert len(gate["metadata_paths"]) == 2
    assert len(gate["manual_review"]["entries"]) == 2
    assert context["pointing_points"]["corner"]["usable"] is True
    accepted = list(context["accepted_geometries"].values())
    assert len(accepted) == 4
    assert {item["video"] for item in accepted} == {"vid_a.mp4", "vid_b.mp4"}
    assert context["pointing_points"]["corner"]["qa_status"] == "PASS"
    assert context["pointing_masks"]["zone"]["usable"] is True

    from core.analysis_sdk import AnalysisSDK

    sdk = AnalysisSDK(analysis_data)
    points_a = sdk.load_pointing_points_for_video("vid_a.mp4")
    points_b = sdk.load_pointing_points_for_video("vid_b.mp4")
    assert points_a["corner"]["x_px"] == 11.0
    assert points_b["corner"]["x_px"] == 12.0


def _dialog_entries(tmp_path):
    entries = []
    for index, name in enumerate(["vid_a.mp4", "vid_b.mp4"]):
        frame = np.full((60, 80, 3), 25 + index, dtype=np.uint8)
        image_path = tmp_path / f"{Path(name).stem}_frame.png"
        cv2.imwrite(str(image_path), frame)
        entries.append(
            {
                "display_name": name,
                "image_path": str(image_path),
                "points": [
                    {
                        "label": "corner",
                        "x_px": 10.0 + index,
                        "y_px": 12.0 + index,
                        "missing": False,
                    }
                ],
                "polygons": [
                    {
                        "label": "zone",
                        "points": [
                            [10 + index, 10],
                            [50 + index, 10],
                            [50 + index, 40],
                            [10 + index, 40],
                        ],
                        "mask_png": str(tmp_path / f"mask_{index}.png"),
                    }
                ],
            }
        )
    return entries


def test_pointing_dialog_pages_between_video_entries(tmp_path):
    _app()
    from behaveagent_qt.widgets.anchor_review_dialog import AnchorReviewDialog

    entries = _dialog_entries(tmp_path)
    dialog = AnchorReviewDialog(
        video_path=entries[0]["image_path"],
        frame_indices=[0],
        label_order=[],
        anchor_coords_path=None,
        mode="pointing",
        entries=entries,
    )
    dialog.view.resetTransform()

    assert dialog.frame_indices == [0, 1]
    assert dialog.label_order == ["corner"]
    assert dialog.reviewed_points(0)[0]["x_px"] == 10.0
    assert dialog.reviewed_points(1)[0]["x_px"] == 11.0
    assert dialog.reviewed_polygons(0)[0]["points"][0] == [10.0, 10.0]
    assert dialog.reviewed_polygons(1)[0]["points"][0] == [11.0, 10.0]
    assert "vid_a.mp4" in dialog.frame_label.text()

    dialog.next_frame()
    assert dialog.current_index == 1
    assert "vid_b.mp4" in dialog.frame_label.text()
    assert dialog.edited_polygons is dialog.entry_polygons[1]

    dialog.set_active_label("corner")
    dialog.place_or_move_active_label(70.0, 55.0)
    assert dialog.reviewed_points(1)[0]["x_px"] == 70.0
    assert dialog.reviewed_points(0)[0]["x_px"] == 10.0

    dialog.prev_frame()
    assert dialog.current_index == 0
    assert dialog.edited_polygons is dialog.entry_polygons[0]


def test_pointing_dialog_restricts_labels_to_current_entry(tmp_path):
    _app()
    from PyQt6.QtCore import Qt

    from behaveagent_qt.widgets.anchor_review_dialog import AnchorReviewDialog

    entries = _dialog_entries(tmp_path)
    entries[1]["points"] = [{"label": "feeder", "x_px": None, "y_px": None, "missing": True}]
    dialog = AnchorReviewDialog(
        video_path=entries[0]["image_path"],
        frame_indices=[0],
        label_order=[],
        anchor_coords_path=None,
        mode="pointing",
        entries=entries,
    )

    assert dialog.label_order == ["corner", "feeder"]
    assert [dialog.active_label_combo.itemText(i) for i in range(dialog.active_label_combo.count())] == [
        "corner"
    ]
    assert [
        dialog.keypoint_list.item(i).data(Qt.ItemDataRole.UserRole)
        for i in range(dialog.keypoint_list.count())
    ] == ["corner"]
    assert dialog.active_label_combo.currentText() == "corner"
    assert dialog._missing_label_indices() == []

    dialog.next_frame()

    assert [dialog.active_label_combo.itemText(i) for i in range(dialog.active_label_combo.count())] == [
        "feeder"
    ]
    assert dialog.active_label_combo.currentText() == "feeder"
    dialog.place_or_move_active_label(30.0, 31.0)
    points = {p["label"]: p for p in dialog.reviewed_points(1)}
    assert points["feeder"]["x_px"] == 30.0
    assert points["corner"]["missing"] is True
    assert {p["label"]: p for p in dialog.reviewed_points(0)}["corner"]["x_px"] == 10.0

    dialog.prev_frame()

    assert [dialog.active_label_combo.itemText(i) for i in range(dialog.active_label_combo.count())] == [
        "corner"
    ]


def test_pointing_dialog_hides_anchor_json_buttons(tmp_path):
    _app()
    from PyQt6.QtWidgets import QPushButton

    from behaveagent_qt.widgets.anchor_review_dialog import AnchorReviewDialog

    entries = _dialog_entries(tmp_path)
    dialog = AnchorReviewDialog(
        video_path=entries[0]["image_path"],
        frame_indices=[0],
        label_order=[],
        anchor_coords_path=None,
        mode="pointing",
        entries=entries,
    )

    texts = {button.text() for button in dialog.findChildren(QPushButton)}
    assert "Save anchors…" not in texts
    assert "Load anchors…" not in texts
    assert "Export images…" not in texts


def test_pointing_dialog_saves_multi_entry_corrections(tmp_path):
    _app()
    from behaveagent_qt.widgets.anchor_review_dialog import AnchorReviewDialog

    entries = _dialog_entries(tmp_path)
    dialog = AnchorReviewDialog(
        video_path=entries[0]["image_path"],
        frame_indices=[0],
        label_order=[],
        anchor_coords_path=None,
        mode="pointing",
        entries=entries,
    )

    saved_path = dialog.save_reviewed_pointing(tmp_path / "corrections.json")
    payload = json.loads(Path(saved_path).read_text())

    assert payload["kind"] == "pointing_review_corrections"
    saved_entries = payload["entries"]
    assert len(saved_entries) == 2
    assert saved_entries[0]["display_name"] == "vid_a.mp4"
    assert saved_entries[0]["image_width"] == 80
    assert saved_entries[0]["image_height"] == 60
    assert saved_entries[0]["points"][0]["x_px"] == 10.0
    assert saved_entries[1]["points"][0]["x_px"] == 11.0
    assert len(saved_entries[0]["polygons"][0]["points"]) == 4
    assert saved_entries[0]["polygons"][0]["mask_png"] == str(tmp_path / "mask_0.png")


def test_single_entry_dialog_payload_unchanged(tmp_path):
    _app()
    from behaveagent_qt.widgets.anchor_review_dialog import AnchorReviewDialog

    frame = np.full((60, 80, 3), 25, dtype=np.uint8)
    image_path = tmp_path / "review_frame.png"
    cv2.imwrite(str(image_path), frame)
    dialog = AnchorReviewDialog(
        video_path=str(image_path),
        frame_indices=[0],
        label_order=[],
        anchor_coords_path=None,
        mode="pointing",
        image_path=str(image_path),
        points=[{"label": "corner", "x_px": 10.0, "y_px": 12.0, "missing": False}],
    )

    saved_path = dialog.save_reviewed_pointing(tmp_path / "corrections.json")
    payload = json.loads(Path(saved_path).read_text())
    assert "entries" not in payload
    assert payload["image_path"] == str(image_path)
    assert payload["points"][0]["label"] == "corner"


# Arena corners
# Arena-corner shape check and contact sheets for multi-video pointing QA.


def _quad(x0=40, y0=40, w=380, h=300):
    return {"tl": (x0, y0), "tr": (x0 + w, y0), "br": (x0 + w, y0 + h), "bl": (x0, y0 + h)}


def test_corner_key_reads_names_and_descriptions():
    assert corner_key("arena_tl") == "tl"
    assert corner_key("arena_corner_br") == "br"
    assert corner_key("top_left_inner_corner_of_arena_floor") == "tl"
    assert corner_key("P3", "bottom left corner of the floor") == "bl"
    assert corner_key("nose", "tip of the snout") is None


def test_shape_check_flags_bad_quads_and_size_outliers():
    videos = [{"video": f"v{i}", "points": _quad(), "width": 460, "height": 380} for i in range(4)]
    videos.append(
        {
            "video": "swapped",
            "points": {**_quad(), "tr": (40, 340), "bl": (420, 40)},
            "width": 460,
            "height": 380,
        }
    )
    videos.append({"video": "small", "points": _quad(w=250, h=200), "width": 460, "height": 380})
    videos.append(
        {
            "video": "missing",
            "points": {k: v for k, v in _quad().items() if k != "br"},
            "width": 460,
            "height": 380,
        }
    )
    res = check_corner_quads(videos)
    assert all(res[f"v{i}"]["status"] == "OK" for i in range(4))
    assert res["swapped"]["status"] == "FLAG"
    assert any("differs" in issue for issue in res["small"]["issues"])
    assert any("missing" in issue for issue in res["missing"]["issues"])


def test_contact_sheet_has_one_row_per_video(tmp_path):
    frame = np.full((380, 460, 3), 120, np.uint8)
    img = tmp_path / "frame.png"
    cv2.imwrite(str(img), frame)
    items = [{"video": f"v{i}", "points": _quad(), "image_path": str(img), "status": "OK"} for i in range(10)]
    paths = build_corner_contact_sheets(items, tmp_path / "sheet", rows_per_sheet=8, cell=100)
    assert len(paths) == 2
    first = cv2.imread(paths[0])
    assert first.shape[1] == 400 and first.shape[0] == 8 * (100 + 22)


def test_shape_check_flags_points_on_the_frame_border():
    res = check_corner_quads(
        [{"video": "edge", "points": {**_quad(), "tr": (459, 0.5)}, "width": 460, "height": 380}]
    )
    assert res["edge"]["status"] == "FLAG" and any("frame border" in i for i in res["edge"]["issues"])
