"""Seed points, anchor frames and image preparation."""

from __future__ import annotations

import json
import math
import re
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image

import interactive_tools
from tools.dev import paintpoint_fewshot_compare as comparison
from tools.dev.paintpoint_fewshot_compare import (
    build_crop_matched_fewshot_montage,
    build_crop_matched_head_reference,
    crop_example_to_nearest_object_box,
    strip_manual_example_prefix,
    target_only_from_stage,
)
from tools.interactive import gemini_pointing as gp
from tools.interactive import grounding_tool as grounding_tool_module
from tools.interactive.anchor_sampling import select_anchor_candidates
from tools.interactive.grounding_tool import GroundingTracking
from tools.interactive.paintpoint_grounder import PaintPointGrounder
from tools.superres.realesrgan_helper import GroundingSuperResolutionResult, RealESRGANGrounderSR

# Gemini pointing
# Gemini JSON pointing backend: parsing, mapping, retries and default wiring.


def _reply(text: str, think: int = 3):
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=10, candidates_token_count=5, thoughts_token_count=think
        ),
    )


class _FakeModels:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append(dict(model=model, contents=contents, config=config))
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _pointer(replies, **kwargs):
    pointer = gp.GeminiJsonPointer(api_key="test-key", max_workers=2, **kwargs)
    models = _FakeModels(replies)
    pointer._client_factory = lambda: SimpleNamespace(models=models)
    return pointer, models


def test_parse_point_reply_maps_normalized_yx_to_pixels_and_offsets():
    payload = [{"label": "nose", "point": [250, 500]}, {"label": "bad", "point": [-1, 3]}, {"label": "x"}]
    out = gp.parse_point_reply(payload, width=200, height=100, offset_x=10, offset_y=5)
    assert out == [("nose", [90.0, 20.0])]


def test_match_requested_labels_orders_normalizes_and_marks_missing():
    returned = [("Left ear", [1.0, 2.0]), ("nose", [3.0, 4.0])]
    out = gp.match_requested_labels(returned, ["nose", "left_ear", "tail_base"])
    assert out[0] == ("nose", [3.0, 4.0])
    assert out[1] == ("left_ear", [1.0, 2.0])
    assert out[2][0] == "tail_base" and all(math.isnan(v) for v in out[2][1])


def test_matching_never_borrows_a_different_landmark():
    returned = [("tail base", [10, 12]), ("ear", [19, 32])]
    result = gp.match_requested_labels(returned, ["tail", "tail_base", "ear_1", "ear_2"])
    assert result[1] == ("tail_base", [10, 12])
    assert all(np.isnan(result[i][1]).all() for i in (0, 2, 3))


@pytest.mark.parametrize("mode", ["context", "white"])
def test_gemini_ignores_padding_and_out_of_range_points(mode):
    pointer, _ = _pointer(
        [
            _reply(
                '[{"label":"nose","point":[5,500]}, {"label":"ear","point":[500,1200]},'
                '{"label":"center","point":[500,500]}]'
            )
        ],
        crop_mode=mode,
    )
    crop = np.zeros((60, 160, 3), np.uint8)
    result = pointer.point(crop, [("nose", ""), ("ear", ""), ("center", "")], segmented=True)
    assert np.isnan(result[0][1]).all() and np.isnan(result[1][1]).all()
    assert result[2][1] == pytest.approx([80, 30])


def test_normalized_boundaries_are_pixels_and_bad_seeds_are_missing():
    pts = [{"label": "corner", "point": [1000, 1000]}, {"label": "outside", "point": [1001, 500]}]
    assert gp.parse_point_reply(pts, 11, 7) == [("corner", [10, 6])]
    pointer, _ = _pointer([_reply('{"positive":[[0,1000],[100,1450]],"negative":[1001,3]}')])
    pos, neg, _ = pointer.seed_points(np.zeros((7, 11, 3), np.uint8), "mouse")
    assert pos == [[10, 0]] and neg is None


@pytest.mark.parametrize("bad", [True, {}, [None, 500], [float("nan"), 2], [True, 0], [0, 0, 0]])
def test_invalid_pairs_do_not_become_valid_points(bad):
    assert gp.parse_point_reply([{"label": "nose", "point": bad}], 100, 100) == []
    pointer, _ = _pointer([])
    pointer.generate_json = lambda *args: {"positive": bad, "negative": bad}
    assert pointer.seed_points(np.zeros((7, 11, 3), np.uint8), "mouse")[:2] == ([], None)


def test_pad_to_square_round_trip_returns_crop_coordinates():
    crop = np.zeros((60, 100, 3), dtype=np.uint8)
    canvas, ox, oy = gp.pad_to_square(crop)
    assert canvas.shape[:2] == (128, 128) and (ox, oy) == (14, 34)
    assert canvas[0, 0].tolist() == [255, 255, 255]
    x_crop, y_crop = 40.0, 25.0
    payload = [{"label": "p", "point": [(y_crop + oy) / 128 * 1000, (x_crop + ox) / 128 * 1000]}]
    ((_label, (x, y)),) = gp.parse_point_reply(payload, 128, 128, ox, oy)
    assert x == pytest.approx(x_crop) and y == pytest.approx(y_crop)


def test_extract_json_accepts_code_fence():
    assert gp.extract_json('```json\n[{"label": "a", "point": [1, 2]}]\n```') == [
        {"label": "a", "point": [1, 2]}
    ]


def test_generate_json_retries_unreadable_reply_without_seed_or_temperature():
    pointer, models = _pointer(
        [_reply('[{"label": "nose", "point": [1'), _reply('[{"label": "nose", "point": [500, 500]}]')]
    )
    payload = pointer.generate_json(np.zeros((8, 8, 3), np.uint8), "prompt")
    assert payload == [{"label": "nose", "point": [500, 500]}]
    assert len(models.calls) == 2
    config = models.calls[0]["config"]
    assert config.response_mime_type == "application/json"
    assert config.seed is None and config.temperature is None
    assert pointer.usage["calls"] == 1 and pointer.usage["attempts"] == 2


def test_generate_json_stops_on_non_retryable_error(monkeypatch):
    monkeypatch.setattr(gp.time, "sleep", lambda s: None)
    pointer, models = _pointer([RuntimeError("400 INVALID_ARGUMENT bad request")], max_attempts=4)
    assert pointer.generate_json(np.zeros((8, 8, 3), np.uint8), "prompt") is None
    assert len(models.calls) == 1 and pointer.usage["failed"] == 1


def test_generate_json_retries_server_errors(monkeypatch):
    monkeypatch.setattr(gp.time, "sleep", lambda s: None)
    pointer, models = _pointer([RuntimeError("503 UNAVAILABLE"), _reply("[]")], max_attempts=3)
    assert pointer.generate_json(np.zeros((8, 8, 3), np.uint8), "prompt") == []
    assert len(models.calls) == 2


def test_point_on_segmented_crop_pads_and_maps_back():
    crop = np.zeros((60, 100, 3), dtype=np.uint8)
    # padded canvas is 128 x 128 with offsets (14, 34); answer the crop point (40, 25)
    reply = _reply(
        '[{"label": "nose", "point": [%f, %f]}]' % ((25 + 34) / 128 * 1000, (40 + 14) / 128 * 1000)
    )
    pointer, models = _pointer([reply], crop_mode="white")
    (name, (x, y)), (name2, xy2) = pointer.point(
        crop, [("nose", "tip of the snout"), ("tail_base", "")], subject="mouse", segmented=True
    )
    assert name == "nose" and x == pytest.approx(40.0) and y == pytest.approx(25.0)
    assert name2 == "tail_base" and all(math.isnan(v) for v in xy2)
    prompt = models.calls[0]["contents"][1]
    assert "white background" in prompt and "- nose: tip of the snout" in prompt and "- tail_base" in prompt


def test_point_full_frame_is_not_padded():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    pointer, models = _pointer([_reply('[{"label": "arena_tl", "point": [100, 50]}]')])
    ((_name, (x, y)),) = pointer.point(frame, [("arena_tl", "top-left floor corner")])
    assert (x, y) == (pytest.approx(10.0), pytest.approx(10.0))
    assert "white background" not in models.calls[0]["contents"][1]


def test_seed_points_parse_positive_and_negative():
    frame = np.zeros((101, 201, 3), dtype=np.uint8)
    pointer, _ = _pointer([_reply('{"positive": [[500, 500], [250, 750]], "negative": [0, 0]}')])
    pos, neg, raw = pointer.seed_points(frame, "black mouse with tail", seeds_per_object=2)
    assert pos == [[100, 50], [150, 25]] and neg == [0, 0] and "positive" in raw


@pytest.mark.parametrize(
    "raw_negative, expected",
    [
        ([250, 750], [150, 25]),
        ([[250, 750]], [150, 25]),
        ([], None),
        ([[250, 750], [500, 600]], None),
        ([[250, 1001]], None),
        ([[False, 750]], None),
        ([[250]], None),
        ([[[250, 750]]], None),
    ],
)
def test_single_negative_seed_may_be_wrapped_once(raw_negative, expected):
    payload = {"positive": [[500, 500]], "negative": raw_negative}
    pointer, models = _pointer([_reply(json.dumps(payload))])
    frame = np.zeros((101, 201, 3), dtype=np.uint8)
    pos, neg, raw = pointer.seed_points(frame, "mouse")
    assert pos == [[100, 50]]
    assert neg == expected
    assert json.loads(raw) == payload
    assert len(models.calls) == 1


def test_credentials_prefer_pointing_key_then_google_key(monkeypatch):
    for name in (
        "GEMINI_POINTING_API_KEY",
        "GEMINI_POINTING_BASE_URL",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "GEMINI_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "portal")
    monkeypatch.setenv("GEMINI_BASE_URL", "https://portal.example")
    assert gp.resolve_gemini_pointing_credentials() == ("portal", "https://portal.example")
    monkeypatch.setenv("GOOGLE_API_KEY", "personal")
    assert gp.resolve_gemini_pointing_credentials() == ("personal", None)
    monkeypatch.setenv("GEMINI_POINTING_API_KEY", "pointing")
    assert gp.resolve_gemini_pointing_credentials() == ("pointing", None)


def test_grounding_tracking_dispatches_gemini_without_superres():
    from tools.interactive.grounding_tool import GroundingTracking

    tracker = GroundingTracking.__new__(GroundingTracking)
    tracker.grounding_backend = "gemini"
    tracker.use_superresolution_for_grounding = True
    tracker.gemini_segmented_crops = True
    tracker.gemini_subject = "mouse"
    seen = {}

    class FakePointer:
        model = "gemini-3.8-flash"

        def _ensure_loaded(self):
            pass

        def point_batch(self, frames, targets, subject=None, segmented=False):
            seen.update(n=len(frames), targets=targets, subject=subject, segmented=segmented)
            return [[(name, [1.0 + i, 2.0]) for i, (name, _) in enumerate(targets)] for _ in frames]

    tracker.gemini_pointer = FakePointer()
    frames = [np.zeros((10, 10, 3), np.uint8), np.zeros((10, 10, 3), np.uint8)]
    out = tracker._ground_standard_frames(frames, [("Nose", "tip of snout"), ("tail base", "")])
    assert seen == dict(
        n=2, targets=[("nose", "tip of snout"), ("tail_base", "tail base")], subject="mouse", segmented=True
    )
    assert out[0] == [("nose", [1.0, 2.0]), ("tail_base", [2.0, 2.0])]
    assert tracker._prepare_grounding_frames(frames) == (frames, None)


def test_video_segmenter_uses_gemini_seeds():
    from tools.interactive.video_segment_tool import VideoSegmenter

    seg = VideoSegmenter(debug=False, grounding_backend="gemini")
    seg._gemini_pointer = SimpleNamespace(
        seed_points=lambda frame, desc, expected_count=1, seeds_per_object=2: ([[1, 2]], [3, 4], "{}"),
        seed_points_batch=lambda frames, desc, expected_count=1, seeds_per_object=2: (
            [([[1, 2]], None)] * len(frames)
        ),
    )
    assert seg.resolve_seed_points(np.zeros((4, 4, 3), np.uint8), "mouse") == ([[1, 2]], [3, 4], "{}")
    assert (
        seg.resolve_seed_points_batch([np.zeros((4, 4, 3), np.uint8)] * 2, "mouse") == [([[1, 2]], None)] * 2
    )


def test_gemini_is_the_default_backend(monkeypatch):
    monkeypatch.delenv("TRACKING_GROUNDING_BACKEND", raising=False)
    from core.runtime_settings import apply_runtime_settings, runtime_setting_defaults, setting_specs
    from tools.interactive.pointing_tool import PointingTool
    from tools.interactive.video_segment_tool import VideoSegmenter

    assert runtime_setting_defaults()["tracking/grounding_backend"] == "gemini"
    assert "gemini" in setting_specs()["tracking/grounding_backend"].choices
    assert PointingTool().grounding_backend == "gemini"
    assert VideoSegmenter(debug=False).grounding_backend == "gemini"
    target = apply_runtime_settings(
        {}, {"tracking/grounding_backend": "gemini", "tracking/use_superresolution_for_grounding": True}
    )
    assert target["grounding_backend"] == "gemini" and target["use_superresolution_for_grounding"] is False


def test_crop_mode_defaults_to_context(monkeypatch):
    monkeypatch.delenv("GEMINI_POINTING_CROP_MODE", raising=False)
    assert gp.gemini_crop_mode() == "context"
    assert gp.gemini_crop_mode("white") == "white"
    assert gp.gemini_crop_mode("unknown") == "context"
    monkeypatch.setenv("GEMINI_POINTING_CROP_MODE", "white")
    assert gp.GeminiJsonPointer(api_key="k").crop_mode == "white"


def test_context_crop_keeps_original_pixels_and_leaves_out_stray_pieces():
    frame = np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype=np.uint8)
    mask = np.zeros((200, 300), np.uint8)
    mask[80:120, 100:160] = 1  # animal, 60 x 40 px
    mask[5:8, 280:290] = 1  # stray piece far away
    crop, (x1, y1, x2, y2) = gp.context_crop_from_mask(frame, mask)
    margin = max(20, int(0.2 * 60))
    assert (x1, y1, x2, y2) == (100 - margin, 80 - margin, 159 + margin + 1, 119 + margin + 1)
    assert np.array_equal(crop, frame[y1:y2, x1:x2])
    edge, (ex1, ey1, ex2, ey2) = gp.context_crop_from_mask(
        frame, np.pad(np.ones((10, 10), np.uint8), ((0, 190), (0, 290)))
    )
    assert (ex1, ey1) == (0, 0) and edge.shape[:2] == (ey2, ex2)
    assert gp.context_crop_from_mask(frame, np.zeros((200, 300), np.uint8)) is None


def test_context_crop_keeps_a_tail_piece_next_to_the_body():
    mask = np.zeros((200, 300), np.uint8)
    mask[80:120, 100:160] = 1
    mask[98:102, 162:190] = 1  # tail separated from the body by a 2 px gap
    _, (_x1, _y1, x2, _y2) = gp.context_crop_from_mask(np.zeros((200, 300, 3), np.uint8), mask)
    assert x2 > 190


def test_point_on_context_crop_enlarges_pads_and_maps_back():
    crop = np.zeros((64, 128, 3), dtype=np.uint8)
    # enlarged 4x to 512 x 256, padded to 512 x 512 with offsets (0, 128); crop point (40, 25) -> canvas (160, 228)
    reply = _reply('[{"label": "nose", "point": [%f, %f]}]' % (228 / 512 * 1000, 160 / 512 * 1000))
    pointer, models = _pointer([reply], crop_mode="context")
    ((name, (x, y)),) = pointer.point(crop, [("nose", "tip of the snout")], subject="mouse", segmented=True)
    assert name == "nose" and x == pytest.approx(40.0) and y == pytest.approx(25.0)
    prompt = models.calls[0]["contents"][1]
    assert "crop from a video frame, centred on the mouse" in prompt and "white background" not in prompt


def test_seed_prompt_lets_a_target_be_absent():
    single = gp.build_seed_prompt("the six-legged robot")
    assert "If the six-legged robot is not visible in this image, return an empty positive list" in single
    assert "never point to a different object instead" in single
    assert "If the mouse is not visible" in gp.build_seed_prompt("mouse with tail")
    multi = gp.build_seed_prompt("the mouse", expected_count=3)
    assert "If fewer than 3 instances are visible, return points only for the visible ones" in multi


def test_absent_target_yields_no_seed_and_the_frame_keeps_other_targets():
    frame = np.zeros((101, 201, 3), dtype=np.uint8)
    pointer, _ = _pointer([_reply('{"positive": [], "negative": [10, 10]}')])
    pos, neg, _raw = pointer.seed_points(frame, "the six-legged robot")
    assert pos == [] and neg is not None


# Service errors


class _Reply:
    def __init__(self, text):
        self.text = text
        self.usage_metadata = None


def _service_pointer(fail_first=None, fail_all=False, reply='{"positive": [[500, 500]], "negative": null}'):
    from tools.interactive.gemini_pointing import GeminiJsonPointer

    pointer = GeminiJsonPointer(api_key="test", max_attempts=1, max_workers=4)
    lock = threading.Lock()
    state = {"n": 0}

    def generate_content(model, contents, config):
        with lock:
            state["n"] += 1
            n = state["n"]
        if fail_all or (fail_first is not None and n <= fail_first):
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded for this project")
        return _Reply(reply)

    client = types.SimpleNamespace(models=types.SimpleNamespace(generate_content=generate_content))
    pointer._client_factory = lambda: client
    return pointer


def _frames(n):
    return [np.full((64, 64, 3), 128, dtype=np.uint8) for _ in range(n)]


def test_failed_service_is_reported_with_its_own_error():
    from tools.interactive.gemini_pointing import GeminiServiceError

    pointer = _service_pointer(fail_all=True)
    with pytest.raises(GeminiServiceError) as caught:
        pointer.seed_points_batch(_frames(4), "the mouse")
    message = str(caught.value)
    assert "GROUNDING_SERVICE_ERROR" in message and "4 of 4" in message
    assert "RESOURCE_EXHAUSTED" in message


def test_keypoint_pointing_raises_when_the_service_fails():
    from tools.interactive.gemini_pointing import GeminiServiceError

    pointer = _service_pointer(fail_all=True)
    with pytest.raises(GeminiServiceError):
        pointer.point_batch(_frames(3), [("nose", "the tip of the snout")])


def test_single_seed_request_failure_is_not_read_as_no_target():
    from tools.interactive.gemini_pointing import GeminiServiceError

    pointer = _service_pointer(fail_all=True)
    with pytest.raises(GeminiServiceError):
        pointer.seed_points(_frames(1)[0], "the mouse")


def test_occasional_failures_keep_the_other_results():
    pointer = _service_pointer(fail_first=1)
    results = pointer.seed_points_batch(_frames(4), "the mouse")
    assert sum(result is None for result in results) == 1
    assert sum(result is not None for result in results) == 3


def test_a_scene_without_the_target_is_not_a_service_error():
    pointer = _service_pointer(reply='{"positive": [], "negative": null}')
    results = pointer.seed_points_batch(_frames(3), "the mouse")
    assert results == [None, None, None]


# Super-resolution


def _tracker_stub() -> GroundingTracking:
    tracker = GroundingTracking.__new__(GroundingTracking)
    tracker.superres_helper = RealESRGANGrounderSR.__new__(RealESRGANGrounderSR)
    return tracker


def test_superres_download_handles_interrupted_and_concurrent_install(tmp_path, monkeypatch):
    import hashlib
    import io

    import pytest

    from core import model_weights

    helper = RealESRGANGrounderSR()
    target = tmp_path / "weights" / helper.model_path.name
    helper.model_path = target
    payload = b"test model data"
    monkeypatch.setitem(helper.model_spec, "sha256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(model_weights, "urlopen", lambda *args, **kwargs: io.BytesIO(payload[:2]))
    with pytest.raises(ValueError, match="mismatch"):
        helper._ensure_weights()
    assert not list(target.parent.iterdir())

    def concurrent_download(*args, **kwargs):
        target.write_bytes(payload)
        return io.BytesIO(payload)

    monkeypatch.setattr(model_weights, "urlopen", concurrent_download)
    helper._ensure_weights()
    assert target.read_bytes() == payload
    target.write_bytes(b"custom")
    with pytest.raises(FileExistsError):
        helper._ensure_weights()
    RealESRGANGrounderSR(model_path=target)._ensure_weights()
    assert target.read_bytes() == b"custom"


def test_realesrgan_point_mapping_maps_back_to_native_pixels():
    point = RealESRGANGrounderSR.map_point_to_source(
        [399.0, 199.0],
        source_size=(100, 50),
        output_size=(400, 200),
    )
    assert np.allclose(point, np.array([99.0, 49.0], dtype=np.float32))


def test_grounding_points_are_rescaled_back_after_superres():
    tracker = _tracker_stub()
    sr_meta = [
        GroundingSuperResolutionResult(
            image_bgr=np.zeros((200, 400, 3), dtype=np.uint8),
            source_size=(100, 50),
            output_size=(400, 200),
            scale_x=4.0,
            scale_y=4.0,
            device="cpu",
            model_name="RealESRGAN_x4plus",
        )
    ]
    mapped = tracker._map_points_list_to_source_resolution(
        [[("nose", [200.0, 100.0])]],
        sr_meta,
    )
    assert mapped[0][0][0] == "nose"
    assert np.allclose(np.array(mapped[0][0][1]), np.array([49.62406, 24.623116]), atol=1e-4)


def test_grounding_superres_helper_uses_selected_scale(monkeypatch):
    created = {}

    class FakeHelper:
        def __init__(self, model_name, outscale):
            created["model_name"] = model_name
            created["outscale"] = outscale

    monkeypatch.setattr(grounding_tool_module, "RealESRGANGrounderSR", FakeHelper)

    tracker = GroundingTracking.__new__(GroundingTracking)
    tracker.superres_helper = None
    tracker.grounding_superresolution_scale = 2

    helper = tracker._ensure_superres_helper()

    assert isinstance(helper, FakeHelper)
    assert created["model_name"] == "RealESRGAN_x2plus"
    assert created["outscale"] == 2.0


# Manual examples


def test_strip_manual_example_prefix_keeps_target_prompt():
    prompt = (
        "Manual example panels are prepended above the target panels. Each manual example is two adjacent panels: "
        "a clean input image followed by the desired green-screen output for that same image. Use these examples "
        "only to understand what each requested point means visually and what color to use; do not copy example "
        "coordinates. Produce the requested green-screen dots for the target panels below the examples. "
        "Only target panels are parsed for coordinates.\n"
        "Advanced PaintPoint head landmark refinement pass."
    )

    assert strip_manual_example_prefix(prompt) == "Advanced PaintPoint head landmark refinement pass."


def test_target_only_from_stage_removes_reference_row():
    source = Image.new("RGB", (128, 192), (242, 242, 242))
    summary = {
        "source_montage": "unused.png",
        "panels": [
            {
                "panel": 1,
                "tile_xywh": [0, 64, 64, 64],
                "image_placement_xywh": [4, 68, 56, 56],
                "source_shape_hw": [28, 14],
            },
            {
                "panel": 2,
                "tile_xywh": [64, 128, 64, 64],
                "image_placement_xywh": [68, 132, 56, 56],
                "source_shape_hw": [28, 28],
            },
        ],
    }

    montage, records, row_offset = target_only_from_stage(source, summary)

    assert row_offset == 64
    assert montage.size == (128, 128)
    assert records[0]["tile_xywh"] == [0, 0, 64, 64]
    assert records[0]["image_placement_xywh"] == [4, 4, 56, 56]
    assert records[0]["scale_x"] == 4.0
    assert records[0]["scale_y"] == 2.0
    assert records[1]["tile_xywh"] == [64, 64, 64, 64]
    assert records[1]["image_placement_xywh"] == [68, 68, 56, 56]
    assert records[1]["scale_x"] == 2.0
    assert records[1]["scale_y"] == 2.0


def test_build_crop_matched_head_reference_renders_zoomed_example_dots():
    grounder = PaintPointGrounder(api_key="x")
    grounder.montage_tile_size = 64
    grounder.montage_cols = 2
    grounder.refinement_pad_fraction = 0.15
    frame = np.full((100, 100, 3), 180, dtype=np.uint8)
    example = {
        "image_bgr": frame,
        "points": {
            "nose": [50.0, 40.0],
            "left_ear": [42.0, 55.0],
            "right_ear": [58.0, 55.0],
        },
    }

    reference = build_crop_matched_head_reference(grounder, example)

    assert reference.size == (192, 64)
    arr = np.asarray(reference)
    clean_panel = arr[:, :64]
    overlay_panel = arr[:, 64:128]
    green_panel = arr[:, 128:192]
    assert clean_panel[..., 1].mean() < 230
    assert overlay_panel[..., 1].mean() < 230
    assert green_panel[..., 1].mean() > 230
    yellow = (green_panel[..., 0] > 220) & (green_panel[..., 1] > 220) & (green_panel[..., 2] < 80)
    red = (green_panel[..., 0] > 220) & (green_panel[..., 1] < 100) & (green_panel[..., 2] < 100)
    overlay_yellow = (
        (overlay_panel[..., 0] > 220) & (overlay_panel[..., 1] > 220) & (overlay_panel[..., 2] < 80)
    )
    overlay_red = (
        (overlay_panel[..., 0] > 220) & (overlay_panel[..., 1] < 100) & (overlay_panel[..., 2] < 100)
    )
    assert int(yellow.sum()) > 0
    assert int(red.sum()) > 0
    assert int(overlay_yellow.sum()) > 0
    assert int(overlay_red.sum()) > 0


def test_crop_matched_fewshot_prompt_uses_points_not_target_words():
    grounder = PaintPointGrounder(api_key="x")
    grounder.montage_tile_size = 64
    grounder.montage_cols = 4
    target = Image.new("RGB", (128, 64), (128, 128, 128))
    records = [
        {
            "panel": 1,
            "tile_xywh": [0, 0, 64, 64],
            "image_placement_xywh": [0, 0, 64, 64],
            "source_shape_hw": [64, 64],
            "scale_x": 1.0,
            "scale_y": 1.0,
        }
    ]
    target_prompt = "Locate nose and ears in each target panel."
    example = {
        "image_bgr": np.full((64, 64, 3), 180, dtype=np.uint8),
        "points": {
            "nose": [30.0, 20.0],
            "left_ear": [20.0, 35.0],
            "right_ear": [40.0, 35.0],
        },
    }

    montage, shifted, prompt = build_crop_matched_fewshot_montage(
        grounder,
        target,
        records,
        target_prompt,
        example,
    )

    assert montage.size == (256, 128)
    assert shifted[0]["tile_xywh"] == [0, 64, 64, 64]
    lower = prompt.lower()
    assert re.search(r"\bnose\b", lower) is None
    assert re.search(r"\bears?\b", lower) is None
    assert "overlaid" in lower
    assert "same colors" in lower


def test_crop_example_to_nearest_object_box_converts_points_to_crop_space():
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    example = {
        "image_bgr": frame,
        "frame_index": 5,
        "points": {
            "nose": [50.0, 55.0],
            "left_ear": [45.0, 50.0],
        },
    }
    object_boxes = np.full((10, 1, 4), np.nan, dtype=np.float32)
    object_boxes[4, 0] = [40.0, 40.0, 60.0, 70.0]

    cropped = crop_example_to_nearest_object_box(example, object_boxes)

    assert cropped["source_bbox_frame_index"] == 4
    assert cropped["source_crop_xyxy"] == [37, 37, 63, 73]
    assert cropped["image_bgr"].shape[:2] == (36, 26)
    assert cropped["points"]["nose"] == [13.0, 18.0]
    assert cropped["points"]["left_ear"] == [8.0, 13.0]


def _saved_experiment(root):
    memory = root / "long_term_memory"
    stages = (
        memory
        / "paintpoint_stages"
        / "trial"
        / "0"
        / "stage4_final_refinement"
        / "head_ears_nose_together"
        / "chunk_01"
    )
    coordinates = memory / "coordinates" / "trial"
    examples = memory / "paintpoint_manual_examples"
    for path in (stages, coordinates, examples):
        path.mkdir(parents=True)
    video = root / "trial.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    try:
        writer.write(np.full((64, 64, 3), 90, dtype=np.uint8))
    finally:
        writer.release()
    np.save(examples / "trial_reviewed.npy", np.array([[30, 20, 20, 34, 40, 34]], dtype=np.float32))
    (coordinates / "trial_anchor_review.json").write_text(
        json.dumps({"video_path": str(video), "label_order": ["nose", "left_ear", "right_ear"]})
    )
    source = stages / "source.png"
    Image.new("RGB", (64, 64), (90, 90, 90)).save(source)
    (stages / "summary.json").write_text(
        json.dumps(
            {
                "source_montage": str(source),
                "panels": [
                    {
                        "panel": 1,
                        "tile_xywh": [0, 0, 64, 64],
                        "image_placement_xywh": [0, 0, 64, 64],
                        "source_shape_hw": [64, 64],
                        "source_origin_xy": [0, 0],
                    }
                ],
            }
        )
    )


def _model_output(image):
    # Simulate a provider that pads the canvas before generating the edit.
    frame = np.full((image.height, image.width + 32, 3), (0, 255, 0), dtype=np.uint8)
    for (x, y), color in zip([(30, 20), (20, 34), (40, 34)], comparison.HEAD_POINT_COLORS_RGB, strict=True):
        cv2.circle(frame, (x, image.height - 64 + y), 4, color, -1)
    output = Image.fromarray(frame)
    output.info["paintpoint_geometry"] = {"canvas_size": list(output.size)}
    return output


def test_dry_run_builds_both_requests_without_an_account(tmp_path, monkeypatch):
    _saved_experiment(tmp_path)
    monkeypatch.setattr(comparison, "load_repository_config", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    result = comparison.run_comparison(tmp_path, tmp_path / "output", dry_run=True)
    baseline = Path(result["words_only"]["prompt"]).read_text()
    assert all(label in baseline for label in ("nose", "left ear", "right ear"))
    assert "nose" not in Path(result["fewshot_crop_matched"]["prompt"]).read_text()
    assert result["manual_example_frame_index"] == 0


def test_comparison_keeps_rgb_assignments_and_cached_canvas_geometry(tmp_path, monkeypatch):
    _saved_experiment(tmp_path)
    stage = json.loads(comparison.find_head_stage_summary(tmp_path).read_text())
    with Image.open(stage["source_montage"]) as source:
        image, records, _ = target_only_from_stage(source, stage)
    grounder = PaintPointGrounder(api_key="unused")
    calls = []
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)

    def edit(montage, prompt):
        calls.append(prompt)
        return _model_output(montage)

    monkeypatch.setattr(grounder, "_edit_with_fallback", edit)
    for _ in range(2):
        result = comparison._run_mode(grounder, tmp_path, "words_only", image, records, "find points")
        np.testing.assert_allclose(result["points"][0], [[30, 20], [20, 34], [40, 34]], atol=1)
        assert Path(result["overlay"]).is_file()
    assert len(calls) == 1
    grounder.model = "another-model"
    comparison._run_mode(grounder, tmp_path, "words_only", image, records, "find points")
    assert len(calls) == 2


# Anchor sampling


def test_diversity_finds_changed_subject_within_temporal_stratum():
    rng = np.random.default_rng(3)
    background = rng.integers(30, 170, (24, 32), dtype=np.uint8)
    frames = np.repeat(background[None], 60, axis=0)
    frames[22, 8:14, 12:18] = 240
    selected = select_anchor_candidates(frames, list(range(60)), 3, 60)
    assert selected == [0, 22, 59]


def test_static_video_remains_distributed_and_deterministic():
    frames = np.zeros((300, 24, 32), np.uint8)
    indices = np.rint(np.linspace(0, 5999, 300)).astype(int).tolist()
    selected = select_anchor_candidates(frames, indices, 50, 6000)
    assert len(set(selected)) == 50
    assert selected == select_anchor_candidates(frames, indices, 50, 6000)
    assert {min(49, indices[i] // 120) for i in selected} == set(range(50))


def test_empty_strata_and_short_video_do_not_duplicate_anchors():
    frames = np.zeros((6, 24, 32), np.uint8)
    indices = [0, 1, 2, 97, 98, 99]
    selected = select_anchor_candidates(frames, indices, 5, 100)
    assert len(set(selected)) == 5
    assert select_anchor_candidates(frames, indices, 50, 100) == list(range(6))
    assert select_anchor_candidates([], [], 5, 100) == []
    assert select_anchor_candidates(frames, indices, 1, 100) == [3]


def test_shared_video_budget_never_silently_expands():
    from interactive_tools import _allocate_experiment_anchor_counts

    paths = ["one.mp4", "two.mp4", "three.mp4"]
    allocation = _allocate_experiment_anchor_counts(paths, 50)
    assert list(allocation.values()) == [17, 17, 16]
    with pytest.raises(ValueError, match="at least the number of videos"):
        _allocate_experiment_anchor_counts(paths, 2)


# Sparse anchors
# Sparse anchor detection, review and reuse across video frames.


def _objects(description="the base of the tail"):
    return [
        {
            "name": "mouse",
            "phrase": "the mouse",
            "keypoints": [
                {"name": "nose", "description": "tip of the nose"},
                {"name": "tail_base", "description": description},
            ],
        }
    ]


def test_grounded_anchors_round_trip_and_fingerprint(tmp_path):
    video = tmp_path / "videos" / "S1_M01.mp4"
    video.parent.mkdir()
    video.write_bytes(b"\0")
    out_dir = tmp_path / "long_term_memory" / "coordinates" / "S1_M01"
    out_dir.mkdir(parents=True)
    objects = _objects()
    labels = list(interactive_tools._sparse_tracking_group_layout(objects)[0])
    coords = np.full((100, 2 * len(labels)), np.nan, np.float32)
    coords[10] = np.arange(2 * len(labels))
    coords[50, :2] = [5, 6]

    class Tracker:
        grounding_backend = "gemini"

    fp = interactive_tools._anchor_request_fingerprint(Tracker(), objects, 5, 1)
    path = interactive_tools._persist_grounded_anchors(
        str(video),
        {"video_dir": str(out_dir), "artifact_prefix": "S1_M01_mouse"},
        labels,
        coords,
        None,
        objects,
        fp,
    )
    assert path and path.endswith("_grounded_anchors.json")
    data = {"experiment_root": str(tmp_path)}
    found = interactive_tools._find_saved_anchor_json(data, str(video), labels, fp)
    assert found and found[0] == path
    array, frames = interactive_tools._anchor_array_from_saved_json(found[1], 100, labels)
    assert frames == [10, 50] and np.allclose(array[10], coords[10]) and np.isnan(array[50, 2])
    # a changed request (keypoint description, anchor count, backend) is never served old anchors
    for other in (
        interactive_tools._anchor_request_fingerprint(Tracker(), _objects("root of the tail"), 5, 1),
        interactive_tools._anchor_request_fingerprint(Tracker(), objects, 8, 1),
    ):
        assert other != fp
        assert interactive_tools._find_saved_anchor_json(data, str(video), labels, other) is None
    # anchors written by a person (no fingerprint) keep being reused as before
    payload = json.loads(Path(path).read_text())
    payload.pop("request_fingerprint")
    (out_dir / "S1_M01_anchors.json").write_text(json.dumps(payload))
    assert interactive_tools._find_saved_anchor_json(data, str(video), labels, "different") is not None


def test_nothing_is_saved_for_empty_or_mismatched_anchors(tmp_path):
    objects = _objects()
    labels = list(interactive_tools._sparse_tracking_group_layout(objects)[0])
    ctx = {"video_dir": str(tmp_path), "artifact_prefix": "x"}
    empty = np.full((10, 2 * len(labels)), np.nan, np.float32)
    assert (
        interactive_tools._persist_grounded_anchors("v.mp4", ctx, labels, empty, None, objects, "fp") is None
    )
    assert (
        interactive_tools._persist_grounded_anchors(
            "v.mp4", ctx, labels[::-1], empty + 1, None, objects, "fp"
        )
        is None
    )


@pytest.mark.parametrize("invalid", [[], None, {"version": "unreadable"}, {"version": 1, "label_order": 42}])
def test_unrelated_anchor_files_cannot_hide_a_valid_match(tmp_path, invalid):
    video = tmp_path / "clip.mp4"
    video.touch()
    (tmp_path / "unrelated_anchors.json").write_text(json.dumps(invalid))
    record = {
        "version": 1,
        "video_path": str(video),
        "label_order": ["subject_nose"],
        "anchors": {"0": [[7, 4]]},
    }
    good = tmp_path / "clip_anchors.json"
    good.write_text(json.dumps(record))
    found = interactive_tools._find_saved_anchor_json(
        {"experiment_root": str(tmp_path)}, str(video), record["label_order"]
    )
    assert found == (str(good), record)


def _sparse_tracker(tmp_path, backend):
    def output_context(video_path, features):
        return {
            "video_dir": str(tmp_path),
            "artifact_prefix": "_".join(label for label, _ in features),
        }

    frames = [np.full((32, 40, 3), value, dtype=np.uint8) for value in [25, 40, 50]]
    return SimpleNamespace(
        grounding_backend=backend,
        dense_tracking_backend="behaveagent_pose",
        get_label_color_map=lambda labels: dict.fromkeys(labels, "#ffffff"),
        extract_frames=Mock(return_value=(frames, [1, 4, 7], 30.0, 9)),
        _resolve_video_output_context=output_context,
        _ground_standard_frames=Mock(side_effect=AssertionError("Unexpected automatic grounding")),
        _write_anchor_review_bundle=Mock(return_value=str(tmp_path / "review.json")),
    )


def _prepare_sparse(tmp_path, tracker, objects):
    return interactive_tools._run_sparse_segmented_grounding(
        tracker=tracker,
        analysis_data={"experiment_root": str(tmp_path), "grounding_backend": tracker.grounding_backend},
        video_path=str(tmp_path / "clip.mp4"),
        tracking_objects=objects,
        every_n=3,
        prepare_only=True,
        reuse_saved_anchors=False,
    )


@pytest.mark.parametrize("missed", [[], None, [{}]], ids=["no-detection", "no-result", "no-mask"])
def test_sparse_grounding_maps_surviving_crops_to_source_frames(tmp_path, missed):
    tracker = _sparse_tracker(tmp_path, "paintpoint")
    mask = np.zeros((32, 40), dtype=np.uint8)
    mask[4:14, 6:18] = 1
    tracker.paintpoint_grounder = SimpleNamespace(
        detect_object_bboxes_batch=Mock(return_value=[[{"mask": mask}], missed, [{"mask": mask}]])
    )
    tracker._ground_standard_frames = Mock(return_value=[[("nose", [3, 4])], [("nose", [6, 7])]])
    result = _prepare_sparse(tmp_path, tracker, _objects())
    phase = result["anchor_phase"]
    anchors = np.load(phase["anchor_coords_path"])
    # The crops start at (4, 2). Neither point belongs to the missing middle frame.
    expected = np.full((9, 4), np.nan, np.float32)
    expected[1, :2] = [7, 6]
    expected[7, :2] = [10, 9]
    np.testing.assert_allclose(anchors, expected)
    boxes = np.load(phase["object_boxes_path"])
    assert np.isfinite(boxes).any(axis=(1, 2)).nonzero()[0].tolist() == [1, 7]


def test_manual_multi_object_preparation_leaves_review_to_shared_workflow(tmp_path):
    tracker = _sparse_tracker(tmp_path, "manual")
    objects = [dict(_objects()[0], name=name) for name in ("first", "second")]
    result = _prepare_sparse(tmp_path, tracker, objects)
    assert result["prepared_anchor_only"]
    assert result["sampled_frame_indices"] == [1, 4, 7]
    phase = result["anchor_phase"]
    assert np.isnan(phase["anchor_coords"]).all()
    assert phase["anchor_coords"].shape == (9, 8)
    assert result["group_jobs"][0]["instance_names"] == ["first", "second"]
    tracker._write_anchor_review_bundle.assert_not_called()
    tracker._ground_standard_frames.assert_not_called()


def test_truncated_clip_without_the_anchor_is_discarded_and_closed(monkeypatch):
    import cv2

    from tools.interactive.sparse_grounding import _extract_centered_clip

    capture = Mock()
    capture.get.return_value = 20
    capture.read.side_effect = [(True, np.zeros((8, 8, 3), np.uint8)), (False, None)]
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: capture)
    assert _extract_centered_clip("clip.avi", 8) == ([], 0)
    capture.release.assert_called_once_with()


def test_short_seed_batch_preserves_other_phrases_and_frame_indices(monkeypatch):
    from tools.interactive import sparse_grounding

    frames = [np.zeros((16, 16, 3), np.uint8) for _ in range(2)]
    batches = [
        [([[3, 4], [3, 5]], [0, 0])],
        [([[7, 9], [10, 9]], None), ([[8, 9]], None)],
    ]
    segmenter = SimpleNamespace(resolve_seed_points_batch=Mock(side_effect=batches))
    monkeypatch.setenv("SEEDVL_SEEDS_PER_OBJECT", "2")
    monkeypatch.setattr(sparse_grounding, "_extract_centered_clip", lambda *args, **kwargs: (frames, 0))
    clips, partial, missing = sparse_grounding._seeded_sparse_clip_infos(
        segmenter, "clip.mp4", frames, [10, 22], {"dark": [{}], "light": [{}, {}]}
    )
    assert (partial, missing) == (2, 2)
    assert clips[0]["phrase_tags"] == ["dark", "light", "light"]
    assert clips[0]["pos_groups"] == [[[3, 4], [3, 5]], [[7, 9]], [[10, 9]]]
    assert clips[1]["raw_frame_idx"] == 22
    assert clips[1]["phrase_tags"] == ["light"]
    assert clips[1]["pos_groups"] == [[[8, 9]]]


def test_crowded_frames_only_reject_duplicate_masks_within_a_phrase():
    from tools.interactive.sparse_grounding import _overlap_pairs

    mask = np.ones((10, 10), np.uint8)
    partial = mask.copy()
    partial[:3] = 0
    first = {"mask": mask, "phrase": "mouse"}
    assert _overlap_pairs([first, first], 0.85) is None
    assert _overlap_pairs([first, {"mask": mask, "phrase": "toy"}], 0.85) == []
    contact = _overlap_pairs([first, {"mask": partial, "phrase": "mouse"}], 0.85)
    assert contact == [{"a": 0, "b": 1, "iou": pytest.approx(0.7)}]
