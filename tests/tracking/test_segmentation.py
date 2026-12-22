"""Video masks and their storage."""

import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import h5py
import numpy as np
import pytest

from core import mask_store
from core.cancellation import ExecutionCancelled
from neurosam.session import LazyVideoFrames, NeuroSamSession
from tools.interactive.behaveagent_pose.detector import BehaveAgentDetectorMixin
from tools.interactive.grounding_tool import GroundingTracking
from tools.interactive.video_segment_tool import VideoSegmenter

# Anchor masks
# Anchor masks from clip memory in VideoSegmenter.segment_frames (control flow, with a scripted session).


H = W = 64


def _blob(x, y, r=6):
    yy, xx = np.ogrid[:H, :W]
    return (xx - x) ** 2 + (yy - y) ** 2 <= r * r


class _ScriptedSession:
    """Forward pass: prompt masks at the anchor (with a stray piece), drifted masks later.
    Reverse pass (prompted with add_mask): clean masks at the last frame, except object 1 comes back empty."""

    def __init__(self):
        self.loads = []
        self.mask_prompts = []
        self._reverse = False

    def load_frames(self, frames):
        self.loads.append(len(frames))
        self._reverse = len(self.loads) > 1
        self._n = len(frames)

    def add_points(self, frame_idx, obj_id, points, labels):
        return {}

    def add_mask(self, frame_idx, obj_id, mask):
        self.mask_prompts.append((frame_idx, obj_id, int(np.asarray(mask).sum())))
        return {}

    def iter_tracking(self, start_frame_idx, reverse=False, show_progress=False):
        for f in range(start_frame_idx, self._n):
            if not self._reverse:
                prompt = _blob(20, 20) | _blob(55, 55, 3)  # stray piece far from the animal
                yield f, {0: prompt, 1: _blob(40, 20)}
            else:
                yield f, {0: _blob(22, 22), 1: np.zeros((H, W), bool)}

    def close_video(self):
        pass


class AnchorMaskFromClipMemoryTests(unittest.TestCase):
    def _run(self, mode):
        seg = VideoSegmenter.__new__(VideoSegmenter)
        seg._session = _ScriptedSession()
        frames = [np.zeros((H, W, 3), np.uint8) for _ in range(9)]
        old = os.environ.get("NEUROSAM_ANCHOR_MASK_MODE")
        os.environ["NEUROSAM_ANCHOR_MASK_MODE"] = mode
        try:
            res = seg.segment_frames(frames, anchor_frame_idx=4, seed_pos_groups=[[[20, 20]], [[40, 20]]])
        finally:
            if old is None:
                os.environ.pop("NEUROSAM_ANCHOR_MASK_MODE", None)
            else:
                os.environ["NEUROSAM_ANCHOR_MASK_MODE"] = old
        return seg._session, res

    def test_clip_memory_mask_replaces_prompt_mask(self):
        sess, res = self._run("clip_memory")
        self.assertTrue(res["success"])
        self.assertEqual(sess.loads, [9, 5])  # clip, then anchor..end reversed
        self.assertEqual([p[1] for p in sess.mask_prompts], [0, 1])
        np.testing.assert_array_equal(res["objects"][0]["mask"] > 0, _blob(22, 22))

    def test_empty_memory_mask_falls_back_to_prompt_mask(self):
        _sess, res = self._run("clip_memory")
        np.testing.assert_array_equal(res["objects"][1]["mask"] > 0, _blob(40, 20))

    def test_prompt_mode_keeps_single_prompt_and_drops_stray_piece(self):
        sess, res = self._run("prompt")
        self.assertEqual(sess.loads, [9])
        np.testing.assert_array_equal(res["objects"][0]["mask"] > 0, _blob(20, 20))


def test_static_and_video_tools_use_the_same_configured_checkpoint(monkeypatch, tmp_path):
    from neurosam import checkpoint
    from tools.interactive.pointing_tool import PointingTool

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NEUROSAM_CHECKPOINT", "neurosam/checkpoints/custom.pt")
    monkeypatch.setenv("NEUROSAM_ARCHITECTURE", "base_plus")
    expected = checkpoint.ROOT / "checkpoints" / "custom.pt"
    assert PointingTool().checkpoint == VideoSegmenter().checkpoint == str(expected)
    assert checkpoint.infer_config_path(expected).endswith("sam2.1_hiera_b+.yaml")
    monkeypatch.delenv("NEUROSAM_ARCHITECTURE")
    monkeypatch.delenv("NEUROSAM_CHECKPOINT")
    assert PointingTool().checkpoint == VideoSegmenter().checkpoint == str(checkpoint.DEFAULT_CHECKPOINT)
    assert VideoSegmenter(checkpoint="own_large.pt").checkpoint == str(tmp_path / "own_large.pt")
    for size in ("tiny", "small", "base_plus", "large"):
        name = checkpoint.infer_config_path(f"sam2.1_hiera_{size}.pt")
        assert (checkpoint.ROOT / "sam2" / name).is_file()


def test_checkpoint_download_verifies_before_publish_and_preserves_custom_files(tmp_path, monkeypatch):
    import hashlib
    import io

    import pytest

    from core import model_weights
    from neurosam import checkpoint

    payload = b"verified test data"
    monkeypatch.setattr(checkpoint, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setitem(checkpoint._SHA256, "tiny", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(model_weights, "urlopen", lambda *a, **kw: io.BytesIO(b"incomplete"))
    with pytest.raises(ValueError, match="mismatch"):
        checkpoint.download("tiny")
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(model_weights, "urlopen", lambda *a, **kw: io.BytesIO(payload))
    target = checkpoint.download("tiny")
    assert target.read_bytes() == payload
    monkeypatch.setattr(model_weights, "urlopen", lambda *a, **kw: pytest.fail("unnecessary request"))
    assert checkpoint.download("tiny") == target
    target.write_bytes(b"custom")
    with pytest.raises(FileExistsError):
        checkpoint.download("tiny")
    assert target.read_bytes() == b"custom"


def test_failed_model_load_can_be_retried(monkeypatch, tmp_path):
    import pytest

    from tools.interactive import video_segment_tool

    attempts = []

    class Session:
        device = "cuda"

        def load_model(self, path):
            attempts.append(path)
            if len(attempts) == 1:
                raise FileNotFoundError(path)

    monkeypatch.setattr(video_segment_tool, "_get_neurosam_session_class", lambda: Session)
    segmenter = VideoSegmenter(checkpoint=tmp_path / "tiny.pt")
    with pytest.raises(FileNotFoundError):
        _ = segmenter.session
    assert segmenter._session is None
    assert isinstance(segmenter.session, Session)
    assert len(attempts) == 2


def test_hiera_checkpoint_reports_load_result_without_logging_error(tmp_path, monkeypatch, caplog):
    import logging
    from pathlib import Path

    import torch

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "neurosam"))
    from sam2.modeling.backbones.hieradet import Hiera

    options = {"embed_dim": 8, "q_pool": 0, "stages": (1,), "window_spec": (4,)}
    checkpoint = tmp_path / "backbone.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = Hiera(**options).to(device)
    torch.save(source.state_dict(), checkpoint)
    with caplog.at_level(logging.INFO):
        loaded = Hiera(**options, weights_path=str(checkpoint)).to(device)
    assert any("Hiera" in record.getMessage() for record in caplog.records)
    for key, value in source.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)


# Video segmentation
# Video masks, object identity, ROI metadata and resource ownership.


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "two_objects.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (64, 64))
    try:
        assert writer.isOpened()
        for value in (10, 20, 30):
            writer.write(np.full((64, 64, 3), value, dtype=np.uint8))
    finally:
        writer.release()
    return str(path)


@pytest.fixture
def segmenter():
    left = np.zeros((64, 64), dtype=bool)
    left[10:17, 10:17] = True
    right = np.zeros_like(left)
    right[20:27, 45:52] = True
    segmenter = VideoSegmenter()
    session = Mock()
    session.iter_tracking.return_value = [(0, {0: left, 1: right}), (1, {1: right}), (2, {})]
    segmenter._session = session
    return segmenter


GROUPS = [[[13, 13]], [[48, 23]]]


@pytest.mark.parametrize("method", ["add_points", "iter_tracking"])
@pytest.mark.parametrize("source", ["frames", "video"])
def test_failed_propagation_releases_session(clip, segmenter, method, source):
    session = segmenter.session
    getattr(session, method).side_effect = ExecutionCancelled("stopped")
    with pytest.raises(ExecutionCancelled, match="stopped"):
        if source == "frames":
            segmenter.segment_frames([np.zeros((64, 64, 3), dtype=np.uint8)], seed_pos_groups=GROUPS)
        else:
            segmenter.segment_video(clip, points=GROUPS[0], seed_pos_groups=GROUPS)
    session.close_video.assert_called_once_with()


def test_missing_object_preserves_columns_and_transforms(clip, segmenter):
    result = segmenter.segment_video(clip, points=GROUPS[0], seed_pos_groups=GROUPS)
    assert result["frames_processed"] == 3
    segmenter.session.close_video.assert_called_once_with()
    data = result["mask_data"]
    np.testing.assert_array_equal(np.load(data["areas"]), [[49, 49], [0, 49], [0, 0]])
    centroids = np.load(data["centroids"])
    assert np.isnan(centroids[1, 0]).all()
    np.testing.assert_array_equal(centroids[1, 1], [48, 23])
    np.testing.assert_array_equal(np.load(data["bboxes"])[1, 1], [45, 20, 51, 26])
    with h5py.File(data["masks"], "r") as store:
        assert store["masks"].shape == (3, 2, 64, 64)
        assert not store["masks"][1, 0].any()
        assert store["masks"][1, 1, 23, 48] == 1
        np.testing.assert_array_equal(store["centroids"][:], centroids)
    transforms = json.loads(Path(result["roi_data"]["transforms"]).read_text(encoding="utf-8"))
    assert transforms["0"]["frames"][1]["missing"]
    transform = transforms["1"]["frames"][1]
    assert not transform["missing"]
    roi_pt = (
        48 - transform["crop_x1"] + transform["roi_offset_x"],
        23 - transform["crop_y1"] + transform["roi_offset_y"],
    )
    assert tuple(segmenter.map_roi_point_to_raw(roi_pt, transform)) == (48, 23)


def test_roi_video_dimensions_match_saved_transform_for_odd_crops(clip, segmenter, monkeypatch):
    monkeypatch.setenv("ROI_VIDEO_MARGIN_PX", "20")
    result = segmenter.segment_video(clip, points=GROUPS[0], seed_pos_groups=GROUPS)
    transforms = json.loads(Path(result["roi_data"]["transforms"]).read_text(encoding="utf-8"))
    for obj_id, path in result["roi_data"]["videos"].items():
        video = cv2.VideoCapture(path)
        try:
            ok, image = video.read()
            assert ok
            actual = list(image.shape[:2][::-1])
            assert actual == transforms[obj_id]["roi_size"]
            assert min(actual) >= 47
        finally:
            video.release()


def test_explicit_groups_need_no_redundant_point_or_automatic_grounding(clip, segmenter):
    segmenter.resolve_seed_points = Mock(side_effect=AssertionError("unexpected grounding request"))
    result = segmenter.segment_video(
        clip, user_description="two mice", seed_pos_groups=GROUPS, generate_roi_videos=False
    )
    assert result["points_used"] == [[13, 13], [48, 23]]
    assert segmenter.session.add_points.call_count == 2


def test_action_preprocessing_preserves_frames_and_time_conversion(clip, monkeypatch, tmp_path):
    from tools.interactive.action_segmentation import preprocess_video_for_gemini

    monkeypatch.chdir(tmp_path)
    result = preprocess_video_for_gemini(clip, {"enabled": True, "resolution_scale": 3, "target_fps": 1})
    assert result["timing_adjustment"] == pytest.approx(1 / 5)
    capture = cv2.VideoCapture(result["processed_video_path"])
    try:
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(1)
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 3
        assert capture.get(cv2.CAP_PROP_FRAME_WIDTH) == 22
    finally:
        capture.release()


def test_contact_sheet_write_error_reaches_the_caller(clip, monkeypatch, tmp_path):
    from tools.interactive.action_segmentation import _codex_action_montages

    monkeypatch.setattr(cv2, "imwrite", lambda *_args: False)
    with pytest.raises(OSError, match="contact sheet"):
        _codex_action_montages(clip, {"experiment_root": str(tmp_path)})


def test_action_preprocessing_cannot_claim_a_failed_export(clip, monkeypatch, tmp_path):
    from tools.interactive.action_segmentation import preprocess_video_for_gemini

    monkeypatch.chdir(tmp_path)
    writer = Mock()
    writer.isOpened.return_value = False
    monkeypatch.setattr(cv2, "VideoWriter", lambda *_args: writer)
    with pytest.raises(RuntimeError, match="video writer"):
        preprocess_video_for_gemini(clip, {"enabled": True})
    writer.release.assert_called_once_with()


def test_failed_video_encoder_is_closed_and_not_reported_as_an_output(clip, segmenter, monkeypatch):
    writer = Mock()
    writer.isOpened.return_value = False
    monkeypatch.setattr(cv2, "VideoWriter", lambda *_args: writer)
    with pytest.raises(RuntimeError, match="video writer"):
        segmenter.segment_video(clip, points=GROUPS[0], seed_pos_groups=GROUPS, generate_roi_videos=False)
    writer.release.assert_called_once_with()


def test_roi_writer_failure_closes_previously_opened_writers(clip, segmenter, monkeypatch):
    first = Mock()
    second = Mock()
    second.isOpened.return_value = False
    monkeypatch.setattr(cv2, "VideoWriter", Mock(side_effect=[first, second]))
    masks = np.zeros((3, 2, 64, 64), dtype=np.uint8)
    boxes = np.full((3, 2, 4), np.nan)
    with pytest.raises(RuntimeError, match="video writer"):
        segmenter._build_roi_videos(clip, masks, boxes, fps=5)
    first.release.assert_called_once_with()
    second.release.assert_called_once_with()


# Video resources
# Decoder ownership during failed tracking and segmentation runs.


@pytest.mark.parametrize("backend", ["grounding", "detection"])
def test_failure_during_anchor_decoding_releases_the_capture(monkeypatch, backend):
    capture = Mock()
    capture.read.side_effect = OSError("failed read")
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: capture)
    with pytest.raises(OSError, match="failed read"):
        if backend == "grounding":
            tracker = GroundingTracking.__new__(GroundingTracking)
            tracker._decode_specific_video_frames("source.avi", [0])
        else:
            BehaveAgentDetectorMixin._decode_specific_frames("source.avi", [0])

    capture.release.assert_called_once()


def test_unopened_lazy_video_releases_the_capture(monkeypatch):
    capture = Mock()
    capture.isOpened.return_value = False
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: capture)
    with pytest.raises(RuntimeError, match="open video"):
        LazyVideoFrames("source.avi", image_size=32)

    capture.release.assert_called_once()


def test_inference_setup_failure_drops_the_lazy_loader_and_state(monkeypatch):
    capture = Mock()
    capture.get.return_value = 4
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: capture)
    session = NeuroSamSession()
    session.predictor = SimpleNamespace(image_size=32)

    def fail_initialization(loader):
        session.inference_state = {"images": loader}
        raise RuntimeError("feature extraction failed")

    monkeypatch.setattr(session, "_init_inference_state", fail_initialization)
    with pytest.raises(RuntimeError, match="feature extraction failed"):
        session.load_video("source.avi")

    assert session.inference_state is None
    assert session.frame_loader is None
    capture.release.assert_called_once()


# Mask files
# Failure handling for the dense, sparse, and rigid mask file formats.


@pytest.mark.parametrize("kind", ["dense", "sparse", "rigid"])
def test_mask_replacement_keeps_the_last_complete_revision(tmp_path, monkeypatch, kind):
    path = tmp_path / "mask.h5d"
    reference = np.ones((40, 60), dtype=np.uint8)
    mask_store.save_mask_h5d(path, masks=reference)
    previous = path.read_bytes()

    def out_of_space(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(mask_store, "_create_dataset", out_of_space)
    with pytest.raises(OSError, match="disk full"):
        if kind == "dense":
            mask_store.save_mask_h5d(path, masks=reference)
        elif kind == "sparse":
            mask_store.save_sparse_mask_sidecar(
                path,
                frame_indices=np.array([0]),
                masks=reference[None, None],
                valid=np.array([[True]]),
                total_frames=1,
                height=40,
                width=60,
            )
        else:
            mask_store.save_rigid_mask_track_h5d(
                path, reference_mask=reference, translations_px=np.zeros((1, 2))
            )

    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]


def test_mask_replacement_respects_a_shared_file_symlink(tmp_path):
    path = tmp_path / "mask.h5d"
    link = tmp_path / "link.h5d"
    link.symlink_to(path)
    mask = np.ones((40, 60), dtype=np.uint8)
    mask_store.save_mask_h5d(path, masks=mask)
    path.chmod(0o640)

    assert mask_store.save_mask_h5d(link, masks=mask * 0) == str(link)

    assert link.is_symlink()
    assert path.stat().st_mode & 0o777 == 0o640
    saved = mask_store.open_mask_array(path)
    try:
        np.testing.assert_array_equal(saved[:], np.zeros_like(mask))
    finally:
        saved.close()


@pytest.mark.parametrize(("field", "shape"), [("reference_mask", (1, 2, 3)), ("translations_px", (4, 3))])
def test_invalid_rigid_tracks_report_the_actual_shape_and_release_the_file(tmp_path, field, shape):
    path = tmp_path / "bad.h5d"
    shapes = {"reference_mask": (2, 3), "translations_px": (4, 2), field: shape}
    with h5py.File(path, "w") as handle:
        handle.attrs["format"] = mask_store.RIGID_MASK_TRACK_FORMAT
        for key, dims in shapes.items():
            handle.create_dataset(key, data=np.zeros(dims, dtype=np.float32))
    with pytest.raises(ValueError) as error:
        mask_store.open_mask_array(path)
    assert str(shape) in str(error.value)
    with h5py.File(path, "r+") as handle:
        assert handle[field].shape == shape


def test_mask_reader_rejects_a_group_in_place_of_the_mask_dataset(tmp_path):
    path = tmp_path / "group.h5d"
    with h5py.File(path, "w") as handle:
        handle.create_group("masks")
    with pytest.raises(ValueError, match="masks"):
        mask_store.open_mask_array(path)
