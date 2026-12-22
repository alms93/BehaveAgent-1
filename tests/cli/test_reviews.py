"""Review queue shared by the CLI, the GUI and the review window."""

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import cv2
import numpy as np
import pytest
from PyQt6.QtWidgets import QDialog, QMessageBox

import core.media_review as media_review
from behaveagent_qt import sidecar
from behaveagent_qt.main_window import MainWindow
from behaveagent_qt.widgets.anchor_review_dialog import AnchorReviewDialog
from core.media_review import (
    InvalidMediaError,
    InvalidOverlayError,
    KeypointOverlay,
    MediaReviewError,
    create_contact_sheet,
    evenly_spaced_frame_indices,
    extract_video_frame,
    render_overlay_preview,
    validate_anchor_review_entry,
    validate_frame_path,
    validate_video_path,
)
from core.review_queue import (
    InvalidReviewTransition,
    ReviewArtifactError,
    ReviewConflictError,
    ReviewCorruptionError,
    ReviewNotFoundError,
    ReviewQueue,
)
from core.state_utils import get_pending_action

# Review queue


def _anchor_request(tmp_path: Path) -> tuple[dict, Path, Path]:
    video_path = tmp_path / "source.avi"
    video_path.write_bytes(b"synthetic-video")
    anchors_path = tmp_path / "source_anchors.npy"
    np.save(
        anchors_path,
        np.array([[10.0, 12.0, np.nan, np.nan]], dtype=np.float32),
    )
    bundle_path = tmp_path / "source_anchor_review.json"
    bundle_path.write_text(json.dumps({"video_path": str(video_path)}), encoding="utf-8")
    request = {
        "anchor_review_required": True,
        "mode": "single_video",
        "raw_video_path": video_path,
        "entries": [
            {
                "display_name": "source.avi",
                "video_path": video_path,
                "anchor_coords_path": anchors_path,
                "review_bundle_path": bundle_path,
                "label_order": ["nose", "tail"],
                "sampled_frame_indices": [0],
            }
        ],
    }
    return request, anchors_path, video_path


def test_enqueue_persists_request_and_immutable_source_provenance(tmp_path):
    experiment = tmp_path / "experiment"
    queue = ReviewQueue.for_experiment(experiment)
    request, anchors_path, video_path = _anchor_request(tmp_path)

    review = queue.enqueue("anchor_review", request, actor="test")

    assert queue.root == (experiment / "long_term_memory" / "reviews").resolve()
    assert review["status"] == "pending"
    assert review["revision"] == 0
    assert Path(queue.manifest_path(review["id"])).is_file()
    assert review["request"]["raw_video_path"] == str(video_path)
    source_paths = {item["path"] for item in review["source_artifacts"]}
    assert str(video_path.resolve()) in source_paths
    assert str(anchors_path.resolve()) in source_paths
    assert all(item["immutable"] for item in review["source_artifacts"])
    assert review["source_snapshot_sha256"]


def test_directory_source_detects_nested_content_change(tmp_path):
    queue = ReviewQueue(tmp_path / "reviews")
    bundle = tmp_path / "review-bundle"
    bundle.mkdir()
    nested = bundle / "anchors.json"
    nested.write_text('{"point": 1}', encoding="utf-8")
    review = queue.enqueue(
        "anchor_review",
        {
            "anchor_review_required": True,
            "review_bundle_path": str(bundle),
            "entries": [],
        },
    )
    bundle_mtime = bundle.stat().st_mtime_ns

    nested.write_text('{"point": 2}', encoding="utf-8")

    assert bundle.stat().st_mtime_ns == bundle_mtime
    mismatches = queue.verify_artifacts(review["id"])
    assert any(item["reason"] == "artifact_content_changed" for item in mismatches)
    with pytest.raises(ReviewArtifactError, match="source changed"):
        queue.approve(review["id"], expected_revision=0)


def test_enqueue_deduplicates_only_active_identical_requests(tmp_path):
    queue = ReviewQueue(tmp_path / "reviews")
    request, _, _ = _anchor_request(tmp_path)

    first = queue.enqueue("anchor_review", request)
    duplicate = queue.enqueue("anchor_review", request)
    rejected = queue.reject(first["id"], expected_revision=0)
    replacement = queue.enqueue("anchor_review", request)

    assert duplicate["id"] == first["id"]
    assert rejected["status"] == "rejected"
    assert replacement["id"] != first["id"]


def test_revision_checked_approval_copies_correction_and_builds_resume_request(
    tmp_path,
):
    queue = ReviewQueue(tmp_path / "reviews")
    request, source_anchors, _ = _anchor_request(tmp_path)
    original_bytes = source_anchors.read_bytes()
    review = queue.enqueue("anchor_review", request)
    opened = queue.open(review["id"], expected_revision=review["revision"], actor="cli")
    corrected_path = tmp_path / "edited.npy"
    np.save(
        corrected_path,
        np.array([[20.0, 21.0, 30.0, 31.0]], dtype=np.float32),
    )

    with pytest.raises(ReviewConflictError):
        queue.approve(
            review["id"],
            expected_revision=review["revision"],
            corrected_artifacts=[corrected_path],
        )

    approved = queue.approve(
        review["id"],
        expected_revision=opened["revision"],
        corrected_artifacts=[
            {
                "path": corrected_path,
                "role": "reviewed_anchor_path",
                "metadata": {"entry_index": 0},
            }
        ],
        actor="cli",
    )
    correction = approved["corrected_artifacts"][0]
    correction_path = Path(correction["path"])
    resume = queue.build_resume_request(review["id"])

    assert approved["status"] == "approved"
    assert approved["revision"] == 2
    assert correction_path.is_file()
    assert correction_path.is_relative_to(queue.review_dir(review["id"]))
    assert correction_path != corrected_path.resolve()
    assert correction["metadata"]["submitted_path"] == str(corrected_path.resolve())
    assert correction["metadata"]["copied_into_review"] is True
    assert source_anchors.read_bytes() == original_bytes
    assert resume["entries"][0]["reviewed_anchor_path"] == str(correction_path)
    assert resume["review_id"] == review["id"]

    resumed = queue.mark_resumed(
        review["id"],
        expected_revision=approved["revision"],
        result={"tracking_status": "completed"},
    )
    assert resumed["status"] == "resumed"
    with pytest.raises(InvalidReviewTransition):
        queue.open(review["id"], expected_revision=resumed["revision"])


def test_corrected_artifact_cannot_alias_immutable_source(tmp_path):
    queue = ReviewQueue(tmp_path / "reviews")
    request, anchors_path, _ = _anchor_request(tmp_path)
    review = queue.enqueue("anchor_review", request)

    with pytest.raises(ReviewArtifactError, match="immutable source"):
        queue.approve(
            review["id"],
            expected_revision=0,
            corrected_artifacts=[
                {
                    "path": anchors_path,
                    "role": "reviewed_anchor_path",
                    "metadata": {"entry_index": 0},
                }
            ],
        )

    unchanged = queue.get(review["id"])
    assert unchanged["status"] == "pending"
    assert unchanged["revision"] == 0


def test_failed_review_can_be_reopened_without_losing_prior_corrections(tmp_path):
    queue = ReviewQueue(tmp_path / "reviews")
    request, _, _ = _anchor_request(tmp_path)
    correction = tmp_path / "corrected.npy"
    np.save(correction, np.zeros((1, 4), dtype=np.float32))
    review = queue.enqueue("anchor_review", request)
    approved = queue.approve(
        review["id"],
        expected_revision=0,
        corrected_artifacts=[
            {
                "path": correction,
                "role": "reviewed_anchor_path",
                "metadata": {"entry_index": 0},
            }
        ],
    )
    failed = queue.fail(
        review["id"],
        expected_revision=approved["revision"],
        error="transient resume failure",
    )
    reopened = queue.open(review["id"], expected_revision=failed["revision"])
    approved_again = queue.approve(review["id"], expected_revision=reopened["revision"])

    assert approved_again["status"] == "approved"
    assert approved_again["corrected_artifacts"] == (approved["corrected_artifacts"])


def test_source_and_correction_content_are_verified_before_resume(tmp_path):
    queue = ReviewQueue(tmp_path / "reviews")
    request, anchors_path, _ = _anchor_request(tmp_path)
    review = queue.enqueue("anchor_review", request)
    np.save(anchors_path, np.ones((1, 4), dtype=np.float32))

    with pytest.raises(ReviewArtifactError, match="source changed"):
        queue.approve(review["id"], expected_revision=0)

    fresh = tmp_path / "fresh"
    fresh.mkdir()
    fresh_queue = ReviewQueue(fresh / "reviews")
    fresh_request, _, _ = _anchor_request(fresh)
    correction = fresh / "corrected.npy"
    np.save(correction, np.zeros((1, 4), dtype=np.float32))
    fresh_review = fresh_queue.enqueue("anchor_review", fresh_request)
    approved = fresh_queue.approve(
        fresh_review["id"],
        expected_revision=0,
        corrected_artifacts=[
            {
                "path": correction,
                "role": "reviewed_anchor_path",
                "metadata": {"entry_index": 0},
            }
        ],
    )
    durable_correction = Path(approved["corrected_artifacts"][0]["path"])
    np.save(durable_correction, np.ones((1, 4), dtype=np.float32))

    mismatches = fresh_queue.verify_artifacts(fresh_review["id"])
    assert any(item["reason"] == "artifact_content_changed" for item in mismatches)
    with pytest.raises(ReviewArtifactError, match="before resume"):
        fresh_queue.build_resume_request(fresh_review["id"])


def test_manifest_detects_mutation_of_immutable_request_snapshot(tmp_path):
    queue = ReviewQueue(tmp_path / "reviews")
    request, _, _ = _anchor_request(tmp_path)
    review = queue.enqueue("anchor_review", request)
    manifest_path = queue.manifest_path(review["id"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["request"]["mode"] = "tampered"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ReviewCorruptionError, match="provenance"):
        queue.get(review["id"])


def test_list_reviews_filters_status_and_action_type(tmp_path):
    queue = ReviewQueue(tmp_path / "reviews")
    request, _, _ = _anchor_request(tmp_path)
    anchor = queue.enqueue("anchor_review", request, review_id="anchor-one")
    model = queue.enqueue(
        "tracking_model_preview",
        {"candidates": [{"id": "model-a"}]},
        review_id="model-one",
    )
    queue.reject(anchor["id"], expected_revision=0)

    assert [
        item["id"] for item in queue.list_reviews(statuses="pending", action_type="tracking_model_preview")
    ] == [model["id"]]
    assert queue.list_reviews(statuses="approved") == []


def test_list_reviews_skips_malformed_manifest_without_hiding_valid_work(
    tmp_path,
):
    queue = ReviewQueue(tmp_path / "reviews")
    valid = queue.enqueue(
        "anchor_review",
        {"anchor_review_required": True, "entries": []},
        review_id="valid-review",
    )
    corrupt_dir = queue.review_dir("corrupt-review")
    corrupt_dir.mkdir()
    queue.manifest_path("corrupt-review").write_text(
        json.dumps(
            {
                "schema_version": "garbage",
                "id": "corrupt-review",
                "status": "pending",
                "revision": "also-garbage",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ReviewCorruptionError, match="malformed"):
        queue.get("corrupt-review")
    assert [item["id"] for item in queue.list_reviews()] == [valid["id"]]


def test_unknown_transition_does_not_create_a_phantom_review_directory(
    tmp_path,
):
    queue = ReviewQueue(tmp_path / "reviews")

    with pytest.raises(ReviewNotFoundError):
        queue.open("does-not-exist", expected_revision=0)

    assert not queue.review_dir("does-not-exist").exists()


def test_only_one_front_end_can_claim_the_same_revision(tmp_path):
    queue = ReviewQueue(tmp_path / "reviews")
    review = queue.enqueue(
        "tracking_model_preview",
        {"candidates": [{"id": "model-a"}]},
    )
    barrier = Barrier(2)

    def claim(actor):
        contender = ReviewQueue(queue.root)
        barrier.wait()
        try:
            contender.open(review["id"], expected_revision=0, actor=actor)
            return "opened"
        except ReviewConflictError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(claim, ("cli", "gui")))

    assert sorted(outcomes) == ["conflict", "opened"]
    assert queue.get(review["id"])["revision"] == 1


def test_resume_claim_is_exclusive_and_recoverable_after_release(tmp_path):
    queue = ReviewQueue(tmp_path / "reviews")
    pending = queue.enqueue(
        "anchor_review",
        {"anchor_review_required": True, "entries": []},
    )
    approved = queue.approve(
        pending["id"],
        expected_revision=pending["revision"],
        corrected_artifacts=[],
    )

    first = queue.claim_resume(
        approved["id"],
        expected_revision=approved["revision"],
        actor="first",
    )
    assert first is not None
    assert first.manifest["status"] == "resuming"
    assert (
        ReviewQueue(queue.root).claim_resume(
            approved["id"],
            expected_revision=first.manifest["revision"],
            actor="second",
        )
        is None
    )

    first.release()
    current = queue.get(approved["id"])
    recovered = ReviewQueue(queue.root).claim_resume(
        approved["id"],
        expected_revision=current["revision"],
        actor="recovered",
    )
    assert recovered is not None
    assert recovered.manifest["status"] == "resuming"
    recovered.release()


def test_editor_claim_reopens_failed_review_and_excludes_second_editor(tmp_path):
    queue = ReviewQueue(tmp_path / "reviews")
    pending = queue.enqueue("anchor_review", {"entries": []})
    failed = queue.fail(
        pending["id"],
        expected_revision=pending["revision"],
        error="validation failed",
    )

    lease = queue.claim_edit(
        failed["id"],
        expected_revision=failed["revision"],
    )
    assert lease is not None
    assert lease.manifest["status"] == "open"
    assert (
        ReviewQueue(queue.root).claim_edit(
            failed["id"],
            expected_revision=lease.manifest["revision"],
        )
        is None
    )
    lease.release()


def test_lock_closes_file_descriptor_only_once_on_body_error(tmp_path, monkeypatch):
    from core import review_queue

    closed = []
    real_close = review_queue.os.close

    def track_close(fd):
        closed.append(fd)
        real_close(fd)

    # The file object owns the descriptor once fdopen succeeds. An explicit
    # close after leaving its context could close another thread's new file.
    monkeypatch.setattr(review_queue.os, "close", track_close)
    with pytest.raises(RuntimeError, match="interrupted"):
        with review_queue._exclusive_lock(tmp_path / "request.lock"):
            raise RuntimeError("interrupted")
    assert not closed


# Frames and media


def _write_video(
    path: Path,
    *,
    frame_count: int = 6,
    size: tuple[int, int] = (64, 48),
    fps: float = 10.0,
) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        size,
    )
    assert writer.isOpened()
    for frame_index in range(frame_count):
        frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        frame[:] = (
            frame_index * 10,
            frame_index * 20,
            frame_index * 30,
        )
        cv2.putText(
            frame,
            str(frame_index),
            (3, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        writer.write(frame)
    writer.release()


def _overlay(tmp_path: Path, frame_count: int = 6) -> KeypointOverlay:
    coordinates = np.full((frame_count, 4), np.nan, dtype=np.float32)
    for frame_index in range(frame_count):
        coordinates[frame_index] = [
            20.0 + frame_index,
            24.0,
            42.0,
            24.0,
        ]
    path = tmp_path / "coordinates.npy"
    np.save(path, coordinates)
    return KeypointOverlay(
        coordinates_path=str(path),
        label_order=("nose", "tail"),
        color_map={"nose": [255, 0, 0], "tail": [0, 255, 0]},
        point_radius=4,
        skeleton_edges=((0, 1),),
        trail_length=3,
    )


def test_validate_video_and_frame_paths(tmp_path):
    video_path = tmp_path / "source.avi"
    _write_video(video_path)

    info = validate_video_path(video_path)
    artifact = extract_video_frame(video_path, 2, tmp_path / "frame.png")
    frame_info = validate_frame_path(artifact.path)

    assert info.path == str(video_path.resolve())
    assert info.frame_count == 6
    assert info.fps == pytest.approx(10.0, rel=0.05)
    assert (info.width, info.height) == (64, 48)
    assert artifact.frame_indices == (2,)
    assert (frame_info.width, frame_info.height, frame_info.channels) == (
        64,
        48,
        3,
    )


def test_invalid_or_out_of_range_media_is_rejected(tmp_path):
    invalid = tmp_path / "invalid.avi"
    invalid.write_bytes(b"not a video")
    with pytest.raises(InvalidMediaError):
        validate_video_path(invalid)

    video_path = tmp_path / "source.avi"
    _write_video(video_path)
    with pytest.raises(InvalidMediaError, match="outside video range"):
        extract_video_frame(video_path, 100, tmp_path / "frame.png")
    with pytest.raises(MediaReviewError, match="must not overwrite"):
        extract_video_frame(video_path, 0, video_path)


def test_extract_frame_draws_keypoint_overlay_without_gui(tmp_path):
    video_path = tmp_path / "source.avi"
    _write_video(video_path)
    overlay = _overlay(tmp_path)

    plain = extract_video_frame(video_path, 3, tmp_path / "plain.png")
    drawn = extract_video_frame(
        video_path,
        3,
        tmp_path / "overlay.png",
        overlay=overlay,
    )
    plain_image = cv2.imread(plain.path)
    drawn_image = cv2.imread(drawn.path)

    assert drawn.kind == "overlay_frame"
    assert not np.array_equal(plain_image, drawn_image)
    # The configured nose is RGB red, so the rendered OpenCV pixel is BGR red.
    neighborhood = drawn_image[18:31, 17:30]
    assert np.any((neighborhood[..., 2] > 180) & (neighborhood[..., 1] < 100) & (neighborhood[..., 0] < 100))


def test_contact_sheet_uses_requested_frames_and_overlay(tmp_path):
    video_path = tmp_path / "source.avi"
    _write_video(video_path)
    overlay = _overlay(tmp_path)
    output_path = tmp_path / "sheet.png"

    artifact = create_contact_sheet(
        video_path,
        [0, 3, 5, 3],
        output_path,
        overlay=overlay,
        columns=2,
        tile_width=160,
        title="Anchor review",
    )
    image = cv2.imread(str(output_path))

    assert artifact.kind == "overlay_contact_sheet"
    assert artifact.frame_indices == (0, 3, 5)
    assert artifact.metadata["columns"] == 2
    assert artifact.metadata["rows"] == 2
    assert image.shape[1] == 320
    assert image.shape[0] > 200


def test_evenly_spaced_frames_are_deterministic_and_unique(tmp_path):
    video_path = tmp_path / "source.avi"
    _write_video(video_path, frame_count=6)

    assert evenly_spaced_frame_indices(video_path, 3) == [0, 2, 5]
    assert evenly_spaced_frame_indices(video_path, 1, include_endpoints=False) == [2]


def test_overlay_preview_writes_decodable_video(tmp_path):
    video_path = tmp_path / "source.avi"
    _write_video(video_path)
    overlay = _overlay(tmp_path)
    output_path = tmp_path / "preview.avi"

    artifact = render_overlay_preview(
        video_path,
        output_path,
        overlay,
        start_frame=1,
        end_frame=6,
        frame_step=2,
    )
    preview = validate_video_path(output_path)

    assert artifact.kind == "overlay_video"
    assert artifact.frame_indices == (1, 3, 5)
    assert preview.frame_count == 3
    assert preview.fps == pytest.approx(5.0, rel=0.1)


def test_invalid_coordinate_shape_is_rejected(tmp_path):
    video_path = tmp_path / "source.avi"
    _write_video(video_path)
    path = tmp_path / "bad.npy"
    np.save(path, np.zeros((6, 3), dtype=np.float32))
    overlay = KeypointOverlay(coordinates_path=str(path))

    with pytest.raises(InvalidOverlayError, match="even"):
        extract_video_frame(
            video_path,
            0,
            tmp_path / "bad-overlay.png",
            overlay=overlay,
        )


def test_anchor_review_entry_validates_video_frames_and_coordinate_schema(tmp_path):
    video_path = tmp_path / "source.avi"
    _write_video(video_path)
    coordinates_path = tmp_path / "anchors.npy"
    np.save(coordinates_path, np.zeros((6, 4), dtype=np.float32))

    info = validate_anchor_review_entry(
        {
            "video_path": str(video_path),
            "sampled_frame_indices": [0, 3, 5],
            "label_order": ["nose", "tail"],
            "anchor_coords_path": str(coordinates_path),
        }
    )

    assert info.path == str(video_path.resolve())
    assert info.frame_count == 6


@pytest.mark.parametrize(
    ("shape", "frames", "message"),
    [
        ((6, 2, 2), [0, 5], "must be 2-D"),
        ((6, 6), [0, 5], "columns do not match"),
        ((3, 4), [0, 5], "rows do not cover"),
    ],
)
def test_anchor_review_entry_rejects_incompatible_coordinate_arrays(
    tmp_path,
    shape,
    frames,
    message,
):
    video_path = tmp_path / "source.avi"
    _write_video(video_path)
    coordinates_path = tmp_path / "anchors.npy"
    np.save(coordinates_path, np.zeros(shape, dtype=np.float32))

    with pytest.raises(InvalidOverlayError, match=message):
        validate_anchor_review_entry(
            {
                "video_path": str(video_path),
                "sampled_frame_indices": frames,
                "label_order": ["nose", "tail"],
                "anchor_coords_path": str(coordinates_path),
            }
        )


def test_anchor_review_entry_rejects_out_of_range_sampled_frame(tmp_path):
    video_path = tmp_path / "source.avi"
    _write_video(video_path)
    coordinates_path = tmp_path / "anchors.npy"
    np.save(coordinates_path, np.zeros((7, 4), dtype=np.float32))

    with pytest.raises(InvalidMediaError, match="outside video range"):
        validate_anchor_review_entry(
            {
                "video_path": str(video_path),
                "sampled_frame_indices": [6],
                "label_order": ["nose", "tail"],
                "anchor_coords_path": str(coordinates_path),
            }
        )


def test_anchor_review_entry_decodes_every_selected_frame(tmp_path, monkeypatch):
    video_path = tmp_path / "source.avi"
    _write_video(video_path)
    coordinates_path = tmp_path / "anchors.npy"
    np.save(coordinates_path, np.zeros((6, 4), dtype=np.float32))
    original_decode = media_review._decode_frame
    decoded: list[int] = []

    def fail_second_selected_frame(capture, frame_index, *, source_path):
        decoded.append(frame_index)
        if frame_index == 4:
            raise InvalidMediaError("selected frame is undecodable")
        return original_decode(capture, frame_index, source_path=source_path)

    monkeypatch.setattr(
        media_review,
        "_decode_frame",
        fail_second_selected_frame,
    )
    with pytest.raises(InvalidMediaError, match="selected frame is undecodable"):
        validate_anchor_review_entry(
            {
                "video_path": str(video_path),
                "sampled_frame_indices": [1, 4],
                "label_order": ["nose", "tail"],
                "anchor_coords_path": str(coordinates_path),
            }
        )
    assert decoded == [1, 4]


def test_review_entry_overlay_is_strict_but_legacy_overlay_remains_permissive(
    tmp_path,
):
    video_path = tmp_path / "source.avi"
    _write_video(video_path)
    coordinates_path = tmp_path / "anchors.npy"
    np.save(coordinates_path, np.zeros((6, 4), dtype=np.float32))
    entry = {
        "video_path": str(video_path),
        "sampled_frame_indices": [0],
        "label_order": ["nose"],
        "anchor_coords_path": str(coordinates_path),
    }

    with pytest.raises(InvalidOverlayError, match="labels do not match"):
        extract_video_frame(
            video_path,
            0,
            tmp_path / "strict.png",
            overlay=KeypointOverlay.from_review_entry(entry),
        )

    artifact = extract_video_frame(
        video_path,
        0,
        tmp_path / "legacy.png",
        overlay=KeypointOverlay(
            coordinates_path=str(coordinates_path),
            label_order=("nose",),
        ),
    )
    assert Path(artifact.path).is_file()


def test_strict_review_overlay_rejects_frame_outside_coordinate_rows(tmp_path):
    video_path = tmp_path / "source.avi"
    _write_video(video_path)
    coordinates_path = tmp_path / "anchors.npy"
    np.save(coordinates_path, np.zeros((2, 4), dtype=np.float32))

    with pytest.raises(InvalidOverlayError, match="outside coordinate range"):
        extract_video_frame(
            video_path,
            3,
            tmp_path / "strict.png",
            overlay=KeypointOverlay.from_review_entry(
                {
                    "label_order": ["nose", "tail"],
                    "anchor_coords_path": str(coordinates_path),
                }
            ),
        )


# Reviews in the GUI


class _StatusBar:
    def __init__(self):
        self.messages = []

    def showMessage(self, message):
        self.messages.append(message)


class _Worker:
    def __init__(self):
        self.started = []
        self.last_status = "running"
        self.last_error = None

    def isRunning(self):
        return False

    def execute_anchor_review_resume(self, request, analysis_data, *, retry_request=None):
        self.started.append(
            (
                copy.deepcopy(request),
                copy.deepcopy(analysis_data),
                copy.deepcopy(retry_request),
            )
        )
        return True


class _Settings:
    def __init__(self, *, autosave_enabled=True, autoload_enabled=True):
        self.autosave_enabled = autosave_enabled
        self.autoload_enabled = autoload_enabled

    def get(self, key, default=None):
        if key == "session/autosave_enabled":
            return self.autosave_enabled
        if key == "session/autoload_enabled":
            return self.autoload_enabled
        if key == "session/autosave_filename":
            return "autosave.json"
        return default


class _ExperimentManager:
    def __init__(self):
        self.updated = []

    def update_last_accessed(self, experiment_id):
        self.updated.append(experiment_id)


class _AcceptedAnchorDialog:
    def deleteLater(self):
        self.released = True

    def __init__(self, **_kwargs):
        self._coords = np.array(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            dtype=np.float32,
        )

    def exec(self):
        return QDialog.DialogCode.Accepted

    def save_reviewed_anchors(self, output_path=None):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, self._coords)
        return str(output_path)


class _RejectedAnchorDialog(_AcceptedAnchorDialog):
    def exec(self):
        return QDialog.DialogCode.Rejected


def _gui_write_video(path):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (24, 16),
    )
    assert writer.isOpened()
    for value in (20, 80, 140):
        writer.write(np.full((16, 24, 3), value, dtype=np.uint8))
    writer.release()


def _window_with_review(tmp_path):
    experiment_root = tmp_path / "experiment"
    ltm = experiment_root / "long_term_memory"
    ltm.mkdir(parents=True)
    video_path = experiment_root / "clip.avi"
    _gui_write_video(video_path)
    anchor_path = experiment_root / "clip_anchors.npy"
    np.save(
        anchor_path,
        np.array(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            dtype=np.float32,
        ),
    )
    request = {
        "anchor_review_required": True,
        "mode": "single_video_tracking",
        "raw_video_path": str(video_path),
        "entries": [
            {
                "display_name": "clip",
                "video_path": str(video_path),
                "sampled_frame_indices": [0, 2],
                "label_order": ["nose"],
                "anchor_coords_path": str(anchor_path),
                "review_bundle_path": str(experiment_root / "bundle.json"),
            }
        ],
    }
    window = MainWindow.__new__(MainWindow)
    window.current_experiment_id = "experiment"
    window.final_state = {
        "messages": [],
        "analysis_data": {
            "experiment_id": "experiment",
            "experiment_root": str(experiment_root),
            "long_term_memory_dir": str(ltm),
            "pending_actions": {"anchor_review": copy.deepcopy(request)},
        },
    }
    window.graph_worker = _Worker()
    window.status_bar = _StatusBar()
    window._handling_anchor_review = False
    window._accept_worker_signals = True
    window._active_review_queue = None
    window._active_review_lease = None
    window._active_review_source_request = None
    window._active_review_experiment_id = None
    window._reset_live_deduplication = lambda: None
    window._autosave_current_session = lambda _reason: True
    window._persist_anchor_review_session_checkpoint = lambda _reason: None
    return window, request


@pytest.mark.parametrize(
    ("terminal_status", "expected_manifest_status", "pending_restored"),
    [
        ("success", "resumed", False),
        ("blocked", "resumed", False),
        ("error", "failed", True),
        ("cancelled", "failed", True),
    ],
)
def test_gui_anchor_review_uses_durable_edit_and_resume_leases(
    tmp_path,
    monkeypatch,
    terminal_status,
    expected_manifest_status,
    pending_restored,
):
    import behaveagent_qt.main_window as main_window_module

    window, source_request = _window_with_review(tmp_path)
    monkeypatch.setattr(main_window_module, "AnchorReviewDialog", _AcceptedAnchorDialog)

    MainWindow._maybe_run_anchor_review(window)

    queue = ReviewQueue.from_analysis_data(window.final_state["analysis_data"])
    manifests = queue.list_reviews(action_type="anchor_review")
    assert len(manifests) == 1
    assert manifests[0]["status"] == "resuming"
    assert window._active_review_lease is not None
    assert get_pending_action(window.final_state["analysis_data"], "anchor_review") is None
    resume_request = window.graph_worker.started[0][0]
    assert window.graph_worker.started[0][2] == source_request
    reviewed_path = resume_request["entries"][0]["reviewed_anchor_path"]
    assert reviewed_path.startswith(str(queue.review_dir(manifests[0]["id"])))

    window.graph_worker.last_status = terminal_status
    window.graph_worker.last_error = "continuation failed" if terminal_status == "error" else None
    checkpoint_snapshots = []

    def checkpoint(_reason):
        checkpoint_snapshots.append(
            {
                "manifest_status": queue.get(manifests[0]["id"])["status"],
                "analysis_data": copy.deepcopy(window.final_state["analysis_data"]),
            }
        )

    window._persist_anchor_review_session_checkpoint = checkpoint
    MainWindow._finalize_active_anchor_review(window, terminal_status)

    finalized = queue.get(manifests[0]["id"])
    assert finalized["status"] == expected_manifest_status
    assert [item["manifest_status"] for item in checkpoint_snapshots] == ["resuming"]
    checkpoint_analysis = checkpoint_snapshots[0]["analysis_data"]
    pending = get_pending_action(window.final_state["analysis_data"], "anchor_review")
    assert (pending is not None) is pending_restored
    if pending_restored:
        assert pending == source_request
        assert get_pending_action(checkpoint_analysis, "anchor_review") == source_request
        assert "reviewed_anchor_path" not in pending["entries"][0]
        deduplicated = queue.enqueue("anchor_review", pending, actor="test")
        assert deduplicated["id"] == finalized["id"]
        assert deduplicated["status"] == "failed"
        assert manifests[0]["id"] not in window.final_state["analysis_data"].get(
            "review_continuation_commits", {}
        )
    else:
        checkpoint_commit = checkpoint_analysis["review_continuation_commits"][manifests[0]["id"]]
        assert checkpoint_commit["status"] == terminal_status
        assert checkpoint_commit["resolved"] is True
        commit = window.final_state["analysis_data"]["review_continuation_commits"][manifests[0]["id"]]
        assert commit["action_type"] == "anchor_review"
        assert commit["status"] == terminal_status
        assert commit["resolved"] is True
    assert window._active_review_lease is None


@pytest.mark.parametrize("worker_busy", [True, False])
def test_review_restores_request_and_releases_lease_if_worker_cannot_start(
    tmp_path, monkeypatch, worker_busy
):
    from PyQt6.QtWidgets import QMessageBox

    import behaveagent_qt.main_window as main_window_module
    from behaveagent_qt import reviews

    window, request = _window_with_review(tmp_path)
    retries = []
    errors = []

    def start(*args, **kwargs):
        if worker_busy:
            return False
        raise RuntimeError("Worker startup failed")

    monkeypatch.setattr(window.graph_worker, "execute_anchor_review_resume", start)
    monkeypatch.setattr(main_window_module, "AnchorReviewDialog", _AcceptedAnchorDialog)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[-1]))
    monkeypatch.setattr(reviews.QTimer, "singleShot", lambda ms, callback: retries.append(callback))

    window._maybe_run_anchor_review()
    analysis = window.final_state["analysis_data"]
    assert get_pending_action(analysis, "anchor_review") == request
    assert window._active_review_queue is None
    assert window._active_review_lease is None
    assert window._active_review_source_request is None
    assert window._active_review_experiment_id is None
    assert not window._handling_anchor_review
    (manifest,) = ReviewQueue.from_analysis_data(analysis).list_reviews(action_type="anchor_review")
    assert manifest["status"] == "failed"
    if worker_busy:
        assert retries == [window._maybe_run_anchor_review]
        assert not errors
    else:
        assert not retries
        assert "Worker startup failed" in errors[0]


def test_gui_review_checkpoint_ignores_disabled_routine_autosave(
    tmp_path,
    monkeypatch,
):
    import behaveagent_qt.main_window as main_window_module

    window, source_request = _window_with_review(tmp_path)
    session_path = tmp_path / "autosave.json"
    window.settings = _Settings(autosave_enabled=False)
    window.experiment_manager = _ExperimentManager()
    window._get_autosave_session_path = lambda: str(session_path)
    del window._autosave_current_session
    del window._persist_anchor_review_session_checkpoint
    monkeypatch.setattr(main_window_module, "AnchorReviewDialog", _AcceptedAnchorDialog)

    MainWindow._maybe_run_anchor_review(window)
    assert MainWindow._autosave_current_session(window, "routine autosave remains disabled") is False

    queue = ReviewQueue.from_analysis_data(window.final_state["analysis_data"])
    manifest = queue.list_reviews(action_type="anchor_review")[0]
    MainWindow._finalize_active_anchor_review(window, "success")

    assert queue.get(manifest["id"])["status"] == "resumed"
    payload = json.loads(session_path.read_text())
    assert payload["analysis_data"]["pending_actions"].get("anchor_review") is None
    assert payload["analysis_data"]["review_continuation_commits"][manifest["id"]]["resolved"] is True
    assert source_request == manifest["request"]
    assert window.experiment_manager.updated == [
        "experiment",
        "experiment",
    ]


def test_gui_rejection_uses_durable_binding_and_clears_exact_gate(
    tmp_path,
    monkeypatch,
):
    from PyQt6.QtWidgets import QMessageBox

    import behaveagent_qt.main_window as main_window_module

    window, source_request = _window_with_review(tmp_path)
    snapshots = []
    window._persist_anchor_review_session_checkpoint = lambda _reason: snapshots.append(
        copy.deepcopy(window.final_state["analysis_data"])
    )
    monkeypatch.setattr(main_window_module, "AnchorReviewDialog", _RejectedAnchorDialog)
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_args, **_kwargs: QMessageBox.StandardButton.Yes,
    )

    MainWindow._maybe_run_anchor_review(window)

    queue = ReviewQueue.from_analysis_data(window.final_state["analysis_data"])
    manifest = queue.list_reviews(action_type="anchor_review")[0]
    assert manifest["status"] == "rejected"
    assert len(snapshots) == 2
    assert snapshots[0]["review_manifest_bindings"]["anchor_review"] == manifest["id"]
    assert get_pending_action(snapshots[0], "anchor_review") == source_request
    assert get_pending_action(window.final_state["analysis_data"], "anchor_review") is None
    assert (
        window.final_state["analysis_data"].get("review_manifest_bindings", {}).get("anchor_review") is None
    )
    assert (
        window.final_state["analysis_data"]["tracking_state"]["tracking_status"][
            Path(source_request["raw_video_path"]).name
        ]
        == "cancelled"
    )


def test_gui_reopens_same_dialog_when_rejection_is_not_confirmed(
    tmp_path,
    monkeypatch,
):
    from PyQt6.QtWidgets import QMessageBox

    import behaveagent_qt.main_window as main_window_module

    window, _source_request = _window_with_review(tmp_path)

    class CloseThenAcceptDialog(_AcceptedAnchorDialog):
        instances = 0
        calls = 0

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.__class__.instances += 1

        def exec(self):
            self.__class__.calls += 1
            if self.__class__.calls == 1:
                return QDialog.DialogCode.Rejected
            return QDialog.DialogCode.Accepted

    confirmations = []
    monkeypatch.setattr(main_window_module, "AnchorReviewDialog", CloseThenAcceptDialog)
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda _parent, _title, message, *_args, **_kwargs: (
            confirmations.append(message) or QMessageBox.StandardButton.No
        ),
    )

    MainWindow._maybe_run_anchor_review(window)

    assert len(confirmations) == 1
    assert CloseThenAcceptDialog.calls == 2
    assert CloseThenAcceptDialog.instances == 1
    queue = ReviewQueue.from_analysis_data(window.final_state["analysis_data"])
    manifest = queue.list_reviews(action_type="anchor_review")[0]
    assert manifest["status"] == "resuming"


def test_gui_reopened_review_seeds_from_previously_reviewed_anchors(
    tmp_path,
    monkeypatch,
):
    import behaveagent_qt.main_window as main_window_module

    window, _source_request = _window_with_review(tmp_path)
    monkeypatch.setattr(main_window_module, "AnchorReviewDialog", _AcceptedAnchorDialog)

    MainWindow._maybe_run_anchor_review(window)
    queue = ReviewQueue.from_analysis_data(window.final_state["analysis_data"])
    manifest = queue.list_reviews(action_type="anchor_review")[0]
    window.graph_worker.last_status = "cancelled"
    MainWindow._finalize_active_anchor_review(window, "cancelled")
    assert queue.get(manifest["id"])["status"] == "failed"

    seeded_paths = []

    class RecordingDialog(_AcceptedAnchorDialog):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            seeded_paths.append(kwargs.get("anchor_coords_path"))

    monkeypatch.setattr(main_window_module, "AnchorReviewDialog", RecordingDialog)
    MainWindow._maybe_run_anchor_review(window)

    assert len(seeded_paths) == 1
    assert seeded_paths[0].startswith(str(queue.review_dir(manifest["id"])))
    assert np.array_equal(
        np.load(seeded_paths[0]),
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32),
    )


def test_gui_review_checkpoint_failure_restores_gate_and_fails_manifest(
    tmp_path,
    monkeypatch,
):
    import behaveagent_qt.main_window as main_window_module

    window, source_request = _window_with_review(tmp_path)
    monkeypatch.setattr(main_window_module, "AnchorReviewDialog", _AcceptedAnchorDialog)
    MainWindow._maybe_run_anchor_review(window)
    queue = ReviewQueue.from_analysis_data(window.final_state["analysis_data"])
    manifest = queue.list_reviews(action_type="anchor_review")[0]
    attempts = []

    def fail_checkpoint(reason):
        attempts.append(reason)
        raise OSError("disk unavailable")

    window._persist_anchor_review_session_checkpoint = fail_checkpoint
    MainWindow._finalize_active_anchor_review(window, "success")

    assert len(attempts) == 2
    finalized = queue.get(manifest["id"])
    assert finalized["status"] == "failed"
    assert get_pending_action(window.final_state["analysis_data"], "anchor_review") == source_request
    assert manifest["id"] not in window.final_state["analysis_data"].get("review_continuation_commits", {})
    assert window._active_review_lease is None


@pytest.mark.parametrize("pending_kind", ["absent", "different"])
def test_gui_restart_reconciles_only_committed_consumed_source_gate(
    tmp_path,
    pending_kind,
):
    window, source_request = _window_with_review(tmp_path)
    queue = ReviewQueue.from_analysis_data(window.final_state["analysis_data"])
    manifest = queue.enqueue("anchor_review", source_request, actor="test")
    approved = queue.approve(
        manifest["id"],
        expected_revision=manifest["revision"],
        corrected_artifacts=[],
        actor="test",
    )
    abandoned = queue.claim_resume(
        manifest["id"],
        expected_revision=approved["revision"],
        actor="crashed-gui",
    )
    assert abandoned is not None
    abandoned.release()

    pending_actions = window.final_state["analysis_data"]["pending_actions"]
    if pending_kind == "absent":
        pending_actions.clear()
    else:
        different = copy.deepcopy(source_request)
        different["mode"] = "new_anchor_review"
        pending_actions["anchor_review"] = different
    window.final_state["analysis_data"]["review_continuation_commits"] = {
        manifest["id"]: {
            "action_type": "anchor_review",
            "status": "success",
            "resolved": True,
            "resume_revision": abandoned.manifest["revision"],
        }
    }

    assert MainWindow._reconcile_committed_anchor_reviews(window) == 1
    assert queue.get(manifest["id"])["status"] == "resumed"


def test_gui_restart_does_not_reconcile_when_source_gate_is_unchanged(
    tmp_path,
):
    window, source_request = _window_with_review(tmp_path)
    queue = ReviewQueue.from_analysis_data(window.final_state["analysis_data"])
    manifest = queue.enqueue("anchor_review", source_request, actor="test")
    approved = queue.approve(
        manifest["id"],
        expected_revision=manifest["revision"],
        corrected_artifacts=[],
        actor="test",
    )
    abandoned = queue.claim_resume(
        manifest["id"],
        expected_revision=approved["revision"],
        actor="crashed-gui",
    )
    assert abandoned is not None
    abandoned.release()
    window.final_state["analysis_data"]["review_continuation_commits"] = {
        manifest["id"]: {
            "action_type": "anchor_review",
            "status": "blocked",
            "resolved": True,
            "resume_revision": abandoned.manifest["revision"],
        }
    }

    assert get_pending_action(window.final_state["analysis_data"], "anchor_review") == source_request
    assert MainWindow._reconcile_committed_anchor_reviews(window) == 0
    assert queue.get(manifest["id"])["status"] == "resuming"


def test_gui_restart_restores_abandoned_consumed_gate_without_commit(
    tmp_path,
):
    window, source_request = _window_with_review(tmp_path)
    queue = ReviewQueue.from_analysis_data(window.final_state["analysis_data"])
    manifest = queue.enqueue("anchor_review", source_request, actor="test")
    approved = queue.approve(
        manifest["id"],
        expected_revision=manifest["revision"],
        corrected_artifacts=[],
        actor="test",
    )
    abandoned = queue.claim_resume(
        manifest["id"],
        expected_revision=approved["revision"],
        actor="crashed-gui",
    )
    assert abandoned is not None
    abandoned.release()
    window.final_state["analysis_data"]["pending_actions"].clear()
    checkpoints = []
    window._persist_anchor_review_session_checkpoint = lambda reason: checkpoints.append(reason)

    assert MainWindow._reconcile_committed_anchor_reviews(window) == 0
    assert get_pending_action(window.final_state["analysis_data"], "anchor_review") == source_request
    assert window.final_state["analysis_data"]["review_manifest_bindings"]["anchor_review"] == manifest["id"]
    assert queue.get(manifest["id"])["status"] == "resuming"
    assert len(checkpoints) == 1


def test_gui_reconciles_before_normal_pending_review_processing(tmp_path):
    window, _source_request = _window_with_review(tmp_path)
    window.final_state["analysis_data"]["pending_actions"].clear()
    calls = []
    window._reconcile_committed_anchor_reviews = lambda: calls.append("reconciled")

    MainWindow._maybe_run_anchor_review(window)

    assert calls == ["reconciled"]


def test_gui_autoload_invokes_review_reconciliation(tmp_path):
    window, _source_request = _window_with_review(tmp_path)
    window.settings = _Settings(autoload_enabled=False)
    window._apply_experiment_context = lambda analysis_data: analysis_data
    window._set_default_video_from_experiment_folder = lambda: None
    window._load_videos_to_gallery = lambda: None
    window.final_state["analysis_data"]["pending_actions"].clear()
    calls = []
    window._reconcile_committed_anchor_reviews = lambda: calls.append("reconciled")

    MainWindow._maybe_autoload_session(window)

    assert calls == ["reconciled"]


@pytest.mark.parametrize("outcome", ["accept", "reject", "save_failure"])
def test_editor_disposed_only_after_final_decision(tmp_path, monkeypatch, outcome):
    from PyQt6.QtWidgets import QMessageBox

    import behaveagent_qt.main_window as main_window_module

    events = []

    class Editor(_AcceptedAnchorDialog):
        def exec(self):
            events.append("open")
            if outcome == "reject" or len(events) == 1:
                return QDialog.DialogCode.Rejected
            return QDialog.DialogCode.Accepted

        def save_reviewed_anchors(self, output_path=None):
            events.append("save")
            if outcome == "save_failure":
                raise OSError("disk full")
            return super().save_reviewed_anchors(output_path)

        def deleteLater(self):
            events.append("release")

    window, _ = _window_with_review(tmp_path)
    monkeypatch.setattr(main_window_module, "AnchorReviewDialog", Editor)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: None)
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args: (
            QMessageBox.StandardButton.Yes if outcome == "reject" else QMessageBox.StandardButton.No
        ),
    )
    MainWindow._maybe_run_anchor_review(window)
    if outcome == "reject":
        assert events == ["open", "release"]
    else:
        assert events == ["open", "open", "save", "release"]


# Review window


def _sidecar_write_video(
    path: Path,
    *,
    frame_count: int = 4,
    size: tuple[int, int] = (48, 32),
) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        size,
    )
    assert writer.isOpened()
    for frame_index in range(frame_count):
        frame = np.full(
            (size[1], size[0], 3),
            frame_index * 20,
            dtype=np.uint8,
        )
        writer.write(frame)
    writer.release()


def _review_request(tmp_path: Path) -> dict:
    video_path = tmp_path / "source.avi"
    _sidecar_write_video(video_path)
    coordinates_path = tmp_path / "source_anchors.npy"
    np.save(coordinates_path, np.zeros((4, 4), dtype=np.float32))
    return {
        "entries": [
            {
                "video_path": str(video_path),
                "sampled_frame_indices": [0, 3],
                "label_order": ["nose", "tail"],
                "anchor_coords_path": str(coordinates_path),
            }
        ]
    }


class _AcceptingDialog:
    def deleteLater(self):
        self.released = True

    saved_paths: list[Path] = []

    def __init__(self, **kwargs):
        self.coordinates = np.load(kwargs["anchor_coords_path"])

    def exec(self):
        return QDialog.DialogCode.Accepted

    def save_reviewed_anchors(self, output_path=None):
        path = Path(output_path)
        self.saved_paths.append(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            np.save(handle, self.coordinates + 1)
        return str(path)


def test_dialog_save_reviewed_anchors_honors_exact_caller_path(tmp_path):
    class DialogData:
        anchor_coords_path = str(tmp_path / "legacy_anchors.npy")
        edited_anchor_coords = np.arange(8, dtype=np.float64).reshape(2, 4)

    exact_path = tmp_path / "nested" / "review-correction"
    returned = AnchorReviewDialog.save_reviewed_anchors(
        DialogData(),
        exact_path,
    )

    assert returned == str(exact_path)
    assert exact_path.is_file()
    np.testing.assert_array_equal(
        np.load(exact_path),
        DialogData.edited_anchor_coords.astype(np.float32),
    )
    assert not Path(f"{exact_path}.npy").exists()


def test_sidecar_reopens_failed_review_and_saves_unique_review_owned_artifact(
    tmp_path,
    monkeypatch,
):
    queue = ReviewQueue(tmp_path / "reviews")
    pending = queue.enqueue(
        "anchor_review",
        _review_request(tmp_path),
        review_id="review-one",
    )
    failed = queue.fail(
        pending["id"],
        expected_revision=pending["revision"],
        error="previous editor crashed",
    )
    assert failed["status"] == "failed"
    _AcceptingDialog.saved_paths = []
    monkeypatch.setattr(sidecar, "AnchorReviewDialog", _AcceptingDialog)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)

    assert sidecar._review(queue.root, pending["id"]) == 0

    approved = queue.get(pending["id"])
    assert approved["status"] == "approved"
    assert [event["to"] for event in approved["history"]][-2:] == [
        "open",
        "approved",
    ]
    assert len(_AcceptingDialog.saved_paths) == 1
    saved_path = _AcceptingDialog.saved_paths[0].resolve()
    assert saved_path.is_relative_to(queue.review_dir(pending["id"]))
    assert saved_path.is_file()
    assert approved["corrected_artifacts"][0]["path"] == str(saved_path)


def test_sidecar_refuses_review_while_another_editor_holds_lease(
    tmp_path,
    monkeypatch,
):
    queue = ReviewQueue(tmp_path / "reviews")
    pending = queue.enqueue(
        "anchor_review",
        _review_request(tmp_path),
        review_id="review-two",
    )
    lease = queue.claim_edit(
        pending["id"],
        expected_revision=pending["revision"],
        actor="first-editor",
    )
    assert lease is not None
    errors: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda _parent, _title, message: errors.append(message),
    )
    try:
        assert sidecar._review(queue.root, pending["id"]) == 2
    finally:
        lease.release()

    assert "another editor" in errors[0]
    assert queue.get(pending["id"])["status"] == "open"


def test_sidecar_requires_confirmation_before_rejecting_closed_dialog(
    tmp_path,
    monkeypatch,
):
    queue = ReviewQueue(tmp_path / "reviews")
    pending = queue.enqueue(
        "anchor_review",
        _review_request(tmp_path),
        review_id="review-three",
    )

    class CloseThenAcceptDialog(_AcceptingDialog):
        calls = 0

        def exec(self):
            self.__class__.calls += 1
            if self.__class__.calls == 1:
                return QDialog.DialogCode.Rejected
            return QDialog.DialogCode.Accepted

    CloseThenAcceptDialog.calls = 0
    CloseThenAcceptDialog.saved_paths = []
    confirmations: list[str] = []
    monkeypatch.setattr(sidecar, "AnchorReviewDialog", CloseThenAcceptDialog)
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda _parent, _title, message, *_args: (
            confirmations.append(message) or QMessageBox.StandardButton.No
        ),
    )
    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)

    assert sidecar._review(queue.root, pending["id"]) == 0
    assert len(confirmations) == 1
    assert CloseThenAcceptDialog.calls == 2
    assert queue.get(pending["id"])["status"] == "approved"


def test_sidecar_confirmed_close_rejects_review(tmp_path, monkeypatch):
    queue = ReviewQueue(tmp_path / "reviews")
    pending = queue.enqueue(
        "anchor_review",
        _review_request(tmp_path),
        review_id="review-four",
    )

    class ClosingDialog(_AcceptingDialog):
        def exec(self):
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(sidecar, "AnchorReviewDialog", ClosingDialog)
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_args, **_kwargs: QMessageBox.StandardButton.Yes,
    )
    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)

    assert sidecar._review(queue.root, pending["id"]) == 1
    assert queue.get(pending["id"])["status"] == "rejected"


@pytest.mark.parametrize("explicit_path", [True, False])
def test_failed_review_save_preserves_previous_coordinates(tmp_path, monkeypatch, explicit_path):
    class DialogData:
        anchor_coords_path = str(tmp_path / "clip_anchors.npy")
        edited_anchor_coords = np.ones((2, 4), dtype=np.float32)

    target = tmp_path / ("corrected" if explicit_path else "clip_anchors_reviewed.npy")
    target.write_bytes(b"last good review")

    def interrupted_save(destination, values):
        if hasattr(destination, "write"):
            destination.write(b"partial")
        else:
            Path(destination).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(np, "save", interrupted_save)
    with pytest.raises(OSError, match="disk full"):
        AnchorReviewDialog.save_reviewed_anchors(DialogData(), target if explicit_path else None)
    assert target.read_bytes() == b"last good review"
    assert list(tmp_path.iterdir()) == [target]
