"""Detached visual viewer/editor used by the BehaveAgent terminal client."""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QScrollArea,
    QVBoxLayout,
)

from behaveagent_qt.review_editor import anchor_editor_options, edit_review, pointing_editor_options
from behaveagent_qt.widgets.anchor_review_dialog import AnchorReviewDialog
from behaveagent_qt.widgets.video_player import VideoPlayer
from core.experiment_data import is_video_path
from core.media_review import (
    InvalidMediaError,
    InvalidOverlayError,
    validate_anchor_review_entry,
)
from core.review_queue import ReviewQueue, ReviewQueueError

IMAGE_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".gif",
    ".webp",
    ".tif",
    ".tiff",
}
TEXT_SUFFIXES = {
    ".txt",
    ".md",
    ".markdown",
    ".rst",
    ".csv",
    ".tsv",
    ".json",
    ".yaml",
    ".yml",
    ".xml",
    ".log",
}


def _show_path(path: Path) -> int:
    if not path.is_file():
        QMessageBox.critical(None, "BehaveAgent", f"File not found:\n{path}")
        return 2
    dialog = QDialog()
    dialog.setWindowTitle(path.name)
    dialog.resize(1100, 760)
    layout = QVBoxLayout(dialog)
    player = None
    if is_video_path(path):
        player = VideoPlayer(dialog)
        if not player.load_video(str(path)):
            QMessageBox.critical(dialog, "BehaveAgent", f"Could not open video:\n{path}")
            return 2
        player.back_to_gallery_requested.connect(dialog.accept)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(player)
    elif path.suffix.lower() in IMAGE_SUFFIXES:
        image = QLabel()
        image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            QMessageBox.critical(dialog, "BehaveAgent", f"Could not open image:\n{path}")
            return 2
        image.setPixmap(pixmap)
        scroll = QScrollArea()
        scroll.setWidget(image)
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll)
    elif path.suffix.lower() in TEXT_SUFFIXES:
        viewer = QPlainTextEdit()
        viewer.setReadOnly(True)
        viewer.setPlainText(path.read_text(encoding="utf-8", errors="replace"))
        layout.addWidget(viewer)
    else:
        label = QLabel(
            f"No built-in visual viewer is registered for {path.suffix or 'this file type'}.\n\n{path}"
        )
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label.setWordWrap(True)
        layout.addWidget(label)
    try:
        dialog.exec()
    finally:
        if player is not None:
            player.close()
    return 0


def _review(queue_root: Path, review_id: str) -> int:
    queue = ReviewQueue(queue_root)
    lease = None
    staged_paths: list[Path] = []
    approved = False
    try:
        manifest = queue.get(review_id)
        lease = queue.claim_edit(
            review_id,
            expected_revision=manifest["revision"],
            actor="qt-sidecar",
        )
        if lease is None:
            raise RuntimeError(f"Review {review_id} is already open in another editor.")
        manifest = lease.manifest
        request = manifest.get("request") or {}
        if str(manifest.get("action_type") or "") == "pointing_review":
            staging_path = (
                queue.review_dir(review_id)
                / "artifacts"
                / "corrected"
                / f"editor_pointing_{uuid.uuid4().hex}.json"
            )
            result = edit_review(
                AnchorReviewDialog(**pointing_editor_options(request)),
                "pointing",
                staging_path,
                rejection_message=(
                    "Closing this editor will reject the review and leave the "
                    "pointing outputs unusable. Reject it?"
                ),
            )
            if result is None:
                current = queue.get(review_id)
                queue.reject(
                    review_id,
                    expected_revision=current["revision"],
                    actor="qt-sidecar",
                    reason="user_cancelled_pointing_editor",
                )
                return 1

            saved_path = Path(result).expanduser().resolve()
            staged_paths.append(saved_path)
            current = queue.get(review_id)
            if current["status"] != "open":
                raise RuntimeError(f"Review {review_id} changed to {current['status']!r} while open.")
            queue.approve(
                review_id,
                expected_revision=current["revision"],
                corrected_artifacts=[
                    {
                        "path": str(saved_path),
                        "role": "reviewed_pointing_path",
                        "metadata": {},
                        "copy": False,
                    }
                ],
                actor="qt-sidecar",
                reason="pointing_reviewed_and_approved",
            )
            approved = True
            return 0
        entries = request.get("entries") or []
        if not entries:
            raise RuntimeError("The anchor-review request has no entries.")

        prepared_entries: list[tuple[int, dict, str]] = []
        fallback_video_path = request.get("raw_video_path")
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise InvalidOverlayError(f"Anchor-review entry {index + 1} is not a mapping.")
            validate_anchor_review_entry(
                entry,
                fallback_video_path=fallback_video_path,
            )
            video_path = entry.get("video_path") or fallback_video_path
            prepared_entries.append((index, entry, str(video_path)))

        corrected = []
        for index, entry, video_path in prepared_entries:
            options = anchor_editor_options(
                request,
                entry,
                video_path=video_path,
                coords_path=entry.get("anchor_coords_path"),
                fallback_name=f"entry {index + 1}",
            )
            staging_path = (
                queue.review_dir(review_id)
                / "artifacts"
                / "corrected"
                / f"editor_entry_{index:03d}_{uuid.uuid4().hex}.npy"
            )
            result = edit_review(
                AnchorReviewDialog(**options),
                "anchor",
                staging_path,
                rejection_message=(
                    "Closing this editor will reject the review and cancel its "
                    "pending workflow. Reject and cancel it?"
                ),
            )
            if result is None:
                current = queue.get(review_id)
                queue.reject(
                    review_id,
                    expected_revision=current["revision"],
                    actor="qt-sidecar",
                    reason="user_cancelled_anchor_editor",
                )
                return 1

            saved_path = Path(result).expanduser().resolve()
            staged_paths.append(saved_path)
            corrected.append(
                {
                    "path": str(saved_path),
                    "role": "reviewed_anchor_path",
                    "metadata": {"entry_index": index},
                    "copy": False,
                }
            )

        current = queue.get(review_id)
        if current["status"] != "open":
            raise RuntimeError(f"Review {review_id} changed to {current['status']!r} while open.")
        queue.approve(
            review_id,
            expected_revision=current["revision"],
            corrected_artifacts=corrected,
            actor="qt-sidecar",
            reason="anchors_reviewed_and_approved",
        )
        approved = True
        return 0
    except (
        ReviewQueueError,
        InvalidMediaError,
        InvalidOverlayError,
        RuntimeError,
        OSError,
        TypeError,
        ValueError,
    ) as exc:
        if lease is not None:
            try:
                current = queue.get(review_id)
                if current["status"] == "open":
                    queue.fail(
                        review_id,
                        expected_revision=current["revision"],
                        error=str(exc),
                        actor="qt-sidecar",
                    )
            except (ReviewQueueError, OSError, ValueError):
                pass
        QMessageBox.critical(None, "Anchor review failed", str(exc))
        return 2
    finally:
        if not approved:
            for path in staged_paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
        if lease is not None:
            lease.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    open_parser = subparsers.add_parser("open", help="open a video, frame, image, or text artifact")
    open_parser.add_argument("path")
    review_parser = subparsers.add_parser("review", help="edit and decide a durable anchor review")
    review_parser.add_argument("--queue-root", required=True)
    review_parser.add_argument("--review-id", required=True)
    args = parser.parse_args(argv)

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("BehaveAgent Visual Review")
    if args.command == "open":
        return _show_path(Path(args.path).expanduser().resolve())
    return _review(Path(args.queue_root).expanduser().resolve(), args.review_id)


if __name__ == "__main__":
    raise SystemExit(main())
