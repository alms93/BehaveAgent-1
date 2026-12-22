"""Build and run the correction editors shared by the desktop and terminal clients."""

from pathlib import Path
from typing import Literal

from PyQt6.QtWidgets import QDialog, QMessageBox

from behaveagent_qt.widgets.anchor_review_dialog import AnchorReviewDialog

ReviewKind = Literal["pointing", "anchor"]


def pointing_editor_options(request: dict) -> dict:
    """Resolve single-image bundles and ordered, multi-image requests."""
    from core.pointing_review import load_pointing_review_bundle, load_pointing_review_dialog_entries

    options = {
        "mode": "pointing",
        "frame_indices": [0],
        "label_order": [],
        "anchor_coords_path": None,
        "title": f"Review pointing results: {request.get('display_name') or 'pointing run'}",
    }
    entries = request.get("entries")
    if isinstance(entries, list) and entries:
        images = load_pointing_review_dialog_entries(request)
        return {**options, "video_path": images[0].get("image_path"), "entries": images}

    bundle = load_pointing_review_bundle(request.get("review_bundle_path"))
    image = bundle.get("image_path")
    return {
        **options,
        "video_path": image,
        "image_path": image,
        "points": bundle.get("points") or [],
        "polygons": bundle.get("polygons") or [],
    }


def anchor_editor_options(
    request: dict,
    entry: dict,
    *,
    video_path: str,
    coords_path: str | None,
    fallback_name: str,
) -> dict:
    """Keep frame, label and instance order aligned with the source request."""
    title = (
        "Label PaintPoint examples"
        if request.get("mode") == "paintpoint_manual_examples"
        else "Review anchors"
    )
    return {
        "video_path": video_path,
        "frame_indices": entry.get("sampled_frame_indices", []),
        "label_order": entry.get("label_order", []),
        "anchor_coords_path": coords_path,
        "color_map": entry.get("color_map") or {},
        "template_size": entry.get("template_size", 0),
        "search_radius": entry.get("search_radius", 0),
        "object_masks_path": entry.get("object_masks_path"),
        "n_instances": entry.get("n_instances", 1),
        "instance_size": entry.get("instance_size", 0),
        "title": f"{title}: {entry.get('display_name') or fallback_name}",
    }


def edit_review(
    dialog: AnchorReviewDialog,
    kind: ReviewKind,
    output_path: Path,
    *,
    rejection_message: str = "Reject this review? All corrections will be discarded and the outputs marked unusable.",
) -> str | None:
    """Save accepted edits or return None after the user confirms rejection.

    Reopen the same dialog after an accidental close. The parent window owns
    it until deletion, so release the editor only once its data has been read.
    """
    try:
        while dialog.exec() != QDialog.DialogCode.Accepted:
            decision = QMessageBox.question(
                dialog,
                f"Reject {kind} review?",
                rejection_message,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if decision == QMessageBox.StandardButton.Yes:
                return None
        if kind == "pointing":
            return dialog.save_reviewed_pointing(output_path)
        return dialog.save_reviewed_anchors(output_path=output_path)
    finally:
        dialog.deleteLater()
