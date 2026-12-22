"""Video player, gallery and report panel."""

from __future__ import annotations

import json
import os
import time
from unittest.mock import Mock

import cv2
import pytest
from PyQt6.QtCore import QCoreApplication, QMimeData, QPointF, Qt, QUrl
from PyQt6.QtGui import QDropEvent, QPixmap
from PyQt6.QtWidgets import QApplication

import behaveagent_qt.widgets.report_panel as report_panel_module
import behaveagent_qt.widgets.video_gallery as video_gallery_module
import behaveagent_qt.widgets.video_player as player_module
from behaveagent_qt.artifact_presentation import result_artifacts_for_display
from behaveagent_qt.main_window import MainWindow, compute_video_status_badges
from behaveagent_qt.widgets.report_panel import ReportPanel, ZoomableImageView
from behaveagent_qt.widgets.video_gallery import VideoGallery
from behaveagent_qt.widgets.video_player import VideoPlayer

# Report panel


QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)


_APP = QApplication.instance() or QApplication([])


def _make_png(path, mtime: float) -> str:
    pixmap = QPixmap(4, 4)
    pixmap.fill(Qt.GlobalColor.red)
    pixmap.save(str(path), "PNG")
    os.utime(path, (mtime, mtime))
    return str(path)


def test_sort_artifacts_skips_rebuild_when_order_is_unchanged(tmp_path, monkeypatch):
    panel = ReportPanel()
    older = _make_png(tmp_path / "older.png", 1000)
    newer = _make_png(tmp_path / "newer.png", 2000)
    panel.add_image(newer)
    panel.add_image(older)

    rebuilds = []
    monkeypatch.setattr(panel, "clear", lambda: rebuilds.append(True))

    panel.sort_artifacts_by_recent()

    assert rebuilds == []
    assert panel.artifacts == [("image", newer), ("image", older)]


def test_sort_artifacts_reorders_when_a_newer_artifact_arrives(tmp_path):
    panel = ReportPanel()
    older = _make_png(tmp_path / "older.png", 1000)
    newer = _make_png(tmp_path / "newer.png", 2000)
    panel.add_image(older)
    panel.add_image(newer)

    panel.sort_artifacts_by_recent()

    assert panel.artifacts == [("image", newer), ("image", older)]


def test_add_image_reuses_cached_pixmap_across_rebuilds(tmp_path, monkeypatch):
    panel = ReportPanel()
    image_path = _make_png(tmp_path / "plot.png", 1000)

    loads = []
    real_pixmap = report_panel_module.QPixmap

    class CountingPixmap(real_pixmap):
        def __init__(self, *args):
            if args and isinstance(args[0], str):
                loads.append(args[0])
            super().__init__(*args)

    monkeypatch.setattr(report_panel_module, "QPixmap", CountingPixmap)

    panel.add_image(image_path)
    panel.clear()
    panel.add_image(image_path)

    assert loads == [image_path]

    os.utime(image_path, (2000, 2000))
    panel.clear()
    panel.add_image(image_path)

    assert loads == [image_path, image_path]


def test_pointing_display_keeps_only_final_combined_overlays(tmp_path):
    displayed = []
    artifacts = []
    for index in range(2):
        stem = tmp_path / f"video_{index}"
        source = str(stem) + "_source.png"
        overlay = str(stem) + "_segmentation_overlay.png"
        target_overlay = str(stem) + "_object_segmentation_overlay.png"
        mask_png = str(stem) + "_object_mask.png"
        mask_h5d = str(stem) + "_object_mask.h5d"
        metadata_path = str(stem) + "_metadata.json"
        for path in (source, overlay, target_overlay, mask_png, mask_h5d):
            open(path, "wb").close()
        with open(metadata_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "artifacts": {
                        "source_image": source,
                        "segmentation_overlay": overlay,
                        "segmentation_mask_png": mask_png,
                        "segmentation_mask_h5d": mask_h5d,
                    }
                },
                handle,
            )
        displayed.append(overlay)
        artifacts.extend([source, overlay, target_overlay, mask_png, mask_h5d, metadata_path])

    assert result_artifacts_for_display("pointing_tool", artifacts) == displayed
    assert result_artifacts_for_display("python_repl_tool", artifacts) == artifacts


def test_pointing_display_fallback_excludes_target_specific_overlays(tmp_path):
    stem = tmp_path / "video"
    combined = str(stem) + "_segmentation_overlay.png"
    target = str(stem) + "_object_segmentation_overlay.png"
    metadata = str(stem) + "_metadata.json"

    assert result_artifacts_for_display("pointing_tool", [target, combined, metadata]) == [combined]


def test_pointing_fallback_applies_per_result_in_mixed_sessions(tmp_path):
    new = str(tmp_path / "custom.png")
    metadata = tmp_path / "new_metadata.json"
    metadata.write_text(json.dumps({"artifacts": {"segmentation_overlay": new}}), encoding="utf-8")
    old = str(tmp_path / "old_segmentation_overlay.png")
    artifacts = [
        str(metadata),
        new,
        str(tmp_path / "new_points_overlay.png"),
        str(tmp_path / "old_metadata.json"),
        old,
        str(tmp_path / "old_animal_segmentation_overlay.png"),
    ]

    assert result_artifacts_for_display("pointing_tool", artifacts) == [new, old]


def test_restored_plots_use_only_files_in_the_active_experiment(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from behaveagent_qt.main_window import MainWindow

    root = tmp_path / "active"
    plots = root / "plots"
    plots.mkdir(parents=True)
    (plots / "directory.png").mkdir()
    image = _make_png(plots / "real.png", 1000)
    outside = _make_png(tmp_path / "other.png", 1001)
    message = SimpleNamespace(
        type="tool", name="python_repl_tool", artifact=[outside, "real.png", "directory.png", "missing.png"]
    )
    window = MainWindow.__new__(MainWindow)
    window.current_experiment_id = "active"
    window.experiment_manager = SimpleNamespace(get_experiment_path=lambda exp: tmp_path / exp)
    window.final_state = {"messages": [message]}
    window.report_panel = Mock(artifacts=[])

    window._extract_plots_from_messages()

    window.report_panel.add_artifacts.assert_called_once_with([image])


def test_add_artifacts_rebuilds_and_schedules_rescale_once(tmp_path, monkeypatch):
    panel = ReportPanel()
    older = _make_png(tmp_path / "older.png", 1000)
    newer = _make_png(tmp_path / "newer.png", 2000)
    rebuilds = []
    scheduled = []
    real_clear = panel.clear

    def counted_clear():
        rebuilds.append(True)
        real_clear()

    monkeypatch.setattr(panel, "clear", counted_clear)
    monkeypatch.setattr(
        report_panel_module.QTimer,
        "singleShot",
        lambda *args: scheduled.append(args),
    )

    panel.add_artifacts([older, newer])

    assert rebuilds == [True]
    assert scheduled == [(0, panel._run_scheduled_image_rescale)]
    assert panel.artifacts == [("image", newer), ("image", older)]


def test_reveal_artifact_with_unknown_path_is_a_noop(tmp_path):
    panel = ReportPanel()
    image_path = _make_png(tmp_path / "plot.png", 1000)
    panel.add_image(image_path)
    label = panel._artifact_widgets[os.path.abspath(image_path)]
    before = label.styleSheet()

    panel.reveal_artifact(str(tmp_path / "missing.png"))
    panel.reveal_artifact("")

    assert label.styleSheet() == before
    assert panel._highlighted_artifact is None
    assert not panel._highlight_timer.isActive()


def test_reveal_artifact_flashes_and_restores_the_widget_style(tmp_path):
    panel = ReportPanel()
    image_path = _make_png(tmp_path / "plot.png", 1000)
    panel.add_image(image_path)
    label = panel._artifact_widgets[os.path.abspath(image_path)]
    original = label.styleSheet()

    panel.reveal_artifact(image_path)

    assert panel._highlighted_artifact is not None
    assert label.styleSheet() != original
    assert panel._highlight_timer.isActive()

    panel._clear_artifact_highlight()

    assert label.styleSheet() == original
    assert panel._highlighted_artifact is None


def test_zoomable_view_opens_at_fit_and_resets_to_full_size():
    pixmap = QPixmap(400, 200)
    pixmap.fill(Qt.GlobalColor.blue)
    view = ZoomableImageView(pixmap)
    view.resize(100, 50)

    view.show()
    try:
        assert view.transform().m11() < 1.0

        view.show_full_size()
        assert view.transform().m11() == 1.0

        view.fit_to_window()
        assert view.transform().m11() < 1.0
    finally:
        view.close()


def test_plot_dock_keeps_analysis_style_and_signals_isolated(tmp_path):
    import matplotlib as mpl

    from behaveagent_qt.widgets.plot_widget import PlotWidget

    with mpl.rc_context({"axes.facecolor": "mistyrose", "lines.linewidth": 7.0}):
        widget = PlotWidget(title="Example")
        updates = []
        widget.plot_updated.connect(lambda: updates.append(True))
        try:
            widget.plot([1, 2], [3, 4], label="sample")
            ax = widget.get_figure().axes[0]
            assert ax.get_title() == "Example"
            assert ax.get_legend() is not None
            assert list(ax.lines[0].get_ydata()) == [3, 4]
            assert mpl.rcParams["axes.facecolor"] == "mistyrose"
            assert mpl.rcParams["lines.linewidth"] == 7.0
            widget.scatter([1], [2])
            widget.plot_multiple({"first": ([1], [2]), "second": ([2], [3])})
            widget.plot_time_series([0, 1], [2, 4])
            widget.plot_trajectory([0, 1], [1, 3])
            assert len(widget.figure.axes[0].collections) == 2
            widget.plot_heatmap([[0, 1], [1, 0]])
            assert len(widget.figure.axes) == 2
            assert len(updates) == 6
            output = tmp_path / "heatmap.png"
            widget.save_figure(str(output))
            assert output.stat().st_size > 0
            widget.clear()
            assert not widget.get_figure().axes
            assert mpl.rcParams["axes.facecolor"] == "mistyrose"
        finally:
            widget.close()


def test_empty_trajectory_has_no_start_or_end_marker():
    from behaveagent_qt.widgets.plot_widget import PlotWidget

    widget = PlotWidget()
    try:
        widget.plot_trajectory([], [])
        assert not widget.figure.axes[0].collections
    finally:
        widget.close()


# Video player


QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)


class _FakeWindow:
    def __init__(self, maximized=False):
        self.maximized = maximized
        self.normal = not maximized
        self.fullscreen = False

    def showMaximized(self):
        self.maximized = True
        self.normal = False
        self.fullscreen = False

    def showNormal(self):
        self.normal = True
        self.maximized = False
        self.fullscreen = False

    def showFullScreen(self):
        self.fullscreen = True
        self.maximized = False
        self.normal = False

    def isFullScreen(self):
        return self.fullscreen

    def isMaximized(self):
        return self.maximized


def test_fullscreen_toggle_enters_fullscreen_and_restores_prior_state():
    player = VideoPlayer()

    for was_maximized in (True, False):
        window = _FakeWindow(maximized=was_maximized)
        player.window = lambda w=window: w

        player._toggle_fullscreen()
        assert window.fullscreen
        assert player.fullscreen_button.text() == "Exit Full Screen"

        player._toggle_fullscreen()
        assert not window.fullscreen
        assert window.maximized is was_maximized
        assert window.normal is (not was_maximized)
        assert player.fullscreen_button.text() == "Full Screen"


def test_video_player_arrow_keys_step_frames():
    from PyQt6.QtCore import QEvent
    from PyQt6.QtGui import QKeyEvent

    player = VideoPlayer()
    calls = []
    player._prev_frame = lambda: calls.append("prev")
    player._next_frame = lambda: calls.append("next")

    player.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier))
    player.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier))

    assert calls == ["prev", "next"]


def _write_video(path, frame_count):
    import numpy as np

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (40, 32),
    )
    for index in range(frame_count):
        frame = np.full((32, 40, 3), index * 10 % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_loading_a_shorter_video_opens_at_frame_zero(tmp_path):
    long_video = tmp_path / "long.avi"
    short_video = tmp_path / "short.avi"
    _write_video(long_video, 10)
    _write_video(short_video, 3)

    player = VideoPlayer()
    assert player.load_video(str(long_video))
    player._seek_to_frame(9)
    assert player.current_frame == 9

    assert player.load_video(str(short_video))
    assert player.current_frame == 0
    assert player.timeline_slider.value() == 0
    assert player.frame_spinbox.value() == 0
    assert player.timeline_slider.maximum() == 2

    player.close()
    assert player.video_cap is None


def test_failed_video_open_releases_capture(tmp_path):
    bogus = tmp_path / "missing.avi"

    player = VideoPlayer()
    assert player.load_video(str(bogus)) is False
    assert player.video_cap is None

    player.close()


def test_next_at_last_frame_does_not_start_playback():
    player = VideoPlayer()
    player.total_frames = 3
    player.current_frame = 2
    toggles = []
    player._toggle_playback = lambda: toggles.append(True)

    player.is_playing = False
    player._next_frame()
    assert toggles == []

    player.is_playing = True
    player._next_frame()
    assert toggles == [True]


def test_video_player_binds_space_shortcut_with_children_context():
    from PyQt6.QtGui import QShortcut

    player = VideoPlayer()
    shortcuts = player.findChildren(QShortcut)
    space = [s for s in shortcuts if s.key().toString() == "Space"]

    assert len(space) == 1
    assert space[0].context() == Qt.ShortcutContext.WidgetWithChildrenShortcut


@pytest.mark.parametrize("outcome", ["cancel", "same_source", "failed_writer", "success"])
def test_player_export_only_publishes_a_complete_new_file(tmp_path, monkeypatch, outcome):
    source = tmp_path / "source.avi"
    _write_video(source, 3)
    original = source.read_bytes()
    destination = source if outcome == "same_source" else tmp_path / "export.avi"
    if source != destination:
        destination.write_bytes(b"previous")
    player = VideoPlayer()
    assert player.load_video(str(source))
    messages = Mock()
    progress = Mock()
    progress.wasCanceled.return_value = outcome == "cancel"
    monkeypatch.setattr(player_module, "QMessageBox", messages)
    monkeypatch.setattr(player_module, "QProgressDialog", lambda *args: progress)
    monkeypatch.setattr(player_module.QFileDialog, "getSaveFileName", lambda *args: (str(destination), ""))
    writer = Mock()
    writer.isOpened.return_value = False
    writer_factory = Mock(return_value=writer)
    if outcome in {"same_source", "failed_writer"}:
        monkeypatch.setattr(cv2, "VideoWriter", writer_factory)

    try:
        player._export_current_view()
        assert not player._exporting
        assert player.play_button.isEnabled()
    finally:
        player.close()

    assert source.read_bytes() == original
    assert set(tmp_path.iterdir()) == {source, destination}
    if outcome == "same_source":
        writer_factory.assert_not_called()
    elif outcome == "success":
        messages.information.assert_called_once()
        capture = cv2.VideoCapture(str(destination))
        try:
            assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 3
        finally:
            capture.release()
    else:
        messages.information.assert_not_called()
        assert destination.read_bytes() == b"previous"
        if outcome == "failed_writer":
            writer.release.assert_called_once()


def test_failed_switch_clears_previous_video_and_stops_playback(tmp_path):
    source = tmp_path / "original.avi"
    _write_video(source, 5)
    player = VideoPlayer()
    try:
        assert player.load_video(str(source))
        player._toggle_playback()
        assert player.playback_timer.isActive()
        assert not player.load_video(str(tmp_path / "missing.avi"))
        assert not player.playback_timer.isActive()
        assert not player.is_playing
        assert not player.video_path
        assert player.total_frames == 0
    finally:
        player.close()


def test_switching_video_clears_overlays_and_releases_masks(tmp_path):
    first, second = tmp_path / "first.avi", tmp_path / "second.avi"
    _write_video(first, 5)
    _write_video(second, 5)
    player = VideoPlayer()
    masks = Mock(shape=(5, 0, 32, 40))
    try:
        assert player.load_video(str(first))
        player.overlay._lazy_masks = masks
        player.overlay.add_tracking_point(1, 3, 4, "nose")
        assert player.load_video(str(second))
        assert not player.overlay.tracking_points
        assert player.overlay._lazy_masks is None
        masks.close.assert_called_once()
    finally:
        player.close()


def test_unreadable_first_frame_does_not_report_a_loaded_video(monkeypatch):
    cap = Mock()
    cap.get.return_value = 3.0
    cap.read.return_value = (False, None)
    monkeypatch.setattr(player_module.cv2, "VideoCapture", lambda _: cap)
    player = VideoPlayer()
    try:
        assert not player.load_video("unreadable.avi")
        assert player.video_cap is None
        cap.release.assert_called_once()
    finally:
        player.close()


def test_closing_preview_releases_player_and_drops_parent_dialog(tmp_path, monkeypatch):
    from PyQt6.QtCore import QEvent
    from PyQt6.QtWidgets import QDialog, QWidget

    from behaveagent_qt.media import MediaMixin

    class Host(QWidget, MediaMixin):
        def _apply_latest_overlays_to_video_player(self):
            self.video_player._toggle_playback()

        def _discover_and_apply_masks_for_video(self, video_path):
            pass

    source = tmp_path / "preview.avi"
    _write_video(source, 5)
    host = Host()
    players = []

    def dismiss(dialog):
        players.append(dialog.findChild(VideoPlayer))
        assert players[0].playback_timer.isActive()
        dialog.reject()
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QDialog, "exec", dismiss)
    try:
        host._show_video_player_dialog(str(source))
        assert host.video_player is None
        assert players[0].video_cap is None
        assert not players[0].playback_timer.isActive()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert not host.findChildren(QDialog)
    finally:
        host.close()


def test_invalid_replacement_masks_release_both_file_handles(tmp_path, monkeypatch):
    from behaveagent_qt.widgets import video_overlay

    path = tmp_path / "mask.h5d"
    path.touch()
    original = Mock(ndim=4)
    invalid = Mock(ndim=2)
    monkeypatch.setattr(video_overlay, "open_mask_array", Mock(side_effect=[original, invalid]))
    overlay = video_overlay.VideoOverlay()
    overlay.set_lazy_masks(str(path))
    assert overlay._lazy_masks is original
    overlay.set_lazy_masks(str(path))
    assert overlay._lazy_masks is None
    original.close.assert_called_once()
    invalid.close.assert_called_once()


def test_same_file_keeps_borrowed_overlays_and_switch_leaves_owner_data_intact(tmp_path):
    from behaveagent_qt.widgets.video_overlay import VideoOverlay

    first, second = tmp_path / "one.avi", tmp_path / "two.avi"
    _write_video(first, 3)
    _write_video(second, 3)
    overlay = VideoOverlay()
    overlay.add_tracking_point(0, 3, 4, "nose")
    player = VideoPlayer()
    try:
        player.set_overlay(overlay)
        assert player.load_video(str(first))
        assert player.load_video(str(first))
        assert player.overlay is overlay
        assert player.load_video(str(second))
        assert not player.overlay.tracking_points
        assert overlay.tracking_points
    finally:
        player.close()


# Video gallery


def _gallery_write_video(path, frame_count=3):
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (40, 32),
    )
    for index in range(frame_count):
        frame = np.full((32, 40, 3), index * 10 % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_compute_video_status_badges_maps_tracking_states():
    analysis_data = {
        "tracking_state": {
            "tracking_status": {
                "a.mp4": "completed",
                "b.mp4": "incomplete",
                "c.mp4": "cancelled",
                "d.mp4": "pending",
            }
        },
    }

    badges = compute_video_status_badges(analysis_data)

    assert badges == {
        "a.mp4": "✓ tracked",
        "b.mp4": "⚠ incomplete",
        "c.mp4": "✗ rejected",
        "d.mp4": "⏳ pending",
    }


def test_compute_video_status_badges_pending_review_overrides_tracking():
    analysis_data = {
        "tracking_state": {"tracking_status": {"b.mp4": "completed"}},
        "pending_actions": {
            "pointing_review": {
                "pointing_review_required": True,
                "entries": [{"display_name": "b.mp4"}],
            },
            "anchor_review": {"raw_video_path": "/data/videos/c.mp4"},
        },
    }

    badges = compute_video_status_badges(analysis_data)

    assert badges["b.mp4"] == "⏳ pending review"
    assert badges["c.mp4"] == "⏳ pending review"


def test_compute_video_status_badges_marks_active_video():
    analysis_data = {
        "tracking_state": {"tracking_status": {"a.mp4": "completed"}},
        "video_path": "/data/videos/a.mp4",
    }

    badges = compute_video_status_badges(analysis_data)

    assert badges["a.mp4"] == "● active · ✓ tracked"

    badges = compute_video_status_badges({"video_path": "/data/videos/solo.mp4"})
    assert badges["solo.mp4"] == "● active"


def test_compute_video_status_badges_unknown_state_gets_no_badge():
    assert compute_video_status_badges({}) == {}
    assert compute_video_status_badges(None) == {}
    assert compute_video_status_badges({"tracking_state": {"tracking_status": {"a.mp4": "mystery"}}}) == {}


def test_set_video_statuses_updates_items_in_place(tmp_path):
    gallery = VideoGallery()
    video = tmp_path / "clip.avi"
    _gallery_write_video(video)
    gallery.add_video(str(video))
    gallery.video_list.setCurrentRow(0)
    item = gallery.video_list.item(0)

    gallery.set_video_statuses({"clip.avi": "✓ tracked"})

    assert gallery.video_list.item(0) is item
    assert gallery.video_list.currentRow() == 0
    assert item.text() == "clip.avi   ✓ tracked"

    gallery.set_video_statuses({})
    assert item.text() == "clip.avi"


def _wait_for_thumbnail(gallery, key, timeout=20.0):
    deadline = time.time() + timeout
    while time.time() < deadline and key not in gallery._thumbnail_cache:
        _APP.processEvents()
        time.sleep(0.01)
    return key in gallery._thumbnail_cache


def test_video_thumbnail_decodes_in_background_and_caches(tmp_path, monkeypatch):
    gallery = VideoGallery()
    video = tmp_path / "clip.avi"
    _gallery_write_video(video)
    gallery.add_video(str(video))
    key = (str(video), os.path.getmtime(str(video)))

    assert _wait_for_thumbnail(gallery, key)
    assert gallery._thumbnail_cache[key] is not None
    assert not gallery.video_list.item(0).icon().isNull()

    decodes = []
    monkeypatch.setattr(
        video_gallery_module,
        "_decode_video_thumbnail",
        lambda *_args, **_kwargs: decodes.append(True),
    )
    gallery.clear()
    gallery.add_video(str(video))
    _APP.processEvents()

    assert decodes == []
    assert not gallery.video_list.item(0).icon().isNull()


def test_failed_thumbnail_keeps_text_only_item(tmp_path):
    gallery = VideoGallery()
    bogus = tmp_path / "broken.avi"
    bogus.write_bytes(b"not a video")
    gallery.add_video(str(bogus))
    key = (str(bogus), os.path.getmtime(str(bogus)))

    assert _wait_for_thumbnail(gallery, key)
    assert gallery._thumbnail_cache[key] is None
    assert gallery.video_list.item(0).icon().isNull()


def test_drop_event_emits_only_local_file_paths(tmp_path):
    gallery = VideoGallery()
    target = tmp_path / "video.mp4"
    target.write_bytes(b"")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(target)), QUrl("https://example.com/x.mp4")])
    received = []
    gallery.files_dropped.connect(received.append)

    event = QDropEvent(
        QPointF(5, 5),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    gallery.dropEvent(event)

    assert received == [[str(target)]]


def test_dropped_files_route_into_the_import_entry_point(tmp_path):
    window = MainWindow.__new__(MainWindow)
    captured = []
    window._start_data_import = lambda paths: captured.append(list(paths))
    real_file = tmp_path / "clip.mp4"
    real_file.write_bytes(b"x")
    missing = tmp_path / "missing.mp4"

    window._on_gallery_files_dropped([str(real_file), str(missing), "", str(tmp_path)])

    assert captured == [[str(real_file)]]


def test_data_preview_routes_by_format_without_opening_a_second_app(tmp_path, monkeypatch):
    from PyQt6.QtGui import QDesktopServices

    window = MainWindow.__new__(MainWindow)
    text, images, external = [], [], []
    window._show_text_data_file_dialog = text.append
    window._show_image_data_file_dialog = images.append
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: external.append(url.toLocalFile()))

    paths = [tmp_path / name for name in ("notes.md", "data.CSV", "frame.tiff", "article.pdf")]
    for path in paths:
        path.touch()
        window._show_data_file_preview(str(path))

    assert text == [str(paths[0]), str(paths[1])]
    assert images == [str(paths[2])]
    assert external == [str(paths[3])]
