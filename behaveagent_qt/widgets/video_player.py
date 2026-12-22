"""
Video player widget with frame-accurate controls
"""

from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFont, QImage, QKeySequence, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from behaveagent_qt.widgets.video_overlay import VideoOverlay
from core.video_io import video_capture, video_writer


class _ExportCancelled(Exception):
    """The user stopped rendering before the destination could be replaced."""


class VideoPlayer(QWidget):
    """Video player with frame-accurate control"""

    frame_changed = pyqtSignal(int)
    back_to_gallery_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.video_cap = None
        self.video_path = ""
        self.current_frame = 0
        self.total_frames = 0
        self.fps = 30.0
        self.is_playing = False
        self.playback_timer = QTimer(self)
        self.playback_timer.timeout.connect(self._next_frame)
        self._default_overlay = VideoOverlay()
        self.overlay = self._default_overlay
        self.show_overlays = True
        self.show_masks = True
        self.show_keypoints = True
        self.show_skeleton = True
        self.show_traces = True
        self._exporting = False
        self._was_maximized_before_fullscreen = False

        self._init_ui()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        space_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        space_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        space_shortcut.activated.connect(self._toggle_playback)

    def keyPressEvent(self, event):
        # Arrow keys arrive here only when the focused child (e.g. the frame
        # spinbox) did not consume them, so spinbox editing keeps working.
        if event.key() == Qt.Key.Key_Left:
            self._prev_frame()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right:
            self._next_frame()
            event.accept()
            return
        super().keyPressEvent(event)

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.setStyleSheet("""
            QWidget {
                background-color: #0f172a;
                color: #e5e7eb;
            }
            QPushButton {
                background-color: #1f2937;
                color: #f8fafc;
                border: 1px solid #334155;
                border-radius: 4px;
                padding: 6px 10px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #334155;
            }
            QPushButton:pressed {
                background-color: #0f172a;
            }
            QCheckBox {
                spacing: 6px;
                color: #d1d5db;
                font-weight: 600;
            }
            QSpinBox {
                background-color: #111827;
                color: #f8fafc;
                border: 1px solid #334155;
                border-radius: 4px;
                padding: 4px 6px;
            }
            QSlider::groove:horizontal {
                height: 5px;
                background: #334155;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                width: 14px;
                margin: -5px 0;
                border-radius: 7px;
                background: #38bdf8;
            }
        """)

        title_layout = QHBoxLayout()
        title_layout.setContentsMargins(12, 10, 12, 8)
        title_layout.setSpacing(8)

        back_button = QPushButton("Back")
        back_button.clicked.connect(self.back_to_gallery_requested)
        title_layout.addWidget(back_button)

        self.title_label = QLabel("Video")
        self.title_label.setFont(QFont("Arial", 13, QFont.Weight.Bold))
        self.title_label.setStyleSheet("color: #f8fafc;")
        title_layout.addWidget(self.title_label)
        title_layout.addStretch()

        self.export_button = QPushButton("Export Current View")
        self.export_button.clicked.connect(self._export_current_view)
        title_layout.addWidget(self.export_button)

        self.fullscreen_button = QPushButton("Full Screen")
        self.fullscreen_button.clicked.connect(self._toggle_fullscreen)
        title_layout.addWidget(self.fullscreen_button)

        layout.addLayout(title_layout)

        self.video_label = QLabel("No video loaded")
        self.video_label.setMinimumHeight(300)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("""
            QLabel {
                background-color: #000;
                color: #fff;
                border-top: 1px solid #1f2937;
                border-bottom: 1px solid #1f2937;
            }
        """)
        layout.addWidget(self.video_label, stretch=1)

        controls_panel = QWidget()
        controls_panel.setStyleSheet("background-color: #111827;")
        controls_panel_layout = QVBoxLayout(controls_panel)
        controls_panel_layout.setContentsMargins(12, 10, 12, 12)
        controls_panel_layout.setSpacing(8)

        self.frame_info = QLabel("Frame: 0 / 0")
        self.frame_info.setStyleSheet("color: #cbd5e1; font-weight: 600;")
        controls_panel_layout.addWidget(self.frame_info)

        self.timeline_slider = QSlider(Qt.Orientation.Horizontal)
        self.timeline_slider.setMinimum(0)
        self.timeline_slider.setMaximum(0)
        self.timeline_slider.valueChanged.connect(self._seek_to_frame)
        controls_panel_layout.addWidget(self.timeline_slider)

        controls_layout = QHBoxLayout()
        controls_layout.setSpacing(8)

        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self._toggle_playback)
        controls_layout.addWidget(self.play_button)

        self.prev_frame_button = QPushButton("Prev")
        self.prev_frame_button.clicked.connect(self._prev_frame)
        controls_layout.addWidget(self.prev_frame_button)

        self.next_frame_button = QPushButton("Next")
        self.next_frame_button.clicked.connect(self._next_frame)
        controls_layout.addWidget(self.next_frame_button)

        speed_label = QLabel("Speed")
        speed_label.setStyleSheet("color: #cbd5e1;")
        controls_layout.addWidget(speed_label)
        self.speed_spinbox = QSpinBox()
        self.speed_spinbox.setRange(1, 10)
        self.speed_spinbox.setValue(1)
        self.speed_spinbox.setSuffix("x")
        controls_layout.addWidget(self.speed_spinbox)

        controls_layout.addStretch()

        self.frame_spinbox = QSpinBox()
        self.frame_spinbox.setRange(0, 0)
        self.frame_spinbox.valueChanged.connect(self._seek_to_frame)
        frame_label = QLabel("Frame")
        frame_label.setStyleSheet("color: #cbd5e1;")
        controls_layout.addWidget(frame_label)
        controls_layout.addWidget(self.frame_spinbox)

        controls_panel_layout.addLayout(controls_layout)

        overlay_layout = QHBoxLayout()
        overlay_layout.setSpacing(12)
        self.overlay_checkbox = QCheckBox("Show All")
        self.overlay_checkbox.setChecked(True)
        self.overlay_checkbox.stateChanged.connect(self._toggle_overlays)
        overlay_layout.addWidget(self.overlay_checkbox)
        self.mask_checkbox = QCheckBox("Masks")
        self.mask_checkbox.setChecked(True)
        self.mask_checkbox.stateChanged.connect(self._toggle_mask_overlay)
        overlay_layout.addWidget(self.mask_checkbox)
        self.keypoint_checkbox = QCheckBox("Keypoints")
        self.keypoint_checkbox.setChecked(True)
        self.keypoint_checkbox.stateChanged.connect(self._toggle_keypoint_overlay)
        overlay_layout.addWidget(self.keypoint_checkbox)
        self.skeleton_checkbox = QCheckBox("Skeleton")
        self.skeleton_checkbox.setChecked(True)
        self.skeleton_checkbox.stateChanged.connect(self._toggle_skeleton_overlay)
        overlay_layout.addWidget(self.skeleton_checkbox)
        self.trace_checkbox = QCheckBox("Traces")
        self.trace_checkbox.setChecked(True)
        self.trace_checkbox.stateChanged.connect(self._toggle_trace_overlay)
        overlay_layout.addWidget(self.trace_checkbox)
        overlay_layout.addStretch()
        controls_panel_layout.addLayout(overlay_layout)
        layout.addWidget(controls_panel)

    def load_video(self, video_path: str) -> bool:
        """Open the clip and confirm that its first frame is readable."""
        same_video = self.video_path == str(video_path)
        self._release_capture(clear_overlays=bool(self.video_path) and not same_video)
        self.video_cap = cv2.VideoCapture(video_path)
        if self.video_cap.isOpened():
            self.video_path = str(video_path)
            self.title_label.setText(Path(video_path).name)
            count = self.video_cap.get(cv2.CAP_PROP_FRAME_COUNT)
            self.total_frames = int(count) if np.isfinite(count) and count > 0 else 0
            fps = self.video_cap.get(cv2.CAP_PROP_FPS)
            self.fps = fps if np.isfinite(fps) and fps > 0 else 30.0
            self._reset_frame_controls()
            if self._display_frame():
                return True

        self._release_capture()
        self.video_label.setText(f"Error loading video: {video_path}")
        return False

    def _reset_frame_controls(self):
        # Changing the range may clamp the previous position and emit a seek.
        self.current_frame = 0
        for control in (self.timeline_slider, self.frame_spinbox):
            previous = control.blockSignals(True)
            try:
                control.setMaximum(max(self.total_frames - 1, 0))
                control.setValue(0)
            finally:
                control.blockSignals(previous)
        self._update_frame_info()

    def _release_capture(self, *, clear_overlays: bool = True):
        self._stop_playback()
        cap, self.video_cap = self.video_cap, None
        if cap is not None:
            cap.release()
        if clear_overlays:
            self._default_overlay.clear_all()
            self.overlay = self._default_overlay
            self._sync_overlay_visibility()
        self.video_path = ""
        self.total_frames = 0
        self.fps = 30.0
        self.title_label.setText("Video")
        self.video_label.setText("No video loaded")
        self._reset_frame_controls()

    def closeEvent(self, event):
        self._release_capture()
        super().closeEvent(event)

    def _render_frame(self, frame: np.ndarray, frame_number: int) -> np.ndarray:
        if self.show_overlays:
            return self.overlay.apply_overlays(frame, frame_number)
        return frame.copy()

    def _display_frame(self) -> bool:
        if not self.video_cap or not self.video_cap.isOpened():
            return False

        self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
        ret, frame = self.video_cap.read()
        if not ret or frame is None:
            self._stop_playback()
            self.video_label.setText(f"Could not read frame {self.current_frame}")
            return False

        frame = self._render_frame(frame, self.current_frame)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame_rgb.shape
        bytes_per_line = ch * w

        qt_image = QImage(frame_rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)

        pixmap = QPixmap.fromImage(qt_image)
        scaled_pixmap = pixmap.scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(scaled_pixmap)

        self.frame_changed.emit(self.current_frame)
        return True

    def _toggle_overlays(self, state):
        """Toggle overlay display"""
        self.show_overlays = state == Qt.CheckState.Checked.value
        self._sync_overlay_visibility()
        self._display_frame()

    def _toggle_mask_overlay(self, state):
        self.show_masks = state == Qt.CheckState.Checked.value
        self._sync_overlay_visibility()
        self._display_frame()

    def _toggle_keypoint_overlay(self, state):
        self.show_keypoints = state == Qt.CheckState.Checked.value
        self._sync_overlay_visibility()
        self._display_frame()

    def _toggle_skeleton_overlay(self, state):
        self.show_skeleton = state == Qt.CheckState.Checked.value
        self._sync_overlay_visibility()
        self._display_frame()

    def _toggle_trace_overlay(self, state):
        self.show_traces = state == Qt.CheckState.Checked.value
        self._sync_overlay_visibility()
        self._display_frame()

    def _sync_overlay_visibility(self):
        enabled = self.show_overlays
        self.overlay.set_visibility(
            show_masks=enabled and self.show_masks,
            show_tracking=enabled and self.show_keypoints,
            show_skeleton=enabled and self.show_keypoints and self.show_skeleton,
            show_trails=enabled and self.show_keypoints and self.show_traces,
        )

    def _toggle_fullscreen(self):
        window = self.window()
        if window.isFullScreen():
            self._apply_expanded_window_state(window, False)
            self.fullscreen_button.setText("Full Screen")
        else:
            self._was_maximized_before_fullscreen = window.isMaximized()
            self._apply_expanded_window_state(window, True)
            self.fullscreen_button.setText("Exit Full Screen")

    def _apply_expanded_window_state(self, window, expanded: bool):
        if expanded:
            window.showFullScreen()
        elif getattr(self, "_was_maximized_before_fullscreen", False):
            window.showMaximized()
        else:
            window.showNormal()

    def _export_current_view(self):
        if self._exporting:
            return
        if not self.video_path:
            QMessageBox.warning(self, "No Video", "Load a video before exporting.")
            return

        source_path = Path(self.video_path)
        default_name = f"{source_path.stem}_visible_overlays.mp4"
        default_path = str(source_path.with_name(default_name))
        export_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Current View",
            default_path,
            "MP4 Video (*.mp4);;AVI Video (*.avi);;MOV Video (*.mov)",
        )
        if not export_path:
            return

        if self.is_playing:
            self._toggle_playback()

        self._exporting = True
        controls = (
            self.export_button,
            self.play_button,
            self.prev_frame_button,
            self.next_frame_button,
            self.timeline_slider,
            self.frame_spinbox,
            self.speed_spinbox,
        )
        enabled = [control.isEnabled() for control in controls]
        for control in controls:
            control.setEnabled(False)
        try:
            count = self._write_current_view(export_path)
            QMessageBox.information(self, "Export Complete", f"Saved {count} frame(s) to:\n{export_path}")
        except _ExportCancelled:
            return
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))
        finally:
            for control, was_enabled in zip(controls, enabled, strict=True):
                control.setEnabled(was_enabled)
            self._exporting = False

    def _write_current_view(self, export_path: str) -> int:
        """Render to a separate decoder so exporting never moves the playback cursor."""
        with video_capture(self.video_path) as capture:
            if not capture.isOpened():
                raise RuntimeError("Could not reopen the source video for export.")
            size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            fps = float(capture.get(cv2.CAP_PROP_FPS) or self.fps or 30.0)
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or self.total_frames or 0)
            codec = "XVID" if Path(export_path).suffix.lower() == ".avi" else "mp4v"
            progress = QProgressDialog("Exporting current view...", "Cancel", 0, max(total, 0), self)
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.setMinimumDuration(0)
            progress.setAutoClose(False)
            progress.setAutoReset(False)
            written = 0
            try:
                with video_writer(export_path, fps, size, codec=codec, source=self.video_path) as write_frame:
                    while True:
                        ok, frame = capture.read()
                        if not ok:
                            break
                        write_frame(self._render_frame(frame, written))
                        written += 1
                        progress.setValue(written)
                        if progress.wasCanceled():
                            raise _ExportCancelled()
                    if written < total:
                        raise RuntimeError(f"Video ended after {written} of {total} expected frames.")
            finally:
                progress.close()
            return written

    def set_overlay(self, overlay: VideoOverlay):
        """Borrow an overlay until the player closes or switches to another clip."""
        if self.overlay is self._default_overlay and overlay is not self.overlay:
            self._default_overlay.clear_all()
        self.overlay = overlay
        self._sync_overlay_visibility()
        self._display_frame()

    def load_tracking_overlays(self, tracking_results: dict):
        """Load tracking overlays from results"""
        self.overlay.load_from_tracking_results(tracking_results, self.fps)
        self._sync_overlay_visibility()
        self._display_frame()

    def clear_tracking_overlays(self):
        """Clear tracking overlays without removing segmentation masks."""
        self.overlay.clear_tracking_data()
        self._display_frame()

    def load_segmentation_overlays(self, segmentation_results: dict):
        """Load segmentation overlays from results"""
        self.overlay.load_from_segmentation_results(segmentation_results)
        self._sync_overlay_visibility()
        self._display_frame()

    def refresh_display(self):
        """Redraw the current frame (e.g. after changing overlay sources)."""
        self._display_frame()

    def _update_frame_info(self):
        """Update frame information display"""
        time_seconds = self.current_frame / self.fps if self.fps > 0 else 0
        self.frame_info.setText(
            f"Frame: {self.current_frame} / {self.total_frames} | "
            f"Time: {time_seconds:.2f}s / {self.total_frames / self.fps:.2f}s"
        )

    def _seek_to_frame(self, frame: int):
        """Seek to specific frame"""
        if frame < 0 or frame >= self.total_frames:
            return

        frame = int(frame)
        if frame == self.current_frame:
            return

        self.current_frame = frame
        for control in (self.timeline_slider, self.frame_spinbox):
            previous = control.blockSignals(True)
            try:
                control.setValue(frame)
            finally:
                control.blockSignals(previous)
        self._display_frame()
        self._update_frame_info()

    def _toggle_playback(self):
        """Toggle play/pause"""
        if not self.video_cap or not self.video_cap.isOpened():
            return

        if self.is_playing:
            self._stop_playback()
            return
        self.is_playing = True
        self.play_button.setText("Pause")
        speed = self.speed_spinbox.value()
        interval = int(1000 / (self.fps * speed))
        self.playback_timer.start(max(1, interval))

    def _stop_playback(self):
        self.is_playing = False
        self.play_button.setText("Play")
        self.playback_timer.stop()

    def _next_frame(self):
        """Go to next frame"""
        if self.current_frame < self.total_frames - 1:
            self._seek_to_frame(self.current_frame + 1)
        elif self.is_playing:
            # End of video: stop playback, but never start it from a Next click
            self._toggle_playback()

    def _prev_frame(self):
        """Go to previous frame"""
        if self.current_frame > 0:
            self._seek_to_frame(self.current_frame - 1)

    def resizeEvent(self, event):
        """Handle resize event"""
        super().resizeEvent(event)
        if self.video_cap and self.video_cap.isOpened():
            self._display_frame()
