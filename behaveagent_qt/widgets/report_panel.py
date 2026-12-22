"""
Report panel for displaying analysis results and artifacts
"""

import os
from pathlib import Path

from PyQt6.QtCore import QEvent, Qt, QTimer, QUrl
from PyQt6.QtGui import QDesktopServices, QFont, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.experiment_data import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS


class ZoomableImageView(QGraphicsView):
    """Full-resolution image view: wheel zooms around the cursor, drag pans."""

    _MIN_SCALE = 0.02
    _MAX_SCALE = 40.0

    def __init__(self, pixmap: QPixmap, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._fitted_once = False

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta == 0:
            # Horizontal-only trackpad scroll must not zoom.
            event.ignore()
            return
        factor = 1.25 if delta > 0 else 1 / 1.25
        current = abs(float(self.transform().m11())) or 1.0
        target = current * factor
        if target < self._MIN_SCALE or target > self._MAX_SCALE:
            return
        self.scale(factor, factor)

    def fit_to_window(self):
        if self._pixmap_item.pixmap().isNull():
            return
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def show_full_size(self):
        self.resetTransform()

    def showEvent(self, event):
        super().showEvent(event)
        # fitInView needs a real viewport size, so fit on first show, not init.
        if not self._fitted_once:
            self._fitted_once = True
            self.fit_to_window()


class ReportPanel(QWidget):
    """Report and artifact viewer panel"""

    _PIXMAP_CACHE_LIMIT = 100
    _HIGHLIGHT_STYLE = """
        QLabel {
            border: 3px solid #f59f00;
            border-radius: 5px;
            background-color: #fff3bf;
            padding: 5px;
        }
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.artifacts = []
        self._image_entries = []
        self._pixmap_cache = {}
        self._artifact_widgets = {}
        self._highlighted_artifact = None
        self._artifact_batch_depth = 0
        self._rescale_pending = False
        self._rescale_scheduled = False
        self._highlight_timer = QTimer(self)
        self._highlight_timer.setSingleShot(True)
        self._highlight_timer.timeout.connect(self._clear_artifact_highlight)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        title_bar = QWidget()
        title_bar.setStyleSheet("""
            QWidget {
                background-color: #e8ecef;
                padding: 6px;
            }
        """)
        title_layout = QHBoxLayout(title_bar)
        title_layout.setContentsMargins(8, 5, 8, 5)

        title = QLabel("Analysis results")
        title.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        title.setStyleSheet("color: #495057;")
        title_layout.addWidget(title)
        title_layout.addStretch()

        layout.addWidget(title_bar)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.viewport().installEventFilter(self)
        self.scroll_area.setStyleSheet("""
            QScrollArea {
                background-color: #f8f9fa;
                border: none;
            }
        """)

        self.content_widget = QWidget()
        self.content_widget.setStyleSheet("""
            QWidget {
                background-color: #f8f9fa;
            }
        """)
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.content_layout.setSpacing(10)
        self.content_layout.setContentsMargins(10, 10, 10, 10)

        self.scroll_area.setWidget(self.content_widget)
        layout.addWidget(self.scroll_area, stretch=1)

    def eventFilter(self, obj, event):
        scroll_area = getattr(self, "scroll_area", None)
        if scroll_area is not None and obj is scroll_area.viewport() and event.type() == QEvent.Type.Resize:
            self._rescale_images()
        return super().eventFilter(obj, event)

    def _available_image_width(self) -> int:
        viewport_width = self.scroll_area.viewport().width() if hasattr(self, "scroll_area") else self.width()
        margins = self.content_layout.contentsMargins()
        chrome_padding = 24  # label border + padding + a small breathing gap
        available = viewport_width - margins.left() - margins.right() - chrome_padding
        return max(120, int(available))

    def _scaled_pixmap_for_panel(self, pixmap: QPixmap) -> QPixmap:
        target_width = min(pixmap.width(), self._available_image_width())
        if target_width <= 0 or pixmap.width() <= target_width:
            return pixmap
        return pixmap.scaledToWidth(target_width, Qt.TransformationMode.SmoothTransformation)

    def _rescale_images(self):
        max_label_width = self._available_image_width() + 14
        for entry in list(self._image_entries):
            label = entry.get("label")
            pixmap = entry.get("pixmap")
            if label is None or pixmap is None:
                continue
            if getattr(label, "parent", lambda: None)() is None:
                continue
            scaled = self._scaled_pixmap_for_panel(pixmap)
            label.setPixmap(scaled)
            label.setMaximumWidth(max_label_width)
            label.setMinimumWidth(0)

    def _schedule_image_rescale(self):
        if self._artifact_batch_depth:
            self._rescale_pending = True
            return
        if self._rescale_scheduled:
            return
        self._rescale_scheduled = True
        QTimer.singleShot(0, self._run_scheduled_image_rescale)

    def _run_scheduled_image_rescale(self):
        self._rescale_scheduled = False
        self._rescale_pending = False
        self._rescale_images()

    def add_image(self, image_path: str):
        """Add image artifact"""
        if not os.path.isabs(image_path):
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            abs_path = os.path.join(project_root, image_path)
            if os.path.exists(abs_path):
                image_path = abs_path
            else:
                abs_path = os.path.abspath(image_path)
                if os.path.exists(abs_path):
                    image_path = abs_path

        if not os.path.exists(image_path):
            filename = os.path.basename(image_path)
            search_paths = [
                os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    "tmp",
                    "plots",
                    filename,
                ),
                os.path.join(os.getcwd(), "tmp", "plots", filename),
                os.path.join(os.getcwd(), filename),
            ]
            for search_path in search_paths:
                if os.path.exists(search_path):
                    image_path = search_path
                    break
            else:
                return

        image_label = QLabel()
        pixmap = self._load_pixmap(image_path)

        if pixmap.isNull():
            error_label = QLabel(f"Failed to load image: {Path(image_path).name}")
            error_label.setStyleSheet("color: red;")
            self.content_layout.addWidget(error_label)
            return

        original_pixmap = pixmap
        image_label.setPixmap(self._scaled_pixmap_for_panel(original_pixmap))
        image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        image_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        image_label.setStyleSheet("""
            QLabel {
                border: 2px solid #3498db;
                border-radius: 5px;
                background-color: white;
                padding: 5px;
            }
            QLabel:hover {
                border: 2px solid #2980b9;
            }
        """)
        image_label.setCursor(Qt.CursorShape.PointingHandCursor)
        image_label.mousePressEvent = lambda e: self._show_image_popup(image_path)

        title_label = QLabel(Path(image_path).name)
        title_label.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        title_label.setStyleSheet("color: #212529;")
        title_label.setWordWrap(True)

        self.content_layout.addWidget(title_label)
        self.content_layout.addWidget(image_label)
        self._image_entries.append({"label": image_label, "pixmap": original_pixmap})
        self._register_artifact_widget(image_path, image_label)
        self._schedule_image_rescale()

        self.artifacts.append(("image", image_path))

    @staticmethod
    def _artifact_key(path: str) -> str:
        return os.path.abspath(os.path.normpath(str(path)))

    def _register_artifact_widget(self, path: str, widget):
        self._artifact_widgets[self._artifact_key(path)] = widget

    def reveal_artifact(self, path: str):
        """Scroll to an artifact's widget and flash-highlight it; unknown paths no-op."""
        if not path:
            return
        widget = self._artifact_widgets.get(self._artifact_key(path))
        if widget is None:
            return
        try:
            self.scroll_area.ensureWidgetVisible(widget)
        except RuntimeError:
            self._artifact_widgets.pop(self._artifact_key(path), None)
            return
        self._clear_artifact_highlight()
        self._highlighted_artifact = (widget, widget.styleSheet())
        widget.setStyleSheet(self._HIGHLIGHT_STYLE)
        self._highlight_timer.start(1000)

    def _clear_artifact_highlight(self):
        self._highlight_timer.stop()
        entry = self._highlighted_artifact
        self._highlighted_artifact = None
        if entry is None:
            return
        widget, original_style = entry
        try:
            widget.setStyleSheet(original_style)
        except RuntimeError:
            pass

    def _load_pixmap(self, image_path: str) -> QPixmap:
        """Decode an image once per (path, mtime); rebuilds reuse the cache."""
        try:
            mtime = os.path.getmtime(image_path)
        except OSError:
            mtime = None
        key = (image_path, mtime)
        cached = self._pixmap_cache.get(key)
        if cached is not None:
            return cached
        pixmap = QPixmap(image_path)
        if mtime is not None and not pixmap.isNull():
            self._pixmap_cache[key] = pixmap
            while len(self._pixmap_cache) > self._PIXMAP_CACHE_LIMIT:
                self._pixmap_cache.pop(next(iter(self._pixmap_cache)))
        return pixmap

    def _show_image_popup(self, image_path: str):
        """Show image in a popup dialog for better viewing"""
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Results Viewer - {Path(image_path).name}")
        dialog.setMinimumSize(900, 700)

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        title_label = QLabel(Path(image_path).name)
        title_label.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title_label)

        image_view = ZoomableImageView(self._load_pixmap(image_path), dialog)
        layout.addWidget(image_view, stretch=1)

        button_style = """
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 8px 20px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
        """
        fit_button = QPushButton("Fit")
        fit_button.setToolTip("Fit the image to the window.")
        fit_button.setStyleSheet(button_style)
        fit_button.clicked.connect(image_view.fit_to_window)
        full_button = QPushButton("100%")
        full_button.setToolTip("Show the image at full resolution.")
        full_button.setStyleSheet(button_style)
        full_button.clicked.connect(image_view.show_full_size)
        close_button = QPushButton("Close")
        close_button.setStyleSheet(button_style)
        close_button.clicked.connect(dialog.close)
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        button_layout.addWidget(fit_button)
        button_layout.addWidget(full_button)
        button_layout.addWidget(close_button)
        button_layout.addStretch()
        layout.addLayout(button_layout)

        hint_label = QLabel("Scroll to zoom around the cursor. Drag to pan. Esc closes.")
        hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint_label.setStyleSheet("color: #6c757d; font-size: 11px;")
        layout.addWidget(hint_label)

        dialog.exec()

    def add_video(self, video_path: str):
        """Add video artifact"""
        if not os.path.exists(video_path):
            return

        video_label = QLabel(f"{Path(video_path).name}\n(Video file - click to open)")
        video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        video_label.setStyleSheet("""
            QLabel {
                background-color: #f0f0f0;
                border: 2px dashed #ccc;
                border-radius: 5px;
                padding: 20px;
            }
        """)
        video_label.mousePressEvent = lambda e: self._open_video(video_path)

        title_label = QLabel(Path(video_path).name)
        title_label.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        title_label.setStyleSheet("color: #212529;")

        self.content_layout.addWidget(title_label)
        self.content_layout.addWidget(video_label)
        self._register_artifact_widget(video_path, video_label)

        self.artifacts.append(("video", video_path))

    def add_file(self, file_path: str):
        """Add a lightweight text/log artifact."""
        if not os.path.exists(file_path):
            return
        name = Path(file_path).name
        try:
            size_kb = os.path.getsize(file_path) / 1024.0
            size_text = f"{size_kb:.1f} KB"
        except OSError:
            size_text = "file"

        title_label = QLabel(name)
        title_label.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        title_label.setStyleSheet("color: #212529;")
        title_label.setWordWrap(True)

        text_suffixes = {".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".yaml", ".yml", ".xml"}
        can_preview_text = Path(file_path).suffix.lower() in text_suffixes
        action_text = "click to inspect" if can_preview_text else "click to open"
        file_label = QLabel(f"{name}\n{size_text} - {action_text}")
        file_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        file_label.setStyleSheet("""
            QLabel {
                background-color: #ffffff;
                border: 2px dashed #6c757d;
                border-radius: 5px;
                padding: 14px;
                color: #343a40;
            }
            QLabel:hover {
                border: 2px solid #495057;
            }
        """)
        file_label.setCursor(Qt.CursorShape.PointingHandCursor)
        if can_preview_text:
            file_label.mousePressEvent = lambda e: self._show_text_popup(file_path)
        else:
            file_label.mousePressEvent = lambda e: self._open_file_external(file_path)

        self.content_layout.addWidget(title_label)
        self.content_layout.addWidget(file_label)
        self._register_artifact_widget(file_path, file_label)
        self.artifacts.append(("file", file_path))

    @staticmethod
    def _artifact_kind(path: str) -> str | None:
        lower = str(path).lower()
        if lower.endswith(IMAGE_EXTENSIONS):
            return "image"
        if lower.endswith(VIDEO_EXTENSIONS):
            return "video"
        if lower.endswith((".log", ".txt", ".json", ".md", ".csv")):
            return "file"
        return None

    @staticmethod
    def _artifact_sort_key(entry):
        kind, path = entry
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = 0.0
        return (-mtime, str(kind), Path(path).name.lower())

    def _append_artifact(self, kind: str, path: str):
        if kind == "image":
            self.add_image(path)
        elif kind == "video":
            self.add_video(path)
        elif kind == "file":
            self.add_file(path)

    def add_artifacts(self, paths):
        """Render a bundle with at most one rebuild and one resize pass."""
        entries = list(self.artifacts)
        known = {self._artifact_key(path) for _, path in entries}
        new_entries = []
        for path in paths or []:
            if not path:
                continue
            normalized = os.path.abspath(os.path.normpath(str(path)))
            if normalized in known:
                continue
            kind = self._artifact_kind(normalized)
            if kind is None:
                continue
            known.add(normalized)
            new_entries.append((kind, normalized))
        if not new_entries:
            return

        combined = entries + new_entries
        ordered = sorted(combined, key=self._artifact_sort_key)
        self._artifact_batch_depth += 1
        try:
            if ordered == combined:
                for kind, path in new_entries:
                    self._append_artifact(kind, path)
            else:
                self.clear()
                for kind, path in ordered:
                    self._append_artifact(kind, path)
        finally:
            self._artifact_batch_depth -= 1
            if self._artifact_batch_depth == 0 and self._rescale_pending:
                self._schedule_image_rescale()

    def sort_artifacts_by_recent(self):
        """Render artifacts newest-first using file modification time."""
        entries = list(self.artifacts)
        if len(entries) < 2:
            return

        ordered = sorted(entries, key=self._artifact_sort_key)
        if ordered == entries:
            return

        self._artifact_batch_depth += 1
        try:
            self.clear()
            for kind, path in ordered:
                self._append_artifact(kind, path)
        finally:
            self._artifact_batch_depth -= 1
            if self._artifact_batch_depth == 0 and self._rescale_pending:
                self._schedule_image_rescale()

    def _open_file_external(self, file_path: str):
        try:
            QDesktopServices.openUrl(QUrl.fromLocalFile(file_path))
        except Exception as exc:
            print(f"Could not open file artifact {file_path}: {exc}")
        return None

    def _show_text_popup(self, file_path: str):
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Artifact - {Path(file_path).name}")
        dialog.setMinimumSize(900, 650)

        layout = QVBoxLayout(dialog)
        title_label = QLabel(Path(file_path).name)
        title_label.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        layout.addWidget(title_label)

        viewer = QPlainTextEdit()
        viewer.setReadOnly(True)
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as handle:
                viewer.setPlainText(handle.read())
        except OSError as exc:
            viewer.setPlainText(f"Could not read file: {exc}")
        layout.addWidget(viewer, stretch=1)

        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.close)
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        button_layout.addWidget(close_button)
        layout.addLayout(button_layout)
        dialog.exec()

    def _open_video(self, video_path: str):
        """Open video in external player"""
        self._open_file_external(video_path)

    def clear(self):
        """Clear all artifacts"""
        self._clear_artifact_highlight()
        while self.content_layout.count():
            item = self.content_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._image_entries.clear()
        self._artifact_widgets.clear()
        self.artifacts.clear()

    def clear_artifacts(self):
        """Clear all artifacts (alias for clear)"""
        self.clear()
