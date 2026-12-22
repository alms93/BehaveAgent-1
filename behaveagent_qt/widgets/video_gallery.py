"""
Video gallery widget for displaying multiple videos
"""

import os
import queue
import threading
from pathlib import Path

import cv2
from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QFont, QIcon, QImage, QPixmap
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core import state_store
from core.experiment_data import GALLERY_DATA_SUFFIXES, IMAGE_SUFFIXES, VIDEO_EXTENSIONS


def _decode_video_thumbnail(video_path: str, max_width: int = 160, max_height: int = 90):
    """Decode the first frame into a small QImage, or None on failure."""
    cap = None
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        ret, frame = cap.read()
        if not ret or frame is None:
            return None
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame_rgb.shape[:2]
        scale = min(max_width / w, max_height / h, 1.0)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        frame_resized = cv2.resize(frame_rgb, (new_w, new_h))
        # .copy() detaches from the temporary numpy buffer before it is freed.
        return QImage(frame_resized.data, new_w, new_h, 3 * new_w, QImage.Format.Format_RGB888).copy()
    except Exception:
        return None
    finally:
        if cap is not None:
            cap.release()


class VideoGallery(QWidget):
    """Gallery widget for displaying multiple videos"""

    video_selected = pyqtSignal(str)
    generated_video_selected = pyqtSignal(str)
    data_file_selected = pyqtSignal(str)
    add_data_requested = pyqtSignal()
    files_dropped = pyqtSignal(list)  # Local paths dropped onto the gallery
    _thumbnail_loaded = pyqtSignal(str, object, object)  # path, mtime, QImage|None

    _THUMBNAIL_CACHE_LIMIT = 256

    def __init__(self, parent=None):
        super().__init__(parent)
        self.videos = []
        self.data_files = []
        self._thumbnail_cache = {}  # (path, mtime) -> QIcon | None (None = failed decode)
        self._thumbnail_pending = set()
        self._thumbnail_queue = queue.Queue()
        self._thumbnail_thread = None
        self._init_ui()
        self._thumbnail_loaded.connect(self._on_thumbnail_loaded)
        self.setAcceptDrops(True)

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

        title = QLabel("Data")
        title.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        title.setStyleSheet("color: #495057;")
        title_layout.addWidget(title)
        title_layout.addStretch()

        add_data_button = QPushButton("Add data")
        add_data_button.setStyleSheet("""
            QPushButton {
                background-color: #2f9e44;
                color: white;
                border: none;
                border-radius: 3px;
                padding: 4px 10px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #2b8a3e;
            }
        """)
        add_data_button.clicked.connect(self.add_data_requested.emit)
        title_layout.addWidget(add_data_button)

        layout.addWidget(title_bar)

        self.video_list = QListWidget()
        self.video_list.setStyleSheet("""
            QListWidget {
                background-color: #f8f9fa;
                border: 1px solid #dee2e6;
                border-radius: 5px;
                color: #212529;
                font-size: 12px;
                padding: 4px;
            }
            QListWidget::item {
                background-color: white;
                border: 1px solid #dee2e6;
                border-radius: 3px;
                padding: 6px;
                margin: 2px;
            }
            QListWidget::item:hover {
                background-color: #e9ecef;
                border: 1px solid #3498db;
            }
            QListWidget::item:selected {
                background-color: #3498db;
                border: 1px solid #2980b9;
                color: white;
            }
        """)
        self.video_list.setIconSize(QSize(80, 45))
        self.video_list.itemDoubleClicked.connect(self._on_item_double_clicked)
        layout.addWidget(self.video_list, stretch=1)

        self.status_label = QLabel("No videos found")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("""
            QLabel {
                background-color: #f8f9fa;
                color: #6c757d;
                padding: 8px;
                font-size: 11px;
            }
        """)
        layout.addWidget(self.status_label)

    def add_video(self, video_path: str, title: str | None = None, item_type: str = "video"):
        """Add a video to the gallery"""
        if not os.path.exists(video_path):
            return

        if video_path not in self.videos:
            self.videos.append(video_path)
            display_name = title or os.path.basename(video_path)

            item = QListWidgetItem(display_name)
            item.setData(Qt.ItemDataRole.UserRole, video_path)
            item.setData(Qt.ItemDataRole.UserRole.value + 1, item_type)
            item.setData(Qt.ItemDataRole.UserRole.value + 2, display_name)
            self.video_list.addItem(item)
            self._request_thumbnail(video_path)
            self._update_status()

    def set_video_statuses(self, statuses: dict):
        """Update per-video badge suffixes in place; selection and scroll survive."""
        statuses = statuses if isinstance(statuses, dict) else {}
        for index in range(self.video_list.count()):
            item = self.video_list.item(index)
            if item.data(Qt.ItemDataRole.UserRole.value + 1) not in ("video", "generated_video"):
                continue
            path = str(item.data(Qt.ItemDataRole.UserRole) or "")
            base_text = item.data(Qt.ItemDataRole.UserRole.value + 2)
            if base_text is None:
                base_text = item.text()
                item.setData(Qt.ItemDataRole.UserRole.value + 2, base_text)
            badge = statuses.get(path) or statuses.get(os.path.basename(path))
            item.setText(f"{base_text}   {badge}" if badge else str(base_text))

    def _request_thumbnail(self, video_path: str):
        try:
            mtime = os.path.getmtime(video_path)
        except OSError:
            return
        key = (video_path, mtime)
        if key in self._thumbnail_cache:
            icon = self._thumbnail_cache[key]
            if icon is not None:
                self._apply_thumbnail_icon(video_path, icon)
            return
        if key in self._thumbnail_pending:
            return
        self._thumbnail_pending.add(key)
        self._thumbnail_queue.put(key)
        self._ensure_thumbnail_thread()

    def _ensure_thumbnail_thread(self):
        if self._thumbnail_thread is not None and self._thumbnail_thread.is_alive():
            return
        self._thumbnail_thread = threading.Thread(
            target=self._thumbnail_worker,
            name="behaveagent-gallery-thumbnails",
            daemon=True,
        )
        self._thumbnail_thread.start()

    def _thumbnail_worker(self):
        while True:
            video_path, mtime = self._thumbnail_queue.get()
            image = _decode_video_thumbnail(video_path)
            try:
                # Cross-thread emit; the queued slot converts to QPixmap on the
                # GUI thread, which is the only thread allowed to create one.
                self._thumbnail_loaded.emit(video_path, mtime, image)
            except RuntimeError:
                return

    def _on_thumbnail_loaded(self, video_path, mtime, image):
        key = (video_path, mtime)
        self._thumbnail_pending.discard(key)
        icon = None
        if isinstance(image, QImage) and not image.isNull():
            icon = QIcon(QPixmap.fromImage(image))
        self._thumbnail_cache[key] = icon
        while len(self._thumbnail_cache) > self._THUMBNAIL_CACHE_LIMIT:
            self._thumbnail_cache.pop(next(iter(self._thumbnail_cache)))
        if icon is not None:
            self._apply_thumbnail_icon(video_path, icon)

    def _apply_thumbnail_icon(self, video_path: str, icon: QIcon):
        for index in range(self.video_list.count()):
            item = self.video_list.item(index)
            if item.data(Qt.ItemDataRole.UserRole) == video_path:
                item.setIcon(icon)

    @staticmethod
    def _local_file_paths(mime_data) -> list:
        if mime_data is None or not mime_data.hasUrls():
            return []
        return [url.toLocalFile() for url in mime_data.urls() if url.isLocalFile()]

    def dragEnterEvent(self, event):
        if self._local_file_paths(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def dropEvent(self, event):
        paths = self._local_file_paths(event.mimeData())
        if not paths:
            event.ignore()
            return
        event.acceptProposedAction()
        self.files_dropped.emit(paths)

    def add_data_file(self, file_path: str, title: str | None = None):
        """Add a non-video experiment data file to the list."""
        if not os.path.exists(file_path):
            return
        if file_path in self.data_files:
            return
        self.data_files.append(file_path)
        suffix = Path(file_path).suffix.lower()
        icon = "PDF" if suffix == ".pdf" else "IMG" if suffix in IMAGE_SUFFIXES else "DATA"
        display_name = title or f"{icon}  {os.path.basename(file_path)}"
        item = QListWidgetItem(display_name)
        item.setData(Qt.ItemDataRole.UserRole, file_path)
        item.setData(Qt.ItemDataRole.UserRole.value + 1, "data")
        self.video_list.addItem(item)
        self._update_status()

    def add_data_files_from_folder(self, folder_path: str, recursive: bool = False):
        """Add non-video data files from a folder."""
        if not os.path.exists(folder_path):
            return
        iterator = Path(folder_path).rglob("*") if recursive else Path(folder_path).iterdir()
        for path in iterator:
            if path.is_file() and path.suffix.lower() in GALLERY_DATA_SUFFIXES:
                self.add_data_file(str(path))

    def add_videos_from_folder(self, folder_path: str, recursive: bool = False):
        """Add all videos from a folder"""
        if not os.path.exists(folder_path):
            return

        if recursive:
            for root, _, files in os.walk(folder_path):
                for file in files:
                    if file.lower().endswith(VIDEO_EXTENSIONS):
                        video_path = os.path.join(root, file)
                        self.add_video(video_path)
        else:
            for file in os.listdir(folder_path):
                if file.lower().endswith(VIDEO_EXTENSIONS):
                    video_path = os.path.join(folder_path, file)
                    self.add_video(video_path)

    def add_generated_videos(self, analysis_data: dict):
        """Add generated videos from analysis data"""
        analysis_context = state_store.read_memory(analysis_data)

        def _add_video_from_result(result: dict, key: str, title: str):
            if not isinstance(result, dict):
                return
            video_path = result.get(key)
            if isinstance(video_path, str) and video_path and os.path.exists(video_path):
                self.add_video(video_path, title, item_type="generated_video")

        tracking_results = analysis_context.get("tracking_results")
        _add_video_from_result(tracking_results, "output_video", "Tracking Overlay")

        segmentation_results = analysis_context.get("segmentation_results")
        _add_video_from_result(segmentation_results, "segmented_video", "Segmentation Overlay")
        _add_video_from_result(segmentation_results, "mask_video", "Mask Video")
        derived_videos = analysis_context.get("derived_videos")
        if isinstance(derived_videos, dict):
            for records in derived_videos.values():
                if not isinstance(records, list):
                    continue
                for record in records:
                    if not isinstance(record, dict):
                        continue
                    path = record.get("path")
                    if isinstance(path, str) and path and os.path.exists(path):
                        title = str(record.get("kind") or "Generated Video").replace("_", " ").title()
                        self.add_video(path, title, item_type="generated_video")

        visual_grounding_results = analysis_context.get("visual_grounding_results")
        _add_video_from_result(visual_grounding_results, "output_video", "Visual Grounding Video")

        tracking_state = analysis_data.get("tracking_state", {})
        if isinstance(tracking_state, dict):
            for result in (tracking_state.get("tracking_results") or {}).values():
                _add_video_from_result(result, "output_video", "Tracking Overlay")

    def clear(self):
        """Clear all videos"""
        self.videos.clear()
        self.data_files.clear()
        self.video_list.clear()
        self._update_status()

    def _update_status(self):
        """Update status label"""
        if len(self.videos) > 0 or len(self.data_files) > 0:
            self.status_label.setText(
                f"{len(self.videos)} video(s), {len(self.data_files)} data file(s) - Double-click to open"
            )
        else:
            self.status_label.setText("No data found. Add videos, PDFs, images, or other experiment files.")

    def _on_item_double_clicked(self, item: QListWidgetItem):
        """Handle item double-click"""
        video_path = item.data(Qt.ItemDataRole.UserRole)
        item_type = item.data(Qt.ItemDataRole.UserRole.value + 1)
        if video_path and item_type == "data":
            self.data_file_selected.emit(str(video_path))
        elif video_path and item_type == "generated_video":
            self.generated_video_selected.emit(str(video_path))
        elif video_path:
            self.video_selected.emit(video_path)
