"""Review, relabel and edit tracking anchors on their source frames."""

import copy
import json
import math
import os
import shutil

import cv2
import numpy as np
from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGraphicsItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from behaveagent_qt.utils.anchor_review_export import export_anchor_review_bundle
from core.file_store import atomic_save_array, atomic_write_json


def _frame_to_qimage(frame_bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    height, width, channels = rgb.shape
    return QImage(rgb.data, width, height, channels * width, QImage.Format.Format_RGB888).copy()


def _label_tokens(label: str) -> set:
    import re

    return {t for t in re.split(r"[^a-z0-9]+", str(label).lower()) if t}


def _guess_label_mapping(current_labels: list, saved_labels: list) -> dict:
    """Best-guess current_idx -> saved_idx mapping by exact (case-insensitive)
    name then distinctive-token overlap. Universal: tokenises on non-alphanumeric
    boundaries and ignores tokens shared by every saved label (e.g. a common
    "mouse" prefix), so no keypoint-name assumptions are baked in."""
    saved_lower = [str(s).lower() for s in saved_labels]
    saved_tokens = [_label_tokens(s) for s in saved_labels]
    common = set.intersection(*saved_tokens) if saved_tokens else set()
    used: set = set()
    mapping: dict = {}
    for ci, cur in enumerate(current_labels):
        cl = str(cur).lower()
        for si, sl in enumerate(saved_lower):
            if si not in used and sl == cl:
                mapping[ci] = si
                used.add(si)
                break
    for ci, cur in enumerate(current_labels):
        if ci in mapping:
            continue
        ct = _label_tokens(cur) - common
        best_si, best_score = -1, 0
        for si, st in enumerate(saved_tokens):
            if si in used:
                continue
            score = len(ct & (st - common))
            if score > best_score:
                best_score, best_si = score, si
        if best_si >= 0 and best_score > 0:
            mapping[ci] = best_si
            used.add(best_si)
    return mapping


class _AnchorLabelMappingDialog(QDialog):
    """Map saved keypoint labels onto the current labels when the names differ.
    The user picks which saved keypoint fills each current keypoint (or leaves
    it empty). Pre-filled with best-guess matches; no keypoint is assumed."""

    def __init__(self, current_labels, saved_labels, initial_map, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Match saved keypoints")
        self._combos: list = []
        outer = QVBoxLayout(self)
        info = QLabel(
            "The saved file uses different keypoint names. Choose which saved "
            "keypoint fills each current keypoint. Leave as — to skip a keypoint."
        )
        info.setWordWrap(True)
        outer.addWidget(info)

        host = QWidget()
        grid = QGridLayout(host)
        grid.addWidget(QLabel("<b>Current keypoint</b>"), 0, 0)
        grid.addWidget(QLabel("<b>Saved keypoint</b>"), 0, 1)
        for r, cur in enumerate(current_labels, start=1):
            grid.addWidget(QLabel(str(cur)), r, 0)
            combo = QComboBox()
            combo.addItem("— (leave empty)", -1)
            for si, lab in enumerate(saved_labels):
                combo.addItem(str(lab), si)
            want = int(initial_map.get(r - 1, -1))
            idx = combo.findData(want)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            grid.addWidget(combo, r, 1)
            self._combos.append(combo)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(host)
        outer.addWidget(scroll)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    def mapping(self) -> dict:
        out: dict = {}
        for ci, combo in enumerate(self._combos):
            si = combo.currentData()
            if isinstance(si, int) and si >= 0:
                out[ci] = si
        return out


class ReviewPointOverlayItem(QGraphicsItem):
    """Image-space template/search overlay for a reviewed keypoint.

    The editable cross itself uses constant screen-space sizing. Template and
    search-radius guides stay in scene/image pixels so they still mean what the
    grounding backend used during review.
    """

    def __init__(
        self,
        color: QColor,
        template_size: int = 0,
        search_radius: int = 0,
    ):
        super().__init__()
        self.color = QColor(color)
        self.template_size = max(0, int(template_size))
        self.search_radius = max(0, int(search_radius))
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setZValue(8)

    def boundingRect(self):
        outer_half = max(
            self.template_size / 2.0,
            float(self.search_radius),
        )
        r = outer_half + 4.0
        return QRectF(-r, -r, r * 2.0, r * 2.0)

    def paint(self, painter: QPainter, _option, _widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.template_size > 0:
            template_half = self.template_size / 2.0
            template_color = QColor(self.color)
            template_color.setAlpha(110)
            painter.setPen(QPen(template_color, 1.0))
            painter.drawRect(
                QRectF(
                    -template_half,
                    -template_half,
                    self.template_size,
                    self.template_size,
                )
            )
        if self.search_radius > 0:
            search_color = QColor(self.color)
            search_color.setAlpha(95)
            painter.setPen(QPen(search_color, 1.0, Qt.PenStyle.DashLine))
            painter.drawEllipse(
                QRectF(
                    -self.search_radius,
                    -self.search_radius,
                    self.search_radius * 2.0,
                    self.search_radius * 2.0,
                )
            )


class _DraggableMarker(QGraphicsItem):
    """Constrain user moves in image space while keeping handles a fixed screen size."""

    def __init__(self):
        super().__init__()
        self.on_moved = None
        self.clamp_position = None
        self.setFlag(self.GraphicsItemFlag.ItemIsMovable, True)
        self.setFlag(self.GraphicsItemFlag.ItemIsSelectable, True)
        self.setFlag(self.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        self.setFlag(self.GraphicsItemFlag.ItemSendsScenePositionChanges, True)
        self.setFlag(self.GraphicsItemFlag.ItemIgnoresTransformations, True)

    def itemChange(self, change, value):
        if change == self.GraphicsItemChange.ItemPositionChange and self.clamp_position:
            value = QPointF(*self.clamp_position(value.x(), value.y()))
        elif change == self.GraphicsItemChange.ItemPositionHasChanged and self.on_moved:
            self.on_moved(self, value)
        return super().itemChange(change, value)


class ReviewPointItem(_DraggableMarker):
    def __init__(
        self,
        label: str,
        color: QColor,
        radius: float = 7.0,
    ):
        super().__init__()
        self.label = label
        self.color = color
        self.radius = float(np.clip(radius, 3.0, 4.5))
        self.hit_radius = self.radius + 1.5
        self.setZValue(10)

    def boundingRect(self):
        r = max(self.hit_radius, self.radius) + 3.0
        return QRectF(-r, -r, r * 2.0, r * 2.0)

    def shape(self):
        path = QPainterPath()
        path.addRect(-self.hit_radius, -self.hit_radius, self.hit_radius * 2.0, self.hit_radius * 2.0)
        return path

    def paint(self, painter: QPainter, _option, _widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        outer_color = QColor(Qt.GlobalColor.black if not self.isSelected() else Qt.GlobalColor.yellow)
        outer_color.setAlpha(170)
        inner_color = QColor(self.color)
        inner_color.setAlpha(210)
        outer_pen = QPen(outer_color, 1.8)
        inner_pen = QPen(inner_color, 1.0)
        p1 = QPointF(-self.radius, -self.radius)
        p2 = QPointF(self.radius, self.radius)
        p3 = QPointF(-self.radius, self.radius)
        p4 = QPointF(self.radius, -self.radius)
        for pen in (outer_pen, inner_pen):
            painter.setPen(pen)
            painter.drawLine(p1, p2)
            painter.drawLine(p3, p4)


class KeypointLabelItem(QGraphicsItem):
    """Constant-screen-size text label for a keypoint, drawn as a child of its
    marker so it follows drags. ItemIgnoresTransformations keeps the text legible
    at any zoom. The offset direction is set per-frame to splay labels away from
    neighbouring keypoints so the text does not overlap nearby markers."""

    _FONT = None

    def __init__(self, text: str, color: QColor):
        super().__init__()
        self.text = str(text)
        self.color = QColor(color)
        self._dir = (1.0, -1.0)  # screen coords: +x right, -y up (up-right default)
        self._gap = 15.0  # px from marker centre to label-box centre
        if KeypointLabelItem._FONT is None:
            f = QFont()
            f.setPointSize(9)
            f.setBold(True)
            KeypointLabelItem._FONT = f
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setZValue(20)

    def set_direction(self, dx: float, dy: float):
        n = math.hypot(dx, dy) or 1.0
        self._dir = (dx / n, dy / n)
        self.prepareGeometryChange()
        self.update()

    def _box(self) -> QRectF:
        fm = QFontMetricsF(KeypointLabelItem._FONT)
        w = fm.horizontalAdvance(self.text) + 8.0
        h = fm.height() + 4.0
        cx = self._dir[0] * self._gap
        cy = self._dir[1] * self._gap
        # push the box out so its near edge (not centre) clears the gap
        cx += self._dir[0] * (w / 2.0)
        cy += self._dir[1] * (h / 2.0)
        return QRectF(cx - w / 2.0, cy - h / 2.0, w, h)

    def boundingRect(self) -> QRectF:
        return self._box().adjusted(-1, -1, 1, 1)

    def paint(self, painter: QPainter, _option, _widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = self._box()
        bg = QColor(0, 0, 0, 150)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(bg))
        painter.drawRoundedRect(box, 3.0, 3.0)
        painter.setFont(KeypointLabelItem._FONT)
        painter.setPen(QPen(self.color))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, self.text)


_POINTING_PALETTE_RGB = (
    (255, 99, 71),
    (60, 179, 113),
    (65, 105, 225),
    (255, 215, 0),
    (218, 112, 214),
    (0, 206, 209),
    (255, 140, 0),
    (154, 205, 50),
)


class PolygonShapeItem(QGraphicsItem):
    """Closed mask outline drawn in image space beneath its editable vertices."""

    def __init__(self, color: QColor):
        super().__init__()
        self.color = QColor(color)
        self._points: list[QPointF] = []
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setZValue(6)

    def set_points(self, points):
        self.prepareGeometryChange()
        self._points = [QPointF(float(x), float(y)) for x, y in points]
        self.update()

    def boundingRect(self) -> QRectF:
        if not self._points:
            return QRectF()
        xs = [p.x() for p in self._points]
        ys = [p.y() for p in self._points]
        return QRectF(
            min(xs) - 3.0,
            min(ys) - 3.0,
            (max(xs) - min(xs)) + 6.0,
            (max(ys) - min(ys)) + 6.0,
        )

    def paint(self, painter: QPainter, _option, _widget=None):
        if len(self._points) < 2:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath(self._points[0])
        for point in self._points[1:]:
            path.lineTo(point)
        path.closeSubpath()
        fill = QColor(self.color)
        fill.setAlpha(45)
        outline = QColor(self.color)
        outline.setAlpha(220)
        painter.setBrush(QBrush(fill))
        painter.setPen(QPen(outline, 0))
        painter.drawPath(path)


class PolygonVertexItem(_DraggableMarker):
    """Draggable polygon vertex with constant screen-space size."""

    def __init__(
        self,
        polygon_index: int,
        vertex_index: int,
        color: QColor,
        radius: float = 4.0,
    ):
        super().__init__()
        self.polygon_index = int(polygon_index)
        self.vertex_index = int(vertex_index)
        self.color = QColor(color)
        self.radius = float(radius)
        self.setZValue(9)

    def boundingRect(self) -> QRectF:
        r = self.radius + 3.0
        return QRectF(-r, -r, r * 2.0, r * 2.0)

    def paint(self, painter: QPainter, _option, _widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        outline = QColor(Qt.GlobalColor.yellow if self.isSelected() else Qt.GlobalColor.black)
        outline.setAlpha(200)
        fill = QColor(self.color)
        fill.setAlpha(230)
        painter.setPen(QPen(outline, 1.4))
        painter.setBrush(QBrush(fill))
        r = self.radius
        painter.drawRect(QRectF(-r, -r, r * 2.0, r * 2.0))


class AnchorReviewView(QGraphicsView):
    def __init__(self, scene: QGraphicsScene, dialog):
        super().__init__(scene)
        self.dialog = dialog
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._panning = False
        self._last_pan_pos = None

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta == 0:
            # Horizontal-only trackpad scroll must not zoom.
            event.ignore()
            return
        factor = 1.15 if delta > 0 else 1 / 1.15
        self.scale(factor, factor)

    def event(self, e):
        # Catch Tab/Shift-Tab before the focus system to cycle the active keypoint.
        if e.type() == QEvent.Type.KeyPress and e.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            self.dialog.cycle_active(1 if e.key() == Qt.Key.Key_Tab else -1)
            return True
        return super().event(e)

    def keyPressEvent(self, event):
        step = 5.0 if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 1.0
        nudges = {
            Qt.Key.Key_Left: (-step, 0.0),
            Qt.Key.Key_Right: (step, 0.0),
            Qt.Key.Key_Up: (0.0, -step),
            Qt.Key.Key_Down: (0.0, step),
        }
        if event.key() in nudges:
            self.dialog.nudge_active_label(*nudges[event.key()])
            event.accept()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._last_pan_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        scene_pos = self.mapToScene(event.pos())
        item = self.itemAt(event.pos())
        if isinstance(item, KeypointLabelItem):
            item = item.parentItem()
        if event.button() == Qt.MouseButton.LeftButton and not isinstance(
            item, (ReviewPointItem, PolygonVertexItem)
        ):
            self.dialog.place_or_move_active_label(scene_pos.x(), scene_pos.y())
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.dialog.delete_nearest_point(scene_pos.x(), scene_pos.y())
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and isinstance(
            item, (ReviewPointItem, PolygonVertexItem)
        ):
            # One undo entry per drag gesture; committed on the first move.
            self.dialog.begin_drag_snapshot()
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if (
            getattr(self.dialog, "mode", "anchor") == "pointing"
            and event.button() == Qt.MouseButton.LeftButton
        ):
            scene_pos = self.mapToScene(event.pos())
            if self.dialog.insert_polygon_vertex(scene_pos.x(), scene_pos.y()):
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event):
        if self.dialog.loupe_enabled:
            sp = self.mapToScene(event.pos())
            self.dialog._update_loupe(sp.x(), sp.y())
        if self._panning and self._last_pan_pos is not None:
            delta = event.position() - self._last_pan_pos
            self._last_pan_pos = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(delta.y()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = False
            self._last_pan_pos = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class AnchorReviewDialog(QDialog):
    def __init__(
        self,
        video_path: str,
        frame_indices: list[int],
        label_order: list[str],
        anchor_coords_path: str,
        color_map: dict | None = None,
        template_size: int = 0,
        search_radius: int = 0,
        object_masks_path: str | None = None,
        n_instances: int = 1,
        instance_size: int = 0,
        title: str | None = None,
        parent=None,
        mode: str = "anchor",
        image_path: str | None = None,
        points: list[dict] | None = None,
        polygons: list[dict] | None = None,
        entries: list[dict] | None = None,
    ):
        super().__init__(parent)
        self.mode = str(mode or "anchor")
        self.pointing_entries = None
        if self.mode == "pointing" and entries:
            self.pointing_entries = [dict(entry) for entry in entries if isinstance(entry, dict)]
        if self.pointing_entries:
            video_path = video_path or self.pointing_entries[0].get("image_path")
            image_path = image_path or self.pointing_entries[0].get("image_path")
        self.video_path = str(video_path)
        self.image_path = (
            str(image_path) if image_path else (self.video_path if self.mode == "pointing" else None)
        )
        if self.pointing_entries:
            entry_points = [
                [dict(p) for p in (entry.get("points") or []) if isinstance(p, dict)]
                for entry in self.pointing_entries
            ]
        else:
            entry_points = [[dict(p) for p in (points or []) if isinstance(p, dict)]]
        if self.mode == "pointing":
            frame_indices = list(range(max(1, len(entry_points))))
            if not label_order:
                label_order = list(
                    dict.fromkeys(
                        str(p.get("label") or "").strip()
                        for row in entry_points
                        for p in row
                        if str(p.get("label") or "").strip()
                    )
                )
        self.frame_indices = [int(v) for v in frame_indices]
        self.label_order = list(label_order)
        self.entry_label_orders = None
        if self.pointing_entries:
            self.entry_label_orders = [
                [
                    label
                    for label in dict.fromkeys(str(p.get("label") or "").strip() for p in row)
                    if label and label in self.label_order
                ]
                for row in entry_points
            ]
        self.anchor_coords_path = str(anchor_coords_path) if anchor_coords_path else ""
        self.object_masks_path = str(object_masks_path) if object_masks_path else None
        self.n_instances = max(1, int(n_instances or 1))
        self.instance_size = max(0, int(instance_size or 0))
        self.color_map = dict(color_map or {})
        self.template_size = max(0, int(template_size))
        self.search_radius = max(0, int(search_radius))
        if self.mode == "pointing":
            for index, label in enumerate(self.label_order):
                self.color_map.setdefault(
                    label,
                    list(_POINTING_PALETTE_RGB[index % len(_POINTING_PALETTE_RGB)]),
                )
        self.setWindowTitle(
            title or ("Review pointing results" if self.mode == "pointing" else "Review anchors")
        )
        self.resize(1280, 900)

        if self.mode == "pointing":
            self.anchor_coords = self._pointing_initial_coords(entry_points)
        else:
            self.anchor_coords = np.load(self.anchor_coords_path).astype(np.float32)
        self.edited_anchor_coords = self.anchor_coords.copy()
        if self.pointing_entries:
            self.entry_polygons = [
                self._pointing_initial_polygons(entry.get("polygons")) for entry in self.pointing_entries
            ]
        else:
            self.entry_polygons = [self._pointing_initial_polygons(polygons)]
        self.edited_polygons = self.entry_polygons[0]
        self.polygon_shape_items: list[PolygonShapeItem] = []
        self.polygon_vertex_items: list[list[PolygonVertexItem]] = []
        self.sampled_frames_bgr = self._load_sampled_frames()
        self.current_index = 0
        self.point_items: dict[str, ReviewPointItem] = {}
        self.overlay_items: dict[str, ReviewPointOverlayItem] = {}
        self.label_items: dict[str, KeypointLabelItem] = {}
        self.marker_radius = self._compute_marker_radius()

        self.scene = QGraphicsScene(self)
        self.view = AnchorReviewView(self.scene, self)
        self.pixmap_item = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmap_item)

        self.frame_label = QLabel("")
        self.path_label = QLabel(os.path.basename(self.video_path))
        self.path_label.setWordWrap(True)
        self.active_label_combo = QComboBox()
        for label in self.label_order:
            self.active_label_combo.addItem(label)
        if self.mode == "pointing":
            self.hint_label = QLabel(
                "Drag points to correct the grounded targets. Left click adds or "
                "moves the selected label. Right click removes the nearest point. "
                "Scroll or +/− to zoom, middle-drag to pan."
            )
        else:
            self.hint_label = QLabel(
                "Drag points to correct anchors. Left click adds or moves the selected label. Right click removes the nearest point. Scroll or +/− to zoom, middle-drag to pan."
            )
        self.polygon_hint_label = None
        if self.mode == "pointing" and any(self.entry_polygons):
            self.polygon_hint_label = QLabel(
                "Masks: drag the outline vertices to correct each mask. "
                "Double-click an outline edge to insert a vertex. Right-click a "
                "vertex (or select it and press Delete) to remove it."
            )
            self.polygon_hint_label.setWordWrap(True)
        self.overlay_hint_label = QLabel("")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, max(0, len(self.frame_indices) - 1))
        self.slider.valueChanged.connect(self._on_slider_changed)

        prev_button = QPushButton("Prev")
        prev_button.clicked.connect(self.prev_frame)
        next_button = QPushButton("Next")
        next_button.clicked.connect(self.next_frame)
        fit_button = QPushButton("Fit")
        fit_button.clicked.connect(self.fit_view)
        zoom_in_button = QPushButton("Zoom +")
        zoom_in_button.setToolTip("Zoom in (or scroll the mouse wheel / press +).")
        zoom_in_button.clicked.connect(self.zoom_in)
        zoom_out_button = QPushButton("Zoom −")
        zoom_out_button.setToolTip("Zoom out (or scroll the mouse wheel / press −).")
        zoom_out_button.clicked.connect(self.zoom_out)
        self.show_names = True
        self.names_checkbox = QCheckBox("Names")
        self.names_checkbox.setToolTip("Show each keypoint's name next to its marker.")
        self.names_checkbox.setChecked(True)
        self.names_checkbox.toggled.connect(self._on_toggle_names)
        self.loupe_checkbox = QCheckBox("Loupe")
        self.loupe_checkbox.setToolTip("Magnifier inset that follows the cursor for precise placement.")
        self.loupe_checkbox.toggled.connect(self._on_toggle_loupe)

        # Keypoint checklist (✓ placed / ✗ missing for the current frame). Click a
        # row to make it the active label without moving the view.
        self.keypoint_list = QListWidget()
        self.keypoint_list.setMaximumWidth(220)
        self.keypoint_list.setToolTip("Click a keypoint to select it (view stays put). ✓ placed · ✗ missing.")
        for label in self.label_order:
            li = QListWidgetItem(label)
            li.setData(Qt.ItemDataRole.UserRole, label)
            self.keypoint_list.addItem(li)
        self.keypoint_list.itemClicked.connect(self._on_keypoint_list_clicked)
        self.active_label_combo.currentTextChanged.connect(self._sync_active_highlight)

        # Magnifier loupe (a child of the view, parked top-right; updated on move).
        self.loupe_enabled = False
        self._loupe_size = 270
        self._loupe_window = 24
        self.loupe = QLabel(self.view)
        self.loupe.setFixedSize(self._loupe_size, self._loupe_size)
        self.loupe.setStyleSheet("border: 1px solid #888; background: #111;")
        self.loupe.hide()

        export_button = save_anchors_button = load_anchors_button = None
        if self.mode != "pointing":
            export_button = QPushButton("Export images…")
            export_button.clicked.connect(self._on_export_images)
            save_anchors_button = QPushButton("Save anchors…")
            save_anchors_button.setToolTip(
                "Dump current anchor positions to JSON for the standalone BehaveAgent tester."
            )
            save_anchors_button.clicked.connect(self._on_save_anchors_json)
            load_anchors_button = QPushButton("Load anchors…")
            load_anchors_button.setToolTip(
                "Load anchor positions from a previously saved JSON (e.g. in Manual mode, to re-test training)."
            )
            load_anchors_button.clicked.connect(self._on_load_anchors_json)
        save_button = QPushButton("Continue")
        save_button.clicked.connect(self.accept)
        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)

        top_row = QHBoxLayout()
        top_row.addWidget(self.path_label, 1)
        top_row.addWidget(QLabel("Active label:"))
        top_row.addWidget(self.active_label_combo)

        nav_row = QHBoxLayout()
        nav_row.addWidget(prev_button)
        nav_row.addWidget(next_button)
        nav_row.addWidget(fit_button)
        nav_row.addWidget(zoom_in_button)
        nav_row.addWidget(zoom_out_button)
        nav_row.addWidget(self.names_checkbox)
        nav_row.addWidget(self.loupe_checkbox)
        if export_button is not None:
            nav_row.addWidget(export_button)
            nav_row.addWidget(save_anchors_button)
            nav_row.addWidget(load_anchors_button)
        nav_row.addStretch(1)
        nav_row.addWidget(cancel_button)
        nav_row.addWidget(save_button)

        bottom_row = QHBoxLayout()
        bottom_row.addWidget(self.frame_label)
        bottom_row.addWidget(self.slider, 1)

        view_row = QHBoxLayout()
        view_row.addWidget(self.view, 1)
        view_row.addWidget(self.keypoint_list)

        layout = QVBoxLayout(self)
        layout.addLayout(top_row)
        layout.addWidget(self.hint_label)
        if self.polygon_hint_label is not None:
            layout.addWidget(self.polygon_hint_label)
        layout.addWidget(self.overlay_hint_label)
        layout.addLayout(view_row, 1)
        layout.addLayout(bottom_row)
        layout.addLayout(nav_row)

        next_action = QAction(self)
        next_action.setShortcut(Qt.Key.Key_D)
        next_action.triggered.connect(self.next_frame)
        self.addAction(next_action)

        prev_action = QAction(self)
        prev_action.setShortcut(Qt.Key.Key_A)
        prev_action.triggered.connect(self.prev_frame)
        self.addAction(prev_action)

        for key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            act = QAction(self)
            act.setShortcut(key)
            act.triggered.connect(self.zoom_in)
            self.addAction(act)
        for key in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
            act = QAction(self)
            act.setShortcut(key)
            act.triggered.connect(self.zoom_out)
            self.addAction(act)
        if self.mode == "pointing":
            delete_action = QAction(self)
            delete_action.setShortcut(Qt.Key.Key_Delete)
            delete_action.triggered.connect(self._delete_selected_polygon_vertex)
            self.addAction(delete_action)

        self._undo_stack: list[dict] = []
        self._undo_limit = 50
        self._pending_drag_snapshot = None
        undo_shortcut = QShortcut(QKeySequence.StandardKey.Undo, self)
        undo_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        undo_shortcut.activated.connect(self.undo_last_edit)

        self._show_current_frame(fit=True)
        if self.mode == "pointing":
            self._build_polygon_items()
        self._sync_active_highlight(self.active_label_combo.currentText())

    def zoom_in(self):
        self.view.scale(1.25, 1.25)

    def zoom_out(self):
        self.view.scale(1 / 1.25, 1 / 1.25)

    # Bounded undo for point and polygon edits
    def _undo_snapshot(self) -> dict:
        frame_idx = self.current_frame_number()
        return {
            "frame_idx": int(frame_idx),
            "page_index": int(self.current_index),
            "coords_row": self.edited_anchor_coords[frame_idx].copy(),
            "polygons": copy.deepcopy(self.edited_polygons),
        }

    def _append_undo_entry(self, entry: dict):
        self._undo_stack.append(entry)
        if len(self._undo_stack) > self._undo_limit:
            del self._undo_stack[0]

    def push_undo_snapshot(self):
        self._pending_drag_snapshot = None
        self._append_undo_entry(self._undo_snapshot())

    def begin_drag_snapshot(self):
        self._pending_drag_snapshot = self._undo_snapshot()

    def _commit_pending_drag_snapshot(self):
        # A press without movement never mutates, so the entry is only
        # committed once the first move callback fires.
        if self._pending_drag_snapshot is None:
            return
        self._append_undo_entry(self._pending_drag_snapshot)
        self._pending_drag_snapshot = None

    def clear_undo_history(self):
        self._undo_stack.clear()
        self._pending_drag_snapshot = None

    def undo_last_edit(self):
        self._pending_drag_snapshot = None
        if not self._undo_stack:
            return
        snapshot = self._undo_stack.pop()
        page_index = snapshot["page_index"]
        if page_index != self.current_index and 0 <= page_index < len(self.frame_indices):
            self.slider.setValue(page_index)
        frame_idx = snapshot["frame_idx"]
        if 0 <= frame_idx < int(self.edited_anchor_coords.shape[0]):
            self.edited_anchor_coords[frame_idx] = snapshot["coords_row"]
        polygons = snapshot["polygons"]
        if self.pointing_entries:
            entry_idx = min(page_index, len(self.entry_polygons) - 1)
            self.entry_polygons[entry_idx] = polygons
            if entry_idx == self.current_index:
                self.edited_polygons = polygons
        else:
            self.entry_polygons[0] = polygons
            self.edited_polygons = polygons
        if self.mode == "pointing":
            self._build_polygon_items()
        self._refresh_points()

    def accept(self):
        self.clear_undo_history()
        super().accept()

    def _on_toggle_names(self, checked: bool):
        self.show_names = bool(checked)
        for item in getattr(self, "label_items", {}).values():
            item.setVisible(self.show_names)

    # Keypoint checklist + active-label selection
    def _sync_visible_labels(self):
        """Restrict the label combo and checklist to the current entry's labels
        so multi-video pointing never steers the user toward labels whose
        corrections the apply step would discard."""
        if not self.pointing_entries or self.entry_label_orders is None:
            return
        labels = self.entry_label_orders[self.current_index]
        current = self.active_label_combo.currentText()
        self.active_label_combo.blockSignals(True)
        self.active_label_combo.clear()
        for label in labels:
            self.active_label_combo.addItem(label)
        idx = self.active_label_combo.findText(current)
        if idx < 0 and self.active_label_combo.count():
            idx = 0
        self.active_label_combo.setCurrentIndex(idx)
        self.active_label_combo.blockSignals(False)
        self.keypoint_list.clear()
        for label in labels:
            li = QListWidgetItem(label)
            li.setData(Qt.ItemDataRole.UserRole, label)
            self.keypoint_list.addItem(li)
        self._sync_active_highlight(self.active_label_combo.currentText())

    def _refresh_checklist(self):
        if not hasattr(self, "keypoint_list"):
            return
        coords = self._current_frame_coords()
        for i in range(self.keypoint_list.count()):
            it = self.keypoint_list.item(i)
            label = str(it.data(Qt.ItemDataRole.UserRole) or it.text())
            if label not in self.label_order:
                continue
            placed = not bool(np.isnan(coords[self.label_order.index(label)]).any())
            it.setText(("✓  " if placed else "✗  ") + label)
            it.setForeground(self._label_color(label) if placed else QColor(150, 150, 150))

    def _on_keypoint_list_clicked(self, item: QListWidgetItem):
        label = item.data(Qt.ItemDataRole.UserRole) or item.text()
        self.set_active_label(str(label))

    def set_active_label(self, label: str):
        idx = self.active_label_combo.findText(label)
        if idx >= 0:
            self.active_label_combo.setCurrentIndex(idx)

    def _sync_active_highlight(self, text: str):
        for i in range(self.keypoint_list.count()):
            it = self.keypoint_list.item(i)
            if (it.data(Qt.ItemDataRole.UserRole) or it.text()) == text:
                self.keypoint_list.setCurrentRow(i)
                break

    def _missing_label_indices(self) -> list[int]:
        """Combo positions of the visible labels still missing on this frame."""
        coords = self._current_frame_coords()
        missing: list[int] = []
        for pos in range(self.active_label_combo.count()):
            label = self.active_label_combo.itemText(pos)
            if label not in self.label_order:
                continue
            if bool(np.isnan(coords[self.label_order.index(label)]).any()):
                missing.append(pos)
        return missing

    def _advance_to_next_missing_label(self, after_label: str | None = None):
        missing = set(self._missing_label_indices())
        if not missing:
            return
        n = self.active_label_combo.count()
        if n == 0:
            return
        start = self.active_label_combo.findText(after_label or "")
        if start < 0:
            start = self.active_label_combo.currentIndex()
        for offset in range(1, n + 1):
            idx = (int(start) + offset) % n
            if idx in missing:
                self.active_label_combo.setCurrentIndex(idx)
                return

    def _select_first_missing_if_active_is_placed(self):
        label = self.active_label_combo.currentText()
        if label in self.label_order:
            coords = self._current_frame_coords()
            if bool(np.isnan(coords[self.label_order.index(label)]).any()):
                return
        missing = self._missing_label_indices()
        if missing:
            self.active_label_combo.setCurrentIndex(missing[0])

    def cycle_active(self, step: int):
        n = self.active_label_combo.count()
        if n == 0:
            return
        i = (self.active_label_combo.currentIndex() + int(step)) % n
        self.active_label_combo.setCurrentIndex(i)
        self._center_on_label(self.active_label_combo.currentText())

    def _center_on_label(self, label: str):
        item = self.point_items.get(label)
        if item is None:
            return
        self.view.centerOn(item)
        cur = self.view.transform().m11()
        if cur < 1.5:
            f = 1.5 / max(cur, 1e-6)
            self.view.scale(f, f)
            self.view.centerOn(item)

    def nudge_active_label(self, dx: float, dy: float):
        label = self.active_label_combo.currentText().strip()
        if not label:
            return
        frame_idx = self.current_frame_number()
        li = self.label_order.index(label)
        x = self.edited_anchor_coords[frame_idx, li * 2]
        y = self.edited_anchor_coords[frame_idx, li * 2 + 1]
        if np.isnan(x) or np.isnan(y):
            return
        self.push_undo_snapshot()
        nx, ny = self._clamp_to_frame(float(x) + float(dx), float(y) + float(dy))
        self.edited_anchor_coords[frame_idx, li * 2] = nx
        self.edited_anchor_coords[frame_idx, li * 2 + 1] = ny
        self._refresh_points()

    # Magnifier loupe
    def _on_toggle_loupe(self, checked: bool):
        self.loupe_enabled = bool(checked)
        self.loupe.setVisible(self.loupe_enabled)

    def _update_loupe(self, scene_x: float, scene_y: float):
        if not self.loupe_enabled or not self.sampled_frames_bgr:
            return
        frame = self.sampled_frames_bgr[self.current_index]
        h, w = frame.shape[:2]
        cx, cy = int(round(scene_x)), int(round(scene_y))
        if not (0 <= cx < w and 0 <= cy < h):
            return
        r = int(self._loupe_window)
        crop = np.zeros((2 * r, 2 * r, 3), dtype=np.uint8)
        sx0, sy0 = max(0, cx - r), max(0, cy - r)
        sx1, sy1 = min(w, cx + r), min(h, cy + r)
        dx0, dy0 = sx0 - (cx - r), sy0 - (cy - r)
        crop[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = frame[sy0:sy1, sx0:sx1]
        qimg = _frame_to_qimage(crop).scaled(
            self._loupe_size,
            self._loupe_size,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        pix = QPixmap.fromImage(qimg)
        painter = QPainter(pix)
        painter.setPen(QPen(QColor(255, 80, 80, 200), 1.0))
        mid = self._loupe_size // 2
        painter.drawLine(mid, 0, mid, self._loupe_size)
        painter.drawLine(0, mid, self._loupe_size, mid)
        painter.end()
        self.loupe.setPixmap(pix)
        self.loupe.move(max(0, self.view.width() - self._loupe_size - 14), 12)
        self.loupe.raise_()

    # Pointing-mode state, polygons, and results
    def _pointing_initial_coords(self, points_rows: list[list[dict]]) -> np.ndarray:
        row_count = max(1, len(points_rows))
        coords = np.full((row_count, len(self.label_order) * 2), np.nan, dtype=np.float32)
        for row_index, points in enumerate(points_rows):
            by_label = {str(item.get("label") or "").strip(): item for item in points}
            for index, label in enumerate(self.label_order):
                item = by_label.get(label)
                if not isinstance(item, dict) or item.get("missing"):
                    continue
                x_px = item.get("x_px")
                y_px = item.get("y_px")
                if x_px is None or y_px is None:
                    continue
                coords[row_index, index * 2] = float(x_px)
                coords[row_index, index * 2 + 1] = float(y_px)
        return coords

    def _pointing_initial_polygons(self, polygons: list[dict] | None) -> list[dict]:
        prepared: list[dict] = []
        for index, item in enumerate(polygons or []):
            if not isinstance(item, dict):
                continue
            points = [[float(x), float(y)] for x, y in (item.get("points") or [])]
            prepared.append(
                {
                    "label": str(item.get("label") or f"mask_{index + 1}"),
                    "points": points,
                    "source": dict(item),
                }
            )
        return prepared

    def _polygon_color(self, index: int, label: str) -> QColor:
        raw = (self.color_map or {}).get(label)
        if isinstance(raw, (list, tuple)) and len(raw) >= 3:
            return QColor(int(raw[0]), int(raw[1]), int(raw[2]))
        rgb = _POINTING_PALETTE_RGB[index % len(_POINTING_PALETTE_RGB)]
        return QColor(*rgb)

    def _build_polygon_items(self):
        for shape in self.polygon_shape_items:
            self.scene.removeItem(shape)
        for vertices in self.polygon_vertex_items:
            for vertex in vertices:
                self.scene.removeItem(vertex)
        self.polygon_shape_items = []
        self.polygon_vertex_items = []
        for polygon_index, polygon in enumerate(self.edited_polygons):
            color = self._polygon_color(polygon_index, polygon["label"])
            shape = PolygonShapeItem(color)
            shape.set_points(polygon["points"])
            self.scene.addItem(shape)
            self.polygon_shape_items.append(shape)
            self.polygon_vertex_items.append(self._make_polygon_vertices(polygon_index, color))

    def _make_polygon_vertices(self, polygon_index: int, color: QColor) -> list[PolygonVertexItem]:
        vertices: list[PolygonVertexItem] = []
        for vertex_index, (x, y) in enumerate(self.edited_polygons[polygon_index]["points"]):
            vertex = PolygonVertexItem(polygon_index, vertex_index, color)
            vertex.setPos(QPointF(float(x), float(y)))
            vertex.clamp_position = self._clamp_to_frame
            vertex.on_moved = self._on_polygon_vertex_moved
            self.scene.addItem(vertex)
            vertices.append(vertex)
        return vertices

    def _rebuild_polygon_vertices(self, polygon_index: int):
        for vertex in self.polygon_vertex_items[polygon_index]:
            self.scene.removeItem(vertex)
        polygon = self.edited_polygons[polygon_index]
        color = self._polygon_color(polygon_index, polygon["label"])
        self.polygon_vertex_items[polygon_index] = self._make_polygon_vertices(polygon_index, color)
        self.polygon_shape_items[polygon_index].set_points(polygon["points"])

    def _on_polygon_vertex_moved(self, item: PolygonVertexItem, value):
        self._commit_pending_drag_snapshot()
        point = value if isinstance(value, QPointF) else item.pos()
        polygon = self.edited_polygons[item.polygon_index]
        if 0 <= item.vertex_index < len(polygon["points"]):
            polygon["points"][item.vertex_index] = [
                float(point.x()),
                float(point.y()),
            ]
            self.polygon_shape_items[item.polygon_index].set_points(polygon["points"])

    def _scene_hit_tolerance(self) -> float:
        scale = abs(float(self.view.transform().m11())) or 1.0
        return max(2.0, 9.0 / scale)

    def _nearest_polygon_edge(self, x: float, y: float):
        best = None
        click = np.array([float(x), float(y)], dtype=np.float64)
        for polygon_index, polygon in enumerate(self.edited_polygons):
            points = polygon["points"]
            count = len(points)
            if count < 2:
                continue
            for edge_index in range(count):
                a = np.asarray(points[edge_index], dtype=np.float64)
                b = np.asarray(points[(edge_index + 1) % count], dtype=np.float64)
                ab = b - a
                denominator = float(ab @ ab)
                t = (
                    0.0
                    if denominator <= 1e-12
                    else float(np.clip(((click - a) @ ab) / denominator, 0.0, 1.0))
                )
                projection = a + t * ab
                distance = float(np.hypot(*(click - projection)))
                if best is None or distance < best[2]:
                    best = (polygon_index, edge_index, distance)
        return best

    def _nearest_polygon_vertex(self, x: float, y: float):
        best = None
        for polygon_index, polygon in enumerate(self.edited_polygons):
            for vertex_index, (px, py) in enumerate(polygon["points"]):
                distance = float(np.hypot(float(px) - x, float(py) - y))
                if best is None or distance < best[2]:
                    best = (polygon_index, vertex_index, distance)
        return best

    def insert_polygon_vertex(self, x: float, y: float) -> bool:
        if self.mode != "pointing" or not self.edited_polygons:
            return False
        hit = self._nearest_polygon_edge(x, y)
        if hit is None or hit[2] > self._scene_hit_tolerance():
            return False
        polygon_index, edge_index, _distance = hit
        self.push_undo_snapshot()
        self.edited_polygons[polygon_index]["points"].insert(edge_index + 1, [float(x), float(y)])
        self._rebuild_polygon_vertices(polygon_index)
        return True

    def remove_polygon_vertex(self, polygon_index: int, vertex_index: int) -> bool:
        polygon = self.edited_polygons[polygon_index]
        if len(polygon["points"]) <= 3:
            return False
        self.push_undo_snapshot()
        del polygon["points"][vertex_index]
        self._rebuild_polygon_vertices(polygon_index)
        return True

    def _remove_polygon_vertex_near(self, x: float, y: float) -> bool:
        if not self.edited_polygons:
            return False
        hit = self._nearest_polygon_vertex(x, y)
        if hit is None or hit[2] > self._scene_hit_tolerance():
            return False
        self.remove_polygon_vertex(hit[0], hit[1])
        return True

    def _delete_selected_polygon_vertex(self):
        for item in self.scene.selectedItems():
            if isinstance(item, PolygonVertexItem):
                self.remove_polygon_vertex(item.polygon_index, item.vertex_index)
                return

    def reviewed_points(self, entry_index: int | None = None) -> list[dict]:
        results: list[dict] = []
        if not self.label_order:
            return results
        row_index = self.current_frame_number() if entry_index is None else int(entry_index)
        row = self.edited_anchor_coords[row_index].reshape(len(self.label_order), 2)
        for label, xy in zip(self.label_order, row):
            missing = bool(np.isnan(xy).any())
            results.append(
                {
                    "label": label,
                    "x_px": None if missing else float(xy[0]),
                    "y_px": None if missing else float(xy[1]),
                    "missing": missing,
                }
            )
        return results

    def reviewed_polygons(self, entry_index: int | None = None) -> list[dict]:
        results: list[dict] = []
        polygons = self.edited_polygons if entry_index is None else self.entry_polygons[int(entry_index)]
        for polygon in polygons:
            entry = {key: value for key, value in polygon.get("source", {}).items() if key != "points"}
            entry["label"] = polygon["label"]
            entry["points"] = [[float(x), float(y)] for x, y in polygon["points"]]
            results.append(entry)
        return results

    def _frame_dimensions(self, index: int) -> tuple[int, int]:
        frame = self.sampled_frames_bgr[index] if 0 <= index < len(self.sampled_frames_bgr) else None
        if frame is None:
            return 0, 0
        return int(frame.shape[1]), int(frame.shape[0])

    def save_reviewed_pointing(
        self,
        output_path: str | os.PathLike[str],
    ) -> str:
        if self.pointing_entries:
            payload_entries = []
            for index, entry in enumerate(self.pointing_entries):
                width, height = self._frame_dimensions(index)
                payload_entries.append(
                    {
                        "display_name": entry.get("display_name"),
                        "image_path": entry.get("image_path"),
                        "image_width": width,
                        "image_height": height,
                        "points": self.reviewed_points(index),
                        "polygons": self.reviewed_polygons(index),
                    }
                )
            payload = {
                "version": 1,
                "kind": "pointing_review_corrections",
                "entries": payload_entries,
            }
        else:
            width, height = self._frame_dimensions(0)
            payload = {
                "version": 1,
                "kind": "pointing_review_corrections",
                "image_path": self.image_path,
                "image_width": width,
                "image_height": height,
                "points": self.reviewed_points(),
                "polygons": self.reviewed_polygons(),
            }
        reviewed_path = os.path.expanduser(os.fspath(output_path))
        atomic_write_json(reviewed_path, payload, newline=False)
        return reviewed_path

    def _overlay_hint_text(self) -> str:
        if self.mode == "pointing":
            return ""
        if self.template_size > 0 and self.search_radius > 0:
            return (
                f"Template overlay: {self.template_size}px square. "
                f"Search radius: {self.search_radius}px circle."
            )
        if self.template_size > 0:
            return f"Template overlay: {self.template_size}px square."
        if self.search_radius > 0:
            return f"Search radius: {self.search_radius}px."
        return "Template/radius overlay unavailable for this run."

    def _load_sampled_frames(self) -> list[np.ndarray]:
        if self.mode == "pointing":
            image_paths = (
                [entry.get("image_path") for entry in self.pointing_entries]
                if self.pointing_entries
                else [self.image_path]
            )
            frames = []
            for path in image_paths:
                image = cv2.imread(str(path), cv2.IMREAD_COLOR) if path else None
                if image is None:
                    image = np.zeros((512, 512, 3), dtype=np.uint8)
                frames.append(image)
            return frames
        cap = cv2.VideoCapture(self.video_path)
        frames = []
        try:
            for frame_idx in self.frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
                ok, frame = cap.read()
                if not ok or frame is None:
                    frames.append(np.zeros((512, 512, 3), dtype=np.uint8))
                    continue
                frames.append(frame)
        finally:
            cap.release()
        return frames

    def _label_color(self, label: str) -> QColor:
        raw = self.color_map.get(label) or [255, 255, 0]
        if len(raw) >= 3:
            return QColor(int(raw[0]), int(raw[1]), int(raw[2]))
        return QColor("#ffd43b")

    def _on_slider_changed(self, value: int):
        self.current_index = int(value)
        self._show_current_frame()

    def current_frame_number(self) -> int:
        return self.frame_indices[self.current_index] if self.frame_indices else 0

    def _current_frame_coords(self) -> np.ndarray:
        frame_idx = self.current_frame_number()
        return self.edited_anchor_coords[frame_idx].reshape(len(self.label_order), 2)

    def _show_current_frame(self, fit: bool = False):
        frame = self.sampled_frames_bgr[self.current_index]
        self.pixmap_item.setPixmap(QPixmap.fromImage(_frame_to_qimage(frame)))
        self.scene.setSceneRect(self.pixmap_item.boundingRect())
        if self.pointing_entries:
            entry = self.pointing_entries[self.current_index]
            display_name = str(entry.get("display_name") or f"video {self.current_index + 1}")
            self.frame_label.setText(
                f"Video {self.current_index + 1}/{len(self.pointing_entries)}: {display_name}"
            )
            self.path_label.setText(display_name)
            self.edited_polygons = self.entry_polygons[self.current_index]
            self._build_polygon_items()
            self._sync_visible_labels()
        else:
            self.frame_label.setText(
                f"Sampled frame {self.current_index + 1}/{len(self.frame_indices)} (video frame {self.current_frame_number() + 1})"
            )
        self.overlay_hint_label.setText(self._overlay_hint_text())
        self._refresh_points()
        self._select_first_missing_if_active_is_placed()
        if fit:
            self.fit_view()

    def _compute_marker_radius(self) -> float:
        if not self.sampled_frames_bgr:
            return 6.0
        frame = self.sampled_frames_bgr[0]
        height, width = frame.shape[:2]
        base = min(height, width)
        return float(np.clip(round(base * 0.012), 5, 14))

    def _refresh_points(self):
        for item in self.point_items.values():
            self.scene.removeItem(item)
        for item in self.overlay_items.values():
            self.scene.removeItem(item)
        self.point_items = {}
        self.overlay_items = {}
        self.label_items = {}
        frame_coords = self._current_frame_coords()
        positions: dict[str, np.ndarray] = {}
        for label, coord in zip(self.label_order, frame_coords):
            if np.isnan(coord).any():
                continue
            if self.template_size > 0 or self.search_radius > 0:
                overlay = ReviewPointOverlayItem(
                    self._label_color(label),
                    template_size=self.template_size,
                    search_radius=self.search_radius,
                )
                overlay.setPos(QPointF(float(coord[0]), float(coord[1])))
                self.scene.addItem(overlay)
                self.overlay_items[label] = overlay
            item = ReviewPointItem(
                label,
                self._label_color(label),
                radius=self.marker_radius,
            )
            item.setPos(QPointF(float(coord[0]), float(coord[1])))
            item.clamp_position = self._clamp_to_frame
            item.on_moved = self._on_point_moved
            self.scene.addItem(item)
            self.point_items[label] = item
            positions[label] = np.array([float(coord[0]), float(coord[1])], dtype=np.float64)

            text = KeypointLabelItem(label, self._label_color(label))
            text.setParentItem(item)
            text.setVisible(self.show_names)
            self.label_items[label] = text
        self._layout_label_directions(positions)
        self._refresh_checklist()

    def _layout_label_directions(self, positions: dict[str, np.ndarray]):
        """Point each name label away from nearby keypoints so the text does not
        sit on top of neighbouring markers. Direction = repulsion from neighbours
        within a few marker radii, quantised to 8 compass directions."""
        thr = max(40.0, 8.0 * float(self.marker_radius))
        for label, p in positions.items():
            rep = np.zeros(2, dtype=np.float64)
            for other, q in positions.items():
                if other == label:
                    continue
                d = p - q
                dist = float(np.hypot(d[0], d[1]))
                if 1e-3 < dist < thr:
                    rep += d / (dist * dist)
            if float(np.hypot(rep[0], rep[1])) < 1e-9:
                dx, dy = 1.0, -1.0  # default up-right when isolated
            else:
                ang = math.atan2(rep[1], rep[0])
                ang = round(ang / (math.pi / 4.0)) * (math.pi / 4.0)
                dx, dy = math.cos(ang), math.sin(ang)
            item = self.label_items.get(label)
            if item is not None:
                item.set_direction(dx, dy)

    def _on_point_moved(self, item: ReviewPointItem, value):
        self._commit_pending_drag_snapshot()
        frame_idx = self.current_frame_number()
        label_idx = self.label_order.index(item.label)
        point = value if isinstance(value, QPointF) else item.pos()
        self.edited_anchor_coords[frame_idx, label_idx * 2] = float(point.x())
        self.edited_anchor_coords[frame_idx, label_idx * 2 + 1] = float(point.y())
        overlay = self.overlay_items.get(item.label)
        if overlay is not None:
            overlay.setPos(point)

    def _clamp_to_frame(self, x: float, y: float) -> tuple[float, float]:
        """Keep edits within the pixel bounds of the displayed frame."""
        if not self.sampled_frames_bgr:
            return float(x), float(y)
        height, width = self.sampled_frames_bgr[self.current_index].shape[:2]
        return (
            float(np.clip(float(x), 0.0, max(0.0, float(width - 1)))),
            float(np.clip(float(y), 0.0, max(0.0, float(height - 1)))),
        )

    def _delete_hit_tolerance(self) -> float:
        """Scene-space radius for right-click deletion (~24 device px)."""
        scale = abs(float(self.view.transform().m11())) or 1.0
        return max(float(self.marker_radius), 24.0 / scale)

    def place_or_move_active_label(self, x: float, y: float):
        label = self.active_label_combo.currentText().strip()
        if not label:
            return
        if self.mode == "pointing" and self.edited_polygons:
            edge_hit = self._nearest_polygon_edge(x, y)
            if edge_hit is not None and edge_hit[2] <= self._scene_hit_tolerance():
                return
        self.push_undo_snapshot()
        x, y = self._clamp_to_frame(x, y)
        frame_idx = self.current_frame_number()
        label_idx = self.label_order.index(label)
        self.edited_anchor_coords[frame_idx, label_idx * 2] = float(x)
        self.edited_anchor_coords[frame_idx, label_idx * 2 + 1] = float(y)
        self._refresh_points()
        self._advance_to_next_missing_label(after_label=label)

    def delete_nearest_point(self, x: float, y: float):
        if self.mode == "pointing" and self._remove_polygon_vertex_near(x, y):
            return
        if not self.point_items:
            return
        click = np.array([x, y], dtype=np.float32)
        nearest_label = None
        nearest_dist = None
        for label, item in self.point_items.items():
            pos = np.array([item.pos().x(), item.pos().y()], dtype=np.float32)
            dist = float(np.linalg.norm(pos - click))
            if nearest_dist is None or dist < nearest_dist:
                nearest_dist = dist
                nearest_label = label
        if nearest_label is None or nearest_dist > self._delete_hit_tolerance():
            return
        self.push_undo_snapshot()
        frame_idx = self.current_frame_number()
        label_idx = self.label_order.index(nearest_label)
        self.edited_anchor_coords[frame_idx, label_idx * 2 : label_idx * 2 + 2] = np.nan
        self.set_active_label(nearest_label)
        self._refresh_points()

    def fit_view(self):
        self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def next_frame(self):
        if self.current_index < len(self.frame_indices) - 1:
            self.slider.setValue(self.current_index + 1)

    def prev_frame(self):
        if self.current_index > 0:
            self.slider.setValue(self.current_index - 1)

    def save_reviewed_anchors(
        self,
        output_path: str | os.PathLike[str] | None = None,
    ) -> str:
        if output_path is None:
            source = os.fspath(self.anchor_coords_path)
            reviewed_path = os.path.splitext(source)[0] + "_reviewed.npy"
        else:
            reviewed_path = os.path.expanduser(os.fspath(output_path))
        atomic_save_array(reviewed_path, self.edited_anchor_coords.astype(np.float32), append_extension=False)
        return reviewed_path

    def _export_source_crop_size(self) -> int:
        if self.template_size > 0:
            return max(128, int(self.template_size) * 2)
        return 128

    def _on_save_anchors_json(self):
        default_name = (os.path.splitext(os.path.basename(self.video_path))[0] or "anchors") + "_anchors.json"
        path, _ = QFileDialog.getSaveFileName(self, "Save anchors as JSON", default_name, "JSON (*.json)")
        if not path:
            return
        try:
            n_labels = len(self.label_order)
            anchors_out: dict[str, list] = {}
            for frame_idx in self.frame_indices:
                row = self.edited_anchor_coords[int(frame_idx)].reshape(n_labels, 2)
                pts = []
                for xy in row:
                    if np.isnan(xy).any():
                        pts.append(None)
                    else:
                        pts.append([float(xy[0]), float(xy[1])])
                anchors_out[str(int(frame_idx))] = pts
            payload = {
                "version": 1,
                "video_path": self.video_path,
                "label_order": list(self.label_order),
                "color_map": {k: list(map(int, v)) for k, v in (self.color_map or {}).items()},
                "template_size": int(self.template_size),
                "search_radius": int(self.search_radius),
                "n_instances": int(self.n_instances),
                "instance_size": int(self.instance_size),
                "anchors": anchors_out,
            }
            saved_masks_path = None
            if self.object_masks_path and os.path.isfile(self.object_masks_path):
                ext = os.path.splitext(self.object_masks_path)[1] or ".h5d"
                saved_masks_path = os.path.splitext(path)[0] + f"_object_masks{ext}"
                if os.path.abspath(saved_masks_path) != os.path.abspath(self.object_masks_path):
                    shutil.copy2(self.object_masks_path, saved_masks_path)
                payload["object_masks_path"] = saved_masks_path
            atomic_write_json(path, payload, newline=False)
            mask_msg = f"\nSaved mask sidecar to:\n{saved_masks_path}" if saved_masks_path else ""
            QMessageBox.information(
                self,
                "Anchors saved",
                f"Saved {len(anchors_out)} anchor frames for {n_labels} labels to:\n{path}{mask_msg}",
            )
        except Exception as e:
            QMessageBox.critical(self, "Save failed", str(e))

    def _on_load_anchors_json(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load anchors from JSON", "", "JSON (*.json)")
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            saved_labels = [str(v) for v in (payload.get("label_order") or [])]
            saved_anchors = payload.get("anchors") or {}
            if not isinstance(saved_anchors, dict) or not saved_anchors:
                QMessageBox.warning(self, "Load anchors", "No anchors found in that file.")
                return
            saved_label_index = {lab: i for i, lab in enumerate(saved_labels)}
            n_labels = len(self.label_order)
            total = int(self.edited_anchor_coords.shape[0])
            valid_frames: dict[int, list] = {}
            for frame_key, pts in saved_anchors.items():
                try:
                    frame_idx = int(frame_key)
                except (TypeError, ValueError):
                    continue
                if not (0 <= frame_idx < total) or not isinstance(pts, list):
                    continue
                valid_frames[frame_idx] = pts
            if not valid_frames:
                QMessageBox.warning(
                    self,
                    "Load anchors",
                    "No frames in that file match this video, so nothing was "
                    "loaded and the current anchors were left unchanged.",
                )
                return
            # Exact name matches first; if every current label matches by name we
            # load straight away. Otherwise pop a mapping dialog (pre-filled with
            # best guesses) so the user can match differently-named saved labels.
            label_map = {
                ci: saved_label_index[lab]
                for ci, lab in enumerate(self.label_order)
                if lab in saved_label_index
            }
            if len(label_map) < n_labels:
                if not saved_labels:
                    QMessageBox.warning(
                        self,
                        "Load anchors",
                        "The saved file does not list keypoint names, so it cannot "
                        "be matched to the current keypoints.",
                    )
                    return
                initial = _guess_label_mapping(list(self.label_order), saved_labels)
                initial.update(label_map)
                dlg = _AnchorLabelMappingDialog(list(self.label_order), saved_labels, initial, parent=self)
                if dlg.exec() != QDialog.DialogCode.Accepted:
                    return
                label_map = dlg.mapping()
            if not label_map:
                QMessageBox.warning(
                    self,
                    "Load anchors",
                    "No keypoints were matched, so nothing was loaded.",
                )
                return
            matched = label_map
            self.edited_anchor_coords[:] = np.nan
            for frame_idx, pts in valid_frames.items():
                row = self.edited_anchor_coords[frame_idx].reshape(n_labels, 2)
                for cur_idx, si in label_map.items():
                    if si is None or si >= len(pts):
                        continue
                    p = pts[si]
                    if (
                        isinstance(p, (list, tuple))
                        and len(p) == 2
                        and np.all(np.isfinite(np.asarray(p, dtype=float)))
                    ):
                        row[cur_idx, 0] = float(p[0])
                        row[cur_idx, 1] = float(p[1])
            saved_frames = sorted(valid_frames)
            self.frame_indices = saved_frames
            self.sampled_frames_bgr = self._load_sampled_frames()
            self.current_index = 0
            self.slider.blockSignals(True)
            self.slider.setRange(0, max(0, len(self.frame_indices) - 1))
            self.slider.setValue(0)
            self.slider.blockSignals(False)
            # Old snapshots reference pre-load pages and rows; drop them.
            self.clear_undo_history()
            self._show_current_frame(fit=True)
            QMessageBox.information(
                self,
                "Anchors loaded",
                f"Loaded {len(saved_frames)} frame(s) and {len(matched)}/{n_labels} matching labels from:\n{path}",
            )
        except Exception as e:
            QMessageBox.critical(self, "Load failed", str(e))

    def _on_export_images(self):
        folder = QFileDialog.getExistingDirectory(self, "Export anchor review images", "")
        if not folder:
            return
        try:
            prefix = os.path.splitext(os.path.basename(self.video_path))[0] or "anchors"
            try:
                model_sz = int(os.environ.get("FEW_SHOT_LOCALIZER_CROP_SIZE", "113"))
            except ValueError:
                model_sz = 113
            info = export_anchor_review_bundle(
                output_dir=folder,
                artifact_prefix=prefix,
                frame_indices=self.frame_indices,
                frames_bgr=self.sampled_frames_bgr,
                anchor_coords_flat=self.edited_anchor_coords,
                label_order=self.label_order,
                source_crop_size=self._export_source_crop_size(),
                model_crop_size=model_sz,
            )
            QMessageBox.information(
                self,
                "Export complete",
                f"Wrote {info['raw_frame_count']} marked frames and {info['localizer_crop_count']} crops to:\n"
                f"{info['export_root']}",
            )
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
