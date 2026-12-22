"""
Modern chat panel with HTML rendering and dynamic tool status
"""

import base64
import html
import json
import os
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import (
    QBuffer,
    QEvent,
    QIODevice,
    QObject,
    QStringListModel,
    Qt,
    QTimer,
    pyqtSignal,
    pyqtSlot,
)
from PyQt6.QtGui import (
    QColor,
    QFont,
    QKeySequence,
    QPixmap,
    QShortcut,
    QSyntaxHighlighter,
    QTextCharFormat,
)
from PyQt6.QtWebChannel import QWebChannel
from PyQt6.QtWebEngineCore import QWebEnginePage
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QCompleter,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from behaveagent_qt.artifact_presentation import result_artifacts_for_display
from behaveagent_qt.widgets.chat_cards import ChatCardsMixin
from behaveagent_qt.widgets.chat_content import ChatContentMixin
from core.llm import supports_reasoning_effort
from core.message_utils import (
    PARADIGM_CARD_PREFIX,
    TRACKING_MODEL_DECISION_PREFIX,
    split_ui_card,
    tool_status_payload,
)


class MentionTextEdit(QTextEdit):
    send_requested = pyqtSignal()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.enter_interceptor = None

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
            event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            if callable(self.enter_interceptor):
                try:
                    if self.enter_interceptor():
                        event.accept()
                        return
                except Exception:
                    pass
            event.accept()
            self.send_requested.emit()
            return
        super().keyPressEvent(event)


class MentionHighlighter(QSyntaxHighlighter):
    def __init__(self, document):
        super().__init__(document)
        self._mention_format = QTextCharFormat()
        self._mention_format.setForeground(QColor("#1d4ed8"))
        self._mention_format.setBackground(QColor("#dbeafe"))
        self._mention_format.setFontWeight(QFont.Weight.Bold)

    def highlightBlock(self, text: str):
        for match in re.finditer(r'@(?:"[^"]+"|[^\s]+)', text):
            self.setFormat(match.start(), len(match.group(0)), self._mention_format)


class ChatPanelBridge(QObject):
    stop_tool_requested = pyqtSignal(str, str)
    skip_tracking_video_requested = pyqtSignal(str)
    tracking_model_choice_requested = pyqtSignal(str)
    tracking_model_preview_requested = pyqtSignal(str)
    artifact_clicked = pyqtSignal(str)
    copy_text_requested = pyqtSignal(str)

    @pyqtSlot(str, str)
    def stopTool(self, tool_id: str, tool_name: str):
        self.stop_tool_requested.emit(str(tool_id), str(tool_name))

    @pyqtSlot(str)
    def skipTrackingVideo(self, video_name: str):
        self.skip_tracking_video_requested.emit(str(video_name))

    @pyqtSlot(str)
    def chooseTrackingModelAction(self, message: str):
        self.tracking_model_choice_requested.emit(str(message or ""))

    @pyqtSlot(str)
    def openTrackingModelPreview(self, preview_path: str):
        self.tracking_model_preview_requested.emit(str(preview_path or ""))

    @pyqtSlot(str)
    def revealArtifact(self, artifact_path: str):
        self.artifact_clicked.emit(str(artifact_path or ""))

    @pyqtSlot(str)
    def copyText(self, text: str):
        self.copy_text_requested.emit(str(text or ""))


class ModernChatPanel(QWidget, ChatCardsMixin, ChatContentMixin):
    """Modern chat interface with HTML rendering"""

    message_sent = pyqtSignal(str)
    save_skill_requested = pyqtSignal()
    request_load_messages = pyqtSignal(list)  # Request to load messages after page is ready
    stop_tool_requested = pyqtSignal(str, str)  # tool_id, tool_name
    skip_tracking_video_requested = pyqtSignal(str)  # video name
    tracking_model_preview_requested = pyqtSignal(str)  # preview image path
    artifact_clicked = pyqtSignal(str)  # artifact path clicked in a tool card

    def __init__(
        self,
        parent=None,
        *,
        before_send: Callable[[], bool] | None = None,
        image_root: Callable[[], str | None] | None = None,
    ):
        super().__init__(parent)
        self.before_send = before_send
        # Folder that relative image paths in an answer start from.
        self.image_root = image_root
        self.displayed_message_ids = set()
        self.current_tool_status = {}
        self._tool_execution_counter = 0
        self._running_tool_ids = {}  # Map tool_name -> list of running tool_ids
        self._anonymous_running_tool_ids = {}  # Unbound live status card per tool
        self._tool_call_status_ids = {}  # Map durable tool_call_id -> UI card ID
        self._pending_scripts = []
        self._tracking_progress_state = {}
        self._streaming_message_id = None
        self._streaming_buffer = ""
        self._streaming_pending = ""
        self._streaming_flush_timer = QTimer(self)
        self._streaming_flush_timer.setInterval(90)
        self._streaming_flush_timer.timeout.connect(self._flush_streaming_assistant_tokens)
        self._mention_videos = []
        self._chat_bridge = ChatPanelBridge(self)
        self._chat_bridge.stop_tool_requested.connect(self._on_stop_tool_requested)
        self._chat_bridge.skip_tracking_video_requested.connect(self._on_skip_tracking_video_requested)
        self._chat_bridge.tracking_model_choice_requested.connect(self._on_tracking_model_choice_requested)
        self._chat_bridge.tracking_model_preview_requested.connect(self._on_tracking_model_preview_requested)
        self._chat_bridge.artifact_clicked.connect(self._on_artifact_clicked)
        self._chat_bridge.copy_text_requested.connect(self._on_copy_text_requested)
        self._agent_icon_data = self._load_icon_as_base64("ico_agent.ico")
        self._human_icon_data = self._load_icon_as_base64("ico_human.ico")
        self._init_ui()
        self.request_load_messages.connect(self.load_messages)

    @staticmethod
    def supports_reasoning_selector(model_name: str) -> bool:
        return supports_reasoning_effort(model_name)

    def set_reasoning_model(
        self,
        model_name: str,
        reasoning_effort: str = "high",
        *,
        codex_subscription: bool = False,
    ):
        enabled = bool(codex_subscription) or self.supports_reasoning_selector(model_name)
        self.reasoning_combo.setEnabled(enabled)
        index = self.reasoning_combo.findData(reasoning_effort)
        self.reasoning_combo.setCurrentIndex(index if index >= 0 else self.reasoning_combo.findData("high"))
        if not enabled:
            self.reasoning_combo.setToolTip(
                "Reasoning effort is available for supported OpenAI GPT-5.4-class models."
            )
            return
        if codex_subscription:
            self.reasoning_combo.setToolTip(
                "Reasoning effort for this message. Higher levels may take "
                "longer and use more of the ChatGPT subscription allowance."
            )
            return
        self.reasoning_combo.setToolTip(
            "Reasoning effort for this message. Higher levels may cost more and take longer."
        )

    def current_reasoning_effort(self) -> str | None:
        if not getattr(self, "reasoning_combo", None) or not self.reasoning_combo.isEnabled():
            return None
        effort = self.reasoning_combo.currentData()
        return str(effort).strip() if effort else None

    def _load_icon_as_base64(self, icon_filename: str) -> str:
        """Load icon file and convert to base64 data URI (converts ICO to PNG for better web compatibility)"""
        try:
            icon_path = Path(__file__).parent.parent.parent / "themes" / icon_filename
            if icon_path.exists():
                pixmap = QPixmap(str(icon_path))
                if not pixmap.isNull():
                    pixmap = pixmap.scaled(
                        24, 24, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                    )
                    buffer = QBuffer()
                    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
                    pixmap.save(buffer, "PNG")
                    icon_data = buffer.data()
                    base64_data = base64.b64encode(icon_data.data()).decode("utf-8")
                    return f"data:image/png;base64,{base64_data}"
        except Exception as e:
            print(f"Failed to load icon {icon_filename}: {e}")
        return ""

    def _display_tool_name(self, tool_name: str) -> str:
        """Human-friendly tool names for the UI."""
        mapping = {
            "python_repl_tool": "Analyzing...",
            "tracking_and_pose_estimation": "Tracking and pose-estimation",
            "pointing_tool": "Pointing Tool",
            "visual_inspect_tool": "Visual Inspect Tool",
        }
        return mapping.get(tool_name, tool_name)

    def _tool_thumbnail_data_uri(self, image_path: str, width: int = 64, height: int = 48) -> str:
        if not image_path or not isinstance(image_path, str) or not os.path.exists(image_path):
            return ""
        try:
            pixmap = QPixmap(image_path)
            if pixmap.isNull():
                return ""
            if pixmap.width() > width or pixmap.height() > height:
                pixmap = pixmap.scaled(
                    width,
                    height,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            buffer = QBuffer()
            buffer.open(QIODevice.OpenModeFlag.WriteOnly)
            pixmap.save(buffer, "PNG")
            data = base64.b64encode(buffer.data().data()).decode("utf-8")
            return f"data:image/png;base64,{data}"
        except Exception:
            return ""

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        title_bar = QWidget()
        title_bar.setObjectName("chatTitleBar")
        title_bar.setStyleSheet("""
            QWidget#chatTitleBar {
                background-color: #e8ecef;
                padding: 10px;
            }
        """)
        title_layout = QHBoxLayout(title_bar)
        title_layout.setContentsMargins(10, 5, 10, 5)
        title_layout.setSpacing(4)

        logo_path = Path(__file__).parent.parent.parent / "themes" / "logo_r.png"
        if logo_path.exists():
            logo_label = QLabel()
            pixmap = QPixmap(str(logo_path))
            if not pixmap.isNull():
                scaled_pixmap = pixmap.scaled(
                    24, 24, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
                logo_label.setPixmap(scaled_pixmap)
                logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                title_layout.addWidget(logo_label)

        title = QLabel("BehaveAgent")
        title.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        title.setStyleSheet("color: #495057;")
        title_layout.addWidget(title)
        title_layout.addStretch()

        self._token_usage_label = QLabel("Context —")
        self._token_usage_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._token_usage_label.setFont(QFont("Consolas", 10))
        self._token_usage_label.setMinimumWidth(150)
        self._token_usage_label.setStyleSheet("color: #6c757d;")
        self._token_usage_label.setToolTip(
            "Main model context/input tokens for the last call, plus cumulative session token usage."
        )
        title_layout.addWidget(self._token_usage_label)

        layout.addWidget(title_bar)

        self.search_bar = QWidget()
        self.search_bar.setVisible(False)
        self.search_bar.setStyleSheet("""
            QWidget {
                background-color: #f1f3f5;
                border-bottom: 1px solid #dee2e6;
            }
        """)
        search_layout = QHBoxLayout(self.search_bar)
        search_layout.setContentsMargins(10, 4, 10, 4)
        search_layout.setSpacing(6)
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Find in conversation... (Enter = next, Shift+Enter = previous)")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setStyleSheet("""
            QLineEdit {
                border: 1px solid #ced4da;
                border-radius: 4px;
                padding: 3px 8px;
                font-size: 12px;
                background: white;
            }
            QLineEdit:focus {
                border: 1px solid #3498db;
            }
        """)
        self.search_input.installEventFilter(self)
        self.search_input.textChanged.connect(lambda _text: self._find_next_in_chat())
        search_layout.addWidget(self.search_input, stretch=1)
        search_button_style = """
            QPushButton {
                background-color: white;
                color: #495057;
                border: 1px solid #ced4da;
                border-radius: 4px;
                padding: 3px 8px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #e9ecef;
            }
        """
        search_prev_button = QPushButton("↑")
        search_prev_button.setToolTip("Previous match (Shift+Enter)")
        search_prev_button.setStyleSheet(search_button_style)
        search_prev_button.clicked.connect(self._find_prev_in_chat)
        search_layout.addWidget(search_prev_button)
        search_next_button = QPushButton("↓")
        search_next_button.setToolTip("Next match (Enter)")
        search_next_button.setStyleSheet(search_button_style)
        search_next_button.clicked.connect(self._find_next_in_chat)
        search_layout.addWidget(search_next_button)
        search_close_button = QPushButton("✕")
        search_close_button.setToolTip("Close search (Esc)")
        search_close_button.setStyleSheet(search_button_style)
        search_close_button.clicked.connect(self._hide_chat_search)
        search_layout.addWidget(search_close_button)
        layout.addWidget(self.search_bar)

        self._search_shortcut = QShortcut(QKeySequence.StandardKey.Find, self)
        self._search_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._search_shortcut.activated.connect(self._show_chat_search)
        self._search_escape_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self.search_bar)
        self._search_escape_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._search_escape_shortcut.activated.connect(self._hide_chat_search)

        self.chat_view = QWebEngineView()
        self._page_loaded = False
        self._web_channel = QWebChannel(self.chat_view.page())
        self._web_channel.registerObject("chatBridge", self._chat_bridge)
        self.chat_view.page().setWebChannel(self._web_channel)
        self.chat_view.loadFinished.connect(self._on_page_loaded)
        self.chat_view.setHtml(self._get_chat_html())
        self.chat_view.setStyleSheet("""
            QWebEngineView {
                background-color: #f8f9fa;
                border: none;
            }
        """)
        layout.addWidget(self.chat_view, stretch=1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self._progress_hide_timer = QTimer(self)
        self._progress_hide_timer.setSingleShot(True)
        self._progress_hide_timer.timeout.connect(self.hide_progress)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #ddd;
                border-radius: 3px;
                text-align: center;
                height: 20px;
            }
            QProgressBar::chunk {
                background-color: #3498db;
                border-radius: 2px;
            }
        """)
        layout.addWidget(self.progress_bar)

        input_container = QWidget()
        input_container.setStyleSheet("""
            QWidget {
                background-color: white;
                border-top: 1px solid #ddd;
                padding: 10px;
            }
        """)
        input_outer_layout = QVBoxLayout(input_container)
        input_outer_layout.setContentsMargins(10, 5, 10, 5)
        input_outer_layout.setSpacing(8)

        input_layout = QHBoxLayout()
        input_layout.setContentsMargins(0, 0, 0, 0)
        input_layout.setSpacing(10)

        self.message_input = MentionTextEdit()
        self.message_input.setPlaceholderText("What would you like to analyze in this experiment?")
        self.message_input.setFixedHeight(44)
        self.message_input.setAcceptRichText(False)
        self.message_input.setStyleSheet("""
            QTextEdit {
                border: 2px solid #ddd;
                border-radius: 20px;
                padding: 8px 15px;
                font-size: 13px;
                background: white;
            }
            QTextEdit:focus {
                border: 2px solid #3498db;
            }
        """)
        self._mention_highlighter = MentionHighlighter(self.message_input.document())
        self.message_input.enter_interceptor = self._accept_active_mention_completion
        self.message_input.send_requested.connect(self._send_message)
        self.message_input.textChanged.connect(self._handle_mention_input)
        input_layout.addWidget(self.message_input, stretch=1)

        self._mention_model = QStringListModel(self)
        self._mention_completer = QCompleter(self._mention_model, self)
        self._mention_completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._mention_completer.setCompletionMode(QCompleter.CompletionMode.UnfilteredPopupCompletion)
        self._mention_completer.setMaxVisibleItems(12)
        self._mention_completer.popup().setStyleSheet("""
            QListView {
                border: 1px solid #9cc9ff;
                border-radius: 10px;
                background: white;
                padding: 6px;
                outline: none;
            }
            QListView::item {
                padding: 8px 10px;
                border-radius: 8px;
                color: #1f2937;
            }
            QListView::item:selected {
                background: #dbeafe;
                color: #1d4ed8;
                border: 1px solid #93c5fd;
            }
            QListView::item:hover {
                background: #eff6ff;
            }
        """)
        self._mention_completer.activated.connect(self._insert_mention_completion)
        self._mention_completer.setWidget(self.message_input)

        self.save_skill_button = QPushButton("Save as Skill")
        self.save_skill_button.setToolTip("Draft a reusable skill from this conversation")
        self.save_skill_button.setFixedHeight(28)
        self.save_skill_button.setStyleSheet("""
            QPushButton {
                background-color: #f1f3f5;
                color: #495057;
                border: 1px solid #ced4da;
                border-radius: 3px;
                padding: 4px 10px;
                font-weight: 600;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #e9ecef;
            }
            QPushButton:pressed {
                background-color: #dee2e6;
            }
        """)
        self.save_skill_button.clicked.connect(self.save_skill_requested.emit)
        input_layout.addWidget(self.save_skill_button)

        self.reasoning_combo = QComboBox()
        self.reasoning_combo.addItem("Low", "low")
        self.reasoning_combo.addItem("Medium", "medium")
        self.reasoning_combo.addItem("High", "high")
        self.reasoning_combo.addItem("XHigh", "xhigh")
        self.reasoning_combo.setCurrentIndex(self.reasoning_combo.findData("high"))
        self.reasoning_combo.setFixedHeight(28)
        self.reasoning_combo.setFixedWidth(128)
        self.reasoning_combo.setStyleSheet("""
            QComboBox {
                background-color: #f1f3f5;
                color: #495057;
                border: 1px solid #ced4da;
                border-radius: 3px;
                padding: 4px 8px;
                font-weight: 600;
                font-size: 11px;
            }
            QComboBox:disabled {
                color: #9ca3af;
                background-color: #f8f9fa;
            }
            QComboBox::drop-down {
                border: none;
                width: 18px;
            }
        """)
        input_layout.addWidget(self.reasoning_combo)

        self.send_button = QPushButton("Send")
        self.send_button.setFixedHeight(28)
        self.send_button.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                border-radius: 3px;
                padding: 4px 12px;
                font-weight: bold;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:pressed {
                background-color: #21618c;
            }
        """)
        self.send_button.clicked.connect(self._send_message)
        input_layout.addWidget(self.send_button)

        input_outer_layout.addLayout(input_layout)
        layout.addWidget(input_container)

    def eventFilter(self, obj, event):
        if (
            obj is getattr(self, "search_input", None)
            and event.type() == QEvent.Type.KeyPress
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        ):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self._find_prev_in_chat()
            else:
                self._find_next_in_chat()
            return True
        return super().eventFilter(obj, event)

    def _show_chat_search(self):
        self.search_bar.setVisible(True)
        self.search_input.setFocus()
        self.search_input.selectAll()

    def _hide_chat_search(self):
        self.search_bar.setVisible(False)
        self.chat_view.findText("")
        self.message_input.setFocus()

    def _find_next_in_chat(self):
        text = self.search_input.text()
        self.chat_view.findText(text)

    def _find_prev_in_chat(self):
        text = self.search_input.text()
        if not text:
            self.chat_view.findText("")
            return
        self.chat_view.findText(text, QWebEnginePage.FindFlag.FindBackward)

    def _send_message(self):
        """Send user message"""
        message = self.message_input.toPlainText().strip()
        if self._send_programmatic_message(message):
            self.message_input.clear()
            self.message_input.setFocus()

    def _send_programmatic_message(self, message: str) -> bool:
        """Check the request before echoing it or clearing the user's draft."""
        message = str(message or "").strip()
        if not message or (self.before_send is not None and not self.before_send()):
            return False
        message_id = f"user_{datetime.now().timestamp()}_{id(message)}"
        self.add_message("user", message, message_id=message_id)
        self.message_sent.emit(message)
        return True

    def send_programmatic_message(self, message: str):
        self._send_programmatic_message(message)

    def _on_tracking_model_choice_requested(self, message: str):
        message = str(message or "").strip()
        if message:
            self._send_programmatic_message(message)
            return
        self.message_input.setPlaceholderText(
            "Type another model ID, reuse instruction, or training preference..."
        )
        self.message_input.setFocus()

    def _on_tracking_model_preview_requested(self, preview_path: str):
        preview_path = str(preview_path or "").strip()
        if preview_path:
            self.tracking_model_preview_requested.emit(preview_path)

    def set_video_mentions(self, video_names: list[str]):
        """Update the list of experiment paths available for @-mention autocomplete."""
        deduped = []
        seen = set()
        for name in video_names or []:
            if not isinstance(name, str) or not name.strip():
                continue
            cleaned = name.strip()
            lower = cleaned.lower()
            if lower in seen:
                continue
            seen.add(lower)
            deduped.append(cleaned)
        self._mention_videos = sorted(deduped, key=str.lower)
        self._mention_model.setStringList(self._mention_videos)

    def _current_mention_bounds(self):
        text = self.message_input.toPlainText()
        cursor = self.message_input.textCursor().position()
        prefix_text = text[:cursor]
        at_idx = prefix_text.rfind("@")
        if at_idx < 0:
            return None
        if at_idx > 0 and not prefix_text[at_idx - 1].isspace():
            return None
        mention_text = prefix_text[at_idx + 1 :]
        if mention_text.startswith('"'):
            quoted_text = mention_text[1:]
            if '"' in quoted_text:
                return None
            return at_idx, cursor, quoted_text
        if any(ch.isspace() for ch in mention_text):
            return None
        return at_idx, cursor, mention_text

    def _handle_mention_input(self):
        bounds = self._current_mention_bounds()
        popup = self._mention_completer.popup()
        if not bounds or not self._mention_videos:
            popup.hide()
            return
        _at_idx, _cursor, mention_text = bounds
        if mention_text:
            filtered = [f"@{name}" for name in self._mention_videos if mention_text.lower() in name.lower()]
        else:
            filtered = [f"@{name}" for name in self._mention_videos]
        if not filtered:
            popup.hide()
            return
        self._mention_model.setStringList(filtered)
        popup.setCurrentIndex(self._mention_completer.completionModel().index(0, 0))
        rect = self.message_input.cursorRect()
        rect.setWidth(max(300, rect.width()))
        self._mention_completer.complete(rect)

    def _accept_active_mention_completion(self) -> bool:
        popup = self._mention_completer.popup()
        if not popup.isVisible():
            return False
        if not self._current_mention_bounds():
            popup.hide()
            return False
        index = popup.currentIndex()
        if not index.isValid():
            index = self._mention_completer.completionModel().index(0, 0)
        if not index.isValid():
            popup.hide()
            return False
        completion = index.data()
        if not completion:
            popup.hide()
            return False
        self._insert_mention_completion(str(completion))
        return True

    def _insert_mention_completion(self, completion: str):
        bounds = self._current_mention_bounds()
        if not bounds:
            return
        at_idx, cursor, _mention_text = bounds
        text = self.message_input.toPlainText()
        raw_completion = completion[1:] if completion.startswith("@") else completion
        if any(ch.isspace() for ch in raw_completion) and '"' not in raw_completion:
            insertion = f'@"{raw_completion}"'
        else:
            insertion = f"@{raw_completion}"
        new_text = f"{text[:at_idx]}{insertion} {text[cursor:]}"
        self.message_input.setPlainText(new_text)
        text_cursor = self.message_input.textCursor()
        text_cursor.setPosition(at_idx + len(insertion) + 1)
        self.message_input.setTextCursor(text_cursor)
        self._mention_completer.popup().hide()

    def add_message(self, role: str, content: str, message_id: str | None = None):
        """Add message to chat"""
        if message_id and message_id in self.displayed_message_ids:
            return

        if message_id:
            self.displayed_message_ids.add(message_id)

        if role == "user":
            content_escaped = html.escape(str(content))
            icon_html = (
                f'<img src="{self._human_icon_data}" class="message-icon" alt="User">'
                if self._human_icon_data
                else ""
            )
            html_content = f"""
            <div class="message message-user">
                {icon_html}
                <div class="message-bubble">
                    <div class="message-content">{content_escaped}</div>
                </div>
            </div>
            """
        elif role == "assistant":
            content_text = str(content)
            paradigm_payload, content_text = split_ui_card(content_text, PARADIGM_CARD_PREFIX)
            content_html = self._inline_local_images(self._markdown_to_html(content_text))
            if paradigm_payload:
                content_html += self._paradigm_card_html(paradigm_payload)
            icon_html = (
                f'<img src="{self._agent_icon_data}" class="message-icon" alt="BehaveAgent">'
                if self._agent_icon_data
                else ""
            )
            html_content = f"""
            <div class="message message-assistant">
                {icon_html}
                <div class="message-bubble">
                    <div class="message-header">BehaveAgent</div>
                    <div class="message-content">{content_html}</div>
                </div>
            </div>
            """
        else:
            content_escaped = html.escape(str(content))
            html_content = f"""
            <div class="message message-{role}">
                <div class="message-bubble">
                    <div class="message-content">{content_escaped}</div>
                </div>
            </div>
            """

        self._append_html(html_content)
        self._scroll_to_bottom(force=(role == "user"))

    def append_streaming_assistant_token(self, token: str):
        """Append a streamed assistant token to the current live bubble."""
        if not isinstance(token, str) or not token:
            return
        self._ensure_streaming_assistant_message()
        self._streaming_pending += token
        if not self._streaming_flush_timer.isActive():
            self._streaming_flush_timer.start()

    def _ensure_streaming_assistant_message(self):
        if self._streaming_message_id:
            return
        self._streaming_message_id = (
            f"assistant_stream_{datetime.now().timestamp()}_{self._tool_execution_counter}"
        )
        self._streaming_buffer = ""
        self._streaming_pending = ""
        icon_html = (
            f'<img src="{self._agent_icon_data}" class="message-icon" alt="BehaveAgent">'
            if self._agent_icon_data
            else ""
        )
        html_content = f"""
        <div class="message message-assistant streaming" id="{self._streaming_message_id}">
            {icon_html}
            <div class="message-bubble">
                <div class="message-header">BehaveAgent</div>
                <div class="message-content"><span class="streaming-cursor"></span></div>
            </div>
        </div>
        """
        self._append_html(html_content)
        self._scroll_to_bottom()

    def _flush_streaming_assistant_tokens(self):
        if not self._streaming_message_id:
            self._streaming_flush_timer.stop()
            return
        if not self._streaming_pending:
            self._streaming_flush_timer.stop()
            return
        self._streaming_buffer += self._streaming_pending
        self._streaming_pending = ""
        content_html = self._markdown_to_html(self._streaming_buffer)
        script = f"""
        (function() {{
            var root = document.getElementById({json.dumps(self._streaming_message_id)});
            if (!root) return;
            var content = root.querySelector('.message-content');
            if (content) content.innerHTML = {json.dumps(content_html)} + '<span class="streaming-cursor"></span>';
        }})();
        """
        self._run_chat_script(script, lambda _res: self._scroll_to_bottom())

    def finalize_streaming_assistant_message(self, content: str = "", message_id: str | None = None) -> bool:
        """Finalize the live assistant bubble. Returns True if a bubble was finalized."""
        if not self._streaming_message_id:
            return False
        self._flush_streaming_assistant_tokens()
        final_text = str(content) if content else self._streaming_buffer
        paradigm_payload, final_text = split_ui_card(final_text, PARADIGM_CARD_PREFIX)
        final_html = self._inline_local_images(self._markdown_to_html(final_text))
        if paradigm_payload:
            final_html += self._paradigm_card_html(paradigm_payload)
        stream_id = self._streaming_message_id
        script = f"""
        (function() {{
            var root = document.getElementById({json.dumps(stream_id)});
            if (!root) return;
            root.classList.remove('streaming');
            var content = root.querySelector('.message-content');
            if (content) content.innerHTML = {json.dumps(final_html)};
            var cursor = root.querySelector('.streaming-cursor');
            if (cursor) cursor.remove();
        }})();
        """
        self._run_chat_script(script)
        if message_id:
            self.displayed_message_ids.add(message_id)
        self._streaming_message_id = None
        self._streaming_buffer = ""
        self._streaming_pending = ""
        self._streaming_flush_timer.stop()
        return True

    def discard_streaming_assistant_message(self):
        """Remove an unfinished stream bubble, used when a turn becomes tool-only."""
        if not self._streaming_message_id:
            return
        stream_id = self._streaming_message_id
        script = f"""
        (function() {{
            var root = document.getElementById({json.dumps(stream_id)});
            if (root) root.remove();
        }})();
        """
        self._run_chat_script(script)
        self._streaming_message_id = None
        self._streaming_buffer = ""
        self._streaming_pending = ""
        self._streaming_flush_timer.stop()

    def _next_tool_status_id(self, tool_name: str) -> str:
        self._tool_execution_counter += 1
        return f"tool_{tool_name}_{self._tool_execution_counter}"

    def _resolve_tool_status_id(
        self,
        tool_name: str,
        status: str,
        execution_id: str | None = None,
    ) -> str:
        """Resolve one execution to one card, including during history replay."""
        execution_key = str(execution_id or "").strip()
        tool_id = None
        if execution_key:
            tool_id = self._tool_call_status_ids.get(execution_key)
            if not tool_id and status == "running":
                # Live runtime status arrives just before its AIMessage. Bind the
                # durable call id to that already-created anonymous card once.
                # Do not use the latest running card here: one AI message may
                # contain multiple calls to the same tool.
                tool_id = self._anonymous_running_tool_ids.pop(tool_name, None)
            if not tool_id:
                tool_id = self._next_tool_status_id(tool_name)
            self._tool_call_status_ids[execution_key] = tool_id
        else:
            running_ids = self._running_tool_ids.get(tool_name) or []
            tool_id = running_ids[-1] if running_ids else None
            if not tool_id and status != "running":
                # Status and ToolMessage events both announce live completion.
                # Reuse the latest anonymous card only for those legacy events;
                # durable/replayed executions always carry an execution id.
                # A card already in a terminal state is a finished transcript
                # entry (e.g. a Skills/Review announcement) and must not be
                # overwritten by the next same-named event.
                for existing_id in reversed(list(self.current_tool_status.keys())):
                    existing = self.current_tool_status.get(existing_id, {})
                    if existing.get("name") == tool_name and existing.get("status") not in (
                        "completed",
                        "error",
                        "cancelled",
                        "blocked",
                        "interrupted",
                    ):
                        tool_id = existing_id
                        break
            if not tool_id:
                tool_id = self._next_tool_status_id(tool_name)
                if status == "running":
                    self._anonymous_running_tool_ids[tool_name] = tool_id

        if status == "running":
            running_ids = self._running_tool_ids.setdefault(tool_name, [])
            if tool_id not in running_ids:
                running_ids.append(tool_id)
        elif status in ("completed", "error", "cancelled", "blocked", "interrupted"):
            running_ids = self._running_tool_ids.get(tool_name)
            if running_ids and tool_id in running_ids:
                running_ids.remove(tool_id)
                if not running_ids:
                    self._running_tool_ids.pop(tool_name, None)
            if self._anonymous_running_tool_ids.get(tool_name) == tool_id:
                self._anonymous_running_tool_ids.pop(tool_name, None)
        return tool_id

    def add_tool_status(
        self,
        tool_name: str,
        status: str,
        details: str = "",
        artifacts=None,
        model_decision_payload=None,
        paradigm_card_payload=None,
        repl_result_payload=None,
        execution_id: str | None = None,
        terminal: bool = False,
    ):
        """Add or update tool status - creates a new status box for each execution"""
        tool_name = str(tool_name) if tool_name is not None else "Unknown Tool"
        status = str(status) if status is not None else "running"
        details = str(details) if details is not None else ""
        pointing_details_payload = None
        if tool_name == "pointing_tool":
            pointing_details_payload = self._parse_pointing_tool_details(details)
            details = self._strip_pointing_tool_details(details)
        tool_id = self._resolve_tool_status_id(
            tool_name,
            status,
            execution_id=execution_id,
        )

        original_details = details
        payload = tool_status_payload(details)
        if repl_result_payload is None:
            repl_result_payload = self._parse_repl_result_memory(details)
        if repl_result_payload:
            details = self._repl_result_memory_summary(repl_result_payload)
        if (
            status == "running"
            and tool_name == "tracking_and_pose_estimation"
            and payload.get("type") == "tracking_progress"
        ):
            details = json.dumps(self._merge_tracking_progress(payload, tool_id), sort_keys=True)
        elif status != "running" and tool_name == "tracking_and_pose_estimation":
            self._tracking_progress_state.pop(tool_id, None)
        if tool_name == "visual_inspect_tool" and payload.get("type") == "visual_inspect_status":
            artifacts = payload.get("image_paths") or artifacts
            count = int(payload.get("images_analyzed") or len(artifacts or []) or 0)
            stage = str(payload.get("stage") or "")
            details = (
                f"{count} frame/image{'s' if count != 1 else ''} sent to VLM"
                if stage == "frames_ready"
                else details
            )

        normalized_artifacts = [artifacts] if isinstance(artifacts, str) else list(artifacts or [])
        if not normalized_artifacts:
            normalized_artifacts = list((self.current_tool_status.get(tool_id) or {}).get("artifacts") or [])
        if not details or details == "Preparing to execute...":
            previous_details = str((self.current_tool_status.get(tool_id) or {}).get("details") or "")
            if previous_details:
                details = previous_details

        self.current_tool_status[tool_id] = {
            "name": tool_name,
            "status": status,
            "details": details,
            "artifacts": normalized_artifacts,
            "pointing_details": pointing_details_payload,
            "execution_id": str(execution_id or ""),
        }

        if details != original_details:
            payload = tool_status_payload(details)
        html_content = self._tool_card_html(
            tool_id,
            self.current_tool_status[tool_id],
            progress=payload,
            terminal=terminal,
            model_decision_payload=model_decision_payload,
            paradigm_card_payload=paradigm_card_payload,
            repl_result_payload=repl_result_payload,
        )
        html_json = json.dumps(html_content)
        incremental_tracking_update = (
            status == "running"
            and tool_name == "tracking_and_pose_estimation"
            and payload.get("type") == "tracking_progress"
        )
        script = f"""
        (function() {{
            var messagesDiv = document.getElementById('messages');
            if (!messagesDiv) {{
                return false;
            }}
            var htmlContent = {html_json};
            var toolId = {json.dumps(tool_id)};
            var incrementalTrackingUpdate = {json.dumps(incremental_tracking_update)};
            var existing = document.getElementById(toolId);

            function syncBlock(oldCard, newCard, selector) {{
                var oldEl = oldCard.querySelector(selector);
                var newEl = newCard.querySelector(selector);
                if (oldEl && newEl) {{
                    oldEl.className = newEl.className;
                    oldEl.innerHTML = newEl.innerHTML;
                }} else if (oldEl && !newEl) {{
                    oldEl.remove();
                }} else if (!oldEl && newEl) {{
                    oldCard.appendChild(newEl);
                }}
            }}

            if (existing) {{
                if (incrementalTrackingUpdate) {{
                    var template = document.createElement('template');
                    template.innerHTML = htmlContent.trim();
                    var next = template.content.firstElementChild;
                    var oldCard = existing.querySelector('.tool-card');
                    var newCard = next ? next.querySelector('.tool-card') : null;
                    if (oldCard && newCard) {{
                        oldCard.className = newCard.className;
                        syncBlock(oldCard, newCard, '.tool-header');
                        syncBlock(oldCard, newCard, '.running-mouse-track');
                        syncBlock(oldCard, newCard, '.tracking-progress-card');
                        syncBlock(oldCard, newCard, '.tool-break-card');
                        syncBlock(oldCard, newCard, '.analysis-running-card');
                        syncBlock(oldCard, newCard, '.tool-details');
                        return false;
                    }}
                }}
                existing.outerHTML = htmlContent;
                return false;
            }} else {{
                messagesDiv.insertAdjacentHTML('beforeend', htmlContent);
                return true;
            }}
        }})();
        """
        self._run_chat_script(
            script,
            lambda inserted: self._scroll_to_bottom() if inserted else None,
        )

    def add_tool_result(
        self,
        tool_name: str,
        content: str,
        message_id: str | None = None,
        artifacts=None,
        status: str = "completed",
        execution_id: str | None = None,
    ):
        """Add tool result to chat"""
        if message_id and message_id in self.displayed_message_ids:
            return

        if message_id:
            self.displayed_message_ids.add(message_id)

        decision_payload, visible = split_ui_card(content, TRACKING_MODEL_DECISION_PREFIX)
        paradigm_payload, clean_content = split_ui_card(visible, PARADIGM_CARD_PREFIX)
        repl_result_payload = self._parse_repl_result_memory(content)
        details = (
            self._repl_result_memory_summary(repl_result_payload) if repl_result_payload else clean_content
        )
        status_details = (
            details
            if tool_name == "pointing_tool"
            else details[:100] + "..."
            if len(details) > 100
            else details
        )
        self.add_tool_status(
            tool_name,
            status,
            status_details,
            artifacts=artifacts,
            model_decision_payload=decision_payload,
            paradigm_card_payload=paradigm_payload,
            repl_result_payload=repl_result_payload,
            execution_id=execution_id,
        )

    def update_progress(self, value: int, maximum: int = 100, label: str = ""):
        """Update progress bar"""
        self._progress_hide_timer.stop()
        if not self.progress_bar.isVisible():
            self.progress_bar.setVisible(True)

        self.progress_bar.setMaximum(maximum)
        self.progress_bar.setValue(value)

        if label:
            self.progress_bar.setFormat(f"{label} - %p%")
        else:
            self.progress_bar.setFormat("%p%")

        if value >= maximum:
            self._progress_hide_timer.start(1000)

    def hide_progress(self):
        """Hide progress bar"""
        self._progress_hide_timer.stop()
        self.progress_bar.setVisible(False)

    def finalize_running_tools(self, status: str = "completed", details: str = "Run ended."):
        """Move any still-running tool cards into a terminal state."""
        pending = [
            (tool_name, tool_id)
            for tool_name, tool_ids in self._running_tool_ids.items()
            for tool_id in list(tool_ids)
        ]
        for tool_name, tool_id in pending:
            execution_id = (
                str((self.current_tool_status.get(tool_id) or {}).get("execution_id") or "") or None
            )
            self.add_tool_status(
                tool_name,
                status,
                details,
                execution_id=execution_id,
                terminal=True,
            )

    def _on_stop_tool_requested(self, tool_id: str, tool_name: str):
        self.stop_tool_requested.emit(str(tool_id), str(tool_name))

    def _on_skip_tracking_video_requested(self, video_name: str):
        self.skip_tracking_video_requested.emit(str(video_name))

    def _on_artifact_clicked(self, artifact_path: str):
        artifact_path = str(artifact_path or "").strip()
        if artifact_path:
            self.artifact_clicked.emit(artifact_path)

    def _on_copy_text_requested(self, text: str):
        # navigator.clipboard is unreliable in QWebEngine; copy on the Qt side.
        app = QApplication.instance()
        if app is not None and text:
            app.clipboard().setText(str(text))

    def _run_chat_script(self, script: str, callback=None):
        """Queue rendered updates until WebEngine is ready, without replaying state changes."""
        if not self._page_loaded:
            self._pending_scripts.append((script, callback))
        elif callback is None:
            self.chat_view.page().runJavaScript(script)
        else:
            self.chat_view.page().runJavaScript(script, callback)

    def _on_page_loaded(self, success: bool):
        self._page_loaded = success
        if not success:
            return
        self._run_chat_script("initChatScrollbar(); initCopyButtons();")
        pending, self._pending_scripts = self._pending_scripts, []
        for script, callback in pending:
            self._run_chat_script(script, callback)
        if pending:
            self._scroll_to_bottom(force=True)

    def _append_html(self, html_content: str):
        html_json = json.dumps(html_content)
        script = f"""
        (function() {{
            var messagesDiv = document.getElementById('messages');
            if (messagesDiv) {{
                messagesDiv.insertAdjacentHTML('beforeend', {html_json});
                updateChatScrollbar();
            }}
        }})();
        """
        self._run_chat_script(script)

    @staticmethod
    def _fmt_tokens_compact(n) -> str:
        if n is None:
            return "—"
        try:
            n = int(n)
        except (TypeError, ValueError):
            return "—"
        if n >= 1_000_000:
            return f"{n / 1_000_000:.1f}M"
        if n >= 1000:
            return f"{n / 1000:.1f}k"
        return str(n)

    def _fmt_chars_compact(self, n) -> str:
        if n is None:
            return "—"
        try:
            n = int(n)
        except (TypeError, ValueError):
            return "—"
        if n >= 1_000_000:
            return f"{n / 1_000_000:.1f}M chars"
        if n >= 1000:
            return f"{n / 1000:.1f}k chars"
        return f"{n} chars"

    def update_token_usage_display(
        self, token_usage: dict | None, context_window_diagnostics: dict | None = None
    ):
        """Show token usage and compact context diagnostics in the title bar."""
        if not token_usage or not isinstance(token_usage, dict):
            self._token_usage_label.setText("Context —")
            tip = [
                "Main model context/input token usage will appear after the next model call that returns usage metadata."
            ]
            if isinstance(context_window_diagnostics, dict):
                sent = context_window_diagnostics.get("sent_to_llm") or {}
                raw = context_window_diagnostics.get("raw") or {}
                tip.extend(
                    [
                        "",
                        "Context window diagnostics:",
                        f"Raw message context: {self._fmt_chars_compact(raw.get('total_chars'))}",
                        f"Sent after compaction: {self._fmt_chars_compact(sent.get('total_chars'))}",
                    ]
                )
            self._token_usage_label.setToolTip("\n".join(tip))
            return
        last = token_usage.get("last") or {}
        cum = token_usage.get("cumulative") or {}
        lin, lout, ltot = last.get("in"), last.get("out"), last.get("total")
        ctx_compact = self._fmt_tokens_compact(lin) if lin is not None else "—"
        out_compact = self._fmt_tokens_compact(lout) if lout is not None else "—"
        if lin is None and lout is None and ltot is not None:
            out_compact = self._fmt_tokens_compact(ltot)
        cin, cout = cum.get("in"), cum.get("out")
        ctot = cum.get("total")
        n_calls = cum.get("n", 0)
        if cin is not None or cout is not None:
            sess = self._fmt_tokens_compact((cin or 0) + (cout or 0))
        elif ctot:
            sess = self._fmt_tokens_compact(ctot)
        else:
            sess = "—"
        self._token_usage_label.setText(f"Ctx {ctx_compact}  |  Out {out_compact}  |  Session {sess}")

        tip = [
            "Main BehaveAgent reasoning model token usage.",
            "",
            "Ctx is the input/context tokens sent to the main model on the last call.",
            "Session is cumulative usage across counted model calls in this chat.",
            "",
        ]
        if lin is not None:
            tip.append(f"Last call context/input: {lin:,}")
        if lout is not None:
            tip.append(f"Last call output: {lout:,}")
        if ltot is not None and (lin is None or lout is None):
            tip.append(f"Last call — total: {ltot:,}")
        tip.append("")
        if cin is not None:
            tip.append(f"Cumulative — input: {cin:,}")
        if cout is not None:
            tip.append(f"Cumulative — output: {cout:,}")
        if ctot is not None:
            tip.append(f"Cumulative — sum of per-call totals: {ctot:,}")
        if n_calls:
            tip.append(f"Counted LLM calls: {n_calls}")
        if isinstance(context_window_diagnostics, dict):
            sent = context_window_diagnostics.get("sent_to_llm") or {}
            raw = context_window_diagnostics.get("raw") or {}
            tip.extend(
                [
                    "",
                    "Context window diagnostics:",
                    f"Raw message context: {self._fmt_chars_compact(raw.get('total_chars'))}",
                    f"Sent after compaction: {self._fmt_chars_compact(sent.get('total_chars'))}",
                ]
            )
            by_type = sent.get("chars_by_type") or {}
            if by_type:
                rendered = ", ".join(
                    f"{key}={self._fmt_chars_compact(value)}"
                    for key, value in sorted(
                        by_type.items(), key=lambda item: int(item[1] or 0), reverse=True
                    )
                )
                tip.append(f"Sent by type: {rendered}")
            largest = sent.get("largest_messages") or []
            if largest:
                tip.append("Largest sent messages:")
                for item in largest[:5]:
                    label = item.get("name") or item.get("type") or "message"
                    tip.append(
                        f"- #{item.get('index')}: {label}, {self._fmt_chars_compact(item.get('chars'))}"
                    )
        self._token_usage_label.setToolTip("\n".join(tip))

    def load_messages(self, messages):
        """Load the newest requested durable transcript into the chat view."""
        self._pending_scripts.clear()
        self.current_tool_status.clear()
        self._running_tool_ids.clear()
        self._anonymous_running_tool_ids.clear()
        self._tool_call_status_ids.clear()
        self._tracking_progress_state.clear()
        self._tool_execution_counter = 0
        self._streaming_message_id = None
        self._streaming_buffer = ""
        self._streaming_pending = ""
        self._streaming_flush_timer.stop()

        script = """
        (function() {
            var messagesDiv = document.getElementById('messages');
            if (messagesDiv) {
                messagesDiv.innerHTML = '';
            }
        })();
        """
        self._run_chat_script(script)
        self.displayed_message_ids.clear()

        # runJavaScript processes commands in order. Queue the clear before
        # replay so live events cannot overtake an older transcript.
        self._load_messages_impl(list(messages or []))

    def _load_messages_impl(self, messages):
        """Replay durable messages using the same tool-card lifecycle as live runs."""
        pending_calls: dict[str, str] = {}
        for message_index, msg in enumerate(messages):
            if hasattr(msg, "type"):
                msg_id = f"{msg.type}_{id(msg)}"
                if msg.type == "human":
                    content = getattr(msg, "content", "")
                    self.add_message("user", content, message_id=msg_id)
                elif msg.type == "ai":
                    content = getattr(msg, "content", "")
                    tool_calls = getattr(msg, "tool_calls", None) or []
                    if isinstance(content, str) and content.strip():
                        self.add_message("assistant", content, message_id=msg_id)
                    elif isinstance(content, list):
                        text_parts = []
                        for item in content:
                            if isinstance(item, str) and item.strip():
                                text_parts.append(item)
                            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                                text_parts.append(item["text"])
                        if text_parts:
                            self.add_message(
                                "assistant",
                                " ".join(text_parts),
                                message_id=msg_id,
                            )
                    for call_index, tool_call in enumerate(tool_calls):
                        if isinstance(tool_call, dict):
                            tool_name = str(tool_call.get("name") or "unknown_tool")
                            call_id = str(
                                tool_call.get("id")
                                or tool_call.get("tool_call_id")
                                or f"history-{message_index}-{call_index}"
                            )
                        else:
                            tool_name = str(getattr(tool_call, "name", None) or "unknown_tool")
                            call_id = str(
                                getattr(tool_call, "id", None)
                                or getattr(tool_call, "tool_call_id", None)
                                or f"history-{message_index}-{call_index}"
                            )
                        pending_calls[call_id] = tool_name
                        self.add_tool_status(
                            tool_name,
                            "running",
                            "Preparing to execute...",
                            execution_id=call_id,
                        )
                elif msg.type == "tool":
                    content = str(getattr(msg, "content", ""))
                    tool_name = str(getattr(msg, "name", None) or "Tool")
                    call_id = str(getattr(msg, "tool_call_id", None) or f"orphan-history-{message_index}")
                    artifacts = getattr(msg, "artifact", None) or []
                    if isinstance(artifacts, str):
                        artifacts = [artifacts]
                    display_artifacts = result_artifacts_for_display(tool_name, artifacts)
                    saved_status = str(getattr(msg, "status", "") or "").lower()
                    status = "error" if saved_status == "error" else "completed"
                    self.add_tool_result(
                        tool_name,
                        content,
                        message_id=msg_id,
                        artifacts=display_artifacts,
                        status=status,
                        execution_id=call_id,
                    )
                    pending_calls.pop(call_id, None)

        for call_id, tool_name in pending_calls.items():
            self.add_tool_status(
                tool_name,
                "interrupted",
                "No saved tool result; the run was interrupted or stopped.",
                execution_id=call_id,
            )

    def _scroll_to_bottom(self, force: bool = False):
        """Scroll chat to bottom unless the user scrolled away (force overrides)."""
        if not self._page_loaded:
            return

        script = f"(function() {{ scrollMessagesToBottom({json.dumps(bool(force))}); }})();"
        QTimer.singleShot(50, lambda: self.chat_view.page().runJavaScript(script))
