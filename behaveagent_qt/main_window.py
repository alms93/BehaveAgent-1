"""
Main window for BehaveAgent Qt application
"""

import faulthandler
import json
import os
import threading
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QFileSystemWatcher, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QIcon,
    QKeySequence,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QDialog,
    QDockWidget,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStatusBar,
    QToolButton,
    QWidget,
)
from PyQt6.QtWidgets import QFileDialog as QFileDialog

from behaveagent_qt.artifact_presentation import result_artifacts_for_display
from behaveagent_qt.media import MediaMixin
from behaveagent_qt.media import (
    compute_video_status_badges as compute_video_status_badges,
)
from behaveagent_qt.review_editor import ReviewKind, edit_review
from behaveagent_qt.reviews import ReviewWorkflowMixin
from behaveagent_qt.sessions import SessionMixin
from behaveagent_qt.utils.settings import Settings
from behaveagent_qt.widgets.anchor_review_dialog import AnchorReviewDialog
from behaveagent_qt.widgets.discovery_dialog import DiscoveryConfigDialog
from behaveagent_qt.widgets.experiment_dialog import ExperimentDialog
from behaveagent_qt.widgets.modern_chat_panel import ModernChatPanel as ChatPanel
from behaveagent_qt.widgets.plot_widget import PlotWidget
from behaveagent_qt.widgets.report_panel import ReportPanel
from behaveagent_qt.widgets.settings_dialog import ApiKeyDialog, SettingsDialog
from behaveagent_qt.widgets.skills_dialog import SkillsDialog
from behaveagent_qt.widgets.trained_models_dialog import TrainedModelsDialog
from behaveagent_qt.widgets.video_gallery import VideoGallery
from behaveagent_qt.workers.graph_worker import GraphWorker
from core import state_store
from core.agent_runtime import discovery_config_from_settings, user_facing_runtime_error
from core.discovery import load_discovery_run_state
from core.experiment_data import (
    prompt_with_experiment_mentions,
    resolve_experiment_mentions,
)
from core.experiments import ExperimentManager
from core.llm import missing_model_api_key
from core.message_utils import clean_incomplete_tool_sequences, tool_status_payload
from core.runtime_settings import apply_runtime_settings
from core.session_runtime import (
    ConversationTurn,
    SessionRuntime,
)
from core.skill_library import save_skill
from core.state_utils import (
    compact_analysis_data_inplace,
    deep_merge_inplace,
    get_pending_action,
)
from core.tracking_schema import tracking_result_is_incomplete
from graph import draft_skill_from_conversation


class MainWindow(QMainWindow, ReviewWorkflowMixin, MediaMixin, SessionMixin):
    """Main application window"""

    # Default so late worker signals are accepted unless a switch turns this off.
    _accept_worker_signals = True

    video_selected = pyqtSignal(str)
    codex_preflight_finished = pyqtSignal(bool, str, str)
    data_import_progress = pyqtSignal(int, int, str)
    data_import_finished = pyqtSignal(object, object)

    def __init__(self, settings: Settings):
        super().__init__()
        self.settings = settings
        self.current_video_path = None
        self.current_experiment_id = None
        self.video_player = None
        self._latest_tracking_overlays = None
        self._latest_segmentation_overlays = None
        self._handling_anchor_review = False
        self._handling_pointing_review = False
        self._active_review_queue = None
        self._active_review_lease = None
        self._active_review_source_request = None
        self._active_review_experiment_id = None
        # Gate for late worker signals: queued events from a run that belonged to
        # a previous experiment must not merge into / autosave over the experiment
        # the user switched to. Set True when a run starts, False on switch.
        self._accept_worker_signals = True
        self._active_conversation_turn: ConversationTurn | None = None
        self._seen_stream_message_keys = set()
        self._seen_tool_status_keys = set()
        self._last_announced_skill_key = None
        self._last_announced_skill_candidate_key = None
        self._close_after_worker_stops = False
        self._switch_after_worker_stops = False
        self._pending_switch_experiment_id = None
        self._pending_user_messages = []
        self._modal_config_dialog_open = False
        self._video_gallery_watcher = QFileSystemWatcher(self)
        self._video_gallery_watcher.directoryChanged.connect(self._schedule_video_gallery_refresh)
        self._video_gallery_refresh_timer = QTimer(self)
        self._video_gallery_refresh_timer.setSingleShot(True)
        self._video_gallery_refresh_timer.timeout.connect(self._refresh_video_gallery_if_changed)
        self._last_gallery_snapshot = None
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(1500)
        self._autosave_timer.timeout.connect(self._flush_pending_autosave)
        self._pending_autosave_reason = None
        self._data_import_progress_dialog = None
        self.data_import_progress.connect(self._on_data_import_progress)
        self.data_import_finished.connect(self._on_data_import_finished)
        self._start_freeze_watchdog()

        self.experiment_manager = ExperimentManager(self._sessions_dir())

        if not self._select_experiment():
            # User cancelled, schedule window close after initialization
            QTimer.singleShot(0, self.close)
            return

        current_model = self.settings.get_model_option()
        initial_analysis_data = apply_runtime_settings(
            self._build_experiment_analysis_context(),
            self.settings,
            model=current_model,
        )
        initial_state = {
            "messages": [],
            "analysis_data": initial_analysis_data,
        }
        self.session = SessionRuntime(
            self.experiment_manager,
            state=initial_state,
            experiment_id=self.current_experiment_id,
            autosave_filename=str(
                self.settings.get(
                    "session/autosave_filename",
                    "autosave.json",
                )
            ),
            state_factory=self._new_session_state,
        )
        self.final_state = self.session.state

        self._init_ui()
        self._create_menu_bar()
        self._create_status_bar()
        self._restore_window_state()
        self._codex_preflight_running = False
        self._codex_preflight_pending = False
        self._resolved_codex_model = ""
        self.codex_preflight_finished.connect(self._on_codex_preflight_finished)
        if self.settings.get("agent/runtime", "direct_api") == "codex_subscription":
            QTimer.singleShot(0, self._start_codex_preflight)

        # Delay autoload to ensure QWebEngineView has finished loading
        QTimer.singleShot(200, self._maybe_autoload_session)
        QTimer.singleShot(400, self._refresh_review_indicator)

        self.graph_worker = GraphWorker()
        self.graph_worker.status_update.connect(self._on_status_update)
        self.graph_worker.progress_update.connect(self._on_progress_update)
        self.graph_worker.tool_status.connect(self._on_tool_status)
        self.graph_worker.ai_token_received.connect(self._on_ai_token_received)
        self.graph_worker.message_received.connect(self._on_message_received)
        self.graph_worker.analysis_data_updated.connect(self._on_analysis_data_updated)
        self.graph_worker.review_requested.connect(self._on_review_requested)
        self.graph_worker.error_occurred.connect(self._on_error_occurred)
        self.graph_worker.run_finished.connect(self._on_analysis_finished)

        self.plot_docks = {}
        self._setup_keyboard_shortcuts()

    def _select_experiment(self) -> bool:
        """Show experiment dialog and get experiment selection. Returns False if cancelled."""
        dialog = ExperimentDialog(self._sessions_dir(), parent=self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.current_experiment_id = dialog.get_selected_experiment_id()
            if self.current_experiment_id:
                self._activate_experiment_workspace()
                self.experiment_manager.update_last_accessed(self.current_experiment_id)
                self._update_window_title()
                return True
        return False

    @staticmethod
    def _experiment_window_title(experiment_name: str | None) -> str:
        name = str(experiment_name or "").strip()
        return f"BehaveAgent: {name}" if name else "BehaveAgent"

    def _update_window_title(self):
        exp_name = ""
        if self.current_experiment_id:
            metadata = self.experiment_manager.get_experiment_metadata(self.current_experiment_id)
            exp_name = str(metadata.get("name") or self.current_experiment_id)
        self.setWindowTitle(self._experiment_window_title(exp_name))

    def _activate_experiment_workspace(self):
        """Ensure the experiment folder exists without changing process cwd."""
        if not self.current_experiment_id:
            return
        self.experiment_manager.ensure_experiment_structure(self.current_experiment_id)

    FREEZE_WATCHDOG_TIMEOUT_S = 20
    FREEZE_WATCHDOG_REARM_MS = 5000

    def _start_freeze_watchdog(self):
        """Dump every thread's stack when the GUI event loop stalls hard.

        faulthandler's watchdog runs at the C level and does not need the GIL,
        so the dump also fires when a native call wedges the whole process.
        """
        self._freeze_watchdog_file = None
        try:
            log_dir = Path(__file__).resolve().parent.parent / "logs"
            log_dir.mkdir(exist_ok=True)
            handle = open(log_dir / "gui_freeze_stacks.log", "a", encoding="utf-8")
            handle.write(f"\n=== GUI session started {datetime.now().isoformat()} ===\n")
            handle.flush()
        except OSError:
            return
        self._freeze_watchdog_file = handle
        self._freeze_watchdog_timer = QTimer(self)
        self._freeze_watchdog_timer.timeout.connect(self._rearm_freeze_watchdog)
        self._freeze_watchdog_timer.start(self.FREEZE_WATCHDOG_REARM_MS)
        self._rearm_freeze_watchdog()

    def _rearm_freeze_watchdog(self):
        if self._freeze_watchdog_file is None:
            return
        faulthandler.dump_traceback_later(
            self.FREEZE_WATCHDOG_TIMEOUT_S,
            repeat=False,
            file=self._freeze_watchdog_file,
        )

    def _stop_freeze_watchdog(self):
        if self.__dict__.get("_freeze_watchdog_file") is None:
            return
        faulthandler.cancel_dump_traceback_later()
        timer = self.__dict__.get("_freeze_watchdog_timer")
        if timer is not None:
            timer.stop()
        try:
            self._freeze_watchdog_file.close()
        except OSError:
            pass
        self._freeze_watchdog_file = None

    def _init_ui(self):
        self._update_window_title()
        logo_path = Path(__file__).parent.parent / "themes" / "logo_r.png"
        if logo_path.exists():
            self.setWindowIcon(QIcon(str(logo_path)))
        self.setMinimumSize(900, 620)
        self.resize(1280, 820)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)

        # Main splitter (left: chat, right: video+report)
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(main_splitter)

        self.chat_panel = ChatPanel(
            self,
            before_send=self._ensure_model_credentials,
            image_root=lambda: self.final_state.get("analysis_data", {}).get("experiment_root"),
        )
        self.chat_panel.message_sent.connect(self._on_user_message)
        self.chat_panel.save_skill_requested.connect(self._save_skill_from_conversation)
        self.chat_panel.stop_tool_requested.connect(self._on_stop_tool_requested)
        self.chat_panel.skip_tracking_video_requested.connect(self._on_skip_tracking_video_requested)
        self.chat_panel.tracking_model_preview_requested.connect(self._on_tracking_model_preview_requested)
        self._sync_reasoning_controls()
        main_splitter.addWidget(self.chat_panel)

        right_splitter = QSplitter(Qt.Orientation.Vertical)
        right_splitter.setChildrenCollapsible(False)

        discovery_container = QWidget()
        discovery_layout = QHBoxLayout(discovery_container)
        discovery_layout.setContentsMargins(5, 5, 5, 5)

        self.discovery_button = QPushButton("🧬 Discovery Mode")
        self.discovery_button.clicked.connect(self._open_discovery_mode_dialog)
        self.discovery_button.setStyleSheet("""
            QPushButton {
                background-color: #5b21b6;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 8px 15px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #4c1d95;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        discovery_layout.addWidget(self.discovery_button)
        discovery_layout.addStretch()
        right_splitter.addWidget(discovery_container)

        self.video_gallery = VideoGallery(self)
        self.video_gallery.video_selected.connect(self._on_gallery_video_selected)
        self.video_gallery.generated_video_selected.connect(self._on_gallery_generated_video_selected)
        self.video_gallery.data_file_selected.connect(self._on_gallery_data_file_selected)
        self.video_gallery.add_data_requested.connect(self._add_data_to_experiment)
        self.video_gallery.files_dropped.connect(self._on_gallery_files_dropped)
        right_splitter.addWidget(self.video_gallery)
        right_splitter.setStretchFactor(1, 1)

        self.report_panel = ReportPanel(self)
        self.chat_panel.artifact_clicked.connect(self.report_panel.reveal_artifact)
        right_splitter.addWidget(self.report_panel)
        right_splitter.setStretchFactor(2, 2)  # Report takes larger portion (more important)

        main_splitter.addWidget(right_splitter)
        main_splitter.setStretchFactor(0, 5)
        main_splitter.setStretchFactor(1, 2)

        main_splitter.setSizes([940, 340])
        right_splitter.setSizes([44, 170, 170])

        self._load_videos_to_gallery()

    def _create_menu_bar(self):
        """Create menu bar"""
        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")

        switch_experiment_action = QAction("&Switch Experiment...", self)
        switch_experiment_action.triggered.connect(self._switch_experiment)
        file_menu.addAction(switch_experiment_action)

        file_menu.addSeparator()

        save_session_action = QAction("&Save Session...", self)
        save_session_action.setShortcut(QKeySequence("Ctrl+S"))
        save_session_action.triggered.connect(self._save_session)
        file_menu.addAction(save_session_action)

        load_session_action = QAction("&Load Session...", self)
        load_session_action.setShortcut(QKeySequence("Ctrl+L"))
        load_session_action.triggered.connect(self._load_session)
        file_menu.addAction(load_session_action)

        file_menu.addSeparator()

        exit_action = QAction("E&xit", self)
        exit_action.setShortcut(QKeySequence("Ctrl+Q"))
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        settings_action = QAction("&Settings", self)
        settings_action.triggered.connect(self._show_settings)
        menubar.addAction(settings_action)

        skills_action = QAction("&Skills", self)
        skills_action.triggered.connect(self._show_skills_manager)
        menubar.addAction(skills_action)

        trained_models_action = QAction("&BA models", self)
        trained_models_action.triggered.connect(self._show_trained_models_manager)
        menubar.addAction(trained_models_action)

        about_action = QAction("&About", self)
        about_action.triggered.connect(self._show_about)
        menubar.addAction(about_action)

        self._create_review_indicator(menubar)

    def _create_review_indicator(self, menubar):
        """Top-right blinking dot signalling unreviewed skill/protocol drafts."""
        self._reviewed_draft_ids = set()
        self._review_blink_on = False
        self.review_indicator = QToolButton(self)
        self.review_indicator.setAutoRaise(True)
        self.review_indicator.setText("●")  # ●
        self.review_indicator.setToolTip("No skill/protocol drafts to review")
        self.review_indicator.clicked.connect(self._show_skills_manager)
        self.review_indicator.hide()
        menubar.setCornerWidget(self.review_indicator, Qt.Corner.TopRightCorner)

        self._review_blink_timer = QTimer(self)
        self._review_blink_timer.setInterval(600)
        self._review_blink_timer.timeout.connect(self._toggle_review_blink)

    def _pending_draft_ids(self):
        """IDs of disabled auto-drafted skills + protocols awaiting review."""
        try:
            from core.skill_library import list_draft_skills, resolve_protocols_dir
        except Exception:
            return set()
        ids = set()
        skills_dir = self.settings.get("paths/skills", None) if self.settings else None
        protocols_dir = self.settings.get("paths/protocols", None) if self.settings else None
        targets = [(skills_dir, True), (str(resolve_protocols_dir(protocols_dir)), False)]
        for directory, seed in targets:
            try:
                for draft in list_draft_skills(directory, seed_defaults=seed):
                    ids.add(str(draft.get("id") or draft.get("file_path")))
            except Exception:
                continue
        return ids

    def _refresh_review_indicator(self):
        """Show/blink the indicator when there are unreviewed drafts."""
        if not hasattr(self, "review_indicator"):
            return
        pending = self._pending_draft_ids() - self._reviewed_draft_ids
        if pending:
            self.review_indicator.setToolTip(
                f"{len(pending)} skill/protocol draft(s) to review — click to open"
            )
            self.review_indicator.show()
            if not self._review_blink_timer.isActive():
                self._review_blink_timer.start()
        else:
            self._review_blink_timer.stop()
            self.review_indicator.hide()

    def _toggle_review_blink(self):
        self._review_blink_on = not self._review_blink_on
        color = "#27c93f" if self._review_blink_on else "rgba(39,201,63,40)"
        self.review_indicator.setStyleSheet(
            f"QToolButton {{ color: {color}; font-size: 16px; border: none; padding: 0 8px; }}"
        )

    def _create_status_bar(self):
        """Create status bar"""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

    def _start_codex_preflight(self):
        """Resolve the active Codex model and validate dynamic-tool support."""
        if self.settings.get("agent/runtime", "direct_api") != "codex_subscription":
            return
        if getattr(self, "_codex_preflight_running", False):
            self._codex_preflight_pending = True
            return
        self._codex_preflight_running = True
        self._codex_preflight_pending = False
        self.status_bar.showMessage("Checking Codex Subscription…")
        values = self.settings.get_runtime_settings()

        def worker() -> None:
            try:
                from core.codex_app_server import CodexAuthenticationError
                from core.codex_auth import codex_runtime_status

                result = codex_runtime_status(values)
                if not result.get("connected"):
                    raise CodexAuthenticationError("Codex Subscription is not connected to ChatGPT.")
                self.codex_preflight_finished.emit(
                    True,
                    str(result.get("resolved_model") or ""),
                    str(result.get("cli_version") or ""),
                )
            except Exception as exc:
                self.codex_preflight_finished.emit(
                    False,
                    "",
                    user_facing_runtime_error(exc),
                )

        threading.Thread(
            target=worker,
            name="behaveagent-codex-preflight",
            daemon=True,
        ).start()

    def _on_codex_preflight_finished(
        self,
        success: bool,
        model: str,
        detail: str,
    ) -> None:
        self._codex_preflight_running = False
        if success:
            self._resolved_codex_model = model
            version = f" · Codex CLI {detail}" if detail else ""
            self.status_bar.showMessage(f"Codex Subscription ready · Model: {model}{version}")
        else:
            self.status_bar.showMessage(f"Codex Subscription unavailable · {detail}")
        if getattr(self, "_codex_preflight_pending", False):
            self._codex_preflight_pending = False
            QTimer.singleShot(0, self._start_codex_preflight)

    def _restore_window_state(self):
        """Restore window geometry and state"""
        geometry, state, maximized = self.settings.restore_window_state()
        if geometry:
            self.restoreGeometry(geometry)
        if state:
            self.restoreState(state)
        if maximized:
            self.showMaximized()

    def closeEvent(self, event):
        """Handle window close event"""
        self.settings.save_window_state(self.saveGeometry(), self.saveState(), self.isMaximized())
        self.settings.sync()

        worker = getattr(self, "graph_worker", None)
        if worker is not None and worker.isRunning():
            self._close_after_worker_stops = True
            self._switch_after_worker_stops = False
            worker.stop()
            self.status_bar.showMessage("Stopping the active operation safely before closing...")
            event.ignore()
            QTimer.singleShot(50, self._complete_deferred_close)
            return

        self._finalize_review_after_worker_stop()

        # Save the stopped/recoverable state after the worker has relinquished
        # ownership of its final state.
        self._autosave_now("autosaving on close")
        self._stop_freeze_watchdog()

        event.accept()

    def _finalize_review_after_worker_stop(self) -> None:
        """Release a review lease only after the worker has stopped."""
        worker = getattr(self, "graph_worker", None)
        if worker is not None and worker.isRunning():
            return
        try:
            lease = self._active_review_lease
        except (AttributeError, RuntimeError):
            return
        if lease is None:
            return
        status = str(getattr(getattr(self, "graph_worker", None), "last_status", "") or "")
        if status not in {"success", "blocked", "cancelled", "error"}:
            status = "cancelled"
        self._finalize_active_anchor_review(status)

    def _complete_deferred_close(self) -> None:
        """Close once cooperative cancellation has released worker ownership."""
        if not getattr(self, "_close_after_worker_stops", False):
            return
        worker = getattr(self, "graph_worker", None)
        if worker is not None and worker.isRunning():
            QTimer.singleShot(50, self._complete_deferred_close)
            return
        self._close_after_worker_stops = False
        self.close()

    def _complete_deferred_experiment_switch(self) -> None:
        """Switch experiments once the current worker has fully exited."""
        if not getattr(self, "_switch_after_worker_stops", False):
            return
        worker = getattr(self, "graph_worker", None)
        if worker is not None and worker.isRunning():
            QTimer.singleShot(50, self._complete_deferred_experiment_switch)
            return
        self._switch_after_worker_stops = False
        target_experiment_id = getattr(self, "_pending_switch_experiment_id", None)
        if target_experiment_id:
            self._perform_experiment_switch(target_experiment_id)

    def _clean_messages(self, messages):
        """Use the shared conversation sanitizer for interrupted tool turns."""
        return clean_incomplete_tool_sequences(messages)

    def _reset_live_deduplication(self):
        self._seen_stream_message_keys.clear()
        self._seen_tool_status_keys.clear()
        self._last_announced_skill_key = None
        self._last_announced_skill_candidate_key = None

    def _message_fingerprint(self, message) -> str:
        msg_type = getattr(message, "type", "unknown")
        payload = {"type": msg_type}
        if msg_type == "tool":
            payload.update(
                {
                    "name": getattr(message, "name", "Tool"),
                    "tool_call_id": getattr(message, "tool_call_id", None),
                    "content": str(getattr(message, "content", "")),
                }
            )
        elif msg_type == "ai":
            payload.update(
                {
                    "content": getattr(message, "content", ""),
                    "tool_calls": getattr(message, "tool_calls", []) or [],
                }
            )
        else:
            payload["content"] = getattr(message, "content", "")
        return json.dumps(payload, sort_keys=True, default=str)

    def _ensure_model_credentials(self, *, discovery: bool = False) -> bool:
        """Resolve Direct API setup before a request enters the session or queue."""
        if self.settings.get("agent/runtime", "direct_api") == "codex_subscription":
            return True
        provider = missing_model_api_key(self.settings.get_model_option())
        if provider is None:
            return True
        dialog = ApiKeyDialog(self, self.settings, provider, discovery=discovery)
        self._modal_config_dialog_open = True
        try:
            return dialog.exec() == QDialog.DialogCode.Accepted
        finally:
            self._modal_config_dialog_open = False
            dialog.deleteLater()

    def _on_user_message(self, message: str):
        """Handle user message from chat panel"""
        from langchain_core.messages import HumanMessage

        # The graph worker can only run one turn at a time. If the user sends a
        # message while a run is in progress (or an anchor review is open), queue
        # it instead of dropping it — execute() would no-op the start and the
        # message would never get its own turn. Drained in _on_analysis_finished.
        if self._handling_anchor_review or (hasattr(self, "graph_worker") and self.graph_worker.isRunning()):
            runtime = self.__dict__.get("session")
            if isinstance(runtime, SessionRuntime):
                queued = runtime.enqueue_prompt(message)
                self.status_bar.showMessage(f"Agent is busy — queued message #{queued.sequence}")
            else:
                self._pending_user_messages.append(message)
                self.status_bar.showMessage("Agent is busy — your message is queued")
            return
        mentioned_paths = self._extract_mentioned_paths(message)
        if mentioned_paths:
            for path in mentioned_paths:
                if os.path.isfile(path):
                    if self._is_video_path(path):
                        self._register_video_in_analysis_data(path)
                    else:
                        self._register_data_file_in_analysis_data(path)
            message = prompt_with_experiment_mentions(
                message,
                mentioned_paths,
            )

        # Message is already displayed in chat panel by _send_message
        user_msg = HumanMessage(content=message)
        runtime = self.__dict__.get("session")
        if isinstance(runtime, SessionRuntime):
            turn = runtime.begin_turn(user_msg)
            self._active_conversation_turn = turn
            self.final_state = runtime.state
            messages_copy = list(turn.baseline_state["messages"])
        else:
            self.final_state["messages"].append(user_msg)
            messages_copy = list(self.final_state["messages"])
        self._autosave_now("autosaving after user message")
        self._reset_live_deduplication()
        self._sync_experiment_data_files()

        model_option = self.settings.get_model_option()

        messages_copy = self._clean_messages(messages_copy)
        analysis_data_copy, tool_settings = self._build_worker_payload(model_option)

        self._accept_worker_signals = True
        started = self.graph_worker.execute(messages_copy, analysis_data_copy, model_option, tool_settings)
        if started is False and isinstance(runtime, SessionRuntime):
            runtime.abandon_turn(turn, keep_user_message=True)
            self._active_conversation_turn = None
            self.final_state = runtime.state

    def _build_worker_payload(self, model_option: str | None = None) -> tuple[dict, dict | None]:
        """Build thread-safe analysis_data and plain settings for a worker run."""
        model_option = model_option or self.settings.get_model_option()
        analysis_data_copy = dict(self.final_state["analysis_data"])
        self._apply_experiment_context(analysis_data_copy)

        reasoning_effort = None
        if hasattr(self.chat_panel, "current_reasoning_effort"):
            reasoning_effort = self.chat_panel.current_reasoning_effort()
        apply_runtime_settings(
            analysis_data_copy,
            self.settings,
            model=model_option,
            reasoning_effort=reasoning_effort,
        )

        runtime_settings = self.settings.get_runtime_settings() if self.settings else None
        if isinstance(runtime_settings, dict):
            runtime_settings["frontend/kind"] = "gui"
        return analysis_data_copy, runtime_settings

    def _open_discovery_mode_dialog(self):
        """Open Discovery Mode configuration before launching the run."""
        if self._handling_anchor_review or (hasattr(self, "graph_worker") and self.graph_worker.isRunning()):
            self.status_bar.showMessage("Agent is busy — start Discovery Mode after the current run")
            return
        if not self._ensure_model_credentials(discovery=True):
            return
        runtime_settings = self.settings.get_runtime_settings()
        initial_config = discovery_config_from_settings(
            runtime_settings,
            goal=self._default_discovery_goal(),
        )
        dialog = DiscoveryConfigDialog(
            self,
            initial_config=initial_config,
        )
        # Block the queued-prompt drain while this modal is open so a queued
        # message cannot start a run that would discard the configured launch.
        self._modal_config_dialog_open = True
        try:
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
        finally:
            self._modal_config_dialog_open = False
        if not accepted:
            return
        self._start_discovery_mode(dialog.discovery_config(), resume_run_dir=dialog.resume_run_dir())

    def _default_discovery_goal(self) -> str:
        for message in reversed(self.final_state.get("messages", [])):
            if getattr(message, "type", None) == "human":
                content = str(getattr(message, "content", "") or "").strip()
                if content:
                    return content[:240]
        return ""

    def _start_discovery_mode(self, discovery_config, *, resume_run_dir: str = ""):
        """Launch a configured Discovery Mode run through the graph worker."""
        if hasattr(self, "graph_worker") and self.graph_worker.isRunning():
            self.status_bar.showMessage("Agent is busy — start Discovery Mode after the current run")
            return
        confirm_goal_change = False
        if resume_run_dir:
            try:
                resumed = load_discovery_run_state(resume_run_dir)
            except ValueError as exc:
                QMessageBox.warning(self, "Discovery resume", str(exc))
                return
            checkpoint_goal = str((resumed.get("config") or {}).get("goal") or "").strip()
            requested_goal = str(discovery_config.goal or "").strip()
            if checkpoint_goal and requested_goal and checkpoint_goal != requested_goal:
                answer = QMessageBox.question(
                    self,
                    "Confirm Discovery goal change",
                    "This blocked/interrupted run has a different checkpointed goal.\n\n"
                    f"Checkpointed: {checkpoint_goal}\n\nRequested: {requested_goal}\n\n"
                    "Resume and explicitly replace the goal?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
                confirm_goal_change = True
        self._reset_live_deduplication()
        self._sync_experiment_data_files()
        model_option = self.settings.get_model_option()
        messages_copy = self._clean_messages(list(self.final_state["messages"]))
        analysis_data_copy, tool_settings = self._build_worker_payload(model_option)
        analysis_data_copy["discovery_mode_requested"] = True
        if hasattr(self, "discovery_button"):
            self.discovery_button.setEnabled(False)
        self.chat_panel.add_tool_status(
            "Discovery Mode",
            "running",
            f"Starting bounded discovery run: {discovery_config.goal or 'general discovery'}",
        )
        self.status_bar.showMessage("Discovery Mode started")
        self._accept_worker_signals = True
        self.graph_worker.execute_discovery(
            messages_copy,
            analysis_data_copy,
            model_option,
            discovery_config,
            tool_settings,
            resume_run_dir=resume_run_dir,
            confirm_goal_change=confirm_goal_change,
        )

    def _extract_mentioned_paths(self, message: str) -> list[str]:
        """Resolve @mentions in chat into absolute experiment file/folder paths."""
        analysis_data = self.final_state.get("analysis_data", {})
        exp_root = None
        if self.current_experiment_id:
            exp_root = self.experiment_manager.get_experiment_path(self.current_experiment_id)
        return resolve_experiment_mentions(
            message,
            analysis_data,
            experiment_root=exp_root,
            search_roots=self._gallery_source_folders(),
        )

    def _on_analysis_data_updated(self, updated_analysis_data: dict):
        """Merge updated analysis_data from worker into final_state"""
        if not isinstance(updated_analysis_data, dict):
            return
        if not self._accept_worker_signals:
            return
        run_experiment_id = updated_analysis_data.get("experiment_id")
        if run_experiment_id and run_experiment_id != self.current_experiment_id:
            return
        compact_analysis_data_inplace(updated_analysis_data)
        prior_analysis_data = self.final_state.get("analysis_data", {})
        had_pending_review = bool(
            get_pending_action(prior_analysis_data, "pointing_review")
            or get_pending_action(prior_analysis_data, "anchor_review")
        )
        runtime = self.__dict__.get("session")
        turn = self.__dict__.get("_active_conversation_turn")
        if isinstance(runtime, SessionRuntime) and isinstance(turn, ConversationTurn):
            runtime.apply_turn_analysis(turn, updated_analysis_data)
            self.final_state = runtime.state
        else:
            deep_merge_inplace(
                self.final_state["analysis_data"],
                updated_analysis_data,
            )
            incoming_discovery = updated_analysis_data.get("discovery")
            if isinstance(incoming_discovery, dict):
                self.final_state["analysis_data"]["discovery"] = incoming_discovery
        compact_analysis_data_inplace(self.final_state["analysis_data"])
        self._apply_experiment_context(self.final_state["analysis_data"])
        if hasattr(self, "video_gallery"):
            self.video_gallery.add_generated_videos(self.final_state["analysis_data"])
            self._update_video_gallery_statuses()
        if "token_usage" in updated_analysis_data or "context_window_diagnostics" in updated_analysis_data:
            analysis_data = self.final_state.get("analysis_data", {})
            self.chat_panel.update_token_usage_display(
                analysis_data.get("token_usage"),
                analysis_data.get("context_window_diagnostics"),
            )
        self._announce_active_skills_if_needed(updated_analysis_data)
        self._announce_skill_candidate_if_needed(updated_analysis_data)
        if (
            get_pending_action(self.final_state.get("analysis_data", {}), "anchor_review")
            and getattr(self, "_active_review_lease", None) is None
        ):
            QTimer.singleShot(0, self._maybe_run_anchor_review)
        analysis_data = self.final_state.get("analysis_data", {})
        has_pending_review = bool(
            get_pending_action(analysis_data, "pointing_review")
            or get_pending_action(analysis_data, "anchor_review")
        )
        if has_pending_review and not had_pending_review:
            # A freshly arrived review request is expensive user-facing work;
            # persist it immediately so a crash cannot orphan the finished run.
            self._autosave_now("autosaving pending review request")
        else:
            self._schedule_autosave("autosaving analysis data update")

    def _on_review_requested(self, action_type: str, request: dict):
        """Surface runtime review gates that the GUI cannot resolve inline."""
        if not self._accept_worker_signals:
            return
        if action_type in {"anchor_review", "pointing_review"}:
            return
        request = request if isinstance(request, dict) else {}
        message = str(request.get("message") or f"Review required: {action_type}")
        terms = ", ".join(
            str(item.get("term") or "").strip()
            for item in (request.get("definitions") or [])
            if isinstance(item, dict) and str(item.get("term") or "").strip()
        )
        details = f"\n\nDefinitions awaiting review: {terms}" if terms else ""
        self.chat_panel.add_tool_status("Review required", "completed", message)
        QMessageBox.information(
            self,
            "Review Required",
            message + details + "\n\nApprove or reject this review in the BehaveAgent CLI with the "
            "/reviews command, then start the run again.",
        )

    def _announce_active_skills_if_needed(self, analysis_data: dict):
        """Show a visible UI note when runtime skills are injected."""
        skills = analysis_data.get("active_skills")
        if not isinstance(skills, list) or not skills:
            return
        normalized: list[dict] = []
        for skill in skills:
            if not isinstance(skill, dict):
                continue
            title = str(skill.get("title") or "").strip()
            if not title:
                continue
            normalized.append(
                {
                    "id": str(skill.get("id") or "").strip(),
                    "title": title,
                }
            )
        if not normalized:
            return
        key = json.dumps(normalized, sort_keys=True)
        if key == self._last_announced_skill_key:
            return
        self._last_announced_skill_key = key
        titles = ", ".join(item["title"] for item in normalized)
        details = f"Using skill{'s' if len(normalized) != 1 else ''}: {titles}"
        self.chat_panel.add_tool_status("Skills", "completed", details)
        self.status_bar.showMessage(details)

    def _announce_skill_candidate_if_needed(self, analysis_data: dict):
        """Show a visible UI note about the latest skill-drafting decision.

        Surfaces both drafted candidates and skips (with the reason), so the
        mechanism is never silently inactive.
        """
        from core.skill_learning import describe_latest_skill_outcome

        details = describe_latest_skill_outcome(analysis_data)
        self._refresh_review_indicator()
        if not details:
            return
        if details == self._last_announced_skill_candidate_key:
            return
        self._last_announced_skill_candidate_key = details
        self.chat_panel.add_tool_status("Skills", "completed", details)
        self.status_bar.showMessage(details)

    def _on_message_received(self, message):
        """Handle message from graph worker"""
        if not self._accept_worker_signals:
            return
        message_id = self._message_fingerprint(message)
        if message_id in self._seen_stream_message_keys:
            # The duplicate's tokens may already have opened a live bubble;
            # drop it so the next message does not stream into a stale bubble.
            if getattr(message, "type", None) == "ai":
                self.chat_panel.discard_streaming_assistant_message()
            return
        self._seen_stream_message_keys.add(message_id)

        runtime = self.__dict__.get("session")
        turn = self.__dict__.get("_active_conversation_turn")
        if isinstance(runtime, SessionRuntime) and isinstance(turn, ConversationTurn):
            message_added = runtime.apply_turn_message(turn, message)
            self.final_state = runtime.state
        elif isinstance(runtime, SessionRuntime):
            message_added = runtime.append_message(message)
            self.final_state = runtime.state
        else:
            self.final_state["messages"].append(message)
            message_added = True
        if message_added:
            self._schedule_autosave("autosaving received message")

        if hasattr(message, "type"):
            if message.type == "human":
                # Skip - user messages are already displayed when sent
                pass
            elif message.type == "ai":
                content = getattr(message, "content", "")
                tool_calls = getattr(message, "tool_calls", [])

                # Tool-calling turns already get a dedicated tool status card.
                # Avoid showing an extra assistant bubble with repeated pre-tool narration.
                if not tool_calls and isinstance(content, str) and content.strip():
                    if not self.chat_panel.finalize_streaming_assistant_message(
                        content, message_id=message_id
                    ):
                        self.chat_panel.add_message("assistant", content, message_id=message_id)
                elif not tool_calls and isinstance(content, list):
                    text_parts = [str(item) for item in content if isinstance(item, str)]
                    if text_parts:
                        text_content = " ".join(text_parts)
                        if not self.chat_panel.finalize_streaming_assistant_message(
                            text_content, message_id=message_id
                        ):
                            self.chat_panel.add_message("assistant", text_content, message_id=message_id)

                if tool_calls:
                    # New tool executions start here: dedupe tool status only
                    # within one step so identical events from later steps
                    # (e.g. a second skip request) still display.
                    self._seen_tool_status_keys.clear()
                    if isinstance(content, str) and content.strip():
                        self.chat_panel.finalize_streaming_assistant_message(content, message_id=message_id)
                    else:
                        self.chat_panel.discard_streaming_assistant_message()
                    for tc in tool_calls:
                        if isinstance(tc, dict):
                            tool_name = tc.get("name", "unknown_tool")
                            tool_call_id = tc.get("id") or tc.get("tool_call_id")
                        else:
                            tool_name = getattr(tc, "name", "unknown_tool")
                            tool_call_id = getattr(tc, "id", None) or getattr(
                                tc,
                                "tool_call_id",
                                None,
                            )
                        self.chat_panel.add_tool_status(
                            tool_name,
                            "running",
                            "Preparing to execute...",
                            execution_id=tool_call_id,
                        )
            elif message.type == "tool":
                content = str(getattr(message, "content", ""))
                tool_name = getattr(message, "name", "Tool")
                artifacts = getattr(message, "artifact", None) or []
                if isinstance(artifacts, str):
                    artifacts = [artifacts]
                display_artifacts = result_artifacts_for_display(tool_name, artifacts)
                status = "error" if getattr(message, "status", None) == "error" else "completed"
                self.chat_panel.add_tool_result(
                    tool_name,
                    content,
                    message_id=message_id,
                    artifacts=display_artifacts,
                    status=status,
                    execution_id=getattr(message, "tool_call_id", None),
                )

                self._add_result_artifacts(self._experiment_result_paths(display_artifacts))

    def _on_status_update(self, status: str):
        """Handle status update from worker"""
        self.status_bar.showMessage(status)

    def _on_progress_update(self, current: int, total: int, label: str):
        """Handle progress update from worker"""
        self.chat_panel.update_progress(current, total, label)

    def _consume_completed_tracking_progress(self, payload: dict) -> None:
        if not isinstance(payload, dict) or payload.get("stage") != "completed_video":
            return
        result = payload.get("tracking_result")
        if not isinstance(result, dict):
            return
        video_name = str(
            payload.get("video")
            or result.get("video_name")
            or os.path.basename(str(result.get("video_path") or ""))
            or ""
        ).strip()
        if not video_name:
            return

        final_state = getattr(self, "final_state", None)
        if not isinstance(final_state, dict):
            return
        analysis_data = final_state.setdefault("analysis_data", {})
        if not isinstance(analysis_data, dict):
            return
        tracking_state = analysis_data.setdefault("tracking_state", {})
        if not isinstance(tracking_state, dict):
            return

        tracking_status = "incomplete" if tracking_result_is_incomplete(result) else "completed"
        tracking_state.setdefault("tracking_results", {})[video_name] = result
        tracking_state.setdefault("tracking_status", {})[video_name] = tracking_status
        processed_videos = tracking_state.setdefault("processed_videos", [])
        if isinstance(processed_videos, list) and video_name not in processed_videos:
            processed_videos.append(video_name)

        videos = (analysis_data.get("video_metadata") or {}).get("videos")
        if isinstance(videos, dict) and isinstance(videos.get(video_name), dict):
            videos[video_name].update({"processed": True, "tracking_status": tracking_status})

        self._latest_tracking_overlays = result
        self._apply_latest_overlays_to_video_player()

    def _on_tool_status(self, tool_name: str, status: str, details: str):
        """Handle tool status update"""
        if not self._accept_worker_signals:
            return
        status_key = json.dumps(
            {
                "tool_name": str(tool_name),
                "status": str(status),
                "details": str(details),
            },
            sort_keys=True,
        )
        if status_key in self._seen_tool_status_keys:
            return
        self._seen_tool_status_keys.add(status_key)
        if tool_name == "tracking_and_pose_estimation" and status == "running":
            progress = tool_status_payload(details)
            if progress.get("type") == "tracking_progress":
                self._consume_completed_tracking_progress(progress)
        self.chat_panel.add_tool_status(tool_name, status, details)

    def _on_ai_token_received(self, token: str):
        """Render assistant text as it streams from the model."""
        if not self._accept_worker_signals:
            return
        self.chat_panel.append_streaming_assistant_token(token)

    def _on_stop_tool_requested(self, tool_id: str, tool_name: str):
        """Handle stop requests from running tool cards in the chat."""
        worker = getattr(self, "graph_worker", None)
        if worker is None or not worker.isRunning():
            self.status_bar.showMessage(f"{tool_name} is no longer attached to a live run.")
            return
        self.status_bar.showMessage(f"Stopping {tool_name}...")
        worker.stop()

    def _on_skip_tracking_video_requested(self, video_name: str):
        """Handle skip requests for the currently running tracking inference video."""
        label = f" {video_name}" if video_name else ""
        worker = getattr(self, "graph_worker", None)
        if worker is None or not worker.isRunning():
            self.status_bar.showMessage(f"Tracking video{label} is no longer attached to a live run.")
            return
        self.status_bar.showMessage(f"Skipping tracking video{label}...")
        worker.skip_current_tracking_video(video_name)

    def _on_error_occurred(self, error: str):
        """Handle error from worker"""
        self.chat_panel.finalize_streaming_assistant_message()
        self.chat_panel.finalize_running_tools("error", "Run ended with an error.")
        self.chat_panel.hide_progress()
        if hasattr(self, "discovery_button"):
            self.discovery_button.setEnabled(True)
        QMessageBox.critical(self, "Error", f"An error occurred:\n{error}")
        self.status_bar.showMessage(f"Error: {error}")

    def _on_analysis_finished(self):
        """Handle analysis completion"""
        worker_status = str(
            getattr(getattr(self, "graph_worker", None), "last_status", "success") or "success"
        )
        runtime = self.__dict__.get("session")
        turn = self.__dict__.get("_active_conversation_turn")
        if isinstance(runtime, SessionRuntime) and isinstance(turn, ConversationTurn):
            outcome = getattr(self.graph_worker, "last_outcome", None)
            if outcome is not None:
                runtime.complete_turn(
                    turn,
                    messages=outcome.messages,
                    analysis_data=outcome.analysis_data,
                    status=outcome.status,
                    maintenance=outcome.maintenance,
                )
            else:
                runtime.complete_turn(
                    turn,
                    messages=[],
                    analysis_data=self.final_state.get(
                        "analysis_data",
                        {},
                    ),
                    status=worker_status,
                )
            self.final_state = runtime.state
            self._active_conversation_turn = None
        self.chat_panel.finalize_streaming_assistant_message()
        if worker_status == "cancelled":
            self.chat_panel.finalize_running_tools("cancelled", "Run stopped by user.")
            terminal_message = "Analysis stopped"
        elif worker_status == "error":
            self.chat_panel.finalize_running_tools("error", "Run ended with an error.")
            terminal_message = "Analysis ended with an error"
        elif worker_status == "blocked":
            self.chat_panel.finalize_running_tools("blocked", "Run paused for review.")
            terminal_message = "Analysis paused for review"
        elif worker_status == "success":
            self.chat_panel.finalize_running_tools("completed", "Run finished.")
            terminal_message = "Ready"
        else:
            self.chat_panel.finalize_running_tools("error", "Run ended unexpectedly.")
            terminal_message = "Analysis ended unexpectedly"
        self.chat_panel.hide_progress()
        if hasattr(self, "discovery_button"):
            self.discovery_button.setEnabled(True)
        self.status_bar.showMessage(terminal_message)
        self._finalize_active_anchor_review(worker_status)
        if not self._accept_worker_signals:
            # Late completion from a run tied to a previous experiment: reset the
            # UI above, but do not autosave/drain it into the current experiment.
            return

        analysis_data = self.final_state.get("analysis_data", {})
        self.video_gallery.add_generated_videos(analysis_data)
        self._update_video_gallery_statuses()

        self._extract_plots_from_messages()
        self._autosave_now("autosaving after analysis completion")

        analysis_context = state_store.read_memory(analysis_data)
        self._latest_tracking_overlays = analysis_context.get("tracking_results")
        self._latest_segmentation_overlays = analysis_context.get("segmentation_results")
        self._apply_latest_overlays_to_video_player()
        if getattr(self, "_close_after_worker_stops", False):
            QTimer.singleShot(0, self._complete_deferred_close)
            return
        if getattr(self, "_switch_after_worker_stops", False):
            QTimer.singleShot(0, self._complete_deferred_experiment_switch)
            return
        if worker_status in {"success", "blocked"}:
            QTimer.singleShot(0, self._maybe_run_anchor_review)
            QTimer.singleShot(0, self._maybe_run_pointing_review)
        QTimer.singleShot(10, self._drain_pending_user_messages)

    def _drain_pending_user_messages(self):
        """Process the next message the user queued while the agent was busy."""
        runtime = self.__dict__.get("session")
        if isinstance(runtime, SessionRuntime):
            if runtime.pending_prompt_count == 0:
                return
        elif not self._pending_user_messages:
            return
        # Wait out anything that keeps the worker occupied (an in-flight run, an
        # open review or config dialog, or a review-resume that just restarted
        # the worker).
        analysis_data = self.final_state.get("analysis_data", {})
        if (
            self._handling_anchor_review
            or self.__dict__.get("_handling_pointing_review", False)
            or self.__dict__.get("_modal_config_dialog_open", False)
            or (hasattr(self, "graph_worker") and self.graph_worker.isRunning())
            or get_pending_action(analysis_data, "anchor_review")
            or get_pending_action(analysis_data, "pointing_review")
        ):
            QTimer.singleShot(200, self._drain_pending_user_messages)
            return
        if isinstance(runtime, SessionRuntime):
            queued = runtime.dequeue_prompt()
            if queued is None:
                return
            message = queued.text
        else:
            message = self._pending_user_messages.pop(0)
        self._on_user_message(message)

    def _open_review_dialog(self, kind: ReviewKind, output_path: Path, **options) -> str | None:
        dialog = AnchorReviewDialog(parent=self, **options)
        return edit_review(dialog, kind, output_path)

    def _setup_keyboard_shortcuts(self):
        """Setup keyboard shortcuts"""
        save_shortcut = QShortcut(QKeySequence("Ctrl+S"), self)
        save_shortcut.activated.connect(self._save_session)

        load_shortcut = QShortcut(QKeySequence("Ctrl+L"), self)
        load_shortcut.activated.connect(self._load_session)

    def create_plot_dock(self, title: str = "Plot") -> QDockWidget:
        """Create a dock widget for plots"""
        dock = QDockWidget(title, self)
        plot_widget = PlotWidget(dock, title=title)
        dock.setWidget(plot_widget)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.plot_docks[title] = dock
        return dock

    def get_plot_widget(self, title: str) -> PlotWidget:
        """Get plot widget by title, create if doesn't exist"""
        if title not in self.plot_docks:
            self.create_plot_dock(title)
        dock = self.plot_docks[title]
        return dock.widget() if hasattr(dock, "widget") else None

    def _switch_experiment(self):
        """Switch to a different experiment"""
        # Ask for the target first: cancelling (or re-picking the current
        # experiment) must leave the active run, queued prompts, and worker
        # signal acceptance untouched.
        dialog = ExperimentDialog(
            self._sessions_dir(),
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        target_experiment_id = dialog.get_selected_experiment_id()
        if not target_experiment_id:
            return
        if target_experiment_id == self.current_experiment_id:
            self.status_bar.showMessage("Already in this experiment")
            return
        self._begin_experiment_switch(target_experiment_id)

    def _show_settings(self):
        """Show settings dialog"""
        dialog = SettingsDialog(self, self.settings)
        dialog.settings_changed.connect(self._on_settings_changed)
        dialog.exec()

    def _show_skills_manager(self):
        """Show skills manager dialog."""
        # Opening the library counts as reviewing the current drafts.
        if hasattr(self, "_reviewed_draft_ids"):
            self._reviewed_draft_ids |= self._pending_draft_ids()
            self._refresh_review_indicator()
        dialog = SkillsDialog(self, self.settings)
        dialog.skills_updated.connect(self._on_settings_changed)
        dialog.exec()
        self._refresh_review_indicator()

    def _show_trained_models_manager(self):
        """Show trained model manager dialog."""
        dialog = TrainedModelsDialog(self, self.settings)
        dialog.models_updated.connect(self._on_settings_changed)
        dialog.exec()

    def _save_skill_from_conversation(self):
        """Draft and save a skill from recent conversation context."""
        try:
            from langchain_core.messages import AIMessage

            if not self.final_state.get("messages"):
                QMessageBox.information(
                    self, "No Conversation Yet", "Start a conversation before saving a skill."
                )
                return

            model_option = self.settings.get_model_option()
            drafted_skill = draft_skill_from_conversation(
                self.final_state.get("messages", []),
                self.final_state.get("analysis_data", {}),
                model_option,
            )
            saved_skill = save_skill(
                skills_dir=self.settings.get("paths/skills", "skills"),
                **drafted_skill,
            )
            confirmation = (
                f"Saved a new skill: `{saved_skill['title']}`.\n\n"
                f"It is now available in the `Skills` menu and can be loaded automatically when relevant."
            )
            confirmation_message = AIMessage(
                content=confirmation,
                name="skill_saver",
            )
            runtime = self.__dict__.get("session")
            if isinstance(runtime, SessionRuntime):
                runtime.append_message(confirmation_message)
                self.final_state = runtime.state
            else:
                self.final_state["messages"].append(confirmation_message)

            self.chat_panel.add_message(
                "assistant",
                confirmation,
            )
            self.status_bar.showMessage(f"Saved skill: {saved_skill['title']}")
        except Exception as e:
            QMessageBox.critical(
                self, "Save Skill Failed", f"Could not save skill from conversation:\n{str(e)}"
            )

    def _sync_reasoning_controls(self):
        if not hasattr(self, "chat_panel"):
            return
        self.chat_panel.set_reasoning_model(
            self.settings.get_model_option(),
            self.settings.get("reasoning/effort", "high"),
            codex_subscription=(self.settings.get("agent/runtime", "direct_api") == "codex_subscription"),
        )

    def _on_settings_changed(self):
        """Handle settings change"""
        current_model = self.settings.get_model_option()
        apply_runtime_settings(
            self.final_state.setdefault("analysis_data", {}),
            self.settings,
            model=current_model,
        )
        self._apply_experiment_context(self.final_state["analysis_data"])
        runtime = self.__dict__.get("session")
        if isinstance(runtime, SessionRuntime):
            runtime.autosave_filename = str(
                self.settings.get(
                    "session/autosave_filename",
                    "autosave.json",
                )
            )
        self._sync_reasoning_controls()
        runtime = self.settings.get("agent/runtime", "direct_api")
        runtime_label = "Codex Subscription" if runtime == "codex_subscription" else "Direct API"
        display_model = (
            self.settings.get("codex/model", "")
            or getattr(self, "_resolved_codex_model", "")
            or "Codex default"
            if runtime == "codex_subscription"
            else current_model
        )
        if runtime == "codex_subscription":
            self.status_bar.showMessage(f"Settings updated. Checking {runtime_label}; model: {display_model}")
            QTimer.singleShot(0, self._start_codex_preflight)
        else:
            self.status_bar.showMessage(f"Settings updated. Runtime: {runtime_label}; model: {display_model}")

    def _show_about(self):
        """Show about dialog"""
        QMessageBox.about(
            self,
            "About BehaveAgent",
            "BehaveAgent v1.0.0\n\nA self-supervised AI agent for quantitative behavior analysis.",
        )
