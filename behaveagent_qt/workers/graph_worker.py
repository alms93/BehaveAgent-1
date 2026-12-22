"""
Worker thread for executing LangGraph
"""

import copy
import json
import re
import sys
import threading

from PyQt6.QtCore import QThread, pyqtSignal

from core.agent_runtime import (
    RunOutcome,
    RuntimeEvent,
    run_anchor_review_resume,
    run_discovery,
    run_turn,
    user_facing_runtime_error,
)
from core.cancellation import (
    ExecutionCancelled,
    TargetedVideoSkipEvent,
    clear_current_cancel_event,
    clear_current_skip_video_event,
    set_current_cancel_event,
    set_current_skip_video_event,
)
from core.discovery import DiscoveryConfig
from core.llm import OPENAI_MODEL
from core.message_utils import VISUAL_INSPECT_UI_PREFIX
from core.tracking_progress import capture_tracking_progress


class _ProgressTeeOutput:
    def __init__(self, original, progress_callback, tool_status_callback):
        self.original = original
        self.progress_callback = progress_callback
        self.tool_status_callback = tool_status_callback
        self.buffer = ""

    def write(self, text):
        self.original.write(text)
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            self._process_line(line)
        progress_match = re.search(r"\[Chunk Progress\].*?(\d+)/(\d+)\s+chunks", self.buffer)
        if progress_match:
            current = int(progress_match.group(1))
            total = int(progress_match.group(2))
            self.progress_callback(current, total, "Video Segmentation")
            self.buffer = ""
        if len(self.buffer) > 1000:
            self.buffer = self.buffer[-500:]

    def _process_line(self, line):
        progress_match = re.search(r"\[Chunk Progress\].*?(\d+)/(\d+)\s+chunks", line)
        if progress_match:
            current = int(progress_match.group(1))
            total = int(progress_match.group(2))
            self.progress_callback(current, total, "Video Segmentation")

        if VISUAL_INSPECT_UI_PREFIX not in line:
            return
        marker_tool = "visual_inspect_tool"
        marker_type = "visual_inspect_status"
        payload_text = line.split(VISUAL_INSPECT_UI_PREFIX, 1)[1].strip()
        if not payload_text:
            return
        try:
            payload = json.loads(payload_text)
        except Exception:
            return
        if not isinstance(payload, dict):
            return
        payload.setdefault("type", marker_type)
        self.tool_status_callback(
            marker_tool,
            "running",
            json.dumps(payload, sort_keys=True),
        )

    def flush(self):
        self.original.flush()


class GraphWorker(QThread):
    """Worker thread for graph execution"""

    message_received = pyqtSignal(object)
    status_update = pyqtSignal(str)
    progress_update = pyqtSignal(int, int, str)  # current, total, label
    tool_status = pyqtSignal(str, str, str)  # tool_name, status, details
    ai_token_received = pyqtSignal(str)  # streamed assistant text token
    analysis_data_updated = pyqtSignal(dict)  # Emit updated analysis_data at the end (and optionally during)
    review_requested = pyqtSignal(str, dict)  # action_type, review request payload
    error_occurred = pyqtSignal(str)
    # Named run_finished so it never shadows the built-in QThread.finished,
    # which only fires once the thread itself has exited.
    run_finished = pyqtSignal()

    @staticmethod
    def _analysis_data_snapshot(analysis_data):
        """Return an isolated copy of ``analysis_data`` for cross-thread handoff.

        The worker thread keeps mutating the nested state dicts after it hands a
        payload to the GUI thread (on input and on every ``analysis_data_updated``
        emit). A shallow ``dict()`` shares those nested objects, so the GUI would
        iterate/merge/autosave them while they change underneath it. A deep copy
        severs that sharing; the shallow fallback preserves prior behaviour if a
        value is ever un-deep-copyable.
        """
        try:
            return copy.deepcopy(analysis_data)
        except Exception:
            return dict(analysis_data or {})

    def __init__(self, parent=None):
        super().__init__(parent)
        self.messages = []
        self.analysis_data = {}
        self.model_option = OPENAI_MODEL
        self.settings = None
        self._stop_requested = False
        self._cancel_event = threading.Event()
        self._skip_current_video_event = TargetedVideoSkipEvent()
        self._active_tools = set()
        self._anchor_review_resume = None
        self._anchor_review_retry_request = None
        self._discovery_config = None
        self._discovery_resume_run_dir = ""
        self._discovery_confirm_goal_change = False
        self.last_status = "idle"
        self.last_error = None
        self.last_outcome: RunOutcome | None = None
        self._finished_emitted = False

    def execute(self, messages, analysis_data, model_option, settings=None):
        """Start graph execution"""
        if self.isRunning():
            # A run is already in progress. Overwriting its inputs/cancel-event
            # here would corrupt it and the start() below would no-op, silently
            # dropping this request. Callers must queue and retry when idle.
            return False
        self.messages = messages
        self.analysis_data = self._analysis_data_snapshot(analysis_data)
        self.model_option = model_option
        self.settings = settings
        self._stop_requested = False
        self._cancel_event = threading.Event()
        self._skip_current_video_event = TargetedVideoSkipEvent()
        self._active_tools = set()
        self._anchor_review_resume = None
        self._anchor_review_retry_request = None
        self._discovery_config = None
        self._discovery_resume_run_dir = ""
        self._discovery_confirm_goal_change = False
        self.last_status = "running"
        self.last_error = None
        self.last_outcome = None
        self._finished_emitted = False
        self.start()
        return True

    def execute_discovery(
        self,
        messages,
        analysis_data,
        model_option,
        discovery_config,
        settings=None,
        *,
        resume_run_dir: str = "",
        confirm_goal_change: bool = False,
    ):
        """Start a Discovery Mode run."""
        if self.isRunning():
            return False
        self.messages = list(messages or [])
        self.analysis_data = self._analysis_data_snapshot(analysis_data)
        self.model_option = model_option
        self.settings = settings
        self._stop_requested = False
        self._cancel_event = threading.Event()
        self._skip_current_video_event = TargetedVideoSkipEvent()
        self._active_tools = set()
        self._anchor_review_resume = None
        self._anchor_review_retry_request = None
        self._discovery_config = (
            discovery_config
            if isinstance(discovery_config, DiscoveryConfig)
            else DiscoveryConfig.from_dict(discovery_config)
        ).normalized()
        self._discovery_resume_run_dir = str(resume_run_dir or "")
        self._discovery_confirm_goal_change = bool(confirm_goal_change)
        self.last_status = "running"
        self.last_error = None
        self.last_outcome = None
        self._finished_emitted = False
        self.start()
        return True

    def execute_anchor_review_resume(
        self,
        review_request,
        analysis_data,
        *,
        retry_request=None,
    ):
        """Resume tracking after the user reviewed sparse anchors."""
        if self.isRunning():
            # Do not replace the inputs or cancellation tokens of the active
            # run. The caller retains ownership of the durable review lease and
            # can retry once this worker is idle.
            return False
        self.messages = []
        self.analysis_data = self._analysis_data_snapshot(analysis_data)
        self.model_option = self.model_option or OPENAI_MODEL
        self.settings = None
        self._stop_requested = False
        self._cancel_event = threading.Event()
        self._skip_current_video_event = TargetedVideoSkipEvent()
        self._active_tools = set()
        self._anchor_review_resume = review_request
        self._anchor_review_retry_request = self._analysis_data_snapshot(
            retry_request if isinstance(retry_request, dict) else review_request
        )
        self._discovery_config = None
        self.last_status = "running"
        self.last_error = None
        self.last_outcome = None
        self._finished_emitted = False
        self.start()
        return True

    def _handle_runtime_event(self, event: RuntimeEvent) -> None:
        """Translate shared runtime events into the existing Qt signal contract."""
        if event.kind == "token":
            self.ai_token_received.emit(event.text)
            return
        if event.kind == "message":
            message = event.data.get("message")
            if message is not None:
                self.message_received.emit(message)
            return
        if event.kind == "state":
            analysis_data = event.data.get("analysis_data")
            if isinstance(analysis_data, dict):
                self.analysis_data_updated.emit(self._analysis_data_snapshot(analysis_data))
            return
        if event.kind == "tool":
            tool_name = str(event.data.get("tool") or "Tool")
            status = str(event.data.get("status") or "")
            details = str(event.data.get("details") or "")
            if status == "running":
                self._active_tools.add(tool_name)
            else:
                self._active_tools.discard(tool_name)
            if len(details) > 100 and status != "running":
                details = details[:100] + "..."
            self.tool_status.emit(tool_name, status, details)
            return
        if event.kind == "progress":
            current = event.data.get("current")
            total = event.data.get("total")
            if isinstance(current, int) and isinstance(total, int):
                self.progress_update.emit(
                    current,
                    total,
                    str(event.data.get("stage") or "Progress"),
                )
            return
        if event.kind == "review":
            request = event.data.get("request")
            self.review_requested.emit(
                str(event.data.get("action_type") or ""),
                dict(request) if isinstance(request, dict) else {},
            )
            return
        if event.kind == "error":
            self.error_occurred.emit(event.text)
            self.status_update.emit(f"❌ Error: {event.text}")
            return
        if event.kind == "status":
            rendered = {
                "Processing your request": "🔄 Processing your request...",
                "Analysis complete": "✅ Analysis complete",
                "Analysis stopped": "🛑 Analysis stopped",
            }.get(event.text, event.text)
            self.status_update.emit(rendered)

    def _handle_tracking_progress(self, payload: dict) -> None:
        """Translate shared tracking progress into the existing Qt contract."""
        self.tool_status.emit(
            "tracking_and_pose_estimation",
            "running",
            json.dumps(dict(payload), sort_keys=True),
        )

    def _recursion_limit(self) -> int:
        try:
            return int((self.settings or {}).get("agent/recursion_limit", 400))
        except (TypeError, ValueError):
            return 400

    def _tracking_verbose_diagnostics(self) -> bool:
        settings = self.settings
        if settings is None:
            settings = (self.analysis_data or {}).get("_settings")
        getter = getattr(settings, "get", None)
        if not callable(getter):
            return False
        return bool(getter("tracking/verbose_diagnostics", False))

    def _run_discovery_mode(self, _run_start=None) -> RunOutcome:
        """Delegate Discovery Mode to the UI-neutral runtime service."""
        return run_discovery(
            self.analysis_data,
            model=self.model_option,
            settings=self.settings or {},
            config=self._discovery_config,
            sink=self._handle_runtime_event,
            cancel_event=self._cancel_event,
            skip_video_event=self._skip_current_video_event,
            recursion_limit=self._recursion_limit(),
            resume_run_dir=self._discovery_resume_run_dir or None,
            confirm_goal_change=self._discovery_confirm_goal_change,
        )

    def stop(self, wait_ms: int = 0) -> bool:
        """Request cooperative cancellation without killing the worker thread."""
        self.status_update.emit("🛑 Stopping...")
        self._stop_requested = True
        self._cancel_event.set()
        self.requestInterruption()
        if not self.isRunning():
            return True
        timeout = max(0, int(wait_ms or 0))
        if timeout <= 0:
            return False
        stopped = bool(self.wait(timeout))
        if not stopped:
            self.status_update.emit(
                "🛑 Cancellation requested; waiting for the active operation to reach a safe stopping point."
            )
        return stopped

    def skip_current_tracking_video(self, video_name: str = ""):
        """Request that the running tracker skip the current video inference."""
        self.status_update.emit("⏭️ Skipping current tracking video...")
        self._skip_current_video_event.request(video_name)
        self.tool_status.emit(
            "tracking_and_pose_estimation",
            "running",
            '{"type":"tracking_progress","stage":"skip_requested","skippable":false}',
        )

    def run(self):
        """Execute graph in thread"""
        old_stdout = None
        self._finished_emitted = False
        self.last_status = "running"
        self.last_error = None
        self.last_outcome = None
        try:
            set_current_cancel_event(self._cancel_event)
            set_current_skip_video_event(self._skip_current_video_event)
            old_stdout = sys.stdout
            sys.stdout = _ProgressTeeOutput(old_stdout, self.progress_update.emit, self.tool_status.emit)
            with capture_tracking_progress(
                self._handle_tracking_progress,
                verbose_diagnostics=self._tracking_verbose_diagnostics(),
            ):
                if self._anchor_review_resume is not None:
                    outcome = self._run_anchor_review_resume()
                elif self._discovery_config is not None:
                    outcome = self._run_discovery_mode()
                else:
                    outcome = run_turn(
                        self.messages,
                        self.analysis_data,
                        model=self.model_option,
                        settings=self.settings or {},
                        sink=self._handle_runtime_event,
                        cancel_event=self._cancel_event,
                        skip_video_event=self._skip_current_video_event,
                        recursion_limit=self._recursion_limit(),
                    )
            self.last_status = outcome.status
            self.last_error = outcome.error
            self.last_outcome = outcome
            self.analysis_data = outcome.analysis_data
            self.analysis_data_updated.emit(self._analysis_data_snapshot(outcome.analysis_data))
        except ExecutionCancelled as exc:
            # Shared runtime functions normally convert cooperative cancellation
            # into a RunOutcome. Keep this guard for unexpected cancellation
            # raised by a custom/injected runtime.
            self.last_status = "cancelled"
            self.last_error = str(exc)
            self.status_update.emit("🛑 Analysis stopped")
        except (Exception, SystemExit) as e:
            self.last_status = "error"
            error_msg = user_facing_runtime_error(e)
            self.last_error = error_msg
            self.error_occurred.emit(error_msg)
            self.status_update.emit(f"❌ Error: {error_msg}")
        finally:
            self._active_tools.clear()
            clear_current_cancel_event()
            clear_current_skip_video_event()
            if old_stdout is not None:
                sys.stdout = old_stdout
            self._emit_finished_once()

    def _emit_finished_once(self) -> None:
        if self._finished_emitted:
            return
        self._finished_emitted = True
        self.run_finished.emit()

    def _run_anchor_review_resume(self) -> RunOutcome:
        """Delegate reviewed-anchor continuation to the shared runtime."""
        return run_anchor_review_resume(
            self.analysis_data,
            self._anchor_review_resume,
            retry_request=self._anchor_review_retry_request,
            sink=self._handle_runtime_event,
            cancel_event=self._cancel_event,
            skip_video_event=self._skip_current_video_event,
        )
