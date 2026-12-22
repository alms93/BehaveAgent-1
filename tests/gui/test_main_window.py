"""Main window, experiments and the analysis worker."""

import base64
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from langchain_core.messages import AIMessage, HumanMessage

import interactive_tools
from behaveagent_qt.main_window import MainWindow
from behaveagent_qt.utils.experiment import ExperimentManager
from behaveagent_qt.utils.session import save_session
from behaveagent_qt.workers.graph_worker import GraphWorker
from core.agent_runtime import RunOutcome, RuntimeEvent
from core.discovery import DiscoveryConfig
from core.session_runtime import SessionRuntime
from core.tracking_progress import emit_tracking_progress, tracking_diagnostic

# Autosave


class _SettingsStub:
    def get(self, key, default=None):
        if key == "session/autosave_enabled":
            return True
        if key == "session/autosave_filename":
            return "autosave.json"
        return default

    def save_window_state(self, geometry, state, maximized):
        pass

    def sync(self):
        pass


class _ExperimentManagerStub:
    def __init__(self):
        self.updated = []

    def update_last_accessed(self, experiment_id):
        self.updated.append(experiment_id)


class _StatusBarStub:
    def __init__(self):
        self.messages = []

    def showMessage(self, message):
        self.messages.append(message)


class _ChatPanelStub:
    def __init__(self):
        self.messages = []
        self.request_load_messages = _SignalStub()

    def finalize_streaming_assistant_message(self, *args, **kwargs):
        return False

    def finalize_running_tools(self, status, details):
        pass

    def hide_progress(self):
        pass

    def add_message(self, role, content, message_id=None):
        self.messages.append((role, content, message_id))

    def discard_streaming_assistant_message(self):
        pass

    def add_tool_status(self, tool_name, status, details):
        pass

    def update_token_usage_display(self, *args, **kwargs):
        pass


class _SignalStub:
    def __init__(self):
        self.emitted = []

    def emit(self, value):
        self.emitted.append(value)


class _VideoGalleryStub:
    def add_generated_videos(self, analysis_data):
        pass


class _ButtonStub:
    def __init__(self):
        self.enabled = None

    def setEnabled(self, enabled):
        self.enabled = enabled


class _GraphWorkerStub:
    def __init__(self, *, running=False):
        self.stopped = False
        self.running = running

    def stop(self):
        self.stopped = True

    def isRunning(self):
        return self.running

    def wait(self, timeout):
        return True


class _ReportPanelStub:
    def __init__(self):
        self.cleared = False

    def clear_artifacts(self):
        self.cleared = True


class _CloseEventStub:
    def __init__(self):
        self.accepted = False
        self.ignored = False

    def accept(self):
        self.accepted = True

    def ignore(self):
        self.ignored = True


def _window_for_autosave(tmp_path, messages):
    window = MainWindow.__new__(MainWindow)
    window.current_experiment_id = "VR_ball2"
    window.final_state = {
        "messages": messages,
        "analysis_data": {"analysis_context": {}},
    }
    window._seen_stream_message_keys = set()
    window._close_after_worker_stops = False
    window._switch_after_worker_stops = False
    window.settings = _SettingsStub()
    window.experiment_manager = _ExperimentManagerStub()
    window.status_bar = _StatusBarStub()
    window.chat_panel = _ChatPanelStub()
    window.video_gallery = _VideoGalleryStub()
    window.discovery_button = _ButtonStub()
    window._get_autosave_session_path = lambda: str(tmp_path / "autosave.json")
    window._extract_plots_from_messages = lambda: None
    window._apply_latest_overlays_to_video_player = lambda: None
    window._maybe_run_anchor_review = lambda: None
    window._drain_pending_user_messages = lambda: None
    window.saveGeometry = lambda: b""
    window.saveState = lambda: b""
    window.isMaximized = lambda: False
    window.graph_worker = _GraphWorkerStub()
    return window


def _message_contents(session_path):
    payload = json.loads(session_path.read_text())
    return [message.get("content") for message in payload.get("messages", [])]


def test_analysis_finished_autosaves_current_messages(tmp_path, monkeypatch):
    window = _window_for_autosave(
        tmp_path,
        [HumanMessage(content="run analysis"), AIMessage(content="done")],
    )
    monkeypatch.setattr("behaveagent_qt.main_window.QTimer.singleShot", lambda *args, **kwargs: None)

    MainWindow._on_analysis_finished(window)

    payload = json.loads((tmp_path / "autosave.json").read_text())
    assert [message["type"] for message in payload["messages"]] == ["human", "ai"]
    assert window.experiment_manager.updated == ["VR_ball2"]


def test_autosave_does_not_overwrite_existing_messages_with_empty_state(tmp_path):
    session_path = tmp_path / "autosave.json"
    save_session(
        str(session_path),
        {
            "messages": [HumanMessage(content="keep this")],
            "analysis_data": {"analysis_context": {}},
        },
    )
    window = _window_for_autosave(tmp_path, [])

    saved = MainWindow._autosave_current_session(window, "autosaving empty state")

    payload = json.loads(session_path.read_text())
    assert saved is False
    assert [message["content"] for message in payload["messages"]] == ["keep this"]


def test_close_event_uses_guarded_autosave(tmp_path):
    session_path = tmp_path / "autosave.json"
    save_session(
        str(session_path),
        {
            "messages": [HumanMessage(content="saved before close")],
            "analysis_data": {"analysis_context": {}},
        },
    )
    window = _window_for_autosave(tmp_path, [])
    event = _CloseEventStub()

    MainWindow.closeEvent(window, event)

    payload = json.loads(session_path.read_text())
    assert event.accepted is True
    assert window.graph_worker.stopped is False
    assert [message["content"] for message in payload["messages"]] == ["saved before close"]


def test_close_event_waits_for_running_worker_before_autosave(
    tmp_path,
    monkeypatch,
):
    window = _window_for_autosave(
        tmp_path,
        [HumanMessage(content="state still owned by worker")],
    )
    window.graph_worker = _GraphWorkerStub(running=True)
    event = _CloseEventStub()
    timers = []
    monkeypatch.setattr(
        "behaveagent_qt.main_window.QTimer.singleShot",
        lambda delay, callback: timers.append((delay, callback)),
    )

    MainWindow.closeEvent(window, event)

    assert event.ignored is True
    assert event.accepted is False
    assert window.graph_worker.stopped is True
    assert window._close_after_worker_stops is True
    assert not (tmp_path / "autosave.json").exists()
    assert timers and timers[0][0] == 50


def test_experiment_switch_is_deferred_while_worker_owns_state(tmp_path):
    window = _window_for_autosave(
        tmp_path,
        [HumanMessage(content="finish current experiment first")],
    )
    window.graph_worker = _GraphWorkerStub(running=True)
    window._pending_user_messages = []
    window._accept_worker_signals = True
    window._switch_after_worker_stops = False

    MainWindow._begin_experiment_switch(window, "other_experiment")

    assert window.graph_worker.stopped is True
    assert window._switch_after_worker_stops is True
    assert window._pending_switch_experiment_id == "other_experiment"
    assert window._accept_worker_signals is True
    assert not (tmp_path / "autosave.json").exists()


def test_cancelled_experiment_switch_leaves_run_and_queue_untouched(
    tmp_path,
    monkeypatch,
):
    from PyQt6.QtWidgets import QDialog

    window = _window_for_autosave(
        tmp_path,
        [HumanMessage(content="active run in progress")],
    )
    window.graph_worker = _GraphWorkerStub(running=True)
    window._pending_user_messages = ["queued prompt"]
    window._accept_worker_signals = True
    window._switch_after_worker_stops = False

    class _CancelledDialog:
        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(
        "behaveagent_qt.main_window.ExperimentDialog",
        _CancelledDialog,
    )

    MainWindow._switch_experiment(window)

    assert window.graph_worker.stopped is False
    assert window._pending_user_messages == ["queued prompt"]
    assert window._accept_worker_signals is True
    assert window._switch_after_worker_stops is False
    assert not (tmp_path / "autosave.json").exists()


def test_reselecting_current_experiment_does_not_stop_the_run(
    tmp_path,
    monkeypatch,
):
    from PyQt6.QtWidgets import QDialog

    window = _window_for_autosave(
        tmp_path,
        [HumanMessage(content="active run in progress")],
    )
    window.graph_worker = _GraphWorkerStub(running=True)
    window._pending_user_messages = ["queued prompt"]
    window._accept_worker_signals = True
    window._switch_after_worker_stops = False

    class _SameExperimentDialog:
        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return QDialog.DialogCode.Accepted

        def get_selected_experiment_id(self):
            return "VR_ball2"

    monkeypatch.setattr(
        "behaveagent_qt.main_window.ExperimentDialog",
        _SameExperimentDialog,
    )

    MainWindow._switch_experiment(window)

    assert window.graph_worker.stopped is False
    assert window._pending_user_messages == ["queued prompt"]
    assert window._accept_worker_signals is True
    assert window._switch_after_worker_stops is False


def test_drain_waits_for_pending_pointing_review(tmp_path, monkeypatch):
    window = _window_for_autosave(tmp_path, [])
    window._pending_user_messages = ["next prompt"]
    window._handling_anchor_review = False
    window._handling_pointing_review = False
    window._modal_config_dialog_open = False
    window.final_state["analysis_data"]["pending_actions"] = {
        "pointing_review": {"pointing_review_required": True}
    }
    retries = []
    monkeypatch.setattr(
        "behaveagent_qt.main_window.QTimer.singleShot",
        lambda delay, callback: retries.append((delay, callback)),
    )
    handled = []
    window._on_user_message = handled.append

    MainWindow._drain_pending_user_messages(window)

    assert handled == []
    assert window._pending_user_messages == ["next prompt"]
    assert retries and retries[0][0] == 200

    retries.clear()
    window.final_state["analysis_data"]["pending_actions"] = {}
    MainWindow._drain_pending_user_messages(window)

    assert handled == ["next prompt"]
    assert window._pending_user_messages == []


def test_drain_waits_while_modal_config_dialog_is_open(tmp_path, monkeypatch):
    window = _window_for_autosave(tmp_path, [])
    window._pending_user_messages = ["next prompt"]
    window._handling_anchor_review = False
    window._handling_pointing_review = False
    window._modal_config_dialog_open = True
    window.final_state["analysis_data"]["pending_actions"] = {}
    retries = []
    monkeypatch.setattr(
        "behaveagent_qt.main_window.QTimer.singleShot",
        lambda delay, callback: retries.append((delay, callback)),
    )
    handled = []
    window._on_user_message = handled.append

    MainWindow._drain_pending_user_messages(window)

    assert handled == []
    assert window._pending_user_messages == ["next prompt"]
    assert retries and retries[0][0] == 200


def test_sessions_dir_resolves_relative_setting_against_repo_root():
    from pathlib import Path

    import behaveagent_qt.utils.settings as settings_module

    repo_root = Path(settings_module.__file__).resolve().parents[2]
    window = MainWindow.__new__(MainWindow)
    window.settings = _SettingsStub()

    assert MainWindow._sessions_dir(window) == str(repo_root / "conversation_histories")


def test_manual_session_load_is_blocked_while_worker_owns_state(tmp_path):
    window = _window_for_autosave(
        tmp_path,
        [HumanMessage(content="do not overwrite active state")],
    )
    window.graph_worker = _GraphWorkerStub(running=True)
    window._pending_user_messages = []
    window._accept_worker_signals = True

    ready = MainWindow._prepare_for_session_experiment_load(
        window,
        window.current_experiment_id,
    )

    assert ready is False
    assert window.graph_worker.stopped is True
    assert window.current_experiment_id == "VR_ball2"
    assert window._accept_worker_signals is True


def test_message_received_autosaves_appended_message(tmp_path):
    window = _window_for_autosave(tmp_path, [HumanMessage(content="request")])

    MainWindow._on_message_received(window, AIMessage(content="partial answer"))

    payload = json.loads((tmp_path / "autosave.json").read_text())
    assert [message["content"] for message in payload["messages"]] == ["request", "partial answer"]


def test_unchanged_gallery_listing_skips_rebuild(tmp_path):
    window = MainWindow.__new__(MainWindow)
    window.settings = _SettingsStub()
    window.current_experiment_id = None
    window._gallery_source_folders = lambda: [str(tmp_path)]
    rebuilds = []
    window._load_videos_to_gallery = lambda: rebuilds.append(True)
    (tmp_path / "video.mp4").write_bytes(b"x")
    (tmp_path / "autosave.json").write_text("{}")

    MainWindow._refresh_video_gallery_if_changed(window)
    assert rebuilds == [True]

    (tmp_path / "autosave.json").write_text('{"messages": []}')
    MainWindow._refresh_video_gallery_if_changed(window)
    assert rebuilds == [True]

    (tmp_path / "video2.mp4").write_bytes(b"y")
    MainWindow._refresh_video_gallery_if_changed(window)
    assert rebuilds == [True, True]


def test_gui_turn_uses_shared_session_transaction(tmp_path, monkeypatch):
    manager = ExperimentManager(tmp_path / "conversation_histories")
    manager.create_experiment("VR_ball2", "VR ball")
    runtime = SessionRuntime(manager)
    runtime.switch_experiment(
        "VR_ball2",
        autosave_current=False,
        autoload=False,
    )
    turn = runtime.begin_turn("inspect the video")
    answer = AIMessage(content="Inspection complete.")

    window = _window_for_autosave(tmp_path, [])
    window.experiment_manager = manager
    window.session = runtime
    window.final_state = runtime.state
    window._active_conversation_turn = turn
    window.graph_worker.last_status = "success"
    window.graph_worker.last_outcome = RunOutcome(
        status="success",
        messages=[answer],
        analysis_data=turn.baseline_state["analysis_data"],
        elapsed_s=0.01,
    )
    monkeypatch.setattr(
        "behaveagent_qt.main_window.QTimer.singleShot",
        lambda *args, **kwargs: None,
    )

    MainWindow._on_message_received(window, answer)
    MainWindow._on_analysis_finished(window)

    assert runtime.active_turn is None
    assert [message.type for message in runtime.snapshot()["messages"]] == [
        "human",
        "ai",
    ]
    payload = json.loads((tmp_path / "autosave.json").read_text())
    assert [message["type"] for message in payload["messages"]] == [
        "human",
        "ai",
    ]


def test_gui_busy_prompt_uses_shared_session_queue(tmp_path):
    manager = ExperimentManager(tmp_path / "conversation_histories")
    manager.create_experiment("VR_ball2", "VR ball")
    runtime = SessionRuntime(manager)
    runtime.switch_experiment(
        "VR_ball2",
        autosave_current=False,
        autoload=False,
    )
    window = MainWindow.__new__(MainWindow)
    window.session = runtime
    window._handling_anchor_review = False
    window.graph_worker = _GraphWorkerStub(running=True)
    window.status_bar = _StatusBarStub()

    MainWindow._on_user_message(window, "run this next")

    assert runtime.pending_prompt_count == 1
    assert runtime.queued_prompts()[0].text == "run this next"
    assert "_pending_user_messages" not in window.__dict__


def test_manual_load_switches_to_session_experiment_before_next_autosave(tmp_path, monkeypatch):
    experiments_root = tmp_path / "conversation_histories"
    manager = ExperimentManager(str(experiments_root))
    manager.create_experiment("experiment_a", "Experiment A")
    manager.create_experiment("experiment_b", "Experiment B")
    session_a = manager.get_session_path("experiment_a")
    session_b = manager.get_session_path("experiment_b")
    save_session(
        str(session_a),
        {
            "messages": [HumanMessage(content="keep experiment A")],
            "analysis_data": {"experiment_id": "experiment_a", "analysis_context": {}},
        },
    )
    save_session(
        str(session_b),
        {
            "messages": [HumanMessage(content="load experiment B")],
            "analysis_data": {"experiment_id": "experiment_b", "analysis_context": {}},
        },
    )

    window = MainWindow.__new__(MainWindow)
    window.current_experiment_id = "experiment_a"
    window.final_state = {
        "messages": [HumanMessage(content="keep experiment A")],
        "analysis_data": {"experiment_id": "experiment_a", "analysis_context": {}},
    }
    window.settings = _SettingsStub()
    window.experiment_manager = manager
    window.status_bar = _StatusBarStub()
    window.chat_panel = _ChatPanelStub()
    window.video_gallery = _VideoGalleryStub()
    window.report_panel = _ReportPanelStub()
    window.graph_worker = _GraphWorkerStub()
    window._pending_user_messages = []
    window._accept_worker_signals = True
    window._set_default_video_from_experiment_folder = lambda: None
    window._load_videos_to_gallery = lambda: None
    window._extract_plots_from_messages = lambda: None
    window._update_window_title = lambda: None

    monkeypatch.setattr(
        "behaveagent_qt.main_window.QFileDialog.getOpenFileName",
        lambda *args, **kwargs: (str(session_b), "JSON Files (*.json)"),
    )

    MainWindow._load_session(window)
    MainWindow._autosave_current_session(window, "autosaving after manual session load")

    assert window.current_experiment_id == "experiment_b"
    assert window.final_state["analysis_data"]["experiment_id"] == "experiment_b"
    assert _message_contents(session_a) == ["keep experiment A"]
    assert _message_contents(session_b) == ["load experiment B"]


def test_pending_review_request_is_autosaved_immediately(tmp_path, monkeypatch):
    window = _window_for_autosave(tmp_path, [HumanMessage(content="point corners")])
    monkeypatch.setattr("behaveagent_qt.main_window.QTimer.singleShot", lambda *args, **kwargs: None)

    class _TimerStub:
        def __init__(self):
            self.starts = 0

        def start(self):
            self.starts += 1

        def stop(self):
            pass

    window._accept_worker_signals = True
    window._autosave_timer = _TimerStub()
    window._pending_autosave_reason = None
    window._apply_experiment_context = lambda analysis_data: None
    window._announce_active_skills_if_needed = lambda analysis_data: None
    window._announce_skill_candidate_if_needed = lambda analysis_data: None
    window._active_review_lease = None

    MainWindow._on_analysis_data_updated(
        window,
        {
            "pending_actions": {
                "pointing_review": {
                    "action_type": "pointing_review",
                    "pointing_review_required": True,
                    "entries": [{"display_name": "a.mp4"}],
                }
            }
        },
    )

    assert (tmp_path / "autosave.json").exists()
    assert window._autosave_timer.starts == 0

    (tmp_path / "autosave.json").unlink()
    MainWindow._on_analysis_data_updated(window, {"run_metrics": {"calls": 1}})
    assert not (tmp_path / "autosave.json").exists()
    assert window._autosave_timer.starts == 1


# Data files


class _FakeReportPanel:
    def __init__(self):
        self.files = []
        self.images = []

    def add_file(self, file_path: str):
        self.files.append(file_path)

    def add_image(self, file_path: str):
        self.images.append(file_path)


class _FakeStatusBar:
    def __init__(self):
        self.messages = []

    def showMessage(self, message: str):
        self.messages.append(message)


def test_gallery_data_file_selection_opens_preview_without_analysis_result(tmp_path):
    from behaveagent_qt.main_window import MainWindow

    prompt_path = tmp_path / "OFT-6.1_prompt.txt"
    prompt_path.write_text("Task prompt", encoding="utf-8")

    window = MainWindow.__new__(MainWindow)
    registered = []
    previewed = []
    window._register_data_file_in_analysis_data = lambda path: registered.append(path)
    window._show_data_file_preview = lambda path: previewed.append(path)
    window.report_panel = _FakeReportPanel()
    window.status_bar = _FakeStatusBar()

    MainWindow._on_gallery_data_file_selected(window, str(prompt_path))

    assert registered == [str(prompt_path)]
    assert previewed == [str(prompt_path)]
    assert window.report_panel.files == []
    assert window.report_panel.images == []
    assert window.status_bar.messages == [f"Opened data file: {prompt_path.name}"]


def test_experiment_window_title_uses_experiment_name():
    from behaveagent_qt.main_window import MainWindow

    assert MainWindow._experiment_window_title("Discovery4") == "BehaveAgent: Discovery4"
    assert MainWindow._experiment_window_title("") == "BehaveAgent"


class _FakeChatPanel:
    def __init__(self):
        self.statuses = []

    def add_tool_status(self, tool_name, status, details):
        self.statuses.append((tool_name, status, details))


def test_tracking_progress_event_updates_overlay_state_immediately():
    from behaveagent_qt.main_window import MainWindow

    tracking_result = {
        "video_name": "video_a.mp4",
        "video_path": "/tmp/video_a.mp4",
        "labels": ["nose"],
        "coordinate_paths": {"raw": "/tmp/video_a_raw.npy"},
        "fps": 25.0,
    }
    payload = {
        "type": "tracking_progress",
        "stage": "completed_video",
        "video": "video_a.mp4",
        "tracking_result": tracking_result,
    }
    window = MainWindow.__new__(MainWindow)
    window._seen_tool_status_keys = set()
    window.chat_panel = _FakeChatPanel()
    window.final_state = {"analysis_data": {"tracking_state": {"tracking_results": {}}}}
    applied = []
    window._apply_latest_overlays_to_video_player = lambda: applied.append(True)

    MainWindow._on_tool_status(
        window,
        "tracking_and_pose_estimation",
        "running",
        json.dumps(payload),
    )

    stored = window.final_state["analysis_data"]["tracking_state"]["tracking_results"]
    assert stored["video_a.mp4"]["coordinate_paths"]["raw"] == "/tmp/video_a_raw.npy"
    assert window._latest_tracking_overlays == tracking_result
    assert applied == [True]


class _ToolStepChatPanel:
    def __init__(self):
        self.statuses = []

    def add_tool_status(self, tool_name, status, details, execution_id=None):
        self.statuses.append((tool_name, status, details))

    def discard_streaming_assistant_message(self):
        pass

    def finalize_streaming_assistant_message(self, *args, **kwargs):
        return False


def test_repeated_tool_status_displays_again_after_new_tool_call_step():
    from langchain_core.messages import AIMessage

    from behaveagent_qt.main_window import MainWindow

    skip_details = '{"type":"tracking_progress","stage":"skip_requested","skippable":false}'
    window = MainWindow.__new__(MainWindow)
    window._seen_tool_status_keys = set()
    window._seen_stream_message_keys = set()
    window.chat_panel = _ToolStepChatPanel()
    window.final_state = {"messages": [], "analysis_data": {}}
    window._schedule_autosave = lambda reason: None
    window._consume_completed_tracking_progress = lambda payload: None

    MainWindow._on_tool_status(window, "tracking_and_pose_estimation", "running", skip_details)
    MainWindow._on_tool_status(window, "tracking_and_pose_estimation", "running", skip_details)
    skip_events = [s for s in window.chat_panel.statuses if s[2] == skip_details]
    assert len(skip_events) == 1

    next_step = AIMessage(
        content="",
        tool_calls=[{"name": "tracking_and_pose_estimation", "args": {}, "id": "call-2"}],
    )
    MainWindow._on_message_received(window, next_step)
    MainWindow._on_tool_status(window, "tracking_and_pose_estimation", "running", skip_details)

    skip_events = [s for s in window.chat_panel.statuses if s[2] == skip_details]
    assert len(skip_events) == 2


# Added videos


def _write_tiny_video(path: str) -> None:
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (40, 32))
    for _ in range(5):
        writer.write(np.zeros((32, 40, 3), dtype=np.uint8))
    writer.release()


@pytest.fixture
def tiny_video(tmp_path):
    path = str(tmp_path / "tiny.avi")
    _write_tiny_video(path)
    return path


def test_process_video_upload_tolerates_partial_video_metadata(tiny_video):
    state = {
        "messages": [],
        "analysis_data": {"video_metadata": {"videos_folder": os.path.dirname(tiny_video)}},
    }
    result = interactive_tools.process_video_upload.func(state=state, video_data=tiny_video)
    assert "Error processing video" not in result
    videos = state["analysis_data"]["video_metadata"]["videos"]
    assert os.path.basename(tiny_video) in videos
    assert state["analysis_data"]["video_metadata"]["total_videos"] == 1


def test_process_video_upload_tolerates_non_dict_videos_entry(tiny_video):
    state = {
        "messages": [],
        "analysis_data": {"video_metadata": {"videos": None}},
    }
    result = interactive_tools.process_video_upload.func(state=state, video_data=tiny_video)
    assert "Error processing video" not in result
    assert os.path.basename(tiny_video) in state["analysis_data"]["video_metadata"]["videos"]


def test_process_video_upload_fresh_state_still_registers(tiny_video):
    state = {"messages": [], "analysis_data": {}}
    result = interactive_tools.process_video_upload.func(state=state, video_data=tiny_video)
    assert "Error processing video" not in result
    metadata = state["analysis_data"]["video_metadata"]
    assert metadata["total_videos"] == 1
    assert metadata["videos_folder"] == os.path.dirname(tiny_video)


def _active_state(path, root):
    return {"analysis_data": {"active_video_path": path, "experiment_root": str(root)}}


def test_invalid_upload_does_not_leave_a_temporary_file(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    response = interactive_tools.process_video_upload.func(state={}, video_data="AAAA")
    assert "Error processing video" in response
    assert not list(tmp_path.glob("*.mp4"))


def test_base64_upload_decodes_video_without_path_lookup_errors(tmp_path, tiny_video, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    encoded = base64.b64encode(Path(tiny_video).read_bytes()).decode("ascii")
    state = {"analysis_data": {"experiment_root": str(tmp_path)}}
    result = interactive_tools.process_video_upload.func(state=state, video_data=encoded)
    assert "Video loaded" in result
    uploaded = Path(state["analysis_data"]["active_video_path"])
    assert uploaded.read_bytes() == Path(tiny_video).read_bytes()


def test_derived_clip_preserves_an_odd_crop_and_requested_frame_range(tmp_path, tiny_video):
    state = _active_state(tiny_video, tmp_path)
    message, files = interactive_tools.focus_or_trim_video_segment.func(
        state, start_frame=1, end_frame=4, x=1, y=2, width=13, height=11
    )
    assert "Frames written: 3" in message
    assert state["analysis_data"]["active_video_path"] == files[0]
    capture = cv2.VideoCapture(files[0])
    try:
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 3
        ok, frame = capture.read()
        assert ok and frame.shape == (12, 14, 3)
    finally:
        capture.release()


@pytest.mark.parametrize(
    ("options", "frames"),
    [
        ({"first_n_frames": 99}, 5),
        ({"last_n_frames": 2}, 2),
        ({"start_frame": 1}, 4),
        ({"end_frame": 2}, 2),
        ({"start_sec": 0.1, "end_sec": 0.4}, 3),
        ({"x": 0, "y": 0, "width": 10, "height": 10}, 5),
    ],
)
def test_trim_modes_publish_the_complete_selection(tiny_video, tmp_path, options, frames):
    state = _active_state(tiny_video, tmp_path)
    message, files = interactive_tools.focus_or_trim_video_segment.func(state, **options)
    assert f"Frames written: {frames}" in message
    assert files == [state["analysis_data"]["active_video_path"]]
    assert state["analysis_data"]["source_video_path"] == tiny_video


def test_partial_crop_does_not_silently_trim_the_entire_frame(tmp_path, tiny_video):
    state = _active_state(tiny_video, tmp_path)
    message, files = interactive_tools.focus_or_trim_video_segment.func(
        state, first_n_frames=2, x=8, width=12
    )
    assert message.startswith("Error:") and not files
    assert state == _active_state(tiny_video, tmp_path)


def test_derived_clip_failure_keeps_existing_clip_and_active_source(tiny_video, tmp_path, monkeypatch):
    state = _active_state(tiny_video, tmp_path)
    old = tmp_path / "videos" / "tiny_first_2_frames.mp4"
    old.parent.mkdir()
    old.write_bytes(b"preserved")
    writer = Mock()
    writer.isOpened.return_value = False
    monkeypatch.setattr(cv2, "VideoWriter", lambda *_: writer)
    message, files = interactive_tools.focus_or_trim_video_segment.func(state, first_n_frames=2)
    assert message.startswith("Error:") and not files
    assert state == _active_state(tiny_video, tmp_path)
    assert old.read_bytes() == b"preserved"
    writer.release.assert_called_once()


def test_derived_clip_rejects_a_truncated_source(tiny_video, tmp_path, monkeypatch):
    capture = Mock()
    capture.get.side_effect = {
        cv2.CAP_PROP_FRAME_COUNT: 5,
        cv2.CAP_PROP_FPS: 10,
        cv2.CAP_PROP_FRAME_WIDTH: 40,
        cv2.CAP_PROP_FRAME_HEIGHT: 32,
    }.get
    capture.read.side_effect = [(True, np.zeros((32, 40, 3), np.uint8)), (False, None)]
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: capture)
    state = _active_state(tiny_video, tmp_path)
    message, files = interactive_tools.focus_or_trim_video_segment.func(state, first_n_frames=3)
    assert message.startswith("Error:") and not files
    assert state == _active_state(tiny_video, tmp_path)
    assert not list(tmp_path.rglob("*.mp4"))
    capture.release.assert_called_once()


def test_tracking_overlay_cannot_report_a_failed_encoder(tiny_video, tmp_path, monkeypatch):
    from tools.interactive.grounding_tool import GroundingTracking

    tracker = GroundingTracking.__new__(GroundingTracking)
    writer = Mock()
    writer.isOpened.return_value = False
    monkeypatch.setattr(cv2, "VideoWriter", lambda *_: writer)
    with pytest.raises(RuntimeError, match="video writer"):
        tracker.write_overlay_video(
            tiny_video, np.zeros((5, 2)), ["nose"], {"nose": (1, 2, 3)}, str(tmp_path / "overlay.mp4"), 10.0
        )
    writer.release.assert_called_once()


def test_sdk_closes_a_decoder_after_an_exception(tiny_video, monkeypatch):
    from core.analysis_sdk import AnalysisSDK

    capture = Mock()
    capture.get.return_value = 5
    capture.read.side_effect = OSError("read error")
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: capture)
    with pytest.raises(OSError, match="read error"):
        AnalysisSDK({}).load_video_frame(tiny_video, 1)
    capture.release.assert_called_once()


# Analysis worker


def test_run_completion_signal_does_not_shadow_qthread_finished():
    from PyQt6.QtCore import QThread, pyqtSignal

    assert GraphWorker.finished is QThread.finished
    assert isinstance(GraphWorker.run_finished, pyqtSignal)


def test_stop_requests_cooperative_cancellation_without_terminating_thread(
    monkeypatch,
):
    worker = GraphWorker()
    monkeypatch.setattr(worker, "isRunning", lambda: True)
    waits = []
    monkeypatch.setattr(
        worker,
        "wait",
        lambda timeout: waits.append(timeout) or False,
    )
    monkeypatch.setattr(
        worker,
        "terminate",
        lambda: pytest.fail("QThread.terminate() must not be used"),
    )

    stopped = worker.stop(wait_ms=25)

    assert stopped is False
    assert worker._stop_requested is True
    assert worker._cancel_event.is_set()
    assert waits == [25]


def test_skip_request_is_bound_to_displayed_video():
    worker = GraphWorker()

    worker.skip_current_tracking_video("mouse_a.mp4")

    assert worker._skip_current_video_event.is_set()
    assert worker._skip_current_video_event.consume("mouse_b.mp4") is False
    assert not worker._skip_current_video_event.is_set()
    worker.skip_current_tracking_video("mouse_a.mp4")
    assert worker._skip_current_video_event.consume("mouse_a.mp4") is True
    assert not worker._skip_current_video_event.is_set()


def test_unexpected_runtime_exception_finishes_once_and_records_error(
    monkeypatch,
):
    import behaveagent_qt.workers.graph_worker as worker_module

    worker = GraphWorker()
    worker.analysis_data = {"pending_actions": {}}
    monkeypatch.setattr(
        worker_module,
        "run_turn",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("runtime exploded")),
    )
    finished = []
    errors = []
    worker.run_finished.connect(lambda: finished.append(True))
    worker.error_occurred.connect(errors.append)

    worker.run()

    assert finished == [True]
    assert worker.last_status == "error"
    assert "unexpected error" in worker.last_error
    assert errors == [worker.last_error]
    assert "runtime exploded" not in errors[0]


def test_gui_error_event_drops_legacy_traceback_payload():
    worker = GraphWorker()
    errors = []
    worker.error_occurred.connect(errors.append)

    worker._handle_runtime_event(
        RuntimeEvent(
            kind="error",
            text="Friendly provider error.",
            data={"traceback": "secret raw traceback"},
        )
    )

    assert errors == ["Friendly provider error."]


def test_discovery_execution_delegates_to_shared_runtime(monkeypatch):
    import behaveagent_qt.workers.graph_worker as worker_module

    worker = GraphWorker()
    worker.analysis_data = {"pending_actions": {}}
    worker.model_option = "test-model"
    worker.settings = {"agent/recursion_limit": 77}
    worker._discovery_config = DiscoveryConfig(goal="inspect").normalized()
    captured = {}

    def fake_discovery(analysis_data, **kwargs):
        captured["analysis_data"] = analysis_data
        captured.update(kwargs)
        return RunOutcome(
            status="blocked",
            messages=[],
            analysis_data={"pending_actions": {"definition": {"term": "x"}}},
            elapsed_s=0.1,
        )

    monkeypatch.setattr(worker_module, "run_discovery", fake_discovery)
    finished = []
    worker.run_finished.connect(lambda: finished.append(True))

    worker.run()

    assert captured["model"] == "test-model"
    assert captured["config"].goal == "inspect"
    assert captured["recursion_limit"] == 77
    assert captured["cancel_event"] is worker._cancel_event
    assert "stream_factory" not in captured
    assert worker.last_status == "blocked"
    assert worker.analysis_data["pending_actions"]["definition"]["term"] == "x"
    assert finished == [True]


def test_gui_turn_leaves_backend_selection_to_shared_runtime(monkeypatch):
    import behaveagent_qt.workers.graph_worker as worker_module

    worker = GraphWorker()
    worker.messages = []
    worker.analysis_data = {"pending_actions": {}}
    worker.model_option = "gpt-test"
    worker.settings = {"agent/runtime": "codex_subscription"}
    captured = {}

    def fake_run_turn(messages, analysis_data, **kwargs):
        captured["messages"] = messages
        captured["analysis_data"] = analysis_data
        captured.update(kwargs)
        return RunOutcome(
            status="success",
            messages=[],
            analysis_data=analysis_data,
            elapsed_s=0.1,
        )

    monkeypatch.setattr(worker_module, "run_turn", fake_run_turn)

    worker.run()

    assert captured["settings"]["agent/runtime"] == "codex_subscription"
    assert "stream_factory" not in captured
    assert worker.last_status == "success"


@pytest.mark.parametrize(
    ("verbose", "expected_output"),
    [(False, ""), (True, "raw tracker detail\n")],
)
def test_gui_uses_shared_tracking_progress_and_diagnostic_policy(
    monkeypatch,
    capsys,
    verbose,
    expected_output,
):
    import behaveagent_qt.workers.graph_worker as worker_module

    worker = GraphWorker()
    worker.analysis_data = {"pending_actions": {}}
    worker.settings = {"tracking/verbose_diagnostics": verbose}
    progress = []
    worker.tool_status.connect(lambda tool, status, details: progress.append((tool, status, details)))

    def fake_run_turn(*_args, **_kwargs):
        emit_tracking_progress(
            "initial_grounding",
            grounding_stage="segmenting_anchors",
            current=3,
            total=10,
        )
        tracking_diagnostic("raw tracker detail")
        return RunOutcome(
            status="success",
            messages=[],
            analysis_data={},
            elapsed_s=0.1,
        )

    monkeypatch.setattr(worker_module, "run_turn", fake_run_turn)

    worker.run()

    assert capsys.readouterr().out == expected_output
    assert len(progress) == 1
    tool, status, details = progress[0]
    assert tool == "tracking_and_pose_estimation"
    assert status == "running"
    assert '"grounding_stage": "segmenting_anchors"' in details
    assert "[tracking-ui]" not in details


def test_anchor_resume_refuses_busy_worker_without_overwriting_inputs(
    monkeypatch,
):
    worker = GraphWorker()
    original_request = {"entries": [{"review_bundle_path": "old"}]}
    original_state = {"pending_actions": {"anchor_review": {"old": True}}}
    original_cancel = worker._cancel_event
    worker._anchor_review_resume = original_request
    worker.analysis_data = original_state
    monkeypatch.setattr(worker, "isRunning", lambda: True)

    started = worker.execute_anchor_review_resume(
        {"entries": [{"review_bundle_path": "new"}]},
        {"pending_actions": {}},
    )

    assert started is False
    assert worker._anchor_review_resume is original_request
    assert worker.analysis_data is original_state
    assert worker._cancel_event is original_cancel


def test_anchor_resume_error_emits_original_durable_retry_request(
    monkeypatch,
):
    import tools.interactive.tracking_review as review_module

    worker = GraphWorker()
    source_request = {
        "anchor_review_required": True,
        "entries": [{"anchor_coords_path": "source.npy"}],
    }
    reviewed_request = {
        **source_request,
        "entries": [
            {
                "anchor_coords_path": "source.npy",
                "reviewed_anchor_path": "review-owned.npy",
            }
        ],
    }
    worker.analysis_data = {"pending_actions": {}}
    worker._anchor_review_resume = reviewed_request
    worker._anchor_review_retry_request = source_request
    monkeypatch.setattr(
        review_module,
        "resume_tracking_from_anchor_review",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("resume failed")),
    )

    worker.run()

    assert worker.last_status == "error"
    assert worker.analysis_data["pending_actions"]["anchor_review"] == source_request
