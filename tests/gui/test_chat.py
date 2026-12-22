"""Chat messages, cards and tracking progress."""

import html
import json
from unittest.mock import Mock

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from behaveagent_qt.widgets.modern_chat_panel import ChatPanelBridge, ModernChatPanel

# Chat messages


def _panel() -> ModernChatPanel:
    return ModernChatPanel.__new__(ModernChatPanel)


def test_key_prompt_cancellation_preserves_draft_without_sending_or_echoing():
    from unittest.mock import Mock

    from PyQt6.QtWidgets import QApplication, QTextEdit, QWidget

    app = QApplication.instance() or QApplication([])
    panel = _panel()
    QWidget.__init__(panel)
    panel.message_input = QTextEdit(panel)
    panel.message_input.setPlainText("  my draft  ")
    panel.add_message = Mock()
    panel.before_send = Mock(return_value=False)
    sent = []
    panel.message_sent.connect(sent.append)
    panel._send_message()
    panel.send_programmatic_message("programmatic")
    assert panel.message_input.toPlainText() == "  my draft  "
    assert not sent
    panel.add_message.assert_not_called()
    panel.before_send.return_value = True
    panel._send_message()
    assert sent == ["my draft"]
    assert panel.message_input.toPlainText() == ""
    panel.add_message.assert_called_once()
    panel.close()
    app.processEvents()


def test_fenced_code_renders_original_characters_without_double_escaping():
    rendered = _panel()._markdown_to_html('```python\nif a < b and c & d:\n    s = "x"\n```')

    assert "if a &lt; b and c &amp; d:" in rendered
    assert "&amp;lt;" not in rendered
    assert "&amp;amp;" not in rendered


def test_inline_code_renders_original_characters():
    rendered = _panel()._markdown_to_html("Use `<b>` to bold text")

    assert "<code>&lt;b&gt;</code>" in rendered
    assert "&amp;lt;" not in rendered


def test_raw_html_outside_code_stays_escaped():
    rendered = _panel()._markdown_to_html("hello <script>alert(1)</script> world")

    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered


def test_unclosed_trailing_fence_stays_inert():
    rendered = _panel()._markdown_to_html("```python\n<script>alert(1)</script>")

    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered


def test_plain_ampersand_renders_as_single_entity():
    rendered = _panel()._markdown_to_html("AT&T runs the maze")

    assert "AT&amp;T" in rendered
    assert "&amp;amp;" not in rendered


def test_skip_tracking_button_escapes_video_names_with_apostrophes():
    panel = _panel()
    panel._tracking_progress_state = {}
    progress = {
        "type": "tracking_progress",
        "stage": "inference",
        "video": "mia's video.mp4",
        "current": 1,
        "total": 10,
        "skippable": True,
    }

    rendered = panel._tracking_progress_html(progress)

    assert "requestSkipTrackingVideo(&quot;mia&#x27;s video.mp4&quot;, this)" in rendered
    assert "requestSkipTrackingVideo(\"mia's" not in rendered


def test_stop_button_escapes_tool_names_with_apostrophes():
    scripts = []

    class _FakePage:
        def runJavaScript(self, script, callback=None):
            scripts.append(script)

    class _FakeChatView:
        def page(self):
            return _FakePage()

    panel = _panel()
    panel._tool_execution_counter = 0
    panel._running_tool_ids = {}
    panel._anonymous_running_tool_ids = {}
    panel._tool_call_status_ids = {}
    panel.current_tool_status = {}
    panel._tracking_progress_state = {}
    panel._page_loaded = True
    panel.chat_view = _FakeChatView()

    panel.add_tool_status("mia's_tool", "running", "working")

    assert "&#x27;" in scripts[-1]
    assert "requestStopTool(&quot;" in scripts[-1]


def test_model_choice_buttons_escape_model_ids_with_apostrophes():
    panel = _panel()
    payload = {
        "video_name": "video.mp4",
        "candidates": [
            {
                "id": "mia's_model",
                "title": "Mia's model",
                "match_score": 3,
            },
            {
                "id": "other_model",
                "title": "Other model",
                "match_score": 1,
            },
        ],
    }

    rendered = panel._tracking_model_decision_html(payload)

    assert "chooseTrackingModelAction(&quot;use saved model mia&#x27;s_model&quot;, this)" in rendered
    assert 'chooseTrackingModelAction("use saved model mia\'s_model"' not in rendered


def test_artifact_table_links_escape_paths_with_apostrophes():
    panel = _panel()

    rendered = panel._artifact_table_html(["/tmp/mia's plot.png"])

    assert "requestRevealArtifact(&quot;/tmp/mia&#x27;s plot.png&quot;)" in rendered
    assert "requestRevealArtifact(\"/tmp/mia's" not in rendered
    assert "artifact-link" in rendered


def test_copy_bridge_slot_emits_the_copy_signal():
    from PyQt6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    bridge = ChatPanelBridge()
    received = []
    bridge.copy_text_requested.connect(received.append)

    bridge.copyText("print('hi')")

    assert received == ["print('hi')"]


def test_copy_handler_sets_the_application_clipboard():
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    panel = _panel()

    panel._on_copy_text_requested("copied text")

    assert app.clipboard().text() == "copied text"


def test_reveal_bridge_slot_emits_the_artifact_signal():
    from PyQt6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    bridge = ChatPanelBridge()
    received = []
    bridge.artifact_clicked.connect(received.append)

    bridge.revealArtifact("/tmp/plot.png")

    assert received == ["/tmp/plot.png"]


def test_chat_embeds_its_assets_independently_of_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    html = _panel()._get_chat_html()
    assert 'src="qrc:///qtwebchannel/qwebchannel.js"' in html
    assert 'id="messages"' in html
    assert "function requestStopTool(" in html
    assert "function initCopyButtons(" in html
    assert ".message-content" in html
    assert 'src="chat.js"' not in html
    assert "$styles" not in html and "$script" not in html


def test_linked_plots_are_embedded_from_the_experiment_folder(tmp_path):
    from PyQt6.QtGui import QColor, QPixmap
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    picture = QPixmap(40, 20)
    picture.fill(QColor("red"))
    (tmp_path / "plots").mkdir()
    assert picture.save(str(tmp_path / "plots" / "speed plot.png"))
    panel = _panel()
    panel.__dict__["image_root"] = lambda: str(tmp_path)

    def render(link):
        return panel._inline_local_images(panel._markdown_to_html(f"![Speed]({link})"))

    absolute = str(tmp_path / "plots" / "speed%20plot.png")
    for link in ("plots/speed%20plot.png", absolute, f"file://{absolute}", f"sandbox:{absolute}"):
        rendered = render(link)
        assert 'src="data:image/png;base64,' in rendered and 'alt="Speed"' in rendered
    assert "Image not found: plots/none.png" in render("plots/none.png")
    assert app is not None


# Model cards


def test_tracking_model_preview_thumbnail_is_clickable_when_preview_path_exists(tmp_path):
    from behaveagent_qt.widgets.modern_chat_panel import ModernChatPanel

    preview_path = tmp_path / "model_preview.png"
    preview_path.write_bytes(b"png")

    panel = ModernChatPanel.__new__(ModernChatPanel)
    panel._tool_thumbnail_data_uri = lambda path, width=180, height=120: "data:image/png;base64,abc"

    rendered = ModernChatPanel._tracking_model_decision_html(
        panel,
        {
            "video_name": "mouse.mp4",
            "candidates": [
                {
                    "id": "model-a",
                    "title": "Model A",
                    "preview_path": str(preview_path),
                    "landmark_warning": "Check <ear> and <leg>.",
                }
            ],
        },
    )

    unescaped = html.unescape(rendered)
    assert "openTrackingModelPreview" in unescaped
    assert json.dumps(str(preview_path)) in unescaped
    assert "model-choice-preview-clickable" in rendered
    assert "Check &lt;ear&gt; and &lt;leg&gt;." in rendered
    assert "Check <ear>" not in rendered


def test_no_compatible_model_renders_train_fresh_decision():
    from behaveagent_qt.widgets.modern_chat_panel import ModernChatPanel

    panel = ModernChatPanel.__new__(ModernChatPanel)
    rendered = ModernChatPanel._tracking_model_decision_html(
        panel,
        {
            "type": "tracking_model_decision",
            "video_name": "mouse.mp4",
            "candidates": [],
            "actions": ["train_fresh", "other"],
            "reason": "no_compatible_saved_model",
        },
    )

    assert "No compatible saved model found" in rendered
    assert "Train fresh" in rendered
    assert "Something else" in rendered
    assert ">Use</button>" not in rendered
    assert ">Fine-tune</button>" not in rendered


# Tracking progress


def test_tracking_progress_history_keeps_multiple_iterations_per_epoch():
    panel = ModernChatPanel.__new__(ModernChatPanel)
    panel._tracking_progress_state = {}

    first = panel._merge_tracking_progress(
        {
            "type": "tracking_progress",
            "stage": "training",
            "training_phase": "crop_pose",
            "epoch": 1,
            "epochs": 5,
            "iteration": 1,
            "iterations": 20,
            "loss": 1.0,
        }
    )
    second = panel._merge_tracking_progress(
        {
            "type": "tracking_progress",
            "stage": "training",
            "training_phase": "crop_pose",
            "epoch": 1,
            "epochs": 5,
            "iteration": 2,
            "iterations": 20,
            "loss": 0.8,
        }
    )

    assert first["loss_history_by_phase"]["crop_pose"][0]["iteration"] == 1
    history = second["loss_history_by_phase"]["crop_pose"]
    assert [item["iteration"] for item in history] == [1, 2]
    assert [item["loss"] for item in history] == [1.0, 0.8]


def test_tracking_progress_html_reports_iteration_and_epoch():
    panel = ModernChatPanel.__new__(ModernChatPanel)
    panel._tracking_progress_state = {}
    progress = {
        "type": "tracking_progress",
        "stage": "training",
        "training_phase": "crop_pose",
        "current": 2,
        "total": 20,
        "epoch": 1,
        "epochs": 5,
        "iteration": 2,
        "iterations": 20,
        "loss": 0.8,
        "loss_history_by_phase": {
            "crop_pose": [
                {"epoch": 1, "iteration": 1, "loss": 1.0},
                {"epoch": 1, "iteration": 2, "loss": 0.8},
            ]
        },
    }

    html = panel._tracking_progress_html(progress)

    assert "iter 2/20" in html
    assert "epoch 1/5" in html
    assert "Loss / iteration" in html


def test_tracking_progress_html_reports_grounding_substage():
    panel = ModernChatPanel.__new__(ModernChatPanel)
    panel._tracking_progress_state = {}

    progress = panel._merge_tracking_progress(
        {
            "type": "tracking_progress",
            "stage": "initial_grounding",
            "grounding_stage": "grounding_keypoints",
            "video": "mouse.mp4",
            "current": 20,
            "total": 40,
        }
    )
    html = panel._tracking_progress_html(progress)

    assert "Grounding keypoints" in html
    assert "50%" in html
    assert progress["video_status"]["mouse.mp4"] == "active"


def test_tracking_progress_html_renders_neurosam_with_shared_meter():
    panel = ModernChatPanel.__new__(ModernChatPanel)
    panel._tracking_progress_state = {}

    progress = panel._merge_tracking_progress(
        {
            "type": "tracking_progress",
            "stage": "initial_grounding",
            "grounding_stage": "segmenting_video",
            "video": "mouse.mp4",
            "current": 25,
            "total": 100,
        }
    )
    html = panel._tracking_progress_html(progress)

    assert "NeuroSAM segmentation" in html
    assert "25%" in html
    assert "tracking-progress-track" in html


def test_finalize_running_tools_terminalizes_each_running_tool(monkeypatch):
    panel = ModernChatPanel.__new__(ModernChatPanel)
    panel._running_tool_ids = {
        "python_repl_tool": ["tool_python_repl_tool_1"],
        "visual_inspect_tool": ["tool_visual_inspect_tool_2"],
    }
    panel.current_tool_status = {}
    calls = []

    def fake_add_tool_status(tool_name, status, details, execution_id=None, terminal=False):
        calls.append((tool_name, status, details, terminal))
        panel._running_tool_ids.pop(tool_name, None)

    monkeypatch.setattr(panel, "add_tool_status", fake_add_tool_status)

    panel.finalize_running_tools("completed", "Run finished.")

    assert calls == [
        ("python_repl_tool", "completed", "Run finished.", True),
        ("visual_inspect_tool", "completed", "Run finished.", True),
    ]
    assert panel._running_tool_ids == {}


class _FakePage:
    def __init__(self, scripts):
        self._scripts = scripts

    def runJavaScript(self, script, callback=None):
        self._scripts.append(script)


class _FakeChatView:
    def __init__(self, scripts):
        self._page = _FakePage(scripts)

    def page(self):
        return self._page


def _live_panel(scripts):
    panel = ModernChatPanel.__new__(ModernChatPanel)
    panel._tool_execution_counter = 0
    panel._running_tool_ids = {}
    panel._anonymous_running_tool_ids = {}
    panel._tool_call_status_ids = {}
    panel.current_tool_status = {}
    panel._tracking_progress_state = {}
    panel._pending_scripts = []
    panel._page_loaded = True
    panel.chat_view = _FakeChatView(scripts)
    return panel


def test_placeholder_details_never_replace_tool_intent_subtitle():
    panel = _live_panel([])

    panel.add_tool_status("demo_tool", "running", "Grounding 2 targets")
    tool_id = next(iter(panel.current_tool_status))
    panel.add_tool_status("demo_tool", "running", "Preparing to execute...", execution_id="call-1")

    assert panel._tool_call_status_ids["call-1"] == tool_id
    assert panel.current_tool_status[tool_id]["details"] == "Grounding 2 targets"


def test_terminal_repl_error_renders_as_error_not_self_correction():
    scripts = []
    panel = _live_panel(scripts)

    panel.add_tool_status("python_repl_tool", "running", "Crunching data", execution_id="call-1")
    panel.finalize_running_tools("error", "Run ended with an error.")

    assert "self-correction" not in scripts[-1]
    assert "Run ended with an error." in scripts[-1]


def test_mid_run_repl_error_still_renders_as_self_correction():
    scripts = []
    panel = _live_panel(scripts)

    panel.add_tool_status("python_repl_tool", "running", "Crunching data", execution_id="call-1")
    panel.add_tool_status("python_repl_tool", "error", "Traceback: boom", execution_id="call-1")

    assert "self-correction" in scripts[-1]


def test_tool_card_identity_uses_call_id_for_repeated_tool_executions():
    panel = ModernChatPanel.__new__(ModernChatPanel)
    panel._tool_execution_counter = 0
    panel._running_tool_ids = {}
    panel._anonymous_running_tool_ids = {}
    panel._tool_call_status_ids = {}
    panel.current_tool_status = {}

    first_running = panel._resolve_tool_status_id("python_repl_tool", "running", "call-1")
    first_completed = panel._resolve_tool_status_id("python_repl_tool", "completed", "call-1")
    second_running = panel._resolve_tool_status_id("python_repl_tool", "running", "call-2")
    second_completed = panel._resolve_tool_status_id("python_repl_tool", "completed", "call-2")

    assert first_running == first_completed
    assert second_running == second_completed
    assert first_running != second_running


def test_tool_card_identity_separates_same_tool_calls_in_one_batch():
    panel = ModernChatPanel.__new__(ModernChatPanel)
    panel._tool_execution_counter = 0
    panel._running_tool_ids = {}
    panel._anonymous_running_tool_ids = {}
    panel._tool_call_status_ids = {}
    panel.current_tool_status = {}

    anonymous_started = panel._resolve_tool_status_id("python_repl_tool", "running")
    first_call = panel._resolve_tool_status_id("python_repl_tool", "running", "call-1")
    second_call = panel._resolve_tool_status_id("python_repl_tool", "running", "call-2")

    assert first_call == anonymous_started
    assert second_call != first_call


def test_parallel_same_tool_cards_all_reach_terminal_state():
    scripts = []
    panel = _live_panel(scripts)

    panel.add_tool_status("python_repl_tool", "running", "first", execution_id="call-1")
    panel.add_tool_status("python_repl_tool", "running", "second", execution_id="call-2")
    first_id = panel._tool_call_status_ids["call-1"]
    second_id = panel._tool_call_status_ids["call-2"]
    assert panel._running_tool_ids["python_repl_tool"] == [first_id, second_id]

    panel.add_tool_status("python_repl_tool", "completed", "done", execution_id="call-2")
    assert panel._running_tool_ids["python_repl_tool"] == [first_id]

    panel.finalize_running_tools("cancelled", "Run stopped by user.")

    assert panel._running_tool_ids == {}
    assert panel.current_tool_status[first_id]["status"] == "cancelled"
    assert panel.current_tool_status[second_id]["status"] == "completed"


def test_tool_details_truncation_never_bisects_html_entities():
    scripts = []
    panel = _live_panel(scripts)

    details = ("a" * 149) + "<b>bold</b>"
    panel.add_tool_status("demo_tool", "completed", details, execution_id="call-1")

    assert "a&lt;..." in scripts[-1]
    assert "a&..." not in scripts[-1]


def test_successive_announcement_cards_do_not_overwrite_each_other():
    panel = _live_panel([])

    panel.add_tool_status("Skills", "completed", "Using skill: A")
    panel.add_tool_status("Skills", "completed", "Using skill: B")

    assert len(panel.current_tool_status) == 2
    details = [entry["details"] for entry in panel.current_tool_status.values()]
    assert details == ["Using skill: A", "Using skill: B"]


def test_history_replay_preserves_tool_status_artifacts_and_interruptions(monkeypatch):
    panel = ModernChatPanel.__new__(ModernChatPanel)
    rendered_messages = []
    started_tools = []
    completed_tools = []
    monkeypatch.setattr(
        panel,
        "add_message",
        lambda role, content, message_id=None: rendered_messages.append((role, content)),
    )
    monkeypatch.setattr(
        panel,
        "add_tool_status",
        lambda name, status, details, **kwargs: started_tools.append(
            (name, status, kwargs.get("execution_id"))
        ),
    )
    monkeypatch.setattr(
        panel,
        "add_tool_result",
        lambda name, content, **kwargs: completed_tools.append(
            (
                name,
                kwargs.get("status"),
                kwargs.get("execution_id"),
                kwargs.get("artifacts"),
            )
        ),
    )
    messages = [
        HumanMessage(content="analyze"),
        AIMessage(
            content="",
            tool_calls=[{"name": "python_repl_tool", "args": {}, "id": "call-1"}],
        ),
        ToolMessage(
            content="first",
            name="python_repl_tool",
            tool_call_id="call-1",
            artifact=["plot.png"],
        ),
        AIMessage(
            content="",
            tool_calls=[{"name": "python_repl_tool", "args": {}, "id": "call-2"}],
        ),
        ToolMessage(
            content="failed",
            name="python_repl_tool",
            tool_call_id="call-2",
            status="error",
        ),
        AIMessage(
            content="",
            tool_calls=[{"name": "pointing_tool", "args": {}, "id": "call-pointing"}],
        ),
        ToolMessage(
            content="masks complete",
            name="pointing_tool",
            tool_call_id="call-pointing",
            artifact=[
                "/tmp/video_source.png",
                "/tmp/video_segmentation_overlay.png",
                "/tmp/video_object_segmentation_overlay.png",
                "/tmp/video_object_mask.png",
                "/tmp/video_object_mask.h5d",
                "/tmp/video_metadata.json",
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[{"name": "tracking_and_pose_estimation", "args": {}, "id": "call-3"}],
        ),
        AIMessage(content="Visible answer."),
    ]

    panel._load_messages_impl(messages)

    assert rendered_messages == [
        ("user", "analyze"),
        ("assistant", "Visible answer."),
    ]
    assert started_tools == [
        ("python_repl_tool", "running", "call-1"),
        ("python_repl_tool", "running", "call-2"),
        ("pointing_tool", "running", "call-pointing"),
        ("tracking_and_pose_estimation", "running", "call-3"),
        ("tracking_and_pose_estimation", "interrupted", "call-3"),
    ]
    assert completed_tools == [
        ("python_repl_tool", "completed", "call-1", ["plot.png"]),
        ("python_repl_tool", "error", "call-2", []),
        (
            "pointing_tool",
            "completed",
            "call-pointing",
            ["/tmp/video_segmentation_overlay.png"],
        ),
    ]


def test_parallel_progress_is_scoped_to_each_tracking_card():
    panel = _live_panel([])
    for video in ("first.mp4", "second.mp4"):
        details = {"type": "tracking_progress", "stage": "training", "current_video": video}
        panel.add_tool_status(
            "tracking_and_pose_estimation", "running", json.dumps(details), execution_id=video
        )

    def progress(video):
        card_id = panel._tool_call_status_ids[video]
        return json.loads(panel.current_tool_status[card_id]["details"])

    assert progress("second.mp4")["videos"] == ["second.mp4"]
    panel.add_tool_status("tracking_and_pose_estimation", "blocked", execution_id="second.mp4")
    panel.add_tool_status(
        "tracking_and_pose_estimation",
        "running",
        json.dumps({"type": "tracking_progress", "stage": "linking"}),
        execution_id="first.mp4",
    )
    assert progress("first.mp4")["videos"] == ["first.mp4"]
    panel.add_tool_status("tracking_and_pose_estimation", "completed", execution_id="first.mp4")
    assert not panel._tracking_progress_state


def _loading_panel(scripts, monkeypatch):
    from PyQt6.QtCore import QTimer

    panel = _live_panel(scripts)
    panel._page_loaded = False
    panel.displayed_message_ids = set()
    panel._human_icon_data = ""
    panel._streaming_flush_timer = Mock()
    panel._scroll_to_bottom = Mock()
    monkeypatch.setattr(QTimer, "singleShot", Mock())
    return panel


def test_early_status_is_rendered_once_without_replaying_the_tool_event(monkeypatch):
    scripts = []
    panel = _loading_panel(scripts, monkeypatch)
    panel.add_tool_status("demo_tool", "completed", "initial status")
    assert not scripts
    panel._on_page_loaded(True)
    assert sum("initial status" in script for script in scripts) == 1
    assert len(panel.current_tool_status) == 1


def test_switch_before_page_load_discards_old_scripts_and_keeps_message_order(monkeypatch):
    scripts = []
    panel = _loading_panel(scripts, monkeypatch)
    panel.add_message("user", "previous session")
    panel.add_tool_status("demo_tool", "running", "stale details")
    panel.load_messages([HumanMessage(content="current session")])
    panel.add_message("user", "live followup")
    panel._on_page_loaded(True)
    html = "".join(scripts)
    assert "previous session" not in html and "stale details" not in html
    assert "current session" in html and "live followup" in html
    assert html.index("current session") < html.index("live followup")
    assert not panel.current_tool_status


def test_tool_card_markup_escapes_names_and_unexpected_status_text():
    scripts = []
    panel = _live_panel(scripts)
    panel.add_tool_status('Bob "A" & Co', "old <status>", "working")
    tool_id, record = next(iter(panel.current_tool_status.items()))
    content = panel._tool_card_html(tool_id, record, progress={})
    assert 'id="tool_Bob &quot;A&quot; &amp; Co_1"' in content
    assert "Old &lt;Status&gt;" in content
