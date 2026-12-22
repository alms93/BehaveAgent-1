"""Terminal commands, jobs and one-shot runs."""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from behaveagent_cli import app as app_module
from behaveagent_cli.commands import (
    COMMAND_HELP,
    command_completion_candidates,
    literal_prompt,
    normalize_setting_key,
    parse_command,
    parse_discovery_arguments,
)
from behaveagent_cli.completion import mention_completion_candidates, path_completion_fragment
from core.agent_runtime import RunOutcome
from core.session_runtime import load_session
from core.state_utils import clear_pending_action, get_pending_action
from core.tracking_progress import emit_tracking_progress


class RecordingRenderer:
    def __init__(self):
        self.lines = []
        self.tables = []
        self.events = []

    def print(self, text="", **_kwargs):
        self.lines.append(str(text))

    def heading(self, text):
        self.lines.append(str(text))

    def error(self, text):
        self.lines.append(f"ERROR:{text}")

    def warning(self, text):
        self.lines.append(f"WARN:{text}")

    def success(self, text):
        self.lines.append(f"OK:{text}")

    def table(self, headers, rows):
        self.tables.append((list(headers), list(rows)))

    def runtime_event(self, event):
        self.events.append(event)

    @staticmethod
    def message_text(message):
        return str(getattr(message, "content", "") or "")


def make_cli(tmp_path, **kwargs):
    renderer = RecordingRenderer()
    cli = app_module.BehaveAgentCLI(
        experiment_id="test",
        experiments_dir=tmp_path / "experiments",
        settings_path=tmp_path / "settings.json",
        auto_open_reviews=False,
        renderer=renderer,
        **kwargs,
    )
    return cli, renderer


def wait_idle(cli, timeout=3):
    deadline = time.monotonic() + timeout
    while cli.active_job() is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert cli.active_job() is None


def test_interactive_banner_uses_product_name_and_shows_reasoning(
    tmp_path,
    monkeypatch,
):
    cli, renderer = make_cli(tmp_path)
    monkeypatch.setattr(cli, "_read_prompt", lambda: "/quit")

    assert cli.run_interactive() == 0
    assert renderer.lines[0] == "BehaveAgent"
    assert (
        "Experiment: test" in renderer.lines[1]
        and "Model:" in renderer.lines[1]
        and "Reasoning: high" in renderer.lines[1]
    )


def test_runtime_status_shows_resolved_codex_model(
    tmp_path,
    monkeypatch,
):
    cli, renderer = make_cli(tmp_path)
    cli.settings.set("agent/runtime", "codex_subscription")
    monkeypatch.setattr(
        "core.codex_auth.codex_runtime_status",
        lambda _settings: {
            "connected": True,
            "compatible": True,
            "resolved_model": "gpt-resolved",
            "cli_version": "0.test",
            "user_agent": "codex-cli/test",
            "plan": "plus",
            "email": "",
        },
    )
    try:
        cli._cmd_runtime(["status"])
    finally:
        cli.close()

    rows = dict(renderer.tables[-1][1])
    assert rows["active model"] == "gpt-resolved"
    assert rows["Codex compatibility"] == "ready"
    assert rows["Codex CLI"] == "0.test"


def test_runtime_status_still_reports_direct_api_when_codex_is_unavailable(
    tmp_path,
    monkeypatch,
):
    from core.codex_app_server import CodexExecutableNotFound

    cli, renderer = make_cli(tmp_path)

    def unavailable(_settings):
        raise CodexExecutableNotFound("missing")

    monkeypatch.setattr(
        "core.codex_auth.codex_runtime_status",
        unavailable,
    )
    try:
        cli._cmd_runtime(["status"])
    finally:
        cli.close()

    rows = dict(renderer.tables[-1][1])
    assert rows["runtime"] == "direct_api"
    assert rows["active model"] == cli.settings.get("model/current")
    assert "not installed" in rows["Codex preflight"]


def test_processing_status_becomes_plain_working_event(tmp_path):
    cli, renderer = make_cli(tmp_path)
    try:
        cli._handle_job_runtime_event(
            app_module.RuntimeEvent(
                kind="status",
                text="Processing your request",
            )
        )
    finally:
        cli.close()

    assert renderer.events[-1].kind == "status"
    assert renderer.events[-1].text == "Working"


def test_at_mention_completion_filters_and_quotes_experiment_paths():
    candidates = mention_completion_candidates(
        "compare @mouse",
        {
            "videos/mouse trial.mp4": "video",
            "data/scores.csv": "table data",
        },
    )

    assert [candidate.text for candidate in candidates] == ['@"videos/mouse trial.mp4" ']
    assert candidates[0].start_position == -6
    assert candidates[0].description == "video"


def test_analysis_complete_status_is_not_rendered(tmp_path):
    cli, renderer = make_cli(tmp_path)
    try:
        cli._handle_job_runtime_event(
            app_module.RuntimeEvent(
                kind="status",
                text="Analysis complete",
            )
        )
    finally:
        cli.close()

    assert renderer.events == []


def test_interactive_prompt_waits_for_active_turn(
    tmp_path,
    monkeypatch,
):
    cli, _renderer = make_cli(tmp_path)
    response_ready = threading.Event()
    reads = []

    def fake_run(_messages, analysis, **_kwargs):
        time.sleep(0.05)
        response_ready.set()
        return RunOutcome(
            status="success",
            messages=[AIMessage(content="**done**")],
            analysis_data=analysis,
            elapsed_s=0.05,
        )

    def fake_read_prompt():
        reads.append(time.monotonic())
        if len(reads) == 1:
            return "hello"
        assert response_ready.is_set()
        assert cli.active_job() is None
        return "/quit"

    monkeypatch.setattr(app_module, "run_turn", fake_run)
    monkeypatch.setattr(cli, "_read_prompt", fake_read_prompt)

    assert cli.run_interactive() == 0
    assert len(reads) == 2
    assert reads[1] - reads[0] >= 0.04


def test_command_parser_keeps_slashes_local_and_supports_literal_escape():
    parsed = parse_command('/settings set tracking.target_anchor_count "80"')

    assert parsed.name == "settings"
    assert parsed.args == ("set", "tracking.target_anchor_count", "80")
    assert parse_command("//settings is a prompt") is None
    assert literal_prompt("//settings is a prompt") == "/settings is a prompt"
    assert normalize_setting_key("tracking.target_anchor_count") == ("tracking/target_anchor_count")


def test_cli_guide_command_inventory_matches_runtime_registry():
    guide = (Path(__file__).resolve().parents[2] / "behaveagent_cli" / "README.md").read_text(
        encoding="utf-8"
    )
    marker_start = "<!-- cli-command-reference:start -->"
    marker_end = "<!-- cli-command-reference:end -->"
    command_reference = guide.split(marker_start, 1)[1].split(marker_end, 1)[0]
    documented = {line.split("`", 2)[1] for line in command_reference.splitlines() if line.startswith("| `/")}

    assert documented == {f"/{name}" for name in COMMAND_HELP}


def test_slash_completion_lists_commands_options_and_close_misspellings():
    root = command_completion_candidates("/")
    assert {candidate.text for candidate in root} == {f"/{name}" for name in COMMAND_HELP}

    reasoning = command_completion_candidates("/reasoning")
    assert "/reasoning high" in {candidate.text for candidate in reasoning}
    reasoning_values = command_completion_candidates("/reasoning ")
    assert {candidate.text for candidate in reasoning_values} == {
        "low",
        "medium",
        "high",
        "xhigh",
    }

    typo = command_completion_candidates("/resoning")
    assert "/reasoning" in {candidate.text for candidate in typo}
    providers = command_completion_candidates("/model default ")
    assert "openai" in {candidate.text for candidate in providers}
    assert command_completion_candidates("ordinary chat") == []


def test_discovery_arguments_support_default_parallel_and_serial_override():
    assert parse_discovery_arguments(["high", "find", "effects"]) == (
        "high",
        None,
        None,
        "find effects",
        "",
        False,
    )
    assert parse_discovery_arguments(["--serial", "find", "effects"]) == (
        "",
        1,
        None,
        "find effects",
        "",
        False,
    )
    assert parse_discovery_arguments(["medium", "--parallel", "4", "find", "effects"]) == (
        "medium",
        4,
        None,
        "find effects",
        "",
        False,
    )
    assert parse_discovery_arguments(["max", "--dataset-memory", "continue", "analysis"]) == (
        "max",
        None,
        True,
        "continue analysis",
        "",
        False,
    )
    assert parse_discovery_arguments(["--fresh", "replicate"]) == (
        "",
        None,
        False,
        "replicate",
        "",
        False,
    )
    assert parse_discovery_arguments(["--resume", "/tmp/run", "--confirm-goal-change", "new goal"]) == (
        "",
        None,
        None,
        "new goal",
        "/tmp/run",
        True,
    )
    with pytest.raises(ValueError, match="between 1 and 6"):
        parse_discovery_arguments(["--parallel", "7"])
    with pytest.raises(ValueError, match="only one"):
        parse_discovery_arguments(["--dataset-memory", "--fresh"])


def test_discovery_completion_exposes_parallel_and_serial_options():
    root_values = {item.text for item in command_completion_candidates("/discovery ")}
    assert {
        "--parallel",
        "--serial",
        "--dataset-memory",
        "--fresh",
        "high",
    }.issubset(root_values)
    parallel_values = {item.text for item in command_completion_candidates("/discovery --parallel ")}
    assert parallel_values == {"1", "2", "3", "4", "5", "6"}
    after_profile = {item.text for item in command_completion_candidates("/discovery high ")}
    assert {"--parallel", "--serial"}.issubset(after_profile)


def test_slash_completion_merges_runtime_choices_and_wildcard_fields():
    dynamic = {
        ("model", "use"): {
            "gpt-runtime-choice": "Configured model",
        },
        ("experiment", "use"): {
            "experiment-two": "Second experiment",
        },
    }

    assert "gpt-runtime-choice" in {
        candidate.text
        for candidate in command_completion_candidates(
            "/model use ",
            dynamic_options=dynamic,
        )
    }
    assert "experiment-two" in {
        candidate.text
        for candidate in command_completion_candidates(
            "/experiment use ",
            dynamic_options=dynamic,
        )
    }
    assert {
        candidate.text for candidate in command_completion_candidates("/definitions status freezing ")
    } == {"accepted", "draft", "superseded", "disabled"}
    assert {
        candidate.text
        for candidate in command_completion_candidates(
            "/definitions status f",
            dynamic_options={
                ("definitions", "status"): {
                    "freezing": "Freezing definition",
                }
            },
        )
    } == {"freezing"}


def test_path_completion_is_limited_to_filesystem_arguments():
    assert path_completion_fragment("/add ") == ""
    assert path_completion_fragment("/add /tmp/vid") == "/tmp/vid"
    assert path_completion_fragment("/review import review-id /tmp/a") == ("/tmp/a")
    assert path_completion_fragment("/approve review-id ") == ""
    assert path_completion_fragment("/reasoning ") is None
    assert path_completion_fragment("/review open ") is None


def test_runtime_completion_catalog_uses_live_cli_inventory(tmp_path):
    cli, _renderer = make_cli(tmp_path)
    cli.settings.set("model/current", "gpt-live-choice")
    cli.experiment_manager.create_experiment(
        "experiment-two",
        "Experiment Two",
    )
    review = cli._review_queue().enqueue(
        "anchor_review",
        {"anchor_review_required": True, "entries": []},
    )
    try:
        options = cli._dynamic_command_completion_options()

        assert "gpt-live-choice" in options[("model", "use")]
        for model_id in ("gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"):
            assert model_id in options[("model", "use")]
            assert model_id in options[("runtime", "model")]
            assert model_id in options[("model", "default", "openai")]
            assert model_id not in options[("model", "default", "anthropic")]
            assert model_id not in options[("model", "default", "google")]
        assert "experiment-two" in options[("experiment", "use")]
        assert review["id"] in options[("approve",)]
        assert "reasoning/effort" in options[("settings", "set")]
        assert options[("tools", "enable")]
    finally:
        cli.close()


def test_cli_prompt_colors_behave_blue_and_agent_red():
    prompt = app_module._cli_prompt_message(color_enabled=True)

    assert prompt == [
        ("fg:#3b82f6 bold", "behave"),
        ("fg:#ef4444 bold", "agent"),
        ("", "> "),
    ]
    assert "".join(text for _style, text in prompt) == "behaveagent> "


def test_cli_prompt_uses_plain_fallback_when_color_is_unavailable():
    class _Stream:
        def __init__(self, is_terminal):
            self.is_terminal = is_terminal

        def isatty(self):
            return self.is_terminal

    terminal = _Stream(True)
    redirected = _Stream(False)

    assert app_module._colored_cli_prompt_enabled(
        no_color=False,
        environ={"TERM": "xterm-256color"},
        input_stream=terminal,
        output_stream=terminal,
    )
    assert not app_module._colored_cli_prompt_enabled(
        no_color=True,
        environ={"TERM": "xterm-256color"},
        input_stream=terminal,
        output_stream=terminal,
    )
    assert not app_module._colored_cli_prompt_enabled(
        no_color=False,
        environ={"TERM": "xterm-256color", "NO_COLOR": ""},
        input_stream=terminal,
        output_stream=terminal,
    )
    assert not app_module._colored_cli_prompt_enabled(
        no_color=False,
        environ={"TERM": "dumb"},
        input_stream=terminal,
        output_stream=terminal,
    )
    assert not app_module._colored_cli_prompt_enabled(
        no_color=False,
        environ={"TERM": "xterm-256color"},
        input_stream=redirected,
        output_stream=terminal,
    )
    assert not app_module._colored_cli_prompt_enabled(
        no_color=False,
        environ={"TERM": "xterm-256color"},
        input_stream=terminal,
        output_stream=redirected,
    )
    assert app_module._cli_prompt_message(color_enabled=False) == "behaveagent> "


def test_cli_and_skill_library_load_without_importing_the_desktop_app():
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import behaveagent_cli.app; import core.skill_library; "
                "assert 'behaveagent_qt' not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_model_settings_and_tools_commands_update_session_state(tmp_path):
    cli, renderer = make_cli(tmp_path)
    try:
        cli.execute_command(parse_command("/model gpt-cli-test"))
        cli.execute_command(parse_command("/settings set tracking.target_anchor_count 80"))
        cli.execute_command(parse_command("/tools disable NEUROSAM"))

        analysis = cli.session.snapshot()["analysis_data"]
        assert cli.settings.get("model/current") == "gpt-cli-test"
        assert analysis["model_option"] == "gpt-cli-test"
        assert analysis["target_anchor_count"] == 80
        assert analysis["_settings"]["tools/NEUROSAM"] is False
        assert any("gpt-cli-test" in line for line in renderer.lines)
    finally:
        cli.close()


def test_background_turn_merges_messages_and_analysis(monkeypatch, tmp_path):
    cli, _renderer = make_cli(tmp_path)

    def fake_run(messages, analysis, **_kwargs):
        assert messages[-1].content == "hello"
        result = dict(analysis)
        result["fake_result"] = 42
        return RunOutcome(
            status="success",
            messages=[AIMessage(content="hi")],
            analysis_data=result,
            elapsed_s=0.01,
        )

    monkeypatch.setattr(app_module, "run_turn", fake_run)
    try:
        cli.submit_prompt("hello")
        wait_idle(cli)
        state = cli.session.snapshot()
        assert [message.content for message in state["messages"][-2:]] == [
            "hello",
            "hi",
        ]
        assert state["analysis_data"]["fake_result"] == 42
    finally:
        cli.close()


def test_cli_at_mention_resolves_and_registers_video(
    monkeypatch,
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    video = cli.experiment_manager.get_videos_path(cli.session.experiment_id) / "mouse trial.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"video")

    def fake_run(messages, analysis, **_kwargs):
        prompt = messages[-1].content
        assert str(video.resolve()) in prompt
        assert prompt.endswith('inspect @"videos/mouse trial.mp4"')
        assert analysis["video_path"] == str(video.resolve())
        return RunOutcome(
            status="success",
            messages=[AIMessage(content="done")],
            analysis_data=analysis,
            elapsed_s=0.01,
        )

    monkeypatch.setattr(app_module, "run_turn", fake_run)
    try:
        cli.submit_prompt('inspect @"videos/mouse trial.mp4"')
        wait_idle(cli)
        state = cli.session.snapshot()
        assert state["analysis_data"]["video_metadata"]["videos"]["mouse trial.mp4"]["path"] == str(
            video.resolve()
        )
    finally:
        cli.close()


def test_background_turn_routes_tracking_progress_without_stdout_marker(
    monkeypatch,
    tmp_path,
    capsys,
):
    cli, renderer = make_cli(tmp_path)

    def fake_run(_messages, analysis, **_kwargs):
        emit_tracking_progress(
            "training",
            training_phase="detector",
            current=12,
            total=60,
        )
        return RunOutcome(
            status="success",
            messages=[AIMessage(content="tracked")],
            analysis_data=analysis,
            elapsed_s=0.01,
        )

    monkeypatch.setattr(app_module, "run_turn", fake_run)
    try:
        cli.submit_prompt("track")
        wait_idle(cli)

        progress = [
            event
            for event in renderer.events
            if event.kind == "progress" and event.data.get("type") == "tracking_progress"
        ]
        assert len(progress) == 1
        assert progress[0].data["current"] == 12
        assert "[tracking-ui]" not in capsys.readouterr().out
    finally:
        cli.close()


def test_followup_receives_exact_prior_assistant_turn(monkeypatch, tmp_path):
    cli, _renderer = make_cli(tmp_path)
    calls = []
    offered = [
        {
            "type": "text",
            "text": "Choose 1 to inspect frames or 2 to track.",
            "index": 0,
        }
    ]

    def fake_run(messages, analysis, **_kwargs):
        calls.append(list(messages))
        response = (
            AIMessage(content=offered) if len(calls) == 1 else AIMessage(content="Inspecting frames now.")
        )
        return RunOutcome(
            status="success",
            messages=[response],
            analysis_data=dict(analysis),
            elapsed_s=0.01,
        )

    monkeypatch.setattr(app_module, "run_turn", fake_run)
    try:
        cli.submit_prompt("What should we do?")
        wait_idle(cli)
        cli.submit_prompt("1")
        wait_idle(cli)

        second_input = calls[1]
        prior = [message for message in second_input if isinstance(message, AIMessage)]
        assert prior and prior[-1].content == offered
        assert [message.type for message in cli.session.snapshot()["messages"]] == [
            "human",
            "ai",
            "human",
            "ai",
        ]

        saved = load_session(cli.experiment_manager.get_session_path("test"))
        assert [message.type for message in saved["messages"]] == [
            "human",
            "ai",
            "human",
            "ai",
        ]
    finally:
        cli.close()


def test_prompt_submitted_while_busy_runs_from_fifo(monkeypatch, tmp_path):
    cli, _renderer = make_cli(tmp_path)
    prompts = []

    def fake_run(messages, analysis, **_kwargs):
        prompt = messages[-1].content
        prompts.append(prompt)
        if prompt == "first":
            time.sleep(0.08)
        return RunOutcome(
            status="success",
            messages=[AIMessage(content=f"done:{prompt}")],
            analysis_data=dict(analysis),
            elapsed_s=0.01,
        )

    monkeypatch.setattr(app_module, "run_turn", fake_run)
    try:
        cli.submit_prompt("first")
        cli.submit_prompt("second")
        deadline = time.monotonic() + 3
        while (
            cli.active_job() is not None or cli.session.pending_prompt_count
        ) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert prompts == ["first", "second"]
        assert cli.session.pending_prompt_count == 0
    finally:
        cli.close()


def test_pending_action_is_persisted_to_review_queue(tmp_path):
    cli, _renderer = make_cli(tmp_path)
    try:
        request = {
            "anchor_review_required": True,
            "mode": "single_video_tracking",
            "entries": [],
        }
        with cli.session.locked_state() as state:
            state["analysis_data"]["pending_actions"] = {"anchor_review": request}

        manifests = cli._sync_pending_reviews()
        assert manifests[0]["action_type"] == "anchor_review"
        assert cli._review_queue().list_reviews(statuses="pending")[0]["request"] == request
    finally:
        cli.close()


def test_approved_review_uses_shared_resume_service_and_marks_resumed(monkeypatch, tmp_path):
    cli, _renderer = make_cli(tmp_path)
    request = {
        "anchor_review_required": True,
        "mode": "single_video_tracking",
        "entries": [{"anchor_coords_path": str(tmp_path / "anchors.npy")}],
    }
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {"anchor_review": request}
    manifest = cli._sync_pending_reviews()[0]
    queue = cli._review_queue()

    def fake_resume(analysis, resume_request, **_kwargs):
        result = dict(analysis)
        result["pending_actions"] = {}
        result["review_resumed"] = resume_request["mode"]
        return RunOutcome(
            status="success",
            messages=[AIMessage(content="tracking done")],
            analysis_data=result,
            elapsed_s=0.01,
        )

    monkeypatch.setattr(app_module, "run_anchor_review_resume", fake_resume)
    approved = queue.approve(
        manifest["id"],
        expected_revision=manifest["revision"],
        corrected_artifacts=[],
    )
    try:
        cli._start_review_resume_job(queue, approved)
        wait_idle(cli)
        assert queue.get(manifest["id"])["status"] == "resumed"
        state = cli.session.snapshot()
        assert state["analysis_data"]["review_resumed"] == "single_video_tracking"
        assert state["messages"][-1].content == "tracking done"
    finally:
        cli.close()


def test_approve_repairs_unbound_anchor_review_and_starts_resume(
    monkeypatch,
    tmp_path,
):
    cli, renderer = make_cli(tmp_path)
    cli._shutdown.set()
    cli._review_watcher.join(timeout=1)
    cli._shutdown.clear()
    request = {
        "anchor_review_required": True,
        "mode": "single_video_tracking",
        "entries": [],
    }
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {"anchor_review": request}
    queue = cli._review_queue()
    pending = queue.enqueue("anchor_review", request)
    approved = queue.approve(
        pending["id"],
        expected_revision=pending["revision"],
        corrected_artifacts=[],
    )
    assert (
        cli.session.snapshot()["analysis_data"].get("review_manifest_bindings", {}).get("anchor_review")
        is None
    )

    def fake_resume(analysis, _resume_request, **_kwargs):
        assert analysis["review_manifest_bindings"]["anchor_review"] == approved["id"]
        result = dict(analysis)
        result["pending_actions"] = {}
        return RunOutcome(
            status="success",
            messages=[AIMessage(content="tracking resumed")],
            analysis_data=result,
            elapsed_s=0.01,
        )

    monkeypatch.setattr(app_module, "run_anchor_review_resume", fake_resume)
    try:
        cli._cmd_approve([approved["id"]])
        wait_idle(cli)
        assert queue.get(approved["id"])["status"] == "resumed"
        analysis = cli.session.snapshot()["analysis_data"]
        assert get_pending_action(analysis, "anchor_review") is None
        assert analysis.get("review_manifest_bindings", {}).get("anchor_review") is None
        assert renderer.lines[-1].endswith("Tracking continuation started.")
    finally:
        cli.close()


def test_background_result_preserves_interactive_video_and_setting_changes(monkeypatch, tmp_path):
    cli, _renderer = make_cli(tmp_path)
    started = threading.Event()
    release = threading.Event()
    video = tmp_path / "new active video.mp4"
    video.write_bytes(b"placeholder")

    def fake_run(_messages, analysis, **_kwargs):
        started.set()
        assert release.wait(2)
        result = dict(analysis)
        result["worker_result"] = "kept"
        return RunOutcome(
            status="success",
            messages=[AIMessage(content="done")],
            analysis_data=result,
            elapsed_s=0.01,
        )

    monkeypatch.setattr(app_module, "run_turn", fake_run)
    monkeypatch.setattr(cli, "_spawn_sidecar", lambda *_args: None)
    try:
        cli.submit_prompt("work")
        assert started.wait(2)
        cli._cmd_video([str(video)])
        cli._cmd_settings(["set", "tracking/target_anchor_count", "91"])
        release.set()
        wait_idle(cli)

        analysis = cli.session.snapshot()["analysis_data"]
        assert analysis["video_path"] == str(video.resolve())
        assert analysis["target_anchor_count"] == 91
        assert analysis["worker_result"] == "kept"
    finally:
        release.set()
        cli.close()


def test_close_never_starts_a_queued_prompt(monkeypatch, tmp_path):
    cli, _renderer = make_cli(tmp_path)
    calls = []
    started = threading.Event()

    def fake_run(messages, analysis, **kwargs):
        calls.append(messages[-1].content)
        started.set()
        cancel = kwargs["cancel_event"]
        assert cancel.wait(2)
        return RunOutcome(
            status="cancelled",
            messages=[],
            analysis_data=dict(analysis),
            elapsed_s=0.01,
            error="cancelled",
        )

    monkeypatch.setattr(app_module, "run_turn", fake_run)
    cli.submit_prompt("first")
    assert started.wait(2)
    cli.submit_prompt("must not run")

    assert cli.close() is True
    assert calls == ["first"]
    assert cli.session.pending_prompt_count == 0


def test_one_shot_discovery_uses_saved_goal_and_closes(
    monkeypatch,
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    captured = {}
    with cli.session.locked_state() as state:
        state["analysis_data"]["discovery_budget"] = {"goal": "prepared clean-state goal"}

    def fake_discovery(analysis, **kwargs):
        captured["goal"] = kwargs["config"].goal
        captured["profile"] = kwargs["config"].profile
        captured["parallel"] = kwargs["config"].parallel_analyses
        result = dict(analysis)
        result["discovery"] = {"status": "complete"}
        return RunOutcome(
            status="success",
            messages=[],
            analysis_data=result,
            elapsed_s=0.01,
        )

    monkeypatch.setattr(app_module, "run_discovery", fake_discovery)

    assert cli.run_discovery_once("", profile="high", parallel_analyses=2) == 0
    assert captured == {
        "goal": "prepared clean-state goal",
        "profile": "high",
        "parallel": 2,
    }
    assert cli._shutdown.is_set()
    assert cli.active_job() is None
    assert not cli._review_watcher.is_alive()


def test_one_shot_discovery_resumes_exact_run_and_uses_checkpoint_goal(
    monkeypatch,
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    run_dir = tmp_path / "durable-discovery-run"
    run_dir.mkdir()
    (run_dir / "state.json").write_text(
        json.dumps(
            {
                "run_id": "discovery-test-resume",
                "run_dir": str(run_dir.resolve()),
                "config": {"goal": "checkpointed discovery goal"},
            }
        ),
        encoding="utf-8",
    )
    captured = {}

    def fake_discovery(analysis, **kwargs):
        captured["goal"] = kwargs["config"].goal
        captured["resume_run_dir"] = str(kwargs["resume_run_dir"])
        result = dict(analysis)
        result["discovery"] = {"status": "complete"}
        return RunOutcome(
            status="success",
            messages=[],
            analysis_data=result,
            elapsed_s=0.01,
        )

    monkeypatch.setattr(app_module, "run_discovery", fake_discovery)

    assert cli.run_discovery_once("", resume_run_dir=str(run_dir)) == 0
    assert captured == {
        "goal": "checkpointed discovery goal",
        "resume_run_dir": str(run_dir),
    }


def test_one_shot_discovery_closes_after_failed_job(monkeypatch, tmp_path):
    cli, _renderer = make_cli(tmp_path)

    def fake_discovery(analysis, **_kwargs):
        return RunOutcome(
            status="error",
            messages=[],
            analysis_data=analysis,
            elapsed_s=0.01,
            error="failed",
        )

    monkeypatch.setattr(app_module, "run_discovery", fake_discovery)

    assert cli.run_discovery_once("test failure cleanup") == 1
    assert cli._shutdown.is_set()
    assert cli.active_job() is None
    assert not cli._review_watcher.is_alive()


def test_cli_main_routes_discovery_once_without_entering_interactive(
    monkeypatch,
):
    from behaveagent_cli import __main__ as main_module

    calls = {}

    class FakeCLI:
        def __init__(self, **kwargs):
            calls["init"] = kwargs

        def run_discovery_once(self, goal, **kwargs):
            calls["discovery"] = (goal, kwargs)
            return 7

        def run_interactive(self):
            raise AssertionError("one-shot mode must not enter the prompt loop")

    monkeypatch.setattr(main_module, "BehaveAgentCLI", FakeCLI)

    assert (
        main_module.main(
            [
                "--experiment",
                "clean-004",
                "--discovery-once",
                "find robust effects",
                "--discovery-profile",
                "max",
                "--discovery-parallel",
                "2",
            ]
        )
        == 7
    )
    assert calls["discovery"] == (
        "find robust effects",
        {
            "profile": "max",
            "parallel_analyses": 2,
            "dataset_memory": None,
            "resume_run_dir": "",
        },
    )


def test_cli_main_routes_one_shot_discovery_memory_override(monkeypatch):
    from behaveagent_cli import __main__ as main_module

    calls = []

    class FakeCLI:
        def __init__(self, **kwargs):
            pass

        def run_discovery_once(self, goal, **kwargs):
            calls.append((goal, kwargs))
            return 0

        def run_interactive(self):
            raise AssertionError("one-shot mode must not enter the prompt loop")

    monkeypatch.setattr(main_module, "BehaveAgentCLI", FakeCLI)

    assert main_module.main(["--discovery-once", "continue", "--discovery-dataset-memory"]) == 0
    assert calls == [
        (
            "continue",
            {
                "profile": "",
                "parallel_analyses": None,
                "dataset_memory": True,
                "resume_run_dir": "",
            },
        )
    ]


def test_cli_main_routes_one_shot_discovery_resume(monkeypatch):
    from behaveagent_cli import __main__ as main_module

    calls = []

    class FakeCLI:
        def __init__(self, **kwargs):
            pass

        def run_discovery_once(self, goal, **kwargs):
            calls.append((goal, kwargs))
            return 0

        def run_interactive(self):
            raise AssertionError("one-shot mode must not enter the prompt loop")

    monkeypatch.setattr(main_module, "BehaveAgentCLI", FakeCLI)

    assert main_module.main(["--discovery-once", "--discovery-resume", "/tmp/discovery-run"]) == 0
    assert calls == [
        (
            "",
            {
                "profile": "",
                "parallel_analyses": None,
                "dataset_memory": None,
                "resume_run_dir": "/tmp/discovery-run",
            },
        )
    ]


def test_historical_rejection_cannot_cancel_new_anchor_request(tmp_path):
    cli, _renderer = make_cli(tmp_path)
    old_request = {
        "raw_video_path": str(tmp_path / "old.mp4"),
        "entries": [],
    }
    new_request = {
        "raw_video_path": str(tmp_path / "new.mp4"),
        "entries": [],
    }
    queue = cli._review_queue()
    old = queue.enqueue("anchor_review", old_request)
    old = queue.reject(
        old["id"],
        expected_revision=old["revision"],
        reason="old rejection",
    )
    with cli.session.locked_state() as state:
        analysis = state["analysis_data"]
        analysis["pending_actions"] = {"anchor_review": new_request}
        analysis["tracking_state"] = {
            "tracking_status": {"new.mp4": "pending"},
            "tracking_results": {},
        }
    try:
        assert cli._handle_rejected_review(old) is False
        analysis = cli.session.snapshot()["analysis_data"]
        assert analysis["pending_actions"]["anchor_review"] == new_request
        assert analysis["tracking_state"]["tracking_status"]["new.mp4"] == "pending"
    finally:
        cli.close()


def test_cancelled_anchor_resume_becomes_recoverable_failed_review(monkeypatch, tmp_path):
    cli, _renderer = make_cli(tmp_path)
    request = {
        "anchor_review_required": True,
        "mode": "single_video_tracking",
        "entries": [],
    }
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {"anchor_review": request}
    manifest = cli._sync_pending_reviews()[0]
    queue = cli._review_queue()
    approved = queue.approve(
        manifest["id"],
        expected_revision=manifest["revision"],
        corrected_artifacts=[],
    )

    def fake_resume(analysis, _request, **_kwargs):
        result = dict(analysis)
        result["pending_actions"] = {
            "anchor_review": {
                **request,
                "review_id": manifest["id"],
                "review_revision": 99,
            }
        }
        return RunOutcome(
            status="cancelled",
            messages=[],
            analysis_data=result,
            elapsed_s=0.01,
            error="user cancelled",
        )

    monkeypatch.setattr(app_module, "run_anchor_review_resume", fake_resume)
    try:
        assert cli._start_review_resume_job(queue, approved)
        wait_idle(cli)
        failed = queue.get(manifest["id"])
        assert failed["status"] == "failed"
        assert cli.session.snapshot()["analysis_data"]["pending_actions"]["anchor_review"] == request
        assert len(queue.list_reviews()) == 1
        lease = queue.claim_edit(
            manifest["id"],
            expected_revision=failed["revision"],
        )
        assert lease is not None
        assert lease.manifest["status"] == "open"
        lease.release()
    finally:
        cli.close()


def test_explicit_launch_model_wins_over_autoloaded_session_override(tmp_path):
    cli, _renderer = make_cli(tmp_path)
    cli.settings.set("model/current", "saved-model")
    cli._refresh_runtime_settings_in_state()
    cli.session.save()
    cli.close()

    renderer = RecordingRenderer()
    relaunched = app_module.BehaveAgentCLI(
        experiment_id="test",
        experiments_dir=tmp_path / "experiments",
        settings_path=tmp_path / "settings.json",
        model="launch-model",
        auto_open_reviews=False,
        renderer=renderer,
    )
    try:
        assert relaunched.settings.get("model/current") == "launch-model"
        assert relaunched.session.snapshot()["analysis_data"]["model_option"] == "launch-model"
    finally:
        relaunched.close()


def test_review_from_previous_experiment_cannot_resume_in_current_state(
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    request = {"anchor_review_required": True, "entries": []}
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {"anchor_review": request}
    queue = cli._review_queue()
    pending = cli._sync_pending_reviews()[0]
    approved = queue.approve(
        pending["id"],
        expected_revision=pending["revision"],
        corrected_artifacts=[],
    )
    cli.experiment_manager.create_experiment("other", "Other")
    try:
        cli._cmd_experiment(["use", "other"])

        assert cli._start_review_resume_job(queue, approved) is False
        assert cli.active_job() is None
        assert queue.get(pending["id"])["status"] == "approved"
        assert cli.session.experiment_id == "other"
    finally:
        cli.close()


def test_final_shutdown_keeps_queue_disabled_if_worker_cannot_stop(tmp_path):
    cli, _renderer = make_cli(tmp_path)
    token = cli.session.capture_generation()
    job = cli._next_job(
        kind="turn",
        description="stuck",
        token=token,
        baseline_state=cli.session.snapshot(token),
    )

    class StuckThread:
        def join(self, timeout=None):
            return None

        def is_alive(self):
            return True

    job.thread = StuckThread()
    cli.session.enqueue_prompt("must never launch")

    assert cli.close(final=True) is False
    assert cli._closing.is_set()
    assert cli._shutdown.is_set()
    assert cli.session.pending_prompt_count == 0


def test_rejected_review_from_old_experiment_cannot_clear_identical_new_gate(
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    request = {"anchor_review_required": True, "entries": []}
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {"anchor_review": request}
    old_queue = cli._review_queue()
    pending = cli._sync_pending_reviews()[0]
    rejected = old_queue.reject(
        pending["id"],
        expected_revision=pending["revision"],
    )
    cli.experiment_manager.create_experiment("new-exp", "New")
    cli._cmd_experiment(["use", "new-exp"])
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {"anchor_review": request}
    try:
        assert (
            cli._handle_rejected_review(
                rejected,
                review_queue=old_queue,
            )
            is False
        )
        assert (
            get_pending_action(
                cli.session.snapshot()["analysis_data"],
                "anchor_review",
            )
            == request
        )
    finally:
        cli.close()


def test_natural_prompt_resolves_tracking_model_gate_through_shared_agent(
    monkeypatch,
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    request = {"candidates": [{"id": "m1"}]}
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {"tracking_model_preview": request}
    called = []

    def fake_run(messages, analysis, **_kwargs):
        called.append(messages[-1].content)
        assert get_pending_action(analysis, "tracking_model_preview") == request
        result = dict(analysis)
        result["pending_actions"] = {}
        return RunOutcome(
            status="success",
            messages=[AIMessage(content="selected")],
            analysis_data=result,
            elapsed_s=0.01,
        )

    monkeypatch.setattr(app_module, "run_turn", fake_run)
    try:
        assert cli._sync_pending_reviews() == []
        cli.submit_prompt("use the one with run-08 in the name")
        wait_idle(cli)
        assert called == ["use the one with run-08 in the name"]
        assert (
            get_pending_action(
                cli.session.snapshot()["analysis_data"],
                "tracking_model_preview",
            )
            is None
        )
        assert cli._review_queue().list_reviews() == []
    finally:
        cli.close()


def test_legacy_tracking_model_review_is_unbound_and_hidden(tmp_path):
    cli, renderer = make_cli(tmp_path)
    action_type = "tracking_model_preview"
    request = {"candidates": [{"id": "model-alpha"}]}
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {action_type: request}
    queue = cli._review_queue()
    legacy = queue.enqueue(action_type, request, actor="legacy-cli")
    with cli.session.locked_state() as state:
        state["analysis_data"]["review_manifest_bindings"] = {action_type: legacy["id"]}

    try:
        assert cli._sync_pending_reviews() == []
        analysis = cli.session.snapshot()["analysis_data"]
        assert action_type not in analysis.get("review_manifest_bindings", {})
        assert get_pending_action(analysis, action_type) == request

        cli._cmd_reviews([])
        assert renderer.tables[-1][1] == []
        with pytest.raises(
            ValueError,
            match="answered in ordinary chat",
        ):
            cli._resolve_review(legacy["id"])
    finally:
        cli.close()


def test_committed_resuming_review_is_reconciled_without_rerunning_gpu(
    monkeypatch,
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    request = {"anchor_review_required": True, "entries": []}
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {"anchor_review": request}
    queue = cli._review_queue()
    pending = cli._sync_pending_reviews()[0]
    approved = queue.approve(
        pending["id"],
        expected_revision=pending["revision"],
        corrected_artifacts=[],
    )
    abandoned = queue.claim_resume(
        approved["id"],
        expected_revision=approved["revision"],
        actor="crashed-cli",
    )
    assert abandoned is not None
    abandoned.release()
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {}
        state["analysis_data"]["review_continuation_commits"] = {
            pending["id"]: {
                "status": "success",
                "resolved": True,
                "action_type": "anchor_review",
                "resume_revision": abandoned.manifest["revision"],
            }
        }
    called = False

    def forbidden_resume(*_args, **_kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(app_module, "run_anchor_review_resume", forbidden_resume)
    try:
        assert (
            cli._start_review_resume_job(
                queue,
                queue.get(pending["id"]),
            )
            is False
        )
        assert called is False
        assert queue.get(pending["id"])["status"] == "resumed"
    finally:
        cli.close()


def test_blocked_anchor_resume_creates_new_review_even_with_same_request(
    monkeypatch,
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    request = {"anchor_review_required": True, "entries": []}
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {"anchor_review": request}
    queue = cli._review_queue()
    original = cli._sync_pending_reviews()[0]
    approved = queue.approve(
        original["id"],
        expected_revision=original["revision"],
        corrected_artifacts=[],
    )

    def fake_resume(analysis, _request, **_kwargs):
        result = dict(analysis)
        result["pending_actions"] = {"anchor_review": request}
        return RunOutcome(
            status="blocked",
            messages=[AIMessage(content="review again")],
            analysis_data=result,
            elapsed_s=0.01,
        )

    monkeypatch.setattr(app_module, "run_anchor_review_resume", fake_resume)
    try:
        assert cli._start_review_resume_job(queue, approved)
        wait_idle(cli)
        reviews = queue.list_reviews(action_type="anchor_review")
        assert len(reviews) == 2
        assert queue.get(original["id"])["status"] == "resumed"
        assert {item["status"] for item in reviews} == {"resumed", "pending"}
    finally:
        cli.close()


def test_clear_conversation_overwrites_autosave_durably(tmp_path):
    cli, _renderer = make_cli(tmp_path)
    cli.session.append_message(AIMessage(content="must disappear"))
    cli.session.save()
    cli._cmd_clear(["conversation"])
    cli.close()

    relaunched, _renderer = make_cli(tmp_path)
    try:
        assert relaunched.session.snapshot()["messages"] == []
    finally:
        relaunched.close()


def test_autosave_filename_is_preload_global_and_relaunches_same_file(tmp_path):
    cli, _renderer = make_cli(tmp_path)
    cli._cmd_settings(["set", "session/autosave_filename", "custom-session.json"])
    cli.session.append_message(AIMessage(content="autoload me"))
    cli.session.save()
    cli.close()

    relaunched, _renderer = make_cli(tmp_path)
    try:
        assert relaunched.session.autosave_filename == "custom-session.json"
        assert relaunched.session.snapshot()["messages"][-1].content == "autoload me"
        assert relaunched.settings.source("session/autosave_filename") == "user"
    finally:
        relaunched.close()


def test_resume_synchronizes_restored_pending_reviews(tmp_path):
    cli, _renderer = make_cli(tmp_path)
    request = {"anchor_review_required": True, "entries": []}
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {"anchor_review": request}
    cli.session.save()
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {}
    try:
        assert cli._review_queue().list_reviews() == []
        cli._cmd_resume([])
        reviews = cli._review_queue().list_reviews(action_type="anchor_review")
        assert len(reviews) == 1
        assert reviews[0]["request"] == request
    finally:
        cli.close()


@pytest.mark.parametrize("action", ["open", "sheet", "import"])
def test_anchor_editor_commands_reject_non_anchor_reviews(
    tmp_path,
    action,
):
    cli, _renderer = make_cli(tmp_path)
    queue = cli._review_queue()
    manifest = queue.enqueue(
        "custom_review",
        {"items": []},
    )
    args = [action, manifest["id"]]
    if action == "import":
        args.append(str(tmp_path / "not-an-anchor.npy"))
    try:
        with pytest.raises(ValueError, match="only valid for anchor"):
            cli._cmd_review(args)
        assert queue.get(manifest["id"])["status"] == "pending"
    finally:
        cli.close()


def test_approved_synchronous_commit_is_reconciled_after_restart(tmp_path):
    cli, _renderer = make_cli(tmp_path)
    action_type = "custom_review"
    request = {"items": []}
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {action_type: request}
    queue = cli._review_queue()
    pending = cli._sync_pending_reviews()[0]
    approved = cli._approve_review_manifest(
        queue,
        pending,
        corrected_artifacts=[],
        reason="test",
    )
    with cli.session.locked_state() as state:
        clear_pending_action(state["analysis_data"], action_type)
        state["analysis_data"]["review_continuation_commits"] = {
            pending["id"]: {
                "action_type": action_type,
                "status": "success",
                "resolved": True,
                "resume_revision": approved["revision"],
            }
        }
    try:
        assert cli._reconcile_committed_review(queue, approved)
        assert queue.get(pending["id"])["status"] == "resumed"
    finally:
        cli.close()


def test_model_use_requires_an_identifier(tmp_path):
    cli, _renderer = make_cli(tmp_path)
    try:
        with pytest.raises(ValueError, match="MODEL_ID"):
            cli._cmd_model(["use"])
    finally:
        cli.close()


def test_reconcile_requires_source_gate_to_be_consumed(tmp_path):
    cli, _renderer = make_cli(tmp_path)
    request = {"anchor_review_required": True, "entries": []}
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {"anchor_review": request}
    queue = cli._review_queue()
    pending = cli._sync_pending_reviews()[0]
    approved = queue.approve(
        pending["id"],
        expected_revision=pending["revision"],
        corrected_artifacts=[],
    )
    abandoned = queue.claim_resume(
        pending["id"],
        expected_revision=approved["revision"],
        actor="crashed-cli",
    )
    assert abandoned is not None
    abandoned.release()
    with cli.session.locked_state() as state:
        state["analysis_data"]["review_continuation_commits"] = {
            pending["id"]: {
                "action_type": "anchor_review",
                "status": "success",
                "resolved": True,
                "resume_revision": abandoned.manifest["revision"],
            }
        }
    try:
        manifest = queue.get(pending["id"])
        assert cli._reconcile_committed_review(queue, manifest) is False
        assert queue.get(pending["id"])["status"] == "resuming"
    finally:
        cli.close()


def test_loaded_session_cannot_override_global_preload_settings(tmp_path):
    cli, _renderer = make_cli(tmp_path)
    with cli.session.locked_state() as state:
        state["analysis_data"]["runtime_setting_overrides"] = {
            "paths/sessions": "legacy-other-root",
            "session/autoload_enabled": False,
            "session/autosave_filename": "legacy.json",
            "model/current": "session-model",
        }
    cli.session.save()
    cli.close()

    relaunched, _renderer = make_cli(tmp_path)
    try:
        for key in (
            "paths/sessions",
            "session/autoload_enabled",
            "session/autosave_filename",
        ):
            assert relaunched.settings.source(key) != "session"
        assert relaunched.settings.get("model/current") == "session-model"
    finally:
        relaunched.close()


def test_generic_settings_cannot_split_provider_default_ownership(tmp_path):
    cli, _renderer = make_cli(tmp_path)
    try:
        with pytest.raises(ValueError, match="/model default openai"):
            cli._cmd_settings(["set", "model/openai", "split-brain-model"])
        with pytest.raises(ValueError, match="/model default google"):
            cli._cmd_settings(["reset", "model/google"])
    finally:
        cli.close()


def test_model_default_rolls_back_config_and_settings_if_store_write_fails(
    monkeypatch,
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    config_path = tmp_path / "config.env"
    original_config = 'OPENAI_DEFAULT_MODEL="old-env-model"\nANTHROPIC_DEFAULT_MODEL="claude-test"\n'
    config_path.write_text(original_config, encoding="utf-8")
    cli.config_env_path = config_path
    cli.settings.global_store.set("model/openai", "old-global-model")
    cli.settings.set(
        "model/openai",
        "old-session-model",
        global_scope=False,
    )
    monkeypatch.setenv("OPENAI_DEFAULT_MODEL", "old-process-model")

    def fail_store_write(_key, _value):
        raise OSError("settings disk full")

    monkeypatch.setattr(cli.settings.global_store, "set", fail_store_write)
    try:
        with pytest.raises(OSError, match="settings disk full"):
            cli._cmd_model(["default", "openai", "new-model"])
        assert config_path.read_text(encoding="utf-8") == original_config
        assert os.environ["OPENAI_DEFAULT_MODEL"] == "old-process-model"
        assert cli.settings.global_store.get("model/openai") == "old-global-model"
        assert cli.settings.session_overrides["model/openai"] == "old-session-model"
    finally:
        cli.close()


def test_tracking_model_command_manages_reuse_metadata(
    monkeypatch,
    tmp_path,
):
    cli, renderer = make_cli(tmp_path)
    card = {
        "id": "model-1",
        "enabled": True,
        "display_name": "Mouse pose",
        "created_at": "now",
        "description": "original",
        "bundle_dir": str(tmp_path / "bundle"),
    }
    updates = []
    deleted = []

    def get_card(model_id, _analysis):
        return dict(card) if model_id == "model-1" else None

    def update_card(model_id, values, _analysis):
        if model_id != "model-1":
            return None
        updates.append(dict(values))
        card.update(values)
        return dict(card)

    monkeypatch.setattr(
        "tools.interactive.tracking_model_library.list_model_cards",
        lambda _analysis: [dict(card)],
    )
    monkeypatch.setattr(
        "tools.interactive.tracking_model_library.get_model_card",
        get_card,
    )
    monkeypatch.setattr(
        "tools.interactive.tracking_model_library.update_model_card",
        update_card,
    )
    monkeypatch.setattr(
        "tools.interactive.tracking_model_library.delete_model_card",
        lambda model_id, _analysis: deleted.append(model_id) or True,
    )
    try:
        cli._cmd_tracking_models(["list"])
        assert "Enabled" in renderer.tables[-1][0]
        cli._cmd_tracking_models(["disable", "model-1"])
        cli._cmd_tracking_models(["set", "model-1", "when-to-use", "same", "schema"])
        with pytest.raises(ValueError, match="--confirm"):
            cli._cmd_tracking_models(["delete", "model-1"])
        monkeypatch.setattr(cli, "active_job", lambda: object())
        with pytest.raises(RuntimeError, match="active GPU job"):
            cli._cmd_tracking_models(["delete", "model-1", "--confirm"])
        monkeypatch.setattr(cli, "active_job", lambda: None)
        cli._cmd_tracking_models(["delete", "model-1", "--confirm"])

        assert updates == [
            {"enabled": False},
            {"when_to_use": "same schema"},
        ]
        assert deleted == ["model-1"]
    finally:
        cli.close()


def test_cli_manages_skills_protocols_and_operational_definitions(
    tmp_path,
):
    cli, renderer = make_cli(tmp_path)
    skills_dir = tmp_path / "skills"
    protocols_dir = tmp_path / "protocols"
    definitions_dir = tmp_path / "definitions"
    cli.settings.set("paths/skills", str(skills_dir))
    cli.settings.set("paths/protocols", str(protocols_dir))
    cli.settings.set("paths/operational_definitions", str(definitions_dir))
    cli._refresh_runtime_settings_in_state()
    try:
        cli._cmd_skills(["create", "Inspect video", "Check every frame."])
        from behaveagent_qt.utils.skills import (
            find_skill,
            is_skill_draft,
            save_skill,
        )

        skill = find_skill(
            "inspect-video",
            skills_dir=str(skills_dir),
            include_disabled=True,
        )
        assert skill is not None
        cli._cmd_skills(["disable", skill["id"]])
        cli._cmd_skills(["set", skill["id"], "when-to-use", "when video is ambiguous"])
        updated = find_skill(
            skill["id"],
            skills_dir=str(skills_dir),
            include_disabled=True,
        )
        assert updated["enabled"] is False
        assert updated["when_to_use"] == "when video is ambiguous"

        draft = save_skill(
            skills_dir=str(skills_dir),
            title="Draft helper",
            content="Draft instructions",
            tags=["auto-drafted"],
            enabled=False,
        )
        assert is_skill_draft(draft)
        cli._cmd_skills(["accept", draft["id"]])
        accepted = find_skill(
            draft["id"],
            skills_dir=str(skills_dir),
            include_disabled=True,
        )
        assert accepted["enabled"] is True
        assert not is_skill_draft(accepted)

        cli._cmd_protocols(["create", "Open field", "Track then calculate distance."])
        protocol = find_skill(
            "open-field",
            skills_dir=str(protocols_dir),
            seed_defaults=False,
            include_disabled=True,
        )
        assert protocol["type"] == "protocol"

        cli._cmd_definitions(["create", "freezing", "No movement except respiration."])
        from core.operational_definitions import get_definition

        definition = get_definition("freezing", library_dir=definitions_dir)
        assert definition is not None
        cli._cmd_definitions(["set", definition["id"], "aliases", "freeze, immobile"])
        cli._cmd_definitions(["status", definition["id"], "disabled"])
        updated_definition = get_definition(definition["id"], library_dir=definitions_dir)
        assert updated_definition["aliases"] == ["freeze", "immobile"]
        assert updated_definition["status"] == "disabled"
        cli._cmd_definitions(["search", "respiration"])
        assert renderer.tables[-1][1][0][0] == definition["id"]

        cli._cmd_skills(["delete", skill["id"], "--confirm"])
        cli._cmd_protocols(["delete", protocol["id"], "--confirm"])
        cli._cmd_definitions(["delete", definition["id"], "--confirm"])
        assert (
            find_skill(
                skill["id"],
                skills_dir=str(skills_dir),
                include_disabled=True,
            )
            is None
        )
        assert get_definition(definition["id"], library_dir=definitions_dir) is None
    finally:
        cli.close()


def test_offline_bound_rejection_is_applied_before_review_sync(tmp_path):
    cli, _renderer = make_cli(tmp_path)
    request = {"anchor_review_required": True, "entries": []}
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {"anchor_review": request}
    queue = cli._review_queue()
    pending = cli._sync_pending_reviews()[0]
    cli.session.save()
    cli.close()

    rejected = queue.reject(
        pending["id"],
        expected_revision=pending["revision"],
        actor="detached-editor",
        reason="user rejected",
    )
    assert rejected["status"] == "rejected"

    relaunched, _renderer = make_cli(tmp_path)
    try:
        assert relaunched._sync_pending_reviews() == []
        analysis = relaunched.session.snapshot()["analysis_data"]
        assert get_pending_action(analysis, "anchor_review") is None
        assert analysis.get("review_manifest_bindings", {}).get("anchor_review") is None
        reviews = relaunched._review_queue().list_reviews(action_type="anchor_review")
        assert [(item["id"], item["status"]) for item in reviews] == [(pending["id"], "rejected")]
    finally:
        relaunched.close()


@pytest.mark.parametrize("action_type", ["custom_review"])
def test_rejecting_review_cancels_instead_of_starting_another_action(
    monkeypatch,
    tmp_path,
    action_type,
):
    cli, _renderer = make_cli(tmp_path)
    request = {"candidates": [{"id": "model-1"}]}
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {action_type: request}
    manifest = cli._sync_pending_reviews()[0]
    submitted = []
    next_prompt_checks = []
    monkeypatch.setattr(cli, "submit_prompt", lambda prompt: submitted.append(prompt))
    monkeypatch.setattr(
        cli,
        "_start_next_queued_prompt",
        lambda: next_prompt_checks.append(True),
    )
    try:
        cli._cmd_reject([manifest["id"]])
        assert submitted == []
        assert next_prompt_checks == [True]
        assert cli._review_queue().get(manifest["id"])["status"] == "rejected"
        assert get_pending_action(cli.session.snapshot()["analysis_data"], action_type) is None
    finally:
        cli.close()


def test_rejection_forces_checkpoint_when_routine_autosave_is_disabled(
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    action_type = "custom_review"
    request = {"confirmation_required": True}
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {action_type: request}
    manifest = cli._sync_pending_reviews()[0]
    cli.settings.set("session/autosave_enabled", False)
    cli._refresh_runtime_settings_in_state()
    cli.session.save()
    session_path = cli.experiment_manager.get_session_path("test")
    try:
        cli._cmd_reject([manifest["id"]])
        persisted = load_session(session_path)["analysis_data"]
        assert get_pending_action(persisted, action_type) is None
        assert persisted.get("review_manifest_bindings", {}).get(action_type) is None
    finally:
        cli.close()


def test_blocked_turn_forces_gate_and_binding_checkpoint_without_autosave(
    monkeypatch,
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    cli.settings.set("session/autosave_enabled", False)
    cli._refresh_runtime_settings_in_state()
    cli.session.save()
    request = {"anchor_review_required": True, "entries": []}

    def fake_run(_messages, analysis, **_kwargs):
        result = dict(analysis)
        result["pending_actions"] = {"anchor_review": request}
        return RunOutcome(
            status="blocked",
            messages=[AIMessage(content="review anchors")],
            analysis_data=result,
            elapsed_s=0.01,
        )

    monkeypatch.setattr(app_module, "run_turn", fake_run)
    try:
        cli.submit_prompt("track")
        wait_idle(cli)
        session_path = cli.experiment_manager.get_session_path("test")
        persisted = load_session(session_path)["analysis_data"]
        assert get_pending_action(persisted, "anchor_review") == request
        review_id = persisted["review_manifest_bindings"]["anchor_review"]
        assert cli._review_queue().get(review_id)["status"] == "pending"
    finally:
        cli.close()


def test_watcher_retries_review_publication_after_transient_checkpoint_failure(
    monkeypatch,
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    request = {"anchor_review_required": True, "entries": []}

    def fake_run(_messages, analysis, **_kwargs):
        result = dict(analysis)
        result["pending_actions"] = {"anchor_review": request}
        return RunOutcome(
            status="blocked",
            messages=[AIMessage(content="review anchors")],
            analysis_data=result,
            elapsed_s=0.01,
        )

    real_autosave = cli._autosave
    failed_once = False

    def fail_first_required_checkpoint(**kwargs):
        nonlocal failed_once
        if kwargs.get("required") and not failed_once:
            failed_once = True
            raise OSError("transient checkpoint failure")
        return real_autosave(**kwargs)

    monkeypatch.setattr(app_module, "run_turn", fake_run)
    monkeypatch.setattr(cli, "_autosave", fail_first_required_checkpoint)
    try:
        cli.submit_prompt("track")
        wait_idle(cli)
        deadline = time.monotonic() + 3
        reviews = []
        while time.monotonic() < deadline:
            reviews = cli._review_queue().list_reviews(action_type="anchor_review")
            if reviews:
                break
            time.sleep(0.05)

        assert failed_once
        assert len(reviews) == 1
        assert reviews[0]["request"] == request
        persisted = load_session(cli.experiment_manager.get_session_path("test"))["analysis_data"]
        assert get_pending_action(persisted, "anchor_review") == request
        assert persisted["review_manifest_bindings"]["anchor_review"] == reviews[0]["id"]
    finally:
        cli.close()


def test_rejection_checkpoint_failure_remains_retryable_by_watcher(
    monkeypatch,
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    action_type = "custom_review"
    request = {"confirmation_required": True}
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {action_type: request}
    manifest = cli._sync_pending_reviews()[0]
    cli.session.save()
    real_autosave = cli._autosave
    failed_once = False

    def fail_first_required_checkpoint(**kwargs):
        nonlocal failed_once
        if kwargs.get("required") and not failed_once:
            failed_once = True
            raise OSError("transient checkpoint failure")
        return real_autosave(**kwargs)

    cli._closing.set()
    monkeypatch.setattr(cli, "_autosave", fail_first_required_checkpoint)
    try:
        with pytest.raises(OSError, match="transient checkpoint failure"):
            cli._cmd_reject([manifest["id"]])
        assert cli._review_queue().get(manifest["id"])["status"] == "rejected"
        assert get_pending_action(cli.session.snapshot()["analysis_data"], action_type) == request
        assert manifest["id"] not in cli._handled_terminal_reviews

        cli._closing.clear()
        deadline = time.monotonic() + 3
        while (
            get_pending_action(cli.session.snapshot()["analysis_data"], action_type) is not None
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)
        assert get_pending_action(cli.session.snapshot()["analysis_data"], action_type) is None
        assert manifest["id"] in cli._handled_terminal_reviews
    finally:
        cli._closing.clear()
        cli.close()


def test_watcher_does_not_auto_open_orphaned_anchor_review(
    monkeypatch,
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    cli.settings.set("cli/auto_open_reviews", True)
    cli._refresh_runtime_settings_in_state()
    opened = []
    monkeypatch.setattr(
        cli,
        "_spawn_review_sidecar",
        lambda manifest: opened.append(manifest["id"]),
    )
    queue = cli._review_queue()
    orphan = queue.enqueue(
        "anchor_review",
        {"anchor_review_required": True, "entries": []},
        deduplicate=False,
    )
    try:
        deadline = time.monotonic() + 1.2
        while time.monotonic() < deadline:
            time.sleep(0.05)
        assert opened == []
        assert orphan["id"] not in cli._opened_review_ids
    finally:
        cli.close()


def test_watcher_does_not_resume_unbound_duplicate_anchor_review(
    monkeypatch,
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    request = {
        "anchor_review_required": True,
        "mode": "single_video_tracking",
        "entries": [],
    }
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {"anchor_review": request}
    canonical = cli._sync_pending_reviews()[0]
    queue = cli._review_queue()
    duplicate = queue.enqueue(
        "anchor_review",
        request,
        deduplicate=False,
    )
    approved_duplicate = queue.approve(
        duplicate["id"],
        expected_revision=duplicate["revision"],
        corrected_artifacts=[],
    )
    resumes = []
    monkeypatch.setattr(
        app_module,
        "run_anchor_review_resume",
        lambda *_args, **_kwargs: resumes.append(True),
    )
    try:
        assert not cli._start_review_resume_job(queue, approved_duplicate)
        deadline = time.monotonic() + 1.2
        while time.monotonic() < deadline:
            time.sleep(0.05)
        assert resumes == []
        assert queue.get(duplicate["id"])["status"] == "approved"
        assert queue.get(canonical["id"])["status"] == "pending"
        assert (
            cli.session.snapshot()["analysis_data"]["review_manifest_bindings"]["anchor_review"]
            == canonical["id"]
        )
    finally:
        cli.close()


def test_implicit_review_command_prefers_live_bound_manifest(tmp_path):
    cli, _renderer = make_cli(tmp_path)
    action_type = "custom_review"
    request = {"confirmation_required": True}
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {action_type: request}
    canonical = cli._sync_pending_reviews()[0]
    queue = cli._review_queue()
    duplicate = queue.enqueue(
        action_type,
        request,
        deduplicate=False,
    )
    cli._closing.set()
    try:
        cli._cmd_reject([])
        assert queue.get(canonical["id"])["status"] == "rejected"
        assert queue.get(duplicate["id"])["status"] == "pending"
        assert get_pending_action(cli.session.snapshot()["analysis_data"], action_type) is None
    finally:
        cli._closing.clear()
        cli.close()


def test_bound_resuming_review_without_gate_is_recovered(
    monkeypatch,
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    request = {
        "anchor_review_required": True,
        "mode": "single_video_tracking",
        "entries": [],
    }
    cli._closing.set()
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {"anchor_review": request}
    pending = cli._sync_pending_reviews()[0]
    queue = cli._review_queue()
    approved = queue.approve(
        pending["id"],
        expected_revision=pending["revision"],
        corrected_artifacts=[],
    )
    abandoned = queue.claim_resume(
        pending["id"],
        expected_revision=approved["revision"],
        actor="crashed-cli",
    )
    assert abandoned is not None
    abandoned.release()
    with cli.session.locked_state() as state:
        clear_pending_action(state["analysis_data"], "anchor_review")
    cli.session.save()
    assert cli._anchor_review_blocked()

    def fake_resume(analysis, _request, **_kwargs):
        result = dict(analysis)
        result["pending_actions"] = {}
        return RunOutcome(
            status="success",
            messages=[],
            analysis_data=result,
            elapsed_s=0.01,
        )

    monkeypatch.setattr(app_module, "run_anchor_review_resume", fake_resume)
    try:
        cli._closing.clear()
        deadline = time.monotonic() + 3
        while queue.get(pending["id"])["status"] != "resumed" and time.monotonic() < deadline:
            time.sleep(0.05)
        wait_idle(cli)
        assert queue.get(pending["id"])["status"] == "resumed"
        assert (
            get_pending_action(
                cli.session.snapshot()["analysis_data"],
                "anchor_review",
            )
            is None
        )
    finally:
        cli._closing.clear()
        cli.close()


def test_resuming_gate_reconstruction_forces_checkpoint_before_job_start(
    monkeypatch,
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    request = {
        "anchor_review_required": True,
        "mode": "single_video_tracking",
        "entries": [],
    }
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {"anchor_review": request}
    pending = cli._sync_pending_reviews()[0]
    queue = cli._review_queue()
    approved = queue.approve(
        pending["id"],
        expected_revision=pending["revision"],
        corrected_artifacts=[],
    )
    abandoned = queue.claim_resume(
        pending["id"],
        expected_revision=approved["revision"],
        actor="crashed-cli",
    )
    assert abandoned is not None
    abandoned.release()
    with cli.session.locked_state() as state:
        clear_pending_action(state["analysis_data"], "anchor_review")
    cli.settings.set("session/autosave_enabled", False)
    cli._refresh_runtime_settings_in_state()
    cli.session.save()

    def fail_job_start(**_kwargs):
        raise RuntimeError("thread start failed")

    monkeypatch.setattr(cli, "_next_job", fail_job_start)
    try:
        with cli._job_lock:
            with pytest.raises(RuntimeError, match="thread start failed"):
                cli._start_review_resume_job(
                    queue,
                    queue.get(pending["id"]),
                )
        persisted = load_session(cli.experiment_manager.get_session_path("test"))["analysis_data"]
        assert get_pending_action(persisted, "anchor_review") == request
        assert queue.get(pending["id"])["status"] == "failed"
    finally:
        cli.close()


def test_reject_binds_matching_live_gate_before_mutating_manifest(
    tmp_path,
):
    cli, _renderer = make_cli(tmp_path)
    action_type = "custom_review"
    request = {"confirmation_required": True}
    cli._closing.set()
    with cli.session.locked_state() as state:
        state["analysis_data"]["pending_actions"] = {action_type: request}
    queue = cli._review_queue()
    unbound = queue.enqueue(action_type, request)
    try:
        cli._cmd_reject([unbound["id"]])
        assert queue.get(unbound["id"])["status"] == "rejected"
        assert get_pending_action(cli.session.snapshot()["analysis_data"], action_type) is None
    finally:
        cli._closing.clear()
        cli.close()


def test_cli_one_shot_accepts_explicit_strict_validation(monkeypatch):
    from behaveagent_cli import __main__ as main_module

    calls = []

    class FakeCLI:
        def __init__(self, **kwargs):
            pass

        def run_discovery_once(self, goal, **kwargs):
            calls.append(kwargs)
            return 0

    monkeypatch.setattr(main_module, "BehaveAgentCLI", FakeCLI)
    assert main_module.main(["--discovery-once", "explore", "--discovery-validation", "strict"]) == 0
    assert calls[0]["validation_mode"] == "strict"


def test_help_overview_covers_every_command_once(tmp_path):
    from behaveagent_cli.commands import COMMAND_EXAMPLES, COMMAND_GROUPS, COMMAND_SUMMARIES

    grouped = [name for names in COMMAND_GROUPS.values() for name in names]
    assert sorted(grouped) == sorted(COMMAND_HELP)
    assert set(COMMAND_EXAMPLES) | set(COMMAND_SUMMARIES) <= set(COMMAND_HELP)

    cli, renderer = make_cli(tmp_path)
    try:
        cli._cmd_help([])
        overview = "\n".join(renderer.lines)
        renderer.lines.clear()
        cli._cmd_help(["discovery"])
        detail = "\n".join(renderer.lines)
    finally:
        cli.close()
    assert all(f"  /{name}" in overview for name in COMMAND_HELP)
    assert "[medium|high|max|ultimate]" in detail and "Example: /discovery medium" in detail


def test_add_names_a_missing_file(tmp_path):
    cli, renderer = make_cli(tmp_path)
    try:
        cli.execute_command(parse_command("/add /nope/x.mp4"))
        cli.execute_command(parse_command("/files"))
    finally:
        cli.close()

    assert "ERROR:File not found: /nope/x.mp4" in renderer.lines
    assert any("No files yet" in line for line in renderer.lines)


@pytest.mark.parametrize(
    ("status", "analysis", "code"),
    [
        ("success", {}, 0),
        ("error", {}, 1),
        ("success", {"pending_actions": {"tracking_model": {"question": "which"}}}, 2),
    ],
)
def test_prompt_once_reports_the_outcome_as_exit_code(tmp_path, monkeypatch, status, analysis, code):
    seen = []
    source = tmp_path / "trial.csv"
    source.write_text("a,b\n1,2\n", encoding="utf-8")

    def fake_run_turn(messages, analysis_data, **_kwargs):
        seen.append(messages[-1].content)
        return RunOutcome(
            status=status,
            messages=[AIMessage(content="answer")],
            analysis_data={**analysis_data, **analysis},
            elapsed_s=0.0,
            error="failed" if status == "error" else None,
        )

    monkeypatch.setattr(app_module, "run_turn", fake_run_turn)
    cli, _renderer = make_cli(tmp_path)

    assert cli.run_prompt_once("Describe the file", [str(source)]) == code
    assert seen and "Describe the file" in str(seen[0])


@pytest.mark.parametrize("error", [SystemExit(3), TypeError("unexpected failure")])
def test_an_unhandled_error_ends_the_job_with_a_message(tmp_path, monkeypatch, error):
    def fail(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(app_module, "run_turn", fail)
    cli, renderer = make_cli(tmp_path)

    assert cli.run_prompt_once("go") == 1
    assert cli.active_job() is None
    assert [line for line in renderer.lines if line.startswith("ERROR:")]


def test_warnings_go_to_a_log_file_beside_the_settings(tmp_path, monkeypatch):
    import logging

    from behaveagent_cli.__main__ import _log_to_file

    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    _log_to_file(tmp_path / "config")
    logging.getLogger("core.repl").error("details for a developer")
    for handler in root.handlers:
        handler.close()

    assert "details for a developer" in (tmp_path / "config" / "cli.log").read_text(encoding="utf-8")
