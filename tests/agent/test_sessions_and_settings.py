"""Saved sessions, shared state and settings."""

import json
import tempfile
import threading

import numpy as np
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from behaveagent_qt.utils.experiment import ExperimentManager as QtExperimentManager
from behaveagent_qt.utils.session import load_session as qt_load_session
from behaveagent_qt.utils.session import save_session as qt_save_session
from core.background_maintenance import MaintenancePatch, MaintenanceSpec
from core.experiments import ExperimentManager
from core.paradigm_state import (
    compact_paradigm_context_inplace,
    compact_paradigm_identity,
    compact_paradigm_state,
    unparsed_paradigm_state,
)
from core.runtime_settings import (
    JsonSettingsStore,
    LayeredSettings,
    apply_runtime_settings,
    build_runtime_analysis_data,
    coerce_setting_value,
    runtime_graph_settings,
    runtime_setting_defaults,
    runtime_tool_settings,
    setting_specs,
)
from core.session_runtime import (
    ConversationTurn,
    SessionRuntime,
    StaleGenerationError,
    clean_incomplete_tool_sequences,
    dicts_to_messages,
    load_session,
    save_session,
)

# Sessions


def _message_contents(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [message.get("content") for message in payload.get("messages", [])]


def _create_manager(tmp_path):
    manager = ExperimentManager(tmp_path / "conversation_histories")
    manager.create_experiment("experiment_a", "Experiment A")
    manager.create_experiment("experiment_b", "Experiment B")
    return manager


def _pending_digest(index):
    return {
        "run_id": f"run-{index}",
        "request": f"request {index}",
        "tools": [],
        "n_steps": 0,
        "outcome": "no_tools",
        "summary_status": "pending",
        "summary_source": f"report {index}",
    }


def _state_with_pending(count):
    return {
        "messages": [],
        "analysis_data": {
            "analysis_context": {},
            "conversation_memory": {"run_log": [_pending_digest(index) for index in range(count)]},
        },
    }


def test_qt_session_and_experiment_imports_are_compatibility_reexports():
    assert QtExperimentManager is ExperimentManager
    assert qt_save_session is save_session
    assert qt_load_session is load_session


def test_shared_turn_transaction_persists_exact_assistant_history(tmp_path):
    manager = _create_manager(tmp_path)
    runtime = SessionRuntime(manager)
    runtime.switch_experiment(
        "experiment_a",
        autosave_current=False,
        autoload=False,
    )

    turn = runtime.begin_turn("inspect the video")
    assert isinstance(turn, ConversationTurn)
    assistant = AIMessage(
        content=[
            {
                "type": "text",
                "text": "I can inspect frames now. Choose 1.",
                "index": 0,
            }
        ]
    )
    assert runtime.apply_turn_message(turn, assistant)
    assert runtime.apply_turn_analysis(
        turn,
        {
            **turn.baseline_state["analysis_data"],
            "turn_result": "ready",
        },
    )
    assert runtime.complete_turn(
        turn,
        messages=[assistant],
        analysis_data={
            **turn.baseline_state["analysis_data"],
            "turn_result": "ready",
        },
    )
    assert runtime.active_turn is None

    state = runtime.snapshot()
    assert [message.type for message in state["messages"]] == [
        "human",
        "ai",
    ]
    assert state["messages"][-1].content == assistant.content
    assert state["analysis_data"]["turn_result"] == "ready"

    assert runtime.save(guard_empty_overwrite=False)
    loaded = load_session(manager.get_session_path("experiment_a"))
    assert [message.type for message in loaded["messages"]] == [
        "human",
        "ai",
    ]
    assert loaded["messages"][-1].content == assistant.content


def test_sequential_turn_state_advances_without_losing_external_mutations(tmp_path):
    manager = _create_manager(tmp_path)
    runtime = SessionRuntime(manager)
    runtime.switch_experiment(
        "experiment_a",
        autosave_current=False,
        autoload=False,
    )
    turn = runtime.begin_turn("plot results")
    baseline = turn.baseline_state["analysis_data"]
    pending = {
        **baseline,
        "analysis_context": {
            **baseline.get("analysis_context", {}),
            "pointing_visual_qa": {
                "status": "pending",
                "image_paths": ["/tmp/masks.png"],
            },
        },
    }
    reviewed = {
        **pending,
        "analysis_context": {
            **pending["analysis_context"],
            "pointing_visual_qa": {
                **pending["analysis_context"]["pointing_visual_qa"],
                "status": "reviewed",
                "usable": True,
                "verdict": "PASS",
            },
        },
    }

    assert runtime.apply_turn_analysis(turn, pending)
    with runtime.locked_state() as state:
        state["analysis_data"]["analysis_context"]["operator_note"] = "keep this concurrent edit"
    assert runtime.apply_turn_analysis(turn, reviewed)

    live_context = runtime.snapshot()["analysis_data"]["analysis_context"]
    assert live_context["pointing_visual_qa"]["status"] == "reviewed"
    assert live_context["operator_note"] == "keep this concurrent edit"

    final = AIMessage(content="Plot complete.")
    assert runtime.complete_turn(
        turn,
        messages=[final],
        analysis_data=reviewed,
    )
    assert runtime.save(guard_empty_overwrite=False)

    loaded = load_session(manager.get_session_path("experiment_a"))
    loaded_context = loaded["analysis_data"]["analysis_context"]
    assert loaded_context["pointing_visual_qa"]["status"] == "reviewed"
    assert loaded_context["operator_note"] == "keep this concurrent edit"


def test_shared_turn_transaction_preserves_streamed_tool_sequence(tmp_path):
    manager = _create_manager(tmp_path)
    runtime = SessionRuntime(manager)
    runtime.switch_experiment(
        "experiment_a",
        autosave_current=False,
        autoload=False,
    )
    turn = runtime.begin_turn("find my video")
    tool_call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "video_search",
                "args": {},
                "id": "call-video",
            }
        ],
    )
    tool_result = ToolMessage(
        content="found video.mp4",
        name="video_search",
        tool_call_id="call-video",
    )
    final = AIMessage(content="I found video.mp4.")
    emitted = [tool_call, tool_result, final]
    for message in emitted:
        assert runtime.apply_turn_message(turn, message)

    assert runtime.complete_turn(
        turn,
        messages=emitted,
        analysis_data=turn.baseline_state["analysis_data"],
    )
    assert [message.type for message in runtime.snapshot()["messages"]] == [
        "human",
        "ai",
        "tool",
        "ai",
    ]


def test_shared_turn_cancellation_preserves_partial_tool_batch(tmp_path):
    manager = _create_manager(tmp_path)
    runtime = SessionRuntime(manager)
    runtime.switch_experiment(
        "experiment_a",
        autosave_current=False,
        autoload=False,
    )
    turn = runtime.begin_turn("start tracking")
    partial = AIMessage(
        content="Starting tracking.",
        tool_calls=[
            {
                "name": "tracking_and_pose_estimation",
                "args": {},
                "id": "call-track",
            }
        ],
    )
    runtime.apply_turn_message(turn, partial)

    assert runtime.complete_turn(
        turn,
        messages=[partial],
        analysis_data=turn.baseline_state["analysis_data"],
        status="cancelled",
    )
    messages = runtime.snapshot()["messages"]
    assert [message.type for message in messages] == ["human", "ai"]
    assert messages[-1].content == "Starting tracking."
    assert messages[-1].tool_calls[0]["id"] == "call-track"

    assert runtime.save(guard_empty_overwrite=False)
    reloaded = load_session(manager.get_session_path("experiment_a"))["messages"]
    assert reloaded[-1].tool_calls[0]["id"] == "call-track"


def test_session_round_trip_preserves_out_of_order_tool_result(tmp_path):
    first_path = tmp_path / "legacy-autosave.json"
    second_path = tmp_path / "round-tripped-autosave.json"
    messages = [
        HumanMessage(content="start tracking"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "tracking_and_pose_estimation",
                    "args": {},
                    "id": "call-track",
                }
            ],
        ),
        AIMessage(content="Tracking is still running."),
        ToolMessage(
            content="Tracking completed.",
            name="tracking_and_pose_estimation",
            tool_call_id="call-track",
        ),
    ]
    save_session(
        first_path,
        {"messages": messages, "analysis_data": {"analysis_context": {}}},
    )

    loaded = load_session(first_path)
    save_session(second_path, loaded)

    assert [message.type for message in loaded["messages"]] == [
        "human",
        "ai",
        "ai",
        "tool",
    ]
    assert loaded["messages"][1].tool_calls[0]["id"] == "call-track"
    assert loaded["messages"][3].tool_call_id == "call-track"
    assert [item["type"] for item in json.loads(second_path.read_text())["messages"]] == [
        "human",
        "ai",
        "ai",
        "tool",
    ]


def test_shared_turn_rejects_events_after_experiment_switch(tmp_path):
    manager = _create_manager(tmp_path)
    runtime = SessionRuntime(manager)
    runtime.switch_experiment(
        "experiment_a",
        autosave_current=False,
        autoload=False,
    )
    turn = runtime.begin_turn("work in A")

    runtime.switch_experiment(
        "experiment_b",
        autosave_current=False,
        autoload=False,
    )

    assert (
        runtime.apply_turn_message(
            turn,
            AIMessage(content="late A result"),
        )
        is False
    )
    assert (
        runtime.complete_turn(
            turn,
            messages=[AIMessage(content="late A result")],
            analysis_data=turn.baseline_state["analysis_data"],
        )
        is False
    )
    assert runtime.snapshot()["messages"] == []


def test_malformed_saved_tool_records_do_not_brick_session_load(tmp_path):
    path = tmp_path / "malformed-tools.json"
    path.write_text(
        json.dumps(
            {
                "version": "2.0",
                "messages": [
                    {
                        "type": "ai",
                        "content": "visible assistant text",
                        "tool_calls": "bad",
                    },
                    {"type": "tool", "content": "missing call id"},
                    {"type": "human", "content": "continue"},
                ],
                "analysis_data": {},
            }
        ),
        encoding="utf-8",
    )

    direct = dicts_to_messages(
        [
            {"type": "tool", "content": "missing call id"},
            {
                "type": "ai",
                "content": "visible assistant text",
                "tool_calls": "bad",
            },
        ]
    )
    loaded = load_session(path)

    assert [message.content for message in direct] == ["visible assistant text"]
    assert [message.content for message in loaded["messages"]] == [
        "visible assistant text",
        "continue",
    ]


def test_session_save_is_atomic_and_excludes_runtime_settings_without_mutation(tmp_path):
    path = tmp_path / "autosave.json"
    state = {
        "messages": [HumanMessage(content="persist me")],
        "analysis_data": {
            "_settings": {"tools/NEUROSAM": False},
            "context_window_diagnostics": {"total_chars": 42},
            "analysis_context": {"pointing_masks": {"nose": {"area_px": 4}}},
        },
    }

    save_session(path, state)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["timestamp"].endswith("+00:00")
    assert "_settings" not in payload["analysis_data"]
    assert "context_window_diagnostics" not in payload["analysis_data"]
    assert set(payload["analysis_data"]["analysis_context"]) == {"memory", "gates"}
    assert state["analysis_data"]["_settings"] == {"tools/NEUROSAM": False}
    assert state["analysis_data"]["context_window_diagnostics"] == {"total_chars": 42}
    assert "memory" not in state["analysis_data"]["analysis_context"]
    assert list(tmp_path.glob(".autosave.json.*.tmp")) == []


def test_load_session_clears_stale_active_discovery_run(tmp_path):
    from core.agent_context import model_decision_autonomy_allowed

    path = tmp_path / "autosave.json"
    save_session(
        path,
        {
            "messages": [HumanMessage(content="run discovery")],
            "analysis_data": {
                "analysis_context": {},
                "discovery": {
                    "active": True,
                    "status": "running",
                    "run_id": "discovery-test",
                },
            },
        },
    )

    loaded = load_session(path)

    discovery = loaded["analysis_data"]["discovery"]
    assert discovery["active"] is False
    assert discovery["status"] == "cancelled"
    assert model_decision_autonomy_allowed(loaded["analysis_data"]) is False


def test_failed_atomic_session_replace_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "autosave.json"
    save_session(
        path,
        {
            "messages": [HumanMessage(content="old")],
            "analysis_data": {"analysis_context": {}},
        },
    )

    def fail_replace(_source, _destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr("core.session_runtime.os.replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        save_session(
            path,
            {
                "messages": [HumanMessage(content="new")],
                "analysis_data": {"analysis_context": {}},
            },
        )

    assert _message_contents(path) == ["old"]
    assert list(tmp_path.glob(".autosave.json.*.tmp")) == []


def test_experiment_manager_uses_safe_ids_and_builds_canonical_context(tmp_path):
    manager = ExperimentManager(tmp_path / "sessions")
    manager.create_experiment("mouse_study", "Mouse Study")

    context = manager.build_analysis_context("mouse_study")

    assert context["experiment_id"] == "mouse_study"
    assert context["experiment_root"] == str(manager.get_experiment_path("mouse_study").resolve())
    assert context["video_metadata"]["videos_folder"] == str(manager.get_videos_path("mouse_study").resolve())
    assert manager.update_last_accessed("mouse_study") is True
    assert list(manager.get_experiment_path("mouse_study").glob(".metadata.json.*.tmp")) == []
    with pytest.raises(ValueError):
        manager.get_experiment_path("../outside")
    with pytest.raises(ValueError):
        manager.get_session_path("mouse_study", "../outside.json")


def test_prompt_queue_is_fifo_and_scoped_to_generation(tmp_path):
    manager = _create_manager(tmp_path)
    runtime = SessionRuntime(manager)
    switched = runtime.switch_experiment("experiment_a", autosave_current=False, autoload=False)

    first = runtime.enqueue_prompt("first")
    second = runtime.enqueue_prompt("second")

    assert first.sequence < second.sequence
    assert runtime.dequeue_prompt().text == "first"
    assert runtime.dequeue_prompt().text == "second"
    assert runtime.dequeue_prompt() is None

    stale_token = switched.token
    runtime.enqueue_prompt("belongs to A")
    runtime.switch_experiment("experiment_b", autoload=False)

    assert runtime.pending_prompt_count == 0
    assert (
        runtime.replace_state(
            {"messages": [HumanMessage(content="late A result")], "analysis_data": {}},
            token=stale_token,
        )
        is False
    )
    assert runtime.append_message(HumanMessage(content="late A message"), token=stale_token) is False
    with pytest.raises(StaleGenerationError):
        with runtime.locked_state(stale_token):
            pass


def test_switch_autosaves_previous_and_rehydrates_current_runtime_settings(tmp_path):
    manager = _create_manager(tmp_path)
    session_b = manager.get_session_path("experiment_b")
    save_session(
        session_b,
        {
            "messages": [HumanMessage(content="resume B")],
            "analysis_data": {
                "experiment_id": "experiment_b",
                "experiment_root": "/stale/path",
                "analysis_context": {},
                "_settings": {"tools/NEUROSAM": False},
            },
        },
    )

    def state_factory(experiment_id):
        return {
            "messages": [],
            "analysis_data": {
                "experiment_id": experiment_id,
                "analysis_context": {},
                "_settings": {"tools/NEUROSAM": True},
            },
        }

    runtime = SessionRuntime(manager, state_factory=state_factory)
    first_switch = runtime.switch_experiment("experiment_a", autosave_current=False, autoload=False)
    runtime.append_message(HumanMessage(content="save A"), token=first_switch.token)
    runtime.enqueue_prompt("queued A")

    result = runtime.switch_experiment("experiment_b")

    assert result.autosaved_previous is True
    assert result.autoloaded is True
    assert _message_contents(manager.get_session_path("experiment_a")) == ["save A"]
    assert result.state["messages"][0].content == "resume B"
    analysis_data = result.state["analysis_data"]
    assert analysis_data["_settings"] == {"tools/NEUROSAM": True}
    assert analysis_data["experiment_root"] == str(manager.get_experiment_path("experiment_b").resolve())
    assert runtime.pending_prompt_count == 0
    assert runtime.is_current(result.token)
    assert not runtime.is_current(first_switch.token)


def test_guarded_save_does_not_replace_existing_chat_with_empty_state(tmp_path):
    manager = _create_manager(tmp_path)
    path = manager.get_session_path("experiment_a")
    save_session(
        path,
        {
            "messages": [HumanMessage(content="keep me")],
            "analysis_data": {
                "experiment_id": "experiment_a",
                "analysis_context": {},
            },
        },
    )
    runtime = SessionRuntime(manager)
    runtime.switch_experiment(
        "experiment_a",
        autosave_current=False,
        autoload=False,
    )

    assert runtime.save(guard_empty_overwrite=True) is False
    assert _message_contents(path) == ["keep me"]


def test_load_from_path_switches_to_declared_owner_and_invalidates_old_token(tmp_path):
    manager = _create_manager(tmp_path)
    external_session = tmp_path / "exported_b.json"
    save_session(
        external_session,
        {
            "messages": [HumanMessage(content="loaded B")],
            "analysis_data": {
                "experiment_id": "experiment_b",
                "analysis_context": {},
            },
        },
    )
    runtime = SessionRuntime(manager)
    original = runtime.switch_experiment("experiment_a", autosave_current=False, autoload=False)

    loaded = runtime.load_from_path(external_session)

    assert loaded.experiment_id == "experiment_b"
    assert loaded.session_path == external_session.resolve()
    assert loaded.state["messages"][0].content == "loaded B"
    assert runtime.experiment_id == "experiment_b"
    assert not runtime.is_current(original.token)


def test_background_merge_preserves_user_edits_and_worker_results(tmp_path):
    manager = _create_manager(tmp_path)
    runtime = SessionRuntime(manager)
    switched = runtime.switch_experiment("experiment_a", autosave_current=False, autoload=False)
    baseline = runtime.snapshot(switched.token)

    with runtime.locked_state(switched.token) as state:
        state["analysis_data"]["active_video_path"] = "/new/user-video.mp4"
        state["analysis_data"].setdefault("video_metadata", {}).setdefault("videos", {})["user-video.mp4"] = {
            "path": "/new/user-video.mp4"
        }

    worker_result = runtime.snapshot(switched.token)
    worker_result["analysis_data"] = dict(baseline["analysis_data"])
    worker_result["analysis_data"]["tracking_result"] = {"status": "complete"}

    assert runtime.merge_background_result(
        baseline=baseline,
        result=worker_result,
        token=switched.token,
    )
    merged = runtime.snapshot()
    assert merged["analysis_data"]["active_video_path"] == "/new/user-video.mp4"
    assert merged["analysis_data"]["tracking_result"]["status"] == "complete"


def test_interrupted_partial_tool_batch_is_removed_from_live_history():
    messages = [
        HumanMessage(content="run tools"),
        AIMessage(
            content="I started the checks.",
            tool_calls=[
                {"id": "call-a", "name": "tool_a", "args": {}},
                {"id": "call-b", "name": "tool_b", "args": {}},
            ],
        ),
        ToolMessage(content="a complete", tool_call_id="call-a"),
    ]

    cleaned = clean_incomplete_tool_sequences(messages)

    assert len(cleaned) == 2
    assert isinstance(cleaned[-1], AIMessage)
    assert cleaned[-1].content == "I started the checks."
    assert cleaned[-1].tool_calls == []


def test_background_merge_compares_numpy_values_by_content(tmp_path):
    manager = _create_manager(tmp_path)
    runtime = SessionRuntime(
        manager,
        state={
            "messages": [],
            "analysis_data": {"coordinates": np.array([[1.0, np.nan]], dtype=np.float32)},
        },
        experiment_id="experiment_a",
    )
    token = runtime.capture_generation()
    baseline = runtime.snapshot(token)
    result = runtime.snapshot(token)
    result["analysis_data"]["coordinates"] = np.array([[2.0, np.nan]], dtype=np.float32)

    assert runtime.merge_background_result(
        baseline=baseline,
        result=result,
        token=token,
    )
    np.testing.assert_allclose(
        runtime.snapshot()["analysis_data"]["coordinates"],
        np.array([[2.0, np.nan]], dtype=np.float32),
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "responses",
    [
        [
            ToolMessage(content="expected", tool_call_id="call-a"),
            ToolMessage(content="expected", tool_call_id="call-b"),
            ToolMessage(content="unrelated", tool_call_id="call-x"),
        ],
        [
            ToolMessage(content="first", tool_call_id="call-a"),
            ToolMessage(content="duplicate", tool_call_id="call-a"),
        ],
    ],
)
def test_invalid_tool_response_batches_are_removed(responses):
    messages = [
        AIMessage(
            content="visible",
            tool_calls=[
                {"id": "call-a", "name": "tool_a", "args": {}},
                {"id": "call-b", "name": "tool_b", "args": {}},
            ],
        ),
        *responses,
    ]

    cleaned = clean_incomplete_tool_sequences(messages)

    assert len(cleaned) == 1
    assert isinstance(cleaned[0], AIMessage)
    assert cleaned[0].tool_calls == []


def test_standalone_tool_message_is_dropped():
    cleaned = clean_incomplete_tool_sequences(
        [
            HumanMessage(content="hello"),
            ToolMessage(content="orphan", tool_call_id="missing-call"),
        ]
    )

    assert len(cleaned) == 1
    assert isinstance(cleaned[0], HumanMessage)


def test_malformed_streamed_tool_call_is_stripped():
    malformed = AIMessage(
        content="I began the tool call.",
        additional_kwargs={
            "tool_calls": [
                {
                    "id": "call-bad",
                    "type": "function",
                    "function": {
                        "name": "python_repl_tool",
                        "arguments": "{",
                    },
                }
            ]
        },
    )
    assert malformed.invalid_tool_calls or malformed.additional_kwargs.get("tool_calls")

    cleaned = clean_incomplete_tool_sequences([malformed])

    assert len(cleaned) == 1
    assert isinstance(cleaned[0], AIMessage)
    assert cleaned[0].content == "I began the tool call."
    assert cleaned[0].tool_calls == []
    assert cleaned[0].invalid_tool_calls == []
    assert "tool_calls" not in cleaned[0].additional_kwargs


def test_background_maintenance_starts_only_at_full_batch(tmp_path):
    manager = _create_manager(tmp_path)
    calls = []

    def runner(state, spec):
        calls.append(spec.model_name)
        pending = [
            digest
            for digest in state["analysis_data"]["conversation_memory"]["run_log"]
            if digest.get("summary_status") == "pending"
        ]
        if len(pending) < 5:
            return None
        return MaintenancePatch(
            run_updates={
                digest["run_id"]: {
                    "summary_status": "not_needed",
                }
                for digest in pending[:5]
            }
        )

    runtime = SessionRuntime(
        manager,
        state=_state_with_pending(4),
        experiment_id="experiment_a",
        maintenance_runner=runner,
    )
    spec = MaintenanceSpec("memory-model", {"reasoning/effort": "high"})
    turn = runtime.begin_turn("four is not enough")
    assert runtime.complete_turn(
        turn,
        messages=[AIMessage(content="Acknowledged.")],
        analysis_data=turn.baseline_state["analysis_data"],
        maintenance=spec,
    )
    assert runtime.wait_for_background_maintenance(0.1)
    assert calls == []

    turn = runtime.begin_turn("the fifth turn")
    result = runtime.snapshot()["analysis_data"]
    result["conversation_memory"]["run_log"].append(_pending_digest(4))
    assert runtime.complete_turn(
        turn,
        messages=[AIMessage(content="Recorded.")],
        analysis_data=result,
        maintenance=spec,
    )
    assert runtime.wait_for_background_maintenance(2)

    assert calls == ["memory-model"]
    statuses = [
        digest["summary_status"]
        for digest in runtime.snapshot()["analysis_data"]["conversation_memory"]["run_log"]
    ]
    assert statuses == ["not_needed"] * 5


def test_background_exact_patch_preserves_concurrent_sixth_turn(tmp_path):
    manager = _create_manager(tmp_path)
    started = threading.Event()
    release = threading.Event()

    def runner(state, spec):
        pending = [
            digest
            for digest in state["analysis_data"]["conversation_memory"]["run_log"]
            if digest.get("summary_status") == "pending"
        ]
        if len(pending) < 5:
            return None
        started.set()
        assert release.wait(2)
        return MaintenancePatch(
            run_updates={
                digest["run_id"]: {
                    "summary_status": "summarized",
                    "summary": f"Summary for {digest['run_id']}.",
                }
                for digest in pending[:5]
            }
        )

    runtime = SessionRuntime(
        manager,
        state=_state_with_pending(4),
        experiment_id="experiment_a",
        maintenance_runner=runner,
    )
    spec = MaintenanceSpec("memory-model")
    fifth = runtime.begin_turn("fifth")
    fifth_data = runtime.snapshot()["analysis_data"]
    fifth_data["conversation_memory"]["run_log"].append(_pending_digest(4))
    assert runtime.complete_turn(
        fifth,
        messages=[AIMessage(content="Five.")],
        analysis_data=fifth_data,
        maintenance=spec,
    )
    assert started.wait(2)

    sixth = runtime.begin_turn("sixth while memory is running")
    sixth_data = runtime.snapshot()["analysis_data"]
    sixth_data["conversation_memory"]["run_log"].append(_pending_digest(5))
    assert runtime.complete_turn(
        sixth,
        messages=[AIMessage(content="Six.")],
        analysis_data=sixth_data,
        maintenance=spec,
    )
    release.set()
    assert runtime.wait_for_background_maintenance(2)

    log = runtime.snapshot()["analysis_data"]["conversation_memory"]["run_log"]
    assert [digest["run_id"] for digest in log] == [f"run-{index}" for index in range(6)]
    assert all(digest["summary_status"] == "summarized" for digest in log[:5])
    assert log[5]["summary_status"] == "pending"

    saved = load_session(manager.get_session_path("experiment_a"))
    saved_log = saved["analysis_data"]["conversation_memory"]["run_log"]
    assert len(saved_log) == 6
    assert saved_log[0]["summary"] == "Summary for run-0."


def test_background_patch_is_discarded_after_experiment_switch(tmp_path):
    manager = _create_manager(tmp_path)
    started = threading.Event()
    release = threading.Event()

    def runner(state, spec):
        started.set()
        assert release.wait(2)
        return MaintenancePatch(
            run_updates={
                f"run-{index}": {
                    "summary_status": "summarized",
                    "summary": "stale",
                }
                for index in range(5)
            }
        )

    runtime = SessionRuntime(
        manager,
        state=_state_with_pending(5),
        experiment_id="experiment_a",
        maintenance_runner=runner,
    )
    turn = runtime.begin_turn("trigger")
    assert runtime.complete_turn(
        turn,
        messages=[AIMessage(content="Done.")],
        analysis_data=turn.baseline_state["analysis_data"],
        maintenance=MaintenanceSpec("memory-model"),
    )
    assert started.wait(2)

    runtime.switch_experiment(
        "experiment_b",
        autosave_current=False,
        autoload=False,
    )
    release.set()
    assert runtime.wait_for_background_maintenance(2)

    assert runtime.experiment_id == "experiment_b"
    assert runtime.snapshot()["analysis_data"].get("conversation_memory", {}).get("run_log", []) == []


# Saving and loading


def test_session_save_does_not_write_repl_state(tmp_path):
    session_path = tmp_path / "autosave.json"

    qt_save_session(str(session_path), {"messages": [], "analysis_data": {"analysis_context": {}}})

    payload = json.loads(session_path.read_text())
    assert "repl_state" not in payload
    assert not (tmp_path / "autosave.repl.json.gz").exists()


def test_session_load_ignores_legacy_repl_state_metadata(tmp_path):
    session_path = tmp_path / "autosave.json"
    session_path.write_text(
        json.dumps(
            {
                "version": "1.0",
                "messages": [],
                "analysis_data": {"analysis_context": {}},
                "repl_state": {
                    "enabled": True,
                    "path": str(tmp_path / "autosave.repl.json.gz"),
                },
            }
        )
    )

    loaded = qt_load_session(str(session_path))

    assert loaded["messages"] == []
    assert "repl_state" not in loaded["analysis_data"]
    assert loaded["analysis_data"]["analysis_context"].get("pointing_points") == {}


def test_session_save_strips_python_repl_tool_call_code(tmp_path):
    session_path = tmp_path / "autosave.json"
    generated_code = "print('do not preserve generated code between runs')\n" * 80
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "python_repl_tool", "args": {"query": generated_code}, "id": "call-1"}],
            )
        ],
        "analysis_data": {"analysis_context": {}},
    }

    qt_save_session(str(session_path), state)

    payload = json.loads(session_path.read_text())
    saved_query = payload["messages"][0]["tool_calls"][0]["args"]["query"]
    assert "do not preserve generated code" not in saved_query
    assert "omitted" in saved_query
    assert "original_query_chars" in saved_query


def test_session_save_omits_per_turn_context_telemetry(tmp_path):
    session_path = tmp_path / "autosave.json"
    analysis_data = {
        "analysis_context": {},
        "context_window_diagnostics": {"raw": {"total_chars": 900}, "sent_to_llm": {"total_chars": 300}},
        "model_option": "gpt-5.4",
    }

    qt_save_session(str(session_path), {"messages": [], "analysis_data": analysis_data})

    payload = json.loads(session_path.read_text())
    assert "context_window_diagnostics" not in payload["analysis_data"]
    assert payload["analysis_data"]["model_option"] == "gpt-5.4"
    # The live object keeps its telemetry so the token display is unaffected.
    assert "context_window_diagnostics" in analysis_data


# Settings


def test_runtime_registry_contains_gui_and_cli_critical_knobs():
    specs = setting_specs()

    for key in (
        "model/current",
        "agent/recursion_limit",
        "reasoning/effort",
        "visual_inspect/reasoning_effort",
        "tracking/grounding_backend",
        "tracking/verbose_diagnostics",
        "tracking/target_anchor_count",
        "tracking/training_validation_mode",
        "segmentation/chunk_size",
        "skills/max_active",
        "session/autosave_enabled",
        "tools/tracking_and_pose_estimation",
        "cli/auto_open_reviews",
    ):
        assert key in specs


def test_known_setting_values_are_typed_and_validated():
    assert coerce_setting_value("tracking/target_anchor_count", "80") == 80
    assert coerce_setting_value("tracking/verbose_diagnostics", "on") is True
    assert coerce_setting_value("tools/NEUROSAM", "off") is False
    assert coerce_setting_value("skills/duplicate_threshold", "0.75") == pytest.approx(0.75)
    assert coerce_setting_value("tracking/training_validation_patience", "200") == 200

    with pytest.raises(ValueError):
        coerce_setting_value("tracking/grounding_backend", "unknown")
    with pytest.raises(ValueError):
        coerce_setting_value("tracking/target_anchor_count", "2")
    with pytest.raises(ValueError):
        coerce_setting_value("tracking/training_validation_patience", "201")
    with pytest.raises(ValueError):
        coerce_setting_value("tracking/training_validation_mode", "external")


def test_verbose_tracking_diagnostics_default_to_off():
    assert runtime_setting_defaults()["tracking/verbose_diagnostics"] is False


def test_paintpoint_direct_bbox_defaults_on_and_remains_opt_out():
    defaults = runtime_setting_defaults()

    assert defaults["tracking/paintpoint_use_direct_bbox_localization"] is True
    paintpoint = apply_runtime_settings(
        {},
        {"tracking/grounding_backend": "paintpoint"},
    )
    assert paintpoint["paintpoint_use_direct_bbox_localization"] is True

    silhouette = apply_runtime_settings(
        {},
        {
            "tracking/grounding_backend": "paintpoint",
            "tracking/paintpoint_use_direct_bbox_localization": False,
        },
    )
    assert silhouette["paintpoint_use_direct_bbox_localization"] is False


def test_reasoning_defaults_high_and_none_is_not_selectable():
    spec = setting_specs()["reasoning/effort"]

    assert spec.default == "high"
    assert spec.choices == ("low", "medium", "high", "xhigh")
    with pytest.raises(ValueError):
        coerce_setting_value("reasoning/effort", "none")


def test_visual_inspection_reasoning_defaults_low_and_is_independent():
    spec = setting_specs()["visual_inspect/reasoning_effort"]

    assert spec.default == "low"
    assert spec.choices == ("low", "medium", "high", "xhigh")
    assert (
        coerce_setting_value(
            "visual_inspect/reasoning_effort",
            "medium",
        )
        == "medium"
    )
    with pytest.raises(ValueError):
        coerce_setting_value(
            "visual_inspect/reasoning_effort",
            "none",
        )


def test_legacy_none_reasoning_preferences_migrate_to_high(tmp_path):
    path = tmp_path / "legacy-settings.json"
    path.write_text(
        json.dumps({"reasoning/effort": "none"}),
        encoding="utf-8",
    )

    store = JsonSettingsStore(path)
    layered = LayeredSettings(
        store,
        session_overrides={"reasoning/effort": "none"},
    )

    assert store.get("reasoning/effort") == "high"
    assert layered.get("reasoning/effort") == "high"


def test_arbitrary_extension_settings_remain_adjustable():
    assert coerce_setting_value("custom/new_knob", "true") is True
    assert coerce_setting_value("custom/count", "12") == 12
    assert coerce_setting_value("custom/list", '["a", "b"]') == ["a", "b"]
    assert coerce_setting_value("custom/label", "plain text") == "plain text"


def test_json_settings_store_persists_overrides_atomically(tmp_path):
    path = tmp_path / "cli-settings.json"
    store = JsonSettingsStore(path)

    store.set("model/current", "gpt-test")
    store.set("tracking/target_anchor_count", "55")
    store.set("tools/NEUROSAM", "false")

    reloaded = JsonSettingsStore(path)
    assert reloaded.get("model/current") == "gpt-test"
    assert reloaded.get("tracking/target_anchor_count") == 55
    assert reloaded.get("tools/NEUROSAM") is False
    assert json.loads(path.read_text())["tracking/target_anchor_count"] == 55

    reloaded.reset("tracking/target_anchor_count")
    assert (
        reloaded.get("tracking/target_anchor_count")
        == runtime_setting_defaults()["tracking/target_anchor_count"]
    )


def test_json_settings_store_bulk_update_rolls_back_on_sync_failure(
    tmp_path,
    monkeypatch,
):
    store = JsonSettingsStore(tmp_path / "settings.json")
    store.set("reasoning/effort", "low")

    def fail_sync():
        raise OSError("disk unavailable")

    monkeypatch.setattr(store, "sync", fail_sync)

    with pytest.raises(OSError, match="disk unavailable"):
        store.update(
            {
                "reasoning/effort": "high",
                "tracking/target_anchor_count": 80,
            }
        )

    assert store.get("reasoning/effort") == "low"
    assert store.contains("tracking/target_anchor_count") is False


def test_loaded_global_and_session_settings_are_canonically_typed(
    tmp_path,
):
    path = tmp_path / "legacy-settings.json"
    path.write_text(
        json.dumps(
            {
                "session/autoload_enabled": "false",
                "session/autosave_enabled": "false",
                "cli/auto_open_reviews": "false",
                "tracking/target_anchor_count": "75",
                "tracking/grounding_backend": "molmo_video",
                "agent/recursion_limit": "invalid",
            }
        ),
        encoding="utf-8",
    )

    store = JsonSettingsStore(path)
    settings = LayeredSettings(
        store,
        session_overrides={
            "streaming/enabled": "false",
            "skills/max_active": "3",
            "tracking/training_validation_fraction": "invalid",
        },
    )

    assert store.get("session/autoload_enabled") is False
    assert store.get("session/autosave_enabled") is False
    assert store.get("cli/auto_open_reviews") is False
    assert store.get("tracking/target_anchor_count") == 75
    assert store.get("tracking/grounding_backend") == "molmo"
    assert store.get("agent/recursion_limit") == 400
    assert settings.get("streaming/enabled") is False
    assert settings.get("skills/max_active") == 3
    assert (
        settings.get("tracking/training_validation_fraction")
        == runtime_setting_defaults()["tracking/training_validation_fraction"]
    )


def test_apply_runtime_settings_builds_graph_and_tool_payload():
    values = {
        "model/current": "gpt-cli",
        "reasoning/effort": "high",
        "tracking/target_anchor_count": 75,
        "tracking/training_validation_enabled": True,
        "tracking/training_validation_mode": "holdout",
        "tools/NEUROSAM": False,
        "skills/max_active": 2,
    }

    data = apply_runtime_settings({}, values)

    assert data["model_option"] == "gpt-cli"
    assert data["reasoning_effort"] == "high"
    assert data["tracking_backend"] == "behaveagent_pose"
    assert data["target_anchor_count"] == 75
    assert data["training_validation_enabled"] is True
    assert data["training_validation_mode"] == "holdout"
    assert data["_settings"]["tools/NEUROSAM"] is False
    assert data["_settings"]["context/run_summary_model"] == ""
    assert data["_settings"]["context/recent_completed_turn_min"] == 2
    assert data["_settings"]["context/recent_completed_turn_max"] == 5
    assert data["_settings"]["context/recent_conversation_token_budget"] == 4000
    assert data["skills_settings"]["skills/max_active"] == 2
    assert data["gemini_optimization"] == {
        "enabled": False,
        "resolution_scale": 2,
        "target_fps": 1,
    }


def test_validation_mode_and_legacy_grounding_values_are_normalized():
    legacy_enabled = apply_runtime_settings(
        {},
        {
            "tracking/training_validation_enabled": True,
            "tracking/training_validation_mode": "none",
            "tracking/grounding_backend": "molmo_video",
        },
    )
    enabled = apply_runtime_settings(
        {},
        {"tracking/training_validation_mode": "holdout"},
    )

    assert legacy_enabled["training_validation_enabled"] is True
    assert legacy_enabled["grounding_backend"] == "molmo"
    assert enabled["training_validation_enabled"] is True


def test_build_runtime_analysis_data_uses_experiment_paths(tmp_path):
    root = tmp_path / "experiments" / "demo"
    video = tmp_path / "mouse.mp4"
    data = build_runtime_analysis_data(
        experiment_root=root,
        experiment_id="demo",
        video_path=str(video),
        settings={"tracking/target_anchor_count": 60},
    )

    assert data["experiment_id"] == "demo"
    assert data["experiment_root"] == str(root.resolve())
    assert data["video_metadata"]["videos_folder"] == str((root / "videos").resolve())
    assert data["video_path"] == str(video.resolve())
    assert data["target_anchor_count"] == 60
    assert root.is_dir()


def test_every_tool_toggle_is_exposed_by_shared_registry():
    from tools.tool_catalog import iter_tool_setting_keys

    toggles = runtime_tool_settings()
    assert set(toggles) == {f"tools/{key}" for key in iter_tool_setting_keys()}


def test_catalog_toggles_disable_only_the_named_tool():
    from tools.registry import get_tools
    from tools.tool_catalog import TOOL_CATALOG

    enabled = {tool.name for tool in get_tools()}
    for item in TOOL_CATALOG:
        name = item["tool_name"]
        assert name in enabled
        disabled = get_tools({f"tools/{item['key']}": False})
        assert {tool.name for tool in disabled} == enabled - {name}


def test_saved_preferences_cannot_reenable_retired_tools():
    from tools.registry import get_tools
    from tools.tool_catalog import TOOL_NAME_TO_SETTING_KEY, iter_tool_setting_keys

    retired = {"behavioral_clustering", "name_behavioral_clusters", "create_analysis_plan"}
    saved = {f"tools/{name}": True for name in retired}
    saved["planning/enabled"] = True

    assert retired.isdisjoint(tool.name for tool in get_tools(saved))
    assert retired.isdisjoint(TOOL_NAME_TO_SETTING_KEY)
    assert retired.isdisjoint(iter_tool_setting_keys())
    assert saved.keys().isdisjoint(setting_specs())
    assert [tool.name for tool in get_tools(runtime_graph_settings(saved))] == [
        tool.name for tool in get_tools()
    ]


@pytest.mark.parametrize(
    "module", ["tools.planning", "tools.interactive.clustering", "tools.interactive.cluster_naming"]
)
def test_retired_tool_modules_are_absent(module):
    from importlib.util import find_spec

    assert find_spec(module) is None


def test_graph_snapshot_keeps_runtime_settings_beyond_tool_toggles():
    snapshot = runtime_graph_settings(
        {
            "context/run_summary_model": "gpt-summary",
            "session/autosave_enabled": False,
            "cli/render_markdown": False,
        }
    )

    assert snapshot["context/run_summary_model"] == "gpt-summary"
    assert "session/autosave_enabled" not in snapshot
    assert "cli/render_markdown" not in snapshot


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("skills/duplicate_threshold", "nan"),
        ("skills/duplicate_threshold", "inf"),
        ("custom/value", float("nan")),
        ("custom/value", '{"nested": NaN}'),
    ],
)
def test_settings_reject_non_finite_numbers(key, value):
    with pytest.raises(ValueError, match="finite"):
        coerce_setting_value(key, value)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("model/current", ""),
        ("model/openai", "   "),
        ("session/autosave_filename", "../outside.json"),
        ("session/autosave_filename", ""),
    ],
)
def test_required_model_and_autosave_values_are_validated(key, value):
    with pytest.raises(ValueError):
        coerce_setting_value(key, value)


def test_clearing_a_secret_also_removes_duplicate_declarations(tmp_path, monkeypatch):
    import os

    from dotenv import dotenv_values

    from core.runtime_settings import set_secret

    path = tmp_path / "config.env"
    path.write_text(
        "export GOOGLE_API_KEY=first\n# keep\nGOOGLE_API_KEY = second\n"
        "'GOOGLE_API_KEY'=third\nOTHER_GOOGLE_API_KEY=unrelated\n"
    )
    monkeypatch.setattr(os, "environ", {})
    set_secret("google", "", config_path=path)
    assert dotenv_values(path) == {"GOOGLE_API_KEY": "", "OTHER_GOOGLE_API_KEY": "unrelated"}
    assert path.read_text() == 'GOOGLE_API_KEY=""\n# keep\nOTHER_GOOGLE_API_KEY=unrelated\n'


def test_first_secret_save_creates_private_file_and_preserves_existing_settings(tmp_path, monkeypatch):
    import os

    from dotenv import dotenv_values

    from core.runtime_settings import set_secret

    path = tmp_path / "config.env"
    monkeypatch.setattr(os, "environ", {})
    set_secret("openai", "example", config_path=path)
    set_secret("google", 'test "value"', config_path=path)
    assert path.stat().st_mode & 0o777 == 0o600
    assert dotenv_values(path) == {"OPENAI_API_KEY": "example", "GOOGLE_API_KEY": 'test "value"'}
    assert os.environ["OPENAI_API_KEY"] == "example"
    original = path.read_bytes()
    with pytest.raises(ValueError, match="single line"):
        set_secret("google", "a\nSECOND=value", config_path=path)
    assert path.read_bytes() == original


def test_configuration_uses_repository_not_current_directory(tmp_path, monkeypatch):
    import os

    from core import runtime_settings

    path = tmp_path / "project" / "config.env"
    path.parent.mkdir()
    path.write_text("TEST_BA_PROVIDER=repo\nTEST_BA_SHELL=local\n")
    (tmp_path / "config.env").write_text("TEST_BA_PROVIDER=cwd\n")
    (tmp_path / ".env").write_text("TEST_BA_OTHER=unexpected\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runtime_settings, "repository_config_env_path", lambda: path)
    monkeypatch.setattr(os, "environ", {"TEST_BA_SHELL": "exported"})
    runtime_settings.load_repository_config()
    assert os.environ["TEST_BA_PROVIDER"] == "repo"
    assert os.environ["TEST_BA_SHELL"] == "exported"
    assert "TEST_BA_OTHER" not in os.environ


def test_credentials_do_not_enter_shared_settings_or_graph_snapshots(tmp_path):
    store = JsonSettingsStore(tmp_path / "prefs.json")
    for field in ("OPENAI_API_KEY", "provider/access-token", "apiKey", "custom/authorization"):
        with pytest.raises(ValueError, match=r"config\.env"):
            store.set(field, "sample")
        assert field not in runtime_graph_settings({field: "sample"})
    assert not store.path.exists()


def test_repl_context_setting_preserves_zero_and_rejects_negative():
    from core.context_budget import CURRENT_REPL_CODE_CHARS

    key = "context/recent_repl_code_chars"
    assert runtime_graph_settings()[key] == CURRENT_REPL_CODE_CHARS
    assert runtime_graph_settings({key: "0"})[key] == 0
    with pytest.raises(ValueError):
        coerce_setting_value(key, "-1")


# Shared limits and records
# Shared context budgets, experiment paths and artifact records.


def test_repl_record_caps_share_one_constant():
    from core import context_budget
    from core.analysis_sdk import MAX_REPL_RESULT_RECORDS as SDK_CAP
    from core.repl_results import MAX_REPL_LOG_RECORDS, MAX_REPL_RESULT_RECORDS
    from core.state_utils import MAX_PYTHON_REPL_STATE_RECORDS

    assert (
        MAX_REPL_LOG_RECORDS
        == MAX_REPL_RESULT_RECORDS
        == MAX_PYTHON_REPL_STATE_RECORDS
        == SDK_CAP
        == context_budget.MAX_REPL_RECORDS
    )


def test_message_utils_budgets_come_from_context_budget():
    from core import context_budget, message_utils

    assert message_utils.POINTING_CONTEXT_MAX_CHARS == context_budget.POINTING_CONTEXT_MAX_CHARS
    assert message_utils.CURRENT_REPL_CONTEXT_KEEP_LAST == context_budget.CURRENT_REPL_CONTEXT_KEEP_LAST


def test_durable_data_lives_under_long_term_memory(tmp_path):
    from core import artifact_paths as ap

    data = {"experiment_root": str(tmp_path)}
    assert ap.pointing_dir(data) == tmp_path / "long_term_memory" / "pointing"
    assert ap.coordinates_dir(data) == tmp_path / "long_term_memory" / "coordinates"
    assert ap.masks_dir(data) == tmp_path / "long_term_memory" / "masks"
    assert ap.ledger_path(data) == tmp_path / "long_term_memory" / "artifacts.json"
    # The dirs are created on access.
    assert ap.pointing_dir(data).is_dir()


def test_logs_and_media_are_siblings_of_memory(tmp_path):
    from core import artifact_paths as ap

    data = {"experiment_root": str(tmp_path)}
    assert ap.repl_log_dir(data) == tmp_path / "logs" / "python_repl"
    assert ap.run_metrics_dir(data) == tmp_path / "logs" / "run_metrics"
    assert ap.traces_dir(data, "run_7") == tmp_path / "logs" / "traces" / "run_7"
    assert ap.plots_dir(data) == tmp_path / "plots"
    assert ap.videos_dir(data) == tmp_path / "videos"


def test_experiment_root_fallbacks():
    from core import artifact_paths as ap

    assert ap.has_experiment_root({"experiment_root": "/x"}) is True
    assert ap.has_experiment_root({"experiment_id": "exp1"}) is True
    assert ap.has_experiment_root({}) is False
    # No experiment -> scratch root under the repo, not an experiment dir.
    assert ap.experiment_root({}).name == "tmp"


def test_global_resources_are_outside_experiment_root(tmp_path):
    from core import artifact_paths as ap

    data = {"experiment_root": str(tmp_path)}
    model_dir = ap.global_model_library_dir(data)
    skills_dir = ap.global_skills_dir(data)
    # Shared libraries must NOT live inside a single experiment's tree.
    assert str(tmp_path) not in str(model_dir)
    assert str(tmp_path) not in str(skills_dir)


def test_context_creates_and_returns_same_dict():
    from core import state_store

    data = {}
    ctx = state_store.context(data)
    ctx["k"] = 1
    assert data["analysis_context"]["k"] == 1
    assert state_store.context(data) is ctx  # idempotent


def test_read_context_never_creates_the_key():
    from core import state_store

    data = {}
    assert state_store.read_context(data) == {}
    assert "analysis_context" not in data  # read is non-mutating


def test_append_record_caps_to_budget():
    from core import state_store
    from core.context_budget import MAX_REPL_RECORDS

    data = {}
    for i in range(MAX_REPL_RECORDS + 10):
        state_store.append_record(data, "python_repl_results", {"i": i})
    records = state_store.read_context(data)["python_repl_results"]
    assert len(records) == MAX_REPL_RECORDS
    assert records[-1]["i"] == MAX_REPL_RECORDS + 9  # newest kept


def test_ledger_roundtrips_to_long_term_memory(tmp_path):
    from core import artifact_paths, state_store

    data = {"experiment_root": str(tmp_path)}
    artifacts = [{"id": "a1", "kind": "pointing_mask", "path": "/x/m.h5d"}]
    path = state_store.save_ledger(data, artifacts)

    assert path == str(artifact_paths.ledger_path(data))
    on_disk = json.loads(artifact_paths.ledger_path(data).read_text(encoding="utf-8"))
    assert on_disk["artifacts"] == artifacts
    assert state_store.load_ledger(data) == artifacts


def test_failed_ledger_write_keeps_last_readable_artifacts(tmp_path):
    from core import state_store

    data = {"experiment_root": str(tmp_path)}
    previous = [{"kind": "tracking", "id": "valid"}]
    assert state_store.save_ledger(data, previous)
    recursive = {"id": "invalid"}
    recursive["self"] = recursive
    assert state_store.save_ledger(data, [recursive]) is None
    assert state_store.load_ledger(data) == previous


def test_ledger_is_noop_without_experiment_root():
    from core import state_store

    assert state_store.save_ledger({}, [{"id": "a"}]) is None
    assert state_store.load_ledger({}) == []


def test_nest_context_splits_memory_and_gates():
    from core import state_store

    flat = {"pointing_masks": {"a": 1}, "tracking_results": {}, "pointing_visual_qa": {"status": "pending"}}
    nested = state_store.nest_context(flat)
    assert set(nested) == {"memory", "gates"}
    assert "pointing_masks" in nested["memory"] and "tracking_results" in nested["memory"]
    assert nested["gates"] == {"pointing_visual_qa": {"status": "pending"}}


def test_nest_flatten_roundtrip_is_identity():
    from core import state_store

    flat = {"pointing_masks": {"a": 1}, "pointing_visual_qa": {"status": "pending"}, "artifacts": []}
    assert state_store.flatten_context(state_store.nest_context(flat)) == flat
    # Idempotent on already-flat / already-nested input.
    assert state_store.nest_context(state_store.nest_context(flat)) == state_store.nest_context(flat)
    assert state_store.flatten_context(flat) == flat


def test_session_persists_nested_context_and_loads_flat(tmp_path):
    import json

    from behaveagent_qt.utils.session import load_session, save_session

    state = {
        "messages": [],
        "analysis_data": {
            "experiment_root": str(tmp_path),
            "analysis_context": {
                "pointing_masks": {"nose": {"area_px": 5}},
                "pointing_visual_qa": {"status": "pending"},
            },
        },
    }
    path = tmp_path / "autosave.json"
    save_session(str(path), state)

    on_disk = json.loads(path.read_text())["analysis_data"]["analysis_context"]
    # Canonical on-disk schema is the two-bucket form.
    assert set(on_disk) == {"memory", "gates"}
    assert "pointing_masks" in on_disk["memory"]
    assert "pointing_visual_qa" in on_disk["gates"]

    # Runtime object stays flat after load.
    loaded = load_session(str(path))["analysis_data"]["analysis_context"]
    assert "pointing_masks" in loaded
    assert "pointing_visual_qa" in loaded
    assert "memory" not in loaded


# Paradigm state


def test_shared_paradigm_state_compacts_parsed_report():
    parsed = {
        "paradigm_label": "object_interaction_open_field",
        "paradigm_family": "exploration",
        "paradigm_familiar": True,
        "paradigm_description": "Mouse explores objects.",
        "overall_confidence": "MEDIUM",
        "classification_evidence": "Objects and arena are visible.",
        "key_behaviors": ["approach", "sniff", "rear", "extra", "extra2", "extra3", "extra4"],
        "behavioral_goals": ["object investigation bouts", "time near object"],
        "suggested_features": [
            {"name": "nose", "description": "nose tip", "visible": True, "rationale": "contact proxy"},
            {"name": "body_center", "description": "centroid", "visible": True, "rationale": "locomotion"},
        ],
        "not_trackable_features": [
            {
                "name": "whiskers",
                "description": "fine whiskers",
                "visible": False,
                "rationale": "not resolved",
            }
        ],
        "competing_hypotheses": [{"label": "too bulky"}],
    }

    identity = compact_paradigm_identity(parsed)
    state = compact_paradigm_state(
        parsed,
        artifact="/tmp/paradigm.json",
        video_path="/tmp/example_nort.mp4",
    )

    assert identity == {
        "label": "object_interaction_open_field",
        "family": "exploration",
        "familiar": True,
        "description": "Mouse explores objects.",
        "confidence": "MEDIUM",
    }
    assert state["artifact"] == "/tmp/paradigm.json"
    assert state["source_video_name"] == "example_nort.mp4"
    assert state["key_behaviors"] == ["approach", "sniff", "rear", "extra", "extra2", "extra3"]
    assert state["suggested_features"] == [
        {"name": "nose", "description": "nose tip", "rationale": "contact proxy"},
        {"name": "body_center", "description": "centroid", "rationale": "locomotion"},
    ]
    assert "competing_hypotheses" not in state


def test_shared_paradigm_context_migrates_and_deletes_stale_fields():
    context = {
        "paradigm_summary": "raw text",
        "features": {
            "paradigm_label": "open_field_test",
            "paradigm_family": "exploration",
            "paradigm_description": "A mouse explores an arena.",
            "overall_confidence": "HIGH",
            "behavioral_goals": ["locomotion"],
            "suggested_features": [{"name": "body_center"}],
        },
        "paradigm": {
            "label": "open_field_test",
            "confidence": "HIGH",
            "competing_hypotheses": [{"label": "raw"}],
        },
        "scene": {"saved_path": "/tmp/open_field_paradigm.json"},
    }

    compact_paradigm_context_inplace(context)

    assert "paradigm_summary" not in context
    assert "features" not in context
    assert context["paradigm"] == {
        "label": "open_field_test",
        "family": "exploration",
        "description": "A mouse explores an arena.",
        "confidence": "HIGH",
    }
    assert context["paradigm_state"] == {
        "artifact": "/tmp/open_field_paradigm.json",
        "behavioral_goals": ["locomotion"],
        "suggested_features": [{"name": "body_center"}],
    }


def test_unparsed_paradigm_state_is_artifact_backed_not_raw_text():
    state = unparsed_paradigm_state("raw report " * 10, artifact="/tmp/raw.json", video_path="/tmp/nort.mp4")

    assert state == {
        "status": "unparsed",
        "artifact": "/tmp/raw.json",
        "source_video_name": "nort.mp4",
        "raw_chars": 110,
    }


# Paradigm identification


def test_paradigm_identification_stores_compact_runtime_state(monkeypatch):
    from tools.interactive import paradigm_identification as paradigm_module

    parsed = {
        "paradigm_label": "object_interaction_open_field",
        "paradigm_family": "exploration",
        "paradigm_familiar": True,
        "paradigm_description": "Mouse explores an arena containing objects.",
        "classification_evidence": "Top-view arena and object contacts indicate object investigation.",
        "competing_hypotheses": [
            {
                "label": "novel_object_recognition",
                "confidence_pct": 70,
                "evidence_for": "Objects are present.",
                "evidence_against": "Familiarization phase is unknown.",
            },
            {
                "label": "open_field_test",
                "confidence_pct": 30,
                "evidence_for": "Open arena exploration is visible.",
                "evidence_against": "Objects drive the likely task.",
            },
        ],
        "overall_confidence": "MEDIUM",
        "species": "mouse",
        "num_subjects": 1,
        "camera_angle": "top_view",
        "camera_distance_scale": 4,
        "arena_description": "Blue square arena with two objects.",
        "behavioral_goals": [
            "object investigation bouts",
            "time near each object",
            "center vs perimeter occupancy",
        ],
        "suggested_features": [
            {"name": "nose", "description": "nose tip", "visible": True, "rationale": "best contact proxy"},
            {
                "name": "body_center",
                "description": "body centroid",
                "visible": True,
                "rationale": "locomotion",
            },
        ],
        "not_trackable_features": [
            {
                "name": "whiskers",
                "description": "fine whiskers",
                "visible": False,
                "rationale": "not resolved",
            }
        ],
        "overall_rationale": "These fields support object-investigation analysis.",
    }

    with tempfile.NamedTemporaryFile(suffix=".mp4") as video_file:
        monkeypatch.setattr(
            paradigm_module,
            "_extract_frames_from_video",
            lambda _path, n_frames=5: [np.zeros((2, 2, 3), dtype=np.uint8)],
        )
        monkeypatch.setattr(
            paradigm_module,
            "_call_llm_with_frames",
            lambda _frames, _model_name: json.dumps(parsed),
        )
        monkeypatch.setattr(
            paradigm_module,
            "_save_to_experiment",
            lambda *_args, **_kwargs: "/tmp/exp/long_term_memory/paradigm/nort_paradigm.json",
        )
        monkeypatch.setattr(paradigm_module, "_get_video_metadata", lambda _path: {})

        result = paradigm_module.paradigm_identification.func(
            {
                "analysis_data": {
                    "video_metadata": {
                        "videos": {
                            "mouse.mp4": {
                                "path": video_file.name,
                            },
                        },
                    },
                },
            },
            "call_1",
        )

    ctx = result.update["analysis_data"]["analysis_context"]

    assert "paradigm_summary" not in ctx
    assert "features" not in ctx
    assert ctx["paradigm"] == {
        "label": "object_interaction_open_field",
        "family": "exploration",
        "familiar": True,
        "description": "Mouse explores an arena containing objects.",
        "confidence": "MEDIUM",
    }
    assert ctx["paradigm_state"]["artifact"] == "/tmp/exp/long_term_memory/paradigm/nort_paradigm.json"
    assert ctx["paradigm_state"]["behavioral_goals"] == [
        "object investigation bouts",
        "time near each object",
        "center vs perimeter occupancy",
    ]
    assert ctx["paradigm_state"]["suggested_features"] == [
        {"name": "nose", "description": "nose tip", "rationale": "best contact proxy"},
        {"name": "body_center", "description": "body centroid", "rationale": "locomotion"},
    ]
    assert "competing_hypotheses" not in json.dumps(ctx)
