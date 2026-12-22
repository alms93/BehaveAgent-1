"""Turns shared by the GUI and the CLI: events, errors, stops and unattended runs."""

import json
import threading

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

import graph
from core import agent_runtime
from core.agent_runtime import graph_event_messages, merge_graph_event_analysis, tool_intent_subtitle
from core.cancellation import ExecutionCancelled
from core.codex_app_server import CodexCompatibilityError
from core.state_utils import (
    REPLACE_WHOLE_KEYS,
    clear_pending_action,
    deep_merge_dicts,
    deep_merge_inplace,
    set_pending_action,
)
from graph import merge_tool_node_result

# Agent runtime


class FakeProviderError(RuntimeError):
    def __init__(
        self,
        message,
        *,
        status_code=None,
        body=None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


def test_provider_account_quota_errors_have_one_friendly_message():
    failures = [
        FakeProviderError(
            "Error code: 429",
            status_code=429,
            body={"error": {"code": "credit_balance_exhausted"}},
        ),
        FakeProviderError(
            "Your credit balance is too low to access the API.",
            status_code=400,
        ),
        FakeProviderError(
            "429 RESOURCE_EXHAUSTED: quota exceeded",
            status_code=429,
        ),
    ]

    messages = {agent_runtime.user_facing_runtime_error(error) for error in failures}

    assert messages == {
        (
            "The selected model provider has no API credits or quota "
            "remaining. Please top up or check billing for that provider, "
            "or switch models, then try again."
        )
    }


def test_provider_error_categories_do_not_expose_raw_payloads():
    cases = [
        (
            FakeProviderError("too many requests", status_code=429),
            "rate limit",
        ),
        (
            FakeProviderError(
                "secret raw authentication payload",
                status_code=401,
            ),
            "rejected the API key",
        ),
        (
            FakeProviderError("upstream unavailable", status_code=503),
            "temporarily unavailable",
        ),
        (
            RuntimeError("secret internal implementation detail"),
            "unexpected error",
        ),
    ]

    for error, expected in cases:
        message = agent_runtime.user_facing_runtime_error(error)
        assert expected in message
        assert str(error) not in message


def test_codex_compatibility_error_requests_cli_update():
    message = agent_runtime.user_facing_runtime_error(CodexCompatibilityError("raw protocol mismatch"))

    assert "dynamic-tool protocol" in message
    assert "Update the Codex CLI" in message
    assert "raw protocol mismatch" not in message


@pytest.mark.parametrize(
    ("failure", "provider"),
    [
        ("The api_key client option must be set ... OPENAI_API_KEY environment variable", "OpenAI"),
        ("Expected either api_key or auth_token to be set", "Anthropic"),
        ("GOOGLE_API_KEY or GEMINI_API_KEY is required for Gemini 2.5 models.", "Google"),
    ],
)
def test_missing_credentials_explain_setup_without_exposing_the_payload(failure, provider):
    error = RuntimeError(f"{failure} private diagnostic")
    message = agent_runtime.user_facing_runtime_error(error)
    assert f"{provider} API key" in message
    assert "Models & API" in message
    assert f"/settings secret set {provider.lower()}" in message
    assert "private diagnostic" not in message


def test_run_turn_emits_no_raw_exception_or_traceback():
    raw_error = "secret provider response body"

    def fail_stream(*_args, **_kwargs):
        raise RuntimeError(raw_error)

    events = []
    outcome = agent_runtime.run_turn(
        [],
        {},
        model="gpt-test",
        sink=events.append,
        postprocess=False,
        stream_factory=fail_stream,
    )

    error_event = next(event for event in events if event.kind == "error")
    assert outcome.status == "error"
    assert outcome.error == error_event.text
    assert raw_error not in outcome.error
    assert "traceback" not in error_event.data


def test_run_turn_sanitizes_provider_copy_without_mutating_durable_history():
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
    durable_messages = [
        HumanMessage(content="track this"),
        partial,
        HumanMessage(content="continue after stopping"),
    ]
    provider_inputs = []

    def inspect_stream(messages, *_args, **_kwargs):
        provider_inputs.append(messages)
        yield {"agent": {"messages": [AIMessage(content="Continued safely.")]}}

    outcome = agent_runtime.run_turn(
        durable_messages,
        {},
        model="gpt-test",
        postprocess=False,
        stream_factory=inspect_stream,
    )

    assert outcome.status == "success"
    assert partial.tool_calls[0]["id"] == "call-track"
    assert provider_inputs[0][1].content == "Starting tracking."
    assert provider_inputs[0][1].tool_calls == []


def test_process_graph_event_normalizes_messages_tools_and_state():
    events = []
    emitted = []
    analysis = {"analysis_context": {}}
    tool_call = AIMessage(
        content="",
        tool_calls=[{"name": "python_repl_tool", "args": {"query": "2+2"}, "id": "c1"}],
    )
    tool_result = ToolMessage(
        content="4",
        name="python_repl_tool",
        tool_call_id="c1",
    )

    agent_runtime.process_graph_event(
        {
            "agent": {"messages": [tool_call]},
            "tools": {
                "messages": [tool_result],
                "analysis_data": {"answer": 4},
            },
        },
        emitted_messages=emitted,
        analysis_data=analysis,
        sink=events.append,
        active_tools=set(),
    )

    assert emitted == [tool_call, tool_result]
    assert analysis["answer"] == 4
    assert [event.kind for event in events].count("message") == 2
    assert {event.data.get("status") for event in events if event.kind == "tool"} == {
        "running",
        "completed",
    }


def test_run_turn_returns_updates_and_forwards_recursion_limit(monkeypatch):
    captured = {}

    def fake_stream(messages, analysis_data, model, settings, **kwargs):
        captured.update(
            messages=messages,
            model=model,
            settings=settings,
            recursion_limit=kwargs["recursion_limit"],
        )
        yield {
            "agent": {
                "messages": [AIMessage(content="done")],
                "analysis_data": {"result": "ok"},
            }
        }

    monkeypatch.setattr(agent_runtime, "_stream_graph", fake_stream)
    events = []
    outcome = agent_runtime.run_turn(
        [],
        {},
        model="gpt-test",
        settings={"tools/NEUROSAM": False},
        sink=events.append,
        recursion_limit=37,
        postprocess=False,
    )

    assert outcome.status == "success"
    assert outcome.analysis_data["result"] == "ok"
    assert outcome.messages[0].content == "done"
    assert captured["recursion_limit"] == 37
    assert captured["settings"] == {"tools/NEUROSAM": False}
    assert events[-1].kind == "finished"


def test_successful_turn_only_queues_background_semantic_work(monkeypatch):
    def fake_stream(*_args, **_kwargs):
        yield {
            "agent": {
                "messages": [AIMessage(content="The setup was verified.")],
            }
        }

    def forbidden_inference(*_args, **_kwargs):
        raise AssertionError("foreground postprocessing must not call a model")

    monkeypatch.setattr(agent_runtime, "_stream_graph", fake_stream)
    monkeypatch.setattr(
        "core.runtime_inference.runtime_text_completion",
        forbidden_inference,
    )

    outcome = agent_runtime.run_turn(
        [HumanMessage(content="inspect the setup")],
        {},
        model="gpt-test",
        settings={"context/run_summary_model": "memory-model"},
    )

    assert outcome.status == "success"
    assert outcome.maintenance is not None
    assert outcome.maintenance.model_name == "memory-model"
    digest = outcome.analysis_data["conversation_memory"]["run_log"][-1]
    assert digest["summary_status"] == "pending"
    assert digest["summary_source"] == "The setup was verified."
    assert digest["message_start_index"] == 0
    assert digest["message_end_index"] == 2
    assert "summary" not in digest


def test_run_turn_honors_cooperative_cancellation(monkeypatch):
    cancel = threading.Event()

    def fake_stream(*_args, **_kwargs):
        cancel.set()
        yield {"agent": {"messages": [AIMessage(content="too late")]}}

    monkeypatch.setattr(agent_runtime, "_stream_graph", fake_stream)
    outcome = agent_runtime.run_turn(
        [],
        {},
        model="gpt-test",
        cancel_event=cancel,
        postprocess=False,
    )

    assert outcome.status == "cancelled"
    assert outcome.messages == []


def test_pending_action_emits_review_event(monkeypatch):
    def fake_stream(*_args, **_kwargs):
        yield {
            "agent": {
                "analysis_data": {
                    "pending_actions": {
                        "anchor_review": {"review_id": "r1"},
                    }
                }
            }
        }

    monkeypatch.setattr(agent_runtime, "_stream_graph", fake_stream)
    events = []
    outcome = agent_runtime.run_turn(
        [],
        {},
        model="gpt-test",
        sink=events.append,
        postprocess=False,
    )

    assert outcome.status == "success"
    review = [event for event in events if event.kind == "review"]
    assert review[0].data["action_type"] == "anchor_review"


def test_tracking_model_choice_does_not_emit_review_event(monkeypatch):
    def fake_stream(*_args, **_kwargs):
        yield {
            "agent": {
                "analysis_data": {
                    "pending_actions": {
                        "tracking_model_preview": {
                            "candidates": [{"id": "model-alpha"}],
                        },
                    },
                },
            },
        }

    monkeypatch.setattr(agent_runtime, "_stream_graph", fake_stream)
    events = []
    outcome = agent_runtime.run_turn(
        [],
        {},
        model="gpt-test",
        sink=events.append,
        postprocess=False,
    )

    assert outcome.status == "success"
    assert not [event for event in events if event.kind == "review"]


def test_analysis_finalization_blocks_current_turn_unreviewed_pointing_only():
    from graph import _analysis_finalization_issues

    analysis_data = {
        "analysis_context": {
            "pointing_visual_qa": {
                "status": "pending",
                "usable": False,
            }
        }
    }
    current_turn = [
        HumanMessage(content="localize the objects"),
        ToolMessage(
            content="points generated",
            name="pointing_tool",
            tool_call_id="pointing-1",
        ),
    ]
    later_turn = [
        *current_turn,
        HumanMessage(content="what is the video duration?"),
    ]

    assert _analysis_finalization_issues(analysis_data, current_turn) == [
        "pointing output has not passed its required visual-QA gate (status=pending)"
    ]
    assert _analysis_finalization_issues(analysis_data, later_turn) == []


def test_analysis_finalization_accepts_reviewed_current_turn_pointing():
    from graph import _analysis_finalization_issues

    analysis_data = {
        "analysis_context": {
            "pointing_visual_qa": {
                "status": "reviewed",
                "usable": True,
            }
        }
    }
    messages = [
        HumanMessage(content="localize the objects"),
        ToolMessage(
            content="points generated and reviewed",
            name="pointing_tool",
            tool_call_id="pointing-2",
        ),
    ]

    assert _analysis_finalization_issues(analysis_data, messages) == []


def test_analysis_finalization_checks_only_current_repl_artifacts(tmp_path):
    import json

    from core.analysis_sdk import AnalysisSDK
    from graph import _analysis_finalization_issues

    table = tmp_path / "summary.csv"
    table.write_text("metric,value\ntime,1\n", encoding="utf-8")
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    AnalysisSDK(analysis_data).register_derived_artifact(
        "old_orphan",
        paths={"table": str(table)},
        depends_on={"tracking": "missing-tracking"},
    )
    unrelated_call = [
        HumanMessage(content="calculate a separate scalar"),
        ToolMessage(
            content="REPL_RESULT_MEMORY\n" + json.dumps({"derived_artifact_ids": []}),
            name="python_repl_tool",
            tool_call_id="repl-unrelated",
        ),
    ]
    producing_call = [
        HumanMessage(content="make the summary"),
        ToolMessage(
            content="REPL_RESULT_MEMORY\n" + json.dumps({"derived_artifact_ids": ["old_orphan"]}),
            name="python_repl_tool",
            tool_call_id="repl-produced",
        ),
    ]

    assert _analysis_finalization_issues(analysis_data, unrelated_call) == []
    assert _analysis_finalization_issues(analysis_data, producing_call) == [
        "derived artifact old_orphan: tracking dependency 'missing-tracking' is not registered"
    ]


def test_finalization_detects_unregistered_declared_files_and_allows_repair(tmp_path):
    import json

    from core.analysis_sdk import AnalysisSDK
    from graph import _analysis_finalization_issues

    data = {"experiment_root": str(tmp_path)}
    output = tmp_path / "robot_distances.csv"
    output.write_text("robot,distance\nA,3\n")
    messages = [
        HumanMessage(content="calculate distances"),
        ToolMessage(
            name="python_repl_tool",
            tool_call_id="compute",
            content="REPL_RESULT_MEMORY\n"
            + json.dumps(
                {
                    "artifacts": [],
                    "derived_artifact_ids": [],
                    "published_results": [{"artifacts": {"distances": output.name}}],
                }
            ),
        ),
    ]
    issues = _analysis_finalization_issues(data, messages)
    assert len(issues) == 1 and "not registered" in issues[0]
    AnalysisSDK(data).register_derived_artifact("distances", paths={"table": str(output)})
    assert _analysis_finalization_issues(data, messages) == []
    output.unlink()
    assert "file does not exist" in _analysis_finalization_issues(data, messages)[0]
    assert _analysis_finalization_issues(data, messages + [HumanMessage(content="hello")]) == []


def test_finalization_ignores_inspection_paths_and_unpublished_preview_plots(tmp_path):
    from core.repl_results import _compact_repl_success
    from graph import _analysis_finalization_issues

    plot = tmp_path / "crop_preview.png"
    from PIL import Image

    Image.new("RGB", (4, 4)).save(plot)
    receipt = _compact_repl_success(
        'input /data/subjects.csv\n{"video_file":"videos\\/subject.mp4"}',
        [str(plot)],
        None,
    )
    messages = [
        HumanMessage(content="inspect before analysis"),
        ToolMessage(
            name="python_repl_tool",
            tool_call_id="inspect",
            content=receipt,
        ),
    ]
    assert _analysis_finalization_issues({"experiment_root": str(tmp_path)}, messages) == []


@pytest.mark.parametrize("model", ["gpt-5.4", "claude-sonnet-4-6"])
@pytest.mark.parametrize("failure", ["artifact", "empty"])
def test_runtime_retry_reaches_provider_through_real_prompt_preparation(
    tmp_path,
    monkeypatch,
    model,
    failure,
):
    from types import SimpleNamespace

    from langchain_core.messages import SystemMessage

    import graph

    sent = []
    marker = (
        "The current analysis cannot be reported as complete yet"
        if failure == "artifact"
        else "Your previous reply was empty"
    )

    def invoke(messages, **kwargs):
        sent.append(messages)
        if len(sent) == 1:
            return AIMessage(content="" if failure == "empty" else "Done.")
        assert any(marker in str(m.content) for m in messages)
        return AIMessage(content="Repaired.")

    monkeypatch.setattr(graph, "get_tools", lambda settings: [])
    monkeypatch.setattr(
        graph,
        "create_llm_with_tools",
        lambda *args, **kwargs: SimpleNamespace(invoke=invoke),
    )
    monkeypatch.setattr(
        graph,
        "_analysis_finalization_issues",
        lambda *args: (
            ["declared output summary.csv: file does not exist"]
            if failure == "artifact" and len(sent) == 1
            else []
        ),
    )
    state = {
        "analysis_data": {"experiment_root": str(tmp_path), "model_option": model},
        "messages": [HumanMessage(content="analyze")],
        "input_messages_len": [1],
    }
    config = {"configurable": {"model": model}}
    first = graph._call_agent(state, config)
    assert first.goto == "agent"
    nudge = first.update["messages"][0]
    assert isinstance(nudge, SystemMessage)
    assert nudge.additional_kwargs["behaveagent_runtime_instruction"]
    state["messages"].extend(first.update["messages"])
    second = graph._call_agent(state, config)
    assert second.goto == "__end__"
    assert second.update["messages"][-1].content == "Repaired."
    assert sent[0] != sent[1]
    state["messages"].extend(second.update["messages"])
    state["messages"].append(HumanMessage(content="a new request"))
    later = graph.prepare_agent_messages(state["messages"], state["analysis_data"])
    assert not any(marker in str(m.content) for m in later)


def test_failed_finalization_does_not_append_an_unvalidated_success_claim(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import graph

    monkeypatch.setattr(graph, "get_tools", lambda settings: [])
    monkeypatch.setattr(
        graph,
        "create_llm_with_tools",
        lambda *args, **kwargs: SimpleNamespace(
            invoke=lambda *args, **kwargs: AIMessage(content="Everything completed successfully.")
        ),
    )
    monkeypatch.setattr(graph, "prepare_agent_messages", lambda messages, *args: messages)
    monkeypatch.setattr(graph, "_analysis_finalization_issues", lambda *args: ["output file is missing"])
    result = graph._call_agent(
        {
            "analysis_data": {"experiment_root": str(tmp_path), "_analysis_finalization_retries": 1},
            "messages": [HumanMessage(content="analyze")],
            "input_messages_len": [1],
        },
        {"configurable": {"model": "test-model"}},
    )
    assert result.goto == "__end__"
    content = result.update["messages"][-1].content
    assert "remains incomplete" in content
    assert "Everything completed successfully" not in content


def test_anchor_resume_restores_exact_retry_request_on_cancellation(monkeypatch):
    from tools.interactive import tracking_review

    def cancel_resume(*_args, **_kwargs):
        raise ExecutionCancelled("stop")

    monkeypatch.setattr(
        tracking_review,
        "resume_tracking_from_anchor_review",
        cancel_resume,
    )
    resume_payload = {
        "entries": [{"reviewed_anchor_path": "/durable/corrected.npy"}],
        "review_id": "review-1",
        "review_revision": 4,
    }
    original_request = {"entries": [{"anchor_coords_path": "/source.npy"}]}

    outcome = agent_runtime.run_anchor_review_resume(
        {},
        resume_payload,
        retry_request=original_request,
    )

    assert outcome.status == "cancelled"
    assert outcome.analysis_data["pending_actions"]["anchor_review"] == (original_request)


def test_merge_graph_event_analysis_never_overwrites_discovery_state():
    from core.agent_runtime import merge_graph_event_analysis

    live = {
        "discovery": {"analysis_tasks": [{"id": "t1", "status": "complete"}]},
        "_discovery_task_runtime": {"task_id": "t1"},
        "artifacts": {"a": 1},
    }
    stale_snapshot = {
        "discovery": {"analysis_tasks": [{"id": "t1", "status": "running"}]},
        "_discovery_task_runtime": {"task_id": "stale"},
        "artifacts": {"b": 2},
    }

    merge_graph_event_analysis({"agent": {"analysis_data": stale_snapshot}}, live)
    merge_graph_event_analysis({"analysis_data": stale_snapshot}, live)

    assert live["discovery"]["analysis_tasks"][0]["status"] == "complete"
    assert live["_discovery_task_runtime"] == {"task_id": "t1"}
    assert live["artifacts"] == {"a": 1, "b": 2}


# Parallel tool calls
# Results of parallel tool batches reach the event stream, metrics and traces.


def test_mixed_command_and_plain_results_are_merged_in_order():
    result = [
        Command(update={"messages": [ToolMessage("tracked", tool_call_id="a")], "analysis_data": {"x": 1}}),
        {"messages": [ToolMessage("definitions", tool_call_id="b")]},
    ]
    merged = merge_tool_node_result(result)
    assert [m.tool_call_id for m in merged["messages"]] == ["a", "b"]
    assert merged["analysis_data"] == {"x": 1}


def test_navigation_commands_are_left_unchanged():
    result = [Command(update={"messages": []}, goto="agent"), {"messages": []}]
    assert merge_tool_node_result(result) is result


def test_list_updates_are_read_from_graph_events():
    event = {
        "tools": [
            {"messages": [ToolMessage("one", tool_call_id="a")], "analysis_data": {"k": {"a": 1}}},
            {"messages": [ToolMessage("two", tool_call_id="b")]},
        ]
    }
    assert [m.tool_call_id for m in graph_event_messages(event)] == ["a", "b"]
    state = {}
    merge_graph_event_analysis(event, state)
    assert state == {"k": {"a": 1}}


# Tool descriptions for the user


def test_repl_goal_comment_is_extracted():
    query = "import numpy as np\n# Goal: compute per-condition zone occupancy\nx = 1\n"
    assert tool_intent_subtitle("python_repl_tool", {"query": query}) == (
        "compute per-condition zone occupancy"
    )


def test_repl_falls_back_to_first_code_line():
    query = "import numpy as np\nfrom x import y\nspeeds = load_tracking_dataset(rec)\n"
    assert tool_intent_subtitle("python_repl_tool", {"query": query}).startswith("speeds = ")


def test_pointing_and_tracking_templates():
    subtitle = tool_intent_subtitle(
        "pointing_tool",
        {"targets": [{"name": "arena_corner_tl"}, {"name": "arena_corner_br"}], "frame_index": 120},
    )
    assert "arena_corner_tl" in subtitle and "frame 120" in subtitle
    subtitle = tool_intent_subtitle(
        "tracking_and_pose_estimation",
        {"tracking_objects": [{"name": "mouse", "keypoints": []}]},
    )
    assert subtitle == "Tracking mouse"


def test_inspect_and_unknown_tools():
    subtitle = tool_intent_subtitle(
        "visual_inspect_tool", {"analysis_goal": "qa_tracking_overlay", "image_paths": ["a", "b"]}
    )
    assert subtitle == "Checking qa_tracking_overlay (2 images)"
    assert tool_intent_subtitle("video_search", {"videos_folder": "/x"}) == ""
    assert tool_intent_subtitle("python_repl_tool", None) == ""


# Repeated failures


def test_repeated_tool_failure_ignores_log_names_but_allows_new_error_or_checkpoint():
    from langchain_core.messages import AIMessage, ToolMessage

    messages = []
    for index in range(3):
        messages.extend(
            [
                AIMessage(content=""),
                ToolMessage(
                    name="python_repl_tool",
                    tool_call_id=str(index),
                    content=(
                        "REPL_ERROR_SUMMARY\n{}\nError: ValueError: too many values to unpack (expected 6)\n"
                        f"Full traceback/log: /tmp/run_{index}.log"
                    ),
                ),
            ]
        )
    assert graph._repeated_tool_failure(messages, since=0)
    assert graph._repeated_tool_failure(messages, since=2) is None
    success = ToolMessage(
        content='REPL_RESULT_MEMORY\n{"published_results": [{"id": "checkpoint"}]}',
        name="python_repl_tool",
        tool_call_id="ok",
    )
    assert graph._repeated_tool_failure(messages + [success], since=0) is None
    changed = ToolMessage(
        content="Error: KeyError: nose", status="error", name="python_repl_tool", tool_call_id="different"
    )
    assert graph._repeated_tool_failure(messages + [changed], since=0) is None


def test_inspections_do_not_reset_tracking_or_repl_failures():
    from langchain_core.messages import ToolMessage

    for tool in ("tracking_and_pose_estimation", "python_repl_tool"):
        messages = []
        for index in range(3):
            messages.extend(
                [
                    ToolMessage(
                        name=tool,
                        status="error",
                        tool_call_id=f"failure-{index}",
                        content="Error: CUDA out of memory",
                    ),
                    ToolMessage(
                        name="python_repl_tool",
                        tool_call_id=f"inspect-{index}",
                        content='REPL_RESULT_MEMORY\n{"stdout": "no data", "published_results": []}',
                    ),
                ]
            )
        assert graph._repeated_tool_failure(messages, since=0)
        repaired = ToolMessage(
            name=tool,
            tool_call_id="repair",
            content=(
                'REPL_RESULT_MEMORY\n{"derived_artifact_ids": ["fixed"]}'
                if tool == "python_repl_tool"
                else "Tracking complete"
            ),
        )
        assert graph._repeated_tool_failure(messages + [repaired], since=0) is None


def test_failure_streaks_are_separate_for_different_targets():
    from langchain_core.messages import AIMessage, ToolMessage

    messages = []
    for index in range(3):
        messages.extend(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "tracking_and_pose_estimation",
                            "id": str(index),
                            "args": {"video_path": f"video_{index}.mp4"},
                        }
                    ],
                ),
                ToolMessage(
                    name="tracking_and_pose_estimation",
                    tool_call_id=str(index),
                    status="error",
                    content="Error: same failure",
                ),
            ]
        )
    assert graph._repeated_tool_failure(messages, since=0) is None


def test_inspection_stdout_does_not_renew_progress_budget():
    data = {"analysis_context": {"python_repl_results": []}}
    graph._stalled_message_growth(data, message_count=1, input_len=1)
    from core import state_store

    records = state_store.memory(data)["python_repl_results"]
    records.append(
        {
            "id": "inspection",
            "notes": [
                "Automatically retained from structured JSON stdout because publish_result() was not called explicitly."
            ],
        }
    )
    assert graph._stalled_message_growth(data, message_count=5, input_len=1) == 4
    records.append({"id": "metrics", "revision": 1})
    assert graph._stalled_message_growth(data, message_count=7, input_len=1) == 0
    records[-1]["revision"] = 2
    assert graph._stalled_message_growth(data, message_count=9, input_len=1) == 0


def test_three_equivalent_failures_stop_before_provider_request(monkeypatch):
    from langchain_core.messages import HumanMessage, ToolMessage

    data = {}
    graph._stalled_message_growth(data, message_count=1, input_len=1)
    messages = [HumanMessage(content="analyze")]
    for index in range(3):
        messages.append(
            ToolMessage(
                content="Error: identical failure",
                status="error",
                name="python_repl_tool",
                tool_call_id=str(index),
            )
        )
    monkeypatch.setattr(graph, "get_tools", lambda settings: [])
    monkeypatch.setattr(graph, "create_llm_with_tools", lambda *args, **kwargs: None)
    monkeypatch.setattr(graph, "prepare_agent_messages", lambda messages, *args: messages)
    result = graph._call_agent(
        {"analysis_data": data, "messages": messages, "input_messages_len": [1]},
        {"configurable": {"model": "test-model"}},
    )
    assert result.goto == "__end__"
    assert "Repeated tool failures" in result.update["messages"][0].content


def test_saved_tracking_resource_failures_count_even_with_legacy_success_status():
    from langchain_core.messages import ToolMessage

    messages = [
        ToolMessage(
            name="tracking_and_pose_estimation",
            tool_call_id=str(index),
            content=f"Saved-model tracking failed for `video`: CUDA out of memory. Tried {index} GiB.",
        )
        for index in range(3)
    ]
    assert (
        graph._repeated_tool_failure(messages, since=0) == "tracking_and_pose_estimation: CUDA out of memory"
    )


def test_deleted_and_recreated_masks_do_not_reset_progress_and_end_cycle(monkeypatch):
    from core import state_store

    data = {}
    masks = state_store.memory(data).setdefault("pointing_masks", {})
    masks["object"] = {}
    graph._stalled_message_growth(data, message_count=10, input_len=10)
    for cycle in range(3):
        masks.pop("object")
        assert (
            graph._stalled_message_growth(data, message_count=12 + 4 * cycle, input_len=10) == 2 + 4 * cycle
        )
        masks["object"] = {}
        assert (
            graph._stalled_message_growth(data, message_count=14 + 4 * cycle, input_len=10) == 4 + 4 * cycle
        )
    assert data["_progress_guard"]["cycle_detected"] is True
    # The controller must actually stop before another provider request, not
    # merely record a diagnostic flag that the runtime ignores.
    from langchain_core.messages import HumanMessage

    monkeypatch.setattr(graph, "get_tools", lambda settings: [])
    monkeypatch.setattr(graph, "create_llm_with_tools", lambda *args, **kwargs: None)
    monkeypatch.setattr(graph, "prepare_agent_messages", lambda messages, *args: messages)
    result = graph._call_agent(
        {"analysis_data": data, "messages": [HumanMessage(content="task")] * 24, "input_messages_len": [10]},
        {"configurable": {"model": "test-model"}},
    )
    assert result.goto == "__end__"
    assert "Repeated retries" in result.update["messages"][0].content
    state_store.memory(data)["accepted_geometries"] = {"object": {"usable": True}}
    assert graph._stalled_message_growth(data, message_count=26, input_len=10) == 0
    assert data["_progress_guard"]["cycle_detected"] is False


def test_mask_decrease_then_different_domain_progress_keeps_high_watermark():
    from core import state_store

    data = {}
    context = state_store.memory(data)
    context["pointing_masks"] = {"a": {}, "b": {}}
    graph._stalled_message_growth(data, message_count=10, input_len=10)
    context["pointing_masks"].pop("b")
    context["accepted_geometries"] = {"a": {}}
    assert graph._stalled_message_growth(data, message_count=12, input_len=10) == 0
    context["pointing_masks"]["b"] = {}
    assert graph._stalled_message_growth(data, message_count=14, input_len=10) == 2


def test_new_turn_resets_cycle_guard_even_with_same_history_length():
    data = {}
    graph._stalled_message_growth(data, message_count=10, input_len=10)
    data["_progress_guard"]["regressions"] = 3
    assert graph._stalled_message_growth(data, message_count=50, input_len=50) == 0
    assert not data["_progress_guard"]["cycle_detected"]


def test_stall_counter_grows_without_progress():
    analysis_data = {}
    assert graph._stalled_message_growth(analysis_data, message_count=10, input_len=10) == 0
    assert graph._stalled_message_growth(analysis_data, message_count=40, input_len=10) == 30
    assert graph._stalled_message_growth(analysis_data, message_count=160, input_len=10) == 150


def test_stall_counter_resets_when_domain_state_advances():
    analysis_data = {}
    graph._stalled_message_growth(analysis_data, message_count=10, input_len=10)
    assert graph._stalled_message_growth(analysis_data, message_count=100, input_len=10) == 90

    analysis_data.setdefault("tracking_state", {}).setdefault("tracking_status", {})["v1.mp4"] = "completed"
    assert graph._stalled_message_growth(analysis_data, message_count=120, input_len=10) == 0
    assert graph._stalled_message_growth(analysis_data, message_count=200, input_len=10) == 80

    analysis_data["tracking_state"]["tracking_status"]["v2.mp4"] = "completed"
    assert graph._stalled_message_growth(analysis_data, message_count=210, input_len=10) == 0


def test_repl_publishes_and_artifacts_count_as_progress():
    from core import state_store

    analysis_data = {}
    graph._stalled_message_growth(analysis_data, message_count=10, input_len=10)
    graph._stalled_message_growth(analysis_data, message_count=90, input_len=10)

    context = state_store.memory(analysis_data)
    context["python_repl_results"] = [{"result_id": "r1"}]
    assert graph._stalled_message_growth(analysis_data, message_count=100, input_len=10) == 0

    graph._stalled_message_growth(analysis_data, message_count=150, input_len=10)
    context["derived_artifacts"] = {"a1": {"artifact_id": "a1"}}
    assert graph._stalled_message_growth(analysis_data, message_count=160, input_len=10) == 0


def test_stale_guard_from_previous_run_is_clamped_to_run_start():
    analysis_data = {
        "_progress_guard": {"fingerprint": graph._progress_fingerprint({}), "messages_at_progress": 5}
    }
    assert graph._stalled_message_growth(analysis_data, message_count=210, input_len=200) == 10


def test_guard_from_longer_previous_run_resets_at_new_run_start():
    analysis_data = {
        "_progress_guard": {"fingerprint": graph._progress_fingerprint({}), "messages_at_progress": 300}
    }
    assert graph._stalled_message_growth(analysis_data, message_count=10, input_len=10) == 0
    assert analysis_data["_progress_guard"]["messages_at_progress"] == 10


def test_pending_status_does_not_count_as_progress():
    analysis_data = {}
    graph._stalled_message_growth(analysis_data, message_count=10, input_len=10)
    analysis_data.setdefault("tracking_state", {}).setdefault("tracking_status", {})["v1.mp4"] = "pending"
    assert graph._stalled_message_growth(analysis_data, message_count=60, input_len=10) == 50


def test_failed_tracking_result_does_not_count_as_domain_progress():
    data = {}
    graph._stalled_message_growth(data, message_count=10, input_len=10)
    data["tracking_state"] = {
        "tracking_status": {"video.mp4": "error"},
        "tracking_results": {"video.mp4": {"error": "CUDA out of memory"}},
    }
    assert graph._stalled_message_growth(data, message_count=20, input_len=10) == 10


def test_files_written_to_output_folders_count_as_progress(tmp_path):
    data = {"experiment_root": str(tmp_path)}
    graph._stalled_message_growth(data, message_count=10, input_len=10)
    assert graph._stalled_message_growth(data, message_count=90, input_len=10) == 80
    tables = tmp_path / "derived_artifacts" / "tables"
    tables.mkdir(parents=True)
    (tables / "per_animal.csv").write_text("a,b\n1,2\n")
    assert graph._stalled_message_growth(data, message_count=100, input_len=10) == 0
    (tables / "per_animal.csv").write_text("a,b\n3,4\n")
    assert graph._stalled_message_growth(data, message_count=150, input_len=10) == 50
    (tmp_path / "plots").mkdir()
    (tmp_path / "plots" / "summary.png").write_bytes(b"png")
    assert graph._stalled_message_growth(data, message_count=160, input_len=10) == 0


def test_removing_output_files_is_not_a_state_regression(tmp_path):
    data = {"experiment_root": str(tmp_path)}
    out = tmp_path / "derived_artifacts"
    out.mkdir()
    graph._stalled_message_growth(data, message_count=10, input_len=10)
    for cycle in range(4):
        (out / f"tmp_{cycle}.csv").write_text("x")
        graph._stalled_message_growth(data, message_count=12 + 4 * cycle, input_len=10)
        (out / f"tmp_{cycle}.csv").unlink()
        graph._stalled_message_growth(data, message_count=14 + 4 * cycle, input_len=10)
    assert data["_progress_guard"]["cycle_detected"] is False


def test_library_writes_count_as_progress_but_searches_do_not(tmp_path):
    import json

    from core.learning_ledger import ledger_path

    data = {"experiment_root": str(tmp_path)}
    path = ledger_path(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    graph._stalled_message_growth(data, message_count=10, input_len=10)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": "definition_search"}) + "\n")
    assert graph._stalled_message_growth(data, message_count=60, input_len=10) == 50
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": "definition_saved"}) + "\n")
    assert graph._stalled_message_growth(data, message_count=70, input_len=10) == 0
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": "method_published"}) + "\n")
    assert graph._stalled_message_growth(data, message_count=90, input_len=10) == 0


# Unattended runs and researcher rules


def _run_repl(tmp_path, query, **extra):
    from graph import _call_tools

    analysis_data = {"experiment_root": str(tmp_path / "exp"), "analysis_context": {}, **extra}
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "python_repl_tool", "args": {"query": query}, "id": "call-repl"}],
            )
        ],
        "analysis_data": analysis_data,
    }
    result = _call_tools(state, {"configurable": {}})
    merged = dict(analysis_data)
    merged.update(result.get("analysis_data") or {})
    return result["messages"][0], merged


def test_unattended_run_continues_without_a_missing_package(tmp_path):
    message, data = _run_repl(tmp_path, "import ba_missing_pkg_for_test\n", review_policy="autonomous")
    assert "OPTIONAL_DEPENDENCY_UNAVAILABLE" in message.content
    assert "MISSING_DEPENDENCY_REQUEST" not in message.content
    assert "package=ba_missing_pkg_for_test" in message.content
    assert "_pending_dependency" not in data


def test_interactive_run_still_asks_before_installing(tmp_path):
    message, data = _run_repl(tmp_path, "import ba_missing_pkg_for_test\n")
    assert "MISSING_DEPENDENCY_REQUEST" in message.content
    assert data.get("_pending_dependency") == "ba_missing_pkg_for_test"


def test_dependency_request_does_not_stop_an_unattended_run():
    from graph import _handle_dependency_request

    data = {"review_policy": "autonomous"}
    assert _handle_dependency_request("MISSING_DEPENDENCY_REQUEST\npackage=example_pkg", data) is None
    assert "_pending_dependency" not in data
    asked = {}
    assert "Reply" in _handle_dependency_request("MISSING_DEPENDENCY_REQUEST\npackage=example_pkg", asked)
    assert asked["_pending_dependency"] == "example_pkg"


def test_module_written_by_the_analysis_imports(tmp_path):
    query = (
        "with open('ba_local_helper_mod.py', 'w') as handle:\n"
        "    handle.write('VALUE = 41 + 1\\n')\n"
        "import ba_local_helper_mod\n"
        "print('value', ba_local_helper_mod.VALUE)\n"
    )
    message, _data = _run_repl(tmp_path, query, review_policy="autonomous")
    assert "value 42" in message.content
    assert "DEPENDENCY" not in message.content
    import sys

    assert str(tmp_path / "exp") not in sys.path


def test_local_module_is_never_reported_as_a_package():
    from core.repl_dependencies import _extract_missing_dependency_name

    error = "ModuleNotFoundError: No module named 'openfield_methods'"
    assert _extract_missing_dependency_name(error) == "openfield_methods"
    code = "open('derived/openfield_methods.py', 'w').write(src)\nimport openfield_methods\n"
    assert _extract_missing_dependency_name(error, code=code) is None


def _defs_tool(tmp_path):
    from tools.registry import operational_definition_library

    data = {
        "operational_definition_library_dir": str(tmp_path / "defs"),
        "experiment_id": "01_S1",
        "review_policy": "autonomous",
        "learning_ledger_path": str(tmp_path / "ledger.jsonl"),
    }

    def call(**kwargs):
        result = operational_definition_library.func({"analysis_data": data}, "call", **kwargs)
        data.update(result.update.get("analysis_data") or {})
        return json.loads(result.update["messages"][0].content.split("\n", 1)[1])

    def events():
        path = tmp_path / "ledger.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    return call, events


def _library_with_agent_and_researcher_rules(call):
    call(
        action="accept", term="supported rearing", definition="Silhouette area < 0.45 of median near a wall."
    )
    call(
        action="accept",
        term="unsupported rearing",
        definition="Silhouette area < 0.45 of median away from walls.",
    )
    lab = call(
        action="accept",
        term="supported rearing (lab protocol, top view)",
        definition="Nose beyond the floor edge and neck-to-tail-base < 0.75 body lengths.",
        provided_by="user",
        change_reason="the lab's rule",
    )
    return lab["definition"]["id"]


def test_search_ranks_the_researcher_rule_first(tmp_path):
    call, _ = _defs_tool(tmp_path)
    lab_id = _library_with_agent_and_researcher_rules(call)
    found = call(action="search", query="supported rearing")
    ids = [item["id"] for item in found["matches"]]
    assert ids[0] == lab_id
    assert (
        ids.index("supported-rearing") < ids.index("unsupported-rearing") or "unsupported-rearing" not in ids
    )


def test_use_of_agent_rule_pins_the_researcher_rule(tmp_path):
    call, events = _defs_tool(tmp_path)
    lab_id = _library_with_agent_and_researcher_rules(call)
    used = call(action="use", definition_id="supported-rearing")
    assert used["definition"]["id"] == lab_id
    assert used["requested"] == {"id": "supported-rearing", "provided_by": "agent", "replaced_by": lab_id}
    assert "pinned instead" in used["instruction"]
    last = events()[-1]
    assert last["event"] == "definition_reused" and last["definition_id"] == lab_id
    assert last["requested_id"] == "supported-rearing"
    other = call(action="use", definition_id="unsupported-rearing")
    assert other["definition"]["id"] == "unsupported-rearing" and "requested" not in other


def test_declined_researcher_rule_is_not_forced(tmp_path):
    call, _ = _defs_tool(tmp_path)
    lab_id = _library_with_agent_and_researcher_rules(call)
    call(action="decline", definition_id=lab_id, change_reason="side-view camera; the rule needs a top view")
    used = call(action="use", definition_id="supported-rearing")
    assert used["definition"]["id"] == "supported-rearing" and "requested" not in used


def test_variant_of_agent_rule_next_to_researcher_rule_is_a_deviation(tmp_path):
    call, events = _defs_tool(tmp_path)
    lab_id = _library_with_agent_and_researcher_rules(call)
    variant = call(
        action="accept",
        term="supported rearing",
        definition_id="supported-rearing",
        definition="Keypoint foreshortening near a wall.",
        change_type="setup_variant",
        scope={"setup": "smaller arena"},
        change_reason="silhouette area does not separate rearing here",
    )
    assert variant["outcome"] == "deviation"
    assert "report" in variant["note"]
    last = events()[-1]
    assert last["event"] == "definition_deviation" and lab_id in last["binding_ids"]


# State updates
# Deletion semantics of the ``analysis_data`` LangGraph reducer.
#
# ``deep_merge_dicts`` is a deep merge, so it cannot represent "this key is gone".
# These tests pin that behaviour down, because whether a ``pop()`` survives a graph
# step depends on how the call site obtained its dict — and that is easy to get
# wrong when adding a tool.


def _apply(old: dict, returned: dict) -> dict:
    """Mimic how LangGraph folds a node's return value into channel state."""
    return deep_merge_dicts(old, returned)


def test_pop_on_the_received_dict_survives_the_reducer():
    state = {"_pending_dependency": "seaborn", "keep": 1}

    node_view = state  # graph.py passes the state's own dict to its nodes
    node_view.pop("_pending_dependency", None)

    assert "_pending_dependency" not in _apply(state, node_view)


def test_top_level_pop_on_a_shallow_copy_is_resurrected():
    state = {"_pending_dependency": "seaborn", "keep": 1}

    node_view = state.copy()
    node_view.pop("_pending_dependency", None)

    merged = _apply(state, node_view)
    assert merged["_pending_dependency"] == "seaborn"
    assert merged["keep"] == 1


def test_nested_pop_through_a_shallow_copy_survives():
    state = {"analysis_context": {"artifacts": ["a"], "keep": 1}}

    node_view = state.copy()  # nested dict is shared, so the pop is visible in both
    node_view["analysis_context"].pop("artifacts", None)

    assert "artifacts" not in _apply(state, node_view)["analysis_context"]


def test_nested_pop_on_a_detached_nested_dict_is_resurrected():
    state = {"analysis_context": {"artifacts": ["a"], "keep": 1}}

    node_view = {"analysis_context": dict(state["analysis_context"])}
    node_view["analysis_context"].pop("artifacts", None)

    assert _apply(state, node_view)["analysis_context"]["artifacts"] == ["a"]


def test_replace_whole_keys_allow_entries_to_be_removed():
    assert "pending_actions" in REPLACE_WHOLE_KEYS

    state = {}
    set_pending_action(state, "anchor_review", {"anchor_review_required": True})
    set_pending_action(state, "tracking_model_reuse", {"requires_user_confirmation": True})

    node_view = {"pending_actions": dict(state["pending_actions"])}
    node_view["pending_actions"].pop("anchor_review")

    merged = _apply(state, node_view)
    assert "anchor_review" not in merged["pending_actions"]
    assert "tracking_model_reuse" in merged["pending_actions"]


def test_clear_pending_action_survives_a_detached_pending_actions_map():
    state = {}
    set_pending_action(state, "anchor_review", {"anchor_review_required": True})

    node_view = {"pending_actions": dict(state["pending_actions"])}
    clear_pending_action(node_view, "anchor_review")

    assert not _apply(state, node_view)["pending_actions"].get("anchor_review")


def test_lists_and_scalars_are_replaced_not_concatenated():
    state = {"labels": ["nose", "tail"], "count": 2}

    merged = _apply(state, {"labels": ["nose"], "count": 1})

    assert merged["labels"] == ["nose"]
    assert merged["count"] == 1


def test_deep_merge_inplace_returns_the_same_target_object():
    target = {"a": {"b": 1}}

    assert deep_merge_inplace(target, {"a": {"c": 2}}) is target
    assert target["a"] == {"b": 1, "c": 2}
