"""Metrics, traces and background summaries of a run."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from core.background_maintenance import (
    BACKGROUND_RUN_BATCH_SIZE,
    MaintenancePatch,
    MaintenanceSpec,
    apply_maintenance_patch,
    pending_run_count,
    process_maintenance_batch,
)
from core.context_budget import MAX_RUN_SUMMARY_CHARS
from core.conversation_memory import ensure_conversation_memory

# Run metrics


def test_run_metrics_helpers_record_and_save(tmp_path):
    from core.run_metrics import (
        finalize_run_metrics,
        record_llm_call,
        record_tool_batch,
        save_run_metrics,
        start_run_metrics,
    )

    analysis_data = {
        "experiment_root": str(tmp_path),
        "model_option": "gpt-test",
        "benchmark_task_id": "TASK-1",
    }

    metrics = start_run_metrics(analysis_data, model="gpt-test", started_at="2026-06-05T10:00:00Z")
    record_llm_call(
        analysis_data,
        model="gpt-test",
        latency_s=1.25,
        usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        call_index=1,
    )
    record_tool_batch(
        analysis_data,
        tool_names=["python_repl_tool"],
        latency_s=2.5,
        batch_index=1,
    )
    finalize_run_metrics(
        analysis_data,
        status="success",
        ended_at="2026-06-05T10:00:05Z",
        wall_time_s=5.0,
    )
    paths = save_run_metrics(analysis_data)

    assert metrics["run_id"].startswith("run_")
    assert analysis_data["run_metrics"]["benchmark_task_id"] == "TASK-1"
    assert analysis_data["run_metrics"]["llm"]["calls"] == 1
    assert analysis_data["run_metrics"]["llm"]["total_tokens"] == 15
    assert analysis_data["run_metrics"]["tools"]["batches"] == 1
    assert analysis_data["run_metrics"]["tools"]["latency_s_total"] == 2.5

    latest = tmp_path / "logs" / "run_metrics" / "latest_run_metrics.json"
    jsonl = tmp_path / "logs" / "run_metrics" / "run_metrics.jsonl"
    assert paths["latest"] == str(latest)
    assert paths["jsonl"] == str(jsonl)
    assert json.loads(latest.read_text())["status"] == "success"
    assert len(jsonl.read_text().strip().splitlines()) == 1


def test_subscription_runtime_marks_usage_unavailable_instead_of_zero():
    from core.run_metrics import (
        mark_llm_metrics_unavailable,
        start_run_metrics,
    )

    analysis_data = {"model_option": "codex:gpt-test"}
    start_run_metrics(analysis_data, model="codex:gpt-test")
    metrics = mark_llm_metrics_unavailable(
        analysis_data,
        reason="provider does not expose usage",
    )

    assert metrics["llm"]["usage_status"] == "unavailable"
    assert metrics["llm"]["calls"] is None
    assert metrics["llm"]["input_tokens"] is None
    assert metrics["llm"]["output_tokens"] is None
    assert metrics["llm"]["total_tokens"] is None


def test_call_agent_records_llm_latency_and_tokens(monkeypatch):
    import graph

    calls = iter([100.0, 103.5])

    class FakeLLM:
        def invoke(self, _messages, config=None):
            return AIMessage(
                content="done",
                usage_metadata={
                    "input_tokens": 20,
                    "output_tokens": 7,
                    "total_tokens": 27,
                },
            )

    monkeypatch.setattr(graph.time, "perf_counter", lambda: next(calls))
    monkeypatch.setattr(graph, "get_tools", lambda settings=None: [])
    monkeypatch.setattr(graph, "create_llm_with_tools", lambda *_args, **_kwargs: FakeLLM())

    analysis_data = {"model_option": "gpt-test"}
    command = graph._call_agent(
        {
            "messages": [],
            "analysis_data": analysis_data,
        },
        {"configurable": {"model": "fallback-model"}},
    )

    metrics = command.update["analysis_data"]["run_metrics"]
    assert metrics["llm"]["calls"] == 1
    assert metrics["llm"]["latency_s_total"] == 3.5
    assert metrics["llm"]["input_tokens"] == 20
    assert metrics["llm"]["output_tokens"] == 7
    assert metrics["llm"]["total_tokens"] == 27
    assert metrics["llm"]["call_records"][0]["model"] == "gpt-test"


@pytest.mark.parametrize("budget", [None, 0])
def test_call_agent_keeps_recent_prose_but_omits_completed_turn_tool_protocol(monkeypatch, budget):
    import graph

    calls = iter([110.0, 111.0])
    captured = {}

    class FakeLLM:
        def invoke(self, messages, config=None):
            captured["messages"] = messages
            return AIMessage(
                content="done",
                usage_metadata={
                    "input_tokens": 30,
                    "output_tokens": 5,
                    "total_tokens": 35,
                },
            )

    old_code = "print('old historical code')\n" * 80
    current_code = "print('current run code')"
    old_tool_output = "old detailed tool output should not cross run boundary\n" * 120
    current_tool_output = "current run tool output stays available"
    messages = [
        SystemMessage(content="system"),
        HumanMessage(content="old request"),
        AIMessage(
            content="",
            tool_calls=[{"name": "python_repl_tool", "args": {"query": old_code}, "id": "old-call"}],
        ),
        ToolMessage(content=old_tool_output, tool_call_id="old-call", name="python_repl_tool"),
        HumanMessage(content="current request"),
        AIMessage(
            content="",
            tool_calls=[{"name": "python_repl_tool", "args": {"query": current_code}, "id": "new-call"}],
        ),
        ToolMessage(content=current_tool_output, tool_call_id="new-call", name="python_repl_tool"),
    ]

    monkeypatch.setattr(graph.time, "perf_counter", lambda: next(calls))
    monkeypatch.setattr(graph, "get_tools", lambda settings=None: [])
    monkeypatch.setattr(graph, "create_llm_with_tools", lambda *_args, **_kwargs: FakeLLM())

    graph._call_agent(
        {
            "messages": messages,
            "input_messages_len": [5],
            "analysis_data": {
                "model_option": "gpt-test",
                "_settings": {} if budget is None else {"context/recent_repl_code_chars": budget},
            },
        },
        {"configurable": {"model": "fallback-model"}},
    )

    sent = captured["messages"]
    serialized_calls = json.dumps(
        [getattr(msg, "tool_calls", None) for msg in sent],
        default=str,
    )
    current_ai = next(
        msg for msg in sent if getattr(msg, "tool_calls", None) and msg.tool_calls[0].get("id") == "new-call"
    )
    new_query = current_ai.tool_calls[0]["args"]["query"]
    assert any(isinstance(msg, HumanMessage) and msg.content == "old request" for msg in sent)
    assert "old historical code" not in serialized_calls
    assert old_tool_output not in "\n".join(str(getattr(msg, "content", "")) for msg in sent)
    if budget == 0:
        assert "original_query_chars=" in new_query
        assert current_code not in serialized_calls
    else:
        assert new_query == current_code
    assert all(getattr(msg, "tool_call_id", None) != "old-call" for msg in sent)
    current_tool = next(msg for msg in sent if getattr(msg, "tool_call_id", None) == "new-call")
    assert current_tool.content == current_tool_output


def test_call_tools_records_tool_batch_latency(monkeypatch):
    import graph

    calls = iter([200.0, 204.25])

    class FakeToolNode:
        def __init__(self, _tools):
            pass

        def invoke(self, state, config):
            return {
                "messages": [SimpleNamespace(name="python_repl_tool", content="ok", status="success")],
                "analysis_data": state["analysis_data"],
            }

    monkeypatch.setattr(graph.time, "perf_counter", lambda: next(calls))
    monkeypatch.setattr(graph, "get_tools", lambda settings=None: [])
    monkeypatch.setattr(graph, "ToolNode", FakeToolNode)

    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "python_repl_tool",
                        "args": {"query": "print('ok')"},
                        "id": "call-1",
                    }
                ],
            )
        ],
        "analysis_data": {"analysis_context": {}},
    }

    result = graph._call_tools(state, {"configurable": {}})

    metrics = result["analysis_data"]["run_metrics"]
    assert metrics["tools"]["batches"] == 1
    assert metrics["tools"]["latency_s_total"] == 4.25
    assert metrics["tools"]["batch_records"][0]["tool_names"] == ["python_repl_tool"]


def test_call_tools_preserves_metrics_when_tool_returns_separate_analysis_data(monkeypatch):
    import graph

    calls = iter([300.0, 302.0])

    class FakeToolNode:
        def __init__(self, _tools):
            pass

        def invoke(self, state, config):
            return {
                "messages": [SimpleNamespace(name="python_repl_tool", content="ok", status="success")],
                "analysis_data": {
                    "analysis_context": {"from_tool": True},
                    "tool_side_value": "kept",
                },
            }

    monkeypatch.setattr(graph.time, "perf_counter", lambda: next(calls))
    monkeypatch.setattr(graph, "get_tools", lambda settings=None: [])
    monkeypatch.setattr(graph, "ToolNode", FakeToolNode)

    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "python_repl_tool",
                        "args": {"query": "print('ok')"},
                        "id": "call-1",
                    }
                ],
            )
        ],
        "analysis_data": {"analysis_context": {"from_state": True}, "state_side_value": "kept"},
    }

    result = graph._call_tools(state, {"configurable": {}})

    returned = result["analysis_data"]
    assert returned["analysis_context"]["from_state"] is True
    assert returned["analysis_context"]["from_tool"] is True
    assert returned["state_side_value"] == "kept"
    assert returned["tool_side_value"] == "kept"
    assert returned["run_metrics"]["tools"]["batches"] == 1
    assert returned["run_metrics"]["tools"]["latency_s_total"] == 2.0
    assert returned["run_metrics"]["tools"]["batch_records"][0]["tool_names"] == ["python_repl_tool"]


def test_call_tools_records_completed_tool_result_when_cancelled_after_tool_returns(tmp_path, monkeypatch):
    import threading

    import graph
    from core.cancellation import clear_current_cancel_event, set_current_cancel_event

    cancel_event = threading.Event()
    calls = iter([400.0, 402.0])

    class FakeToolNode:
        def __init__(self, _tools):
            pass

        def invoke(self, state, config):
            cancel_event.set()
            return {
                "messages": [SimpleNamespace(name="python_repl_tool", content="done", status="success")],
                "analysis_data": state["analysis_data"],
            }

    monkeypatch.setattr(graph.time, "perf_counter", lambda: next(calls))
    monkeypatch.setattr(graph, "get_tools", lambda settings=None: [])
    monkeypatch.setattr(graph, "ToolNode", FakeToolNode)

    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "python_repl_tool",
                        "args": {"query": "print('done')"},
                        "id": "call-1",
                    }
                ],
            )
        ],
        "analysis_data": {"analysis_context": {}, "experiment_root": str(tmp_path)},
    }

    try:
        set_current_cancel_event(cancel_event)
        result = graph._call_tools(state, {"configurable": {}})
    finally:
        clear_current_cancel_event()

    assert result["messages"][0].content == "done"
    metrics = result["analysis_data"]["run_metrics"]
    assert metrics["tools"]["batches"] == 1
    assert metrics["tools"]["batch_records"][0]["tool_names"] == ["python_repl_tool"]


def test_graph_worker_starts_fresh_metrics_for_each_run(tmp_path, monkeypatch):
    import core.agent_runtime as agent_runtime_module
    from behaveagent_qt.workers.graph_worker import GraphWorker

    monkeypatch.setattr(
        agent_runtime_module,
        "_stream_graph",
        lambda *_args, **_kwargs: iter(()),
    )

    worker = GraphWorker.__new__(GraphWorker)
    GraphWorker.__init__(worker)
    worker.messages = []
    worker.model_option = "gpt-test"
    worker.settings = {}
    worker.analysis_data = {
        "experiment_id": "exp1",
        "experiment_root": str(tmp_path),
        "run_metrics": {
            "run_id": "old_run",
            "status": "success",
            "llm": {"calls": 99, "call_records": []},
            "tools": {"batches": 99, "batch_records": []},
        },
    }

    worker.run()

    metrics = worker.analysis_data["run_metrics"]
    assert metrics["run_id"] != "old_run"
    assert metrics["status"] == "success"
    assert metrics["llm"]["calls"] == 0
    assert metrics["tools"]["batches"] == 0


# Local traces


def test_local_trace_helpers_write_llm_tool_and_summary_files(tmp_path):
    from core.run_traces import record_llm_trace, record_tool_batch_trace, save_trace_summary

    analysis_data = {
        "experiment_root": str(tmp_path),
        "model_option": "gpt-test",
        "active_video_path": "/videos/example.mp4",
        "analysis_context": {
            "artifacts": [{"kind": "plot", "path": "/plots/example.png"}],
            "large_debug_blob": "x" * 2000,
        },
        "run_metrics": {
            "run_id": "run_trace_test",
            "status": "running",
            "llm": {"calls": 1},
            "tools": {"batches": 1},
        },
    }

    llm_path = record_llm_trace(
        analysis_data,
        call_index=1,
        model="gpt-test",
        latency_s=1.2,
        sent_messages=[HumanMessage(content="hello")],
        response=AIMessage(content="done", tool_calls=[]),
        usage={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
    )
    tool_path = record_tool_batch_trace(
        analysis_data,
        batch_index=1,
        tool_names=["python_repl_tool"],
        latency_s=2.3,
        input_messages=[
            AIMessage(
                content="",
                tool_calls=[{"name": "python_repl_tool", "args": {"query": "1+1"}, "id": "call-1"}],
            )
        ],
        result_messages=[ToolMessage(content="2", name="python_repl_tool", tool_call_id="call-1")],
    )
    summary_path = save_trace_summary(analysis_data)

    trace_dir = tmp_path / "logs" / "traces" / "run_trace_test"
    assert llm_path == str(trace_dir / "llm_call_001.json")
    assert tool_path == str(trace_dir / "tool_batch_001.json")
    assert summary_path == str(trace_dir / "trace_summary.json")

    llm_payload = json.loads((trace_dir / "llm_call_001.json").read_text())
    assert llm_payload["model"] == "gpt-test"
    assert llm_payload["usage"]["total_tokens"] == 5
    assert llm_payload["sent_messages"][0]["content"] == "hello"
    assert llm_payload["analysis_data_snapshot"]["model_option"] == "gpt-test"
    assert llm_payload["analysis_data_snapshot"]["active_video_path"] == "/videos/example.mp4"
    assert llm_payload["analysis_data_snapshot"]["analysis_context"]["artifacts"] == [
        {"kind": "plot", "path": "/plots/example.png"}
    ]
    assert llm_payload["analysis_data_snapshot"]["analysis_context"]["large_debug_blob"]["type"] == "str"
    assert llm_payload["analysis_data_snapshot"]["analysis_context"]["large_debug_blob"]["chars"] == 2000

    tool_payload = json.loads((trace_dir / "tool_batch_001.json").read_text())
    assert tool_payload["tool_names"] == ["python_repl_tool"]
    assert tool_payload["result_messages"][0]["content"] == "2"
    assert tool_payload["analysis_data_snapshot"]["model_option"] == "gpt-test"

    summary = json.loads((trace_dir / "trace_summary.json").read_text())
    assert summary["run_id"] == "run_trace_test"
    assert summary["trace_files"]["summary"] == str(trace_dir / "trace_summary.json")
    assert summary["analysis_data_snapshot"]["analysis_context"]["artifacts"] == [
        {"kind": "plot", "path": "/plots/example.png"}
    ]


def test_call_agent_writes_local_llm_trace(tmp_path, monkeypatch):
    import graph

    calls = iter([10.0, 11.5])

    class FakeLLM:
        def invoke(self, messages, config=None):
            return AIMessage(
                content="done",
                usage_metadata={"input_tokens": 8, "output_tokens": 4, "total_tokens": 12},
            )

    monkeypatch.setattr(graph.time, "perf_counter", lambda: next(calls))
    monkeypatch.setattr(graph, "get_tools", lambda settings=None: [])
    monkeypatch.setattr(graph, "create_llm_with_tools", lambda *_args, **_kwargs: FakeLLM())

    analysis_data = {"experiment_root": str(tmp_path), "model_option": "gpt-test"}
    command = graph._call_agent(
        {"messages": [HumanMessage(content="analyze")], "analysis_data": analysis_data},
        {"configurable": {"model": "fallback-model"}},
    )

    run_id = command.update["analysis_data"]["run_metrics"]["run_id"]
    trace_path = tmp_path / "logs" / "traces" / run_id / "llm_call_001.json"
    payload = json.loads(trace_path.read_text())
    assert payload["model"] == "gpt-test"
    assert payload["usage"]["total_tokens"] == 12
    assert payload["response"]["content"] == "done"
    assert payload["sent_messages"]


def test_call_tools_writes_local_tool_trace(tmp_path, monkeypatch):
    import graph

    calls = iter([20.0, 22.0])

    class FakeToolNode:
        def __init__(self, _tools):
            pass

        def invoke(self, state, config):
            return {
                "messages": [ToolMessage(content="ok", name="python_repl_tool", tool_call_id="call-1")],
                "analysis_data": state["analysis_data"],
            }

    monkeypatch.setattr(graph.time, "perf_counter", lambda: next(calls))
    monkeypatch.setattr(graph, "get_tools", lambda settings=None: [])
    monkeypatch.setattr(graph, "ToolNode", FakeToolNode)

    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "python_repl_tool",
                        "args": {"query": "print('ok')"},
                        "id": "call-1",
                    }
                ],
            )
        ],
        "analysis_data": {"experiment_root": str(tmp_path), "analysis_context": {}},
    }

    result = graph._call_tools(state, {"configurable": {}})

    run_id = result["analysis_data"]["run_metrics"]["run_id"]
    trace_path = tmp_path / "logs" / "traces" / run_id / "tool_batch_001.json"
    payload = json.loads(trace_path.read_text())
    assert payload["tool_names"] == ["python_repl_tool"]
    assert payload["latency_s"] == 2.0
    assert payload["result_messages"][0]["content"] == "ok"


def test_call_tools_preserves_trace_links_when_tool_returns_separate_analysis_data(tmp_path, monkeypatch):
    import graph

    calls = iter([30.0, 33.0])

    class FakeToolNode:
        def __init__(self, _tools):
            pass

        def invoke(self, state, config):
            return {
                "messages": [ToolMessage(content="ok", name="python_repl_tool", tool_call_id="call-1")],
                "analysis_data": {
                    "experiment_root": str(tmp_path),
                    "analysis_context": {"from_tool": True},
                },
            }

    monkeypatch.setattr(graph.time, "perf_counter", lambda: next(calls))
    monkeypatch.setattr(graph, "get_tools", lambda settings=None: [])
    monkeypatch.setattr(graph, "ToolNode", FakeToolNode)

    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "python_repl_tool",
                        "args": {"query": "print('ok')"},
                        "id": "call-1",
                    }
                ],
            )
        ],
        "analysis_data": {
            "experiment_root": str(tmp_path),
            "analysis_context": {"from_state": True},
        },
    }

    result = graph._call_tools(state, {"configurable": {}})

    returned = result["analysis_data"]
    run_id = returned["run_metrics"]["run_id"]
    trace_path = tmp_path / "logs" / "traces" / run_id / "tool_batch_001.json"
    assert trace_path.exists()
    assert returned["analysis_context"]["from_state"] is True
    assert returned["analysis_context"]["from_tool"] is True
    assert returned["analysis_context"]["trace_files"]["tool_batches"] == [str(trace_path)]


def test_graph_worker_saves_trace_summary(tmp_path, monkeypatch):
    import core.agent_runtime as agent_runtime_module
    from behaveagent_qt.workers.graph_worker import GraphWorker

    monkeypatch.setattr(
        agent_runtime_module,
        "_stream_graph",
        lambda *_args, **_kwargs: iter(()),
    )

    worker = GraphWorker.__new__(GraphWorker)
    GraphWorker.__init__(worker)
    worker.messages = []
    worker.model_option = "gpt-test"
    worker.settings = {}
    worker.analysis_data = {
        "experiment_id": "trace-summary-exp",
        "experiment_root": str(tmp_path),
    }

    worker.run()

    run_id = worker.analysis_data["run_metrics"]["run_id"]
    trace_path = tmp_path / "logs" / "traces" / run_id / "trace_summary.json"
    payload = json.loads(trace_path.read_text())
    assert payload["run_id"] == run_id
    assert payload["status"] == "success"
    assert payload["trace_files"]["summary"] == str(trace_path)


def test_fresh_run_resets_prior_trace_files_without_clearing_context(tmp_path):
    from core.run_metrics import start_run_metrics

    analysis_data = {
        "experiment_root": str(tmp_path),
        "analysis_context": {
            "trace_files": {
                "llm_calls": ["/old/run/llm_call_001.json"],
                "tool_batches": ["/old/run/tool_batch_001.json"],
                "summary": "/old/run/trace_summary.json",
            },
            "artifacts": [{"kind": "plot", "path": "/keep/plot.png"}],
        },
    }

    start_run_metrics(analysis_data, model="gpt-test", fresh=True)

    assert analysis_data["analysis_context"]["trace_files"] == {}
    assert analysis_data["analysis_context"]["artifacts"] == [{"kind": "plot", "path": "/keep/plot.png"}]


def test_errors_trace_level_skips_success_payloads_and_keeps_failures(tmp_path):
    from core.run_metrics import start_run_metrics
    from core.run_traces import record_llm_trace

    analysis = {
        "experiment_root": str(tmp_path),
        "analysis_context": {},
        "_trace_level": "errors",
    }
    start_run_metrics(analysis, model="test", fresh=True)
    assert (
        record_llm_trace(
            analysis,
            call_index=1,
            model="test",
            latency_s=0.1,
            sent_messages=[],
        )
        is None
    )
    failure = record_llm_trace(
        analysis,
        call_index=2,
        model="test",
        latency_s=0.1,
        sent_messages=[],
        error="disconnect",
    )
    assert failure and failure.endswith("llm_call_002.json")


# Trace explorer


def _write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _sample_trace_dir(tmp_path: Path) -> Path:
    trace_dir = tmp_path / "logs" / "traces" / "run_trace_demo"
    _write_json(
        trace_dir / "trace_summary.json",
        {
            "trace_type": "trace_summary",
            "run_id": "run_trace_demo",
            "status": "success",
            "model": "gpt-test",
            "run_metrics": {
                "run_id": "run_trace_demo",
                "status": "success",
                "wall_time_s": 5.0,
                "llm": {"calls": 1, "total_tokens": 15, "latency_s_total": 1.2},
                "tools": {"batches": 1, "latency_s_total": 2.3},
            },
            "context_window_diagnostics": {"sent_to_llm": {"total_chars": 1234, "message_count": 4}},
            "analysis_data_snapshot": {
                "experiment_id": "demo",
                "analysis_context": {"artifacts": [{"kind": "plot", "path": "/plots/a.png"}]},
            },
        },
    )
    _write_json(
        trace_dir / "llm_call_001.json",
        {
            "trace_type": "llm_call",
            "index": 1,
            "recorded_at": "2026-06-05T16:00:00+00:00",
            "model": "gpt-test",
            "latency_s": 1.2,
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            "sent_messages": [{"type": "system", "content": "system prompt"}],
            "response": {
                "type": "ai",
                "content": "",
                "tool_calls": [{"name": "python_repl_tool", "args": {"query": "print(1)"}, "id": "call-1"}],
            },
            "analysis_data_snapshot": {"active_video_path": "/videos/demo.mp4"},
        },
    )
    _write_json(
        trace_dir / "tool_batch_001.json",
        {
            "trace_type": "tool_batch",
            "index": 1,
            "recorded_at": "2026-06-05T16:00:02+00:00",
            "tool_names": ["python_repl_tool"],
            "latency_s": 2.3,
            "input_messages": [],
            "result_messages": [{"type": "tool", "name": "python_repl_tool", "content": "ok"}],
            "analysis_data_snapshot": {"analysis_context": {"artifacts": []}},
        },
    )
    return trace_dir


def test_trace_explorer_builds_nodes_edges_from_trace_dir(tmp_path):
    from tools.dev.trace_explorer import build_trace_graph, load_trace_run

    trace_dir = _sample_trace_dir(tmp_path)
    run = load_trace_run(trace_dir)
    graph = build_trace_graph(run)

    assert run["run_id"] == "run_trace_demo"
    assert [node["kind"] for node in graph["nodes"]] == [
        "run",
        "llm_call",
        "decision",
        "tool_batch",
    ]
    assert graph["nodes"][1]["title"] == "LLM call 1"
    assert graph["nodes"][2]["title"] == "Decision: call tools"
    assert graph["nodes"][3]["subtitle"] == "python_repl_tool"
    assert graph["edges"] == [
        {"source": "run", "target": "llm_1", "label": "starts"},
        {"source": "llm_1", "target": "decision_1", "label": "requests"},
        {"source": "decision_1", "target": "tool_1", "label": "executes"},
    ]


def test_trace_explorer_writes_standalone_html_report(tmp_path):
    from tools.dev.trace_explorer import build_trace_graph, load_trace_run, write_html_report

    trace_dir = _sample_trace_dir(tmp_path)
    graph = build_trace_graph(load_trace_run(trace_dir))
    output_path = tmp_path / "trace_report.html"

    written = write_html_report(graph, output_path)

    html = Path(written).read_text(encoding="utf-8")
    assert "BehaveAgent Trace Explorer" in html
    assert "window.TRACE_GRAPH" in html
    assert "python_repl_tool" in html
    assert "run_trace_demo" in html
    assert "analysis_data_snapshot" in html


def test_trace_explorer_resolves_latest_run_from_experiment_root(tmp_path):
    from tools.dev.trace_explorer import resolve_trace_dir

    old_trace = _sample_trace_dir(tmp_path)
    new_trace = tmp_path / "logs" / "traces" / "run_later"
    _write_json(new_trace / "trace_summary.json", {"run_id": "run_later", "trace_type": "trace_summary"})
    os.utime(old_trace / "trace_summary.json", (10, 10))
    os.utime(new_trace / "trace_summary.json", (20, 20))

    assert resolve_trace_dir(tmp_path) == new_trace
    assert resolve_trace_dir(old_trace) == old_trace


# Background summaries


def _digest(index):
    return {
        "run_id": f"run-{index}",
        "request": f"request {index}",
        "tools": [],
        "n_steps": 0,
        "outcome": "no_tools",
        "artifact_kinds": [],
        "summary_status": "pending",
        "summary_source": f"assistant report {index}",
    }


def _state(count=BACKGROUND_RUN_BATCH_SIZE):
    runs = [_digest(index) for index in range(count)]
    messages = [HumanMessage(content="start")]
    return {
        "messages": messages,
        "analysis_data": {
            "conversation_memory": {"run_log": runs},
        },
    }


def test_less_than_a_full_batch_does_not_call_inference():
    state = _state(BACKGROUND_RUN_BATCH_SIZE - 1)

    def boom(system, user):
        raise AssertionError("inference must not run")

    result = process_maintenance_batch(
        state,
        MaintenanceSpec("summary-model"),
        completion=boom,
    )

    assert result is None
    assert pending_run_count(state["analysis_data"]) == 4


def test_one_call_semantically_decides_runs_and_extracts_facts():
    state = _state()
    seen = {"calls": 0}

    def complete(system, user):
        seen["calls"] += 1
        payload = json.loads(user)
        assert len(payload["runs"]) == BACKGROUND_RUN_BATCH_SIZE
        assert payload["checkpoint_candidates"] == []
        return json.dumps(
            {
                "runs": [
                    {
                        "run_id": f"run-{index}",
                        "decision": ("not_needed" if index == 1 else "summarize"),
                        "summary": ("" if index == 1 else f"Recorded result {index}."),
                    }
                    for index in range(BACKGROUND_RUN_BATCH_SIZE)
                ],
                "facts": [
                    {
                        "key": "novel object",
                        "value": "right yellow object",
                        "category": "correction",
                        "source_run_id": "run-0",
                    }
                ],
                "checkpoint": None,
            }
        )

    patch = process_maintenance_batch(
        state,
        MaintenanceSpec("summary-model"),
        completion=complete,
    )

    assert seen["calls"] == 1
    assert patch is not None
    assert patch.run_updates["run-1"]["summary_status"] == "not_needed"
    assert patch.facts[0]["key"] == "novel object"

    written = apply_maintenance_patch(state["analysis_data"], patch)

    assert written == BACKGROUND_RUN_BATCH_SIZE + 1
    memory = ensure_conversation_memory(state["analysis_data"])
    log = memory["run_log"]
    assert log[0]["summary"] == "Recorded result 0."
    assert "summary_source" not in log[0]
    assert log[1]["summary_status"] == "not_needed"
    assert "summary" not in log[1]
    assert memory["facts"][0]["value"] == "right yellow object"


def test_missing_run_decision_rejects_the_whole_semantic_response():
    state = _state()

    def incomplete(system, user):
        return json.dumps(
            {
                "runs": [
                    {
                        "run_id": "run-0",
                        "decision": "summarize",
                        "summary": "Only one.",
                    }
                ],
            }
        )

    try:
        process_maintenance_batch(
            state,
            MaintenanceSpec("summary-model"),
            completion=incomplete,
        )
    except ValueError as exc:
        assert "omitted run decision" in str(exc)
    else:
        raise AssertionError("partial decisions must be rejected")

    assert pending_run_count(state["analysis_data"]) == 5


def test_apply_is_exact_idempotent_and_summary_is_capped():
    state = _state()
    patch = MaintenancePatch(
        run_updates={
            "run-0": {
                "summary_status": "summarized",
                "summary": "x" * (MAX_RUN_SUMMARY_CHARS + 100),
            },
            "unknown": {
                "summary_status": "summarized",
                "summary": "must not apply",
            },
        }
    )

    assert apply_maintenance_patch(state["analysis_data"], patch) == 1
    assert apply_maintenance_patch(state["analysis_data"], patch) == 0

    digest = ensure_conversation_memory(state["analysis_data"])["run_log"][0]
    assert digest["summary"].endswith("...")
    assert len(digest["summary"]) <= MAX_RUN_SUMMARY_CHARS + 3


def test_next_batch_folds_all_prior_summaries_into_checkpoint():
    state = _state()
    memory = ensure_conversation_memory(state["analysis_data"])
    prior = [
        {
            "run_id": f"prior-{index}",
            "request": f"prior request {index}",
            "summary": f"Prior summary {index}.",
            "summary_status": "summarized",
        }
        for index in range(3)
    ]
    memory["run_log"] = prior + memory["run_log"]

    def complete(system, user):
        payload = json.loads(user)
        assert [item["run_id"] for item in payload["checkpoint_candidates"]] == [
            "prior-0",
            "prior-1",
            "prior-2",
        ]
        return json.dumps(
            {
                "runs": [
                    {
                        "run_id": f"run-{index}",
                        "decision": "summarize",
                        "summary": f"Current summary {index}.",
                    }
                    for index in range(5)
                ],
                "facts": [],
                "checkpoint": {
                    "through_run_id": "prior-2",
                    "summary": "The prior work was carried forward.",
                },
            }
        )

    patch = process_maintenance_batch(
        state,
        MaintenanceSpec("summary-model"),
        completion=complete,
    )
    assert patch is not None
    assert apply_maintenance_patch(state["analysis_data"], patch) == 9

    memory = ensure_conversation_memory(state["analysis_data"])
    assert memory["checkpoint"]["through_run_id"] == "prior-2"
    assert all(item["checkpointed"] for item in memory["run_log"][:3])
    assert all(not item.get("checkpointed") for item in memory["run_log"][3:])
