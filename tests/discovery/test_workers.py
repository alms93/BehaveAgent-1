"""Analysis workers, shared resources and output checks."""

import functools
import json
import multiprocessing
import subprocess
import threading

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from core.agent_context import DISCOVERY_ANALYSIS_WORKER_PROFILE
from core.agent_runtime import (
    _discovery_analysis_worker_message,
    _discovery_durable_versions,
    _discovery_worker_evidence_summary,
    _make_subprocess_analysis_runner,
)
from core.cancellation import ExecutionCancelled
from core.derived_artifact_registry import register_derived_artifact
from core.discovery import DiscoveryConfig, DiscoveryRunner
from core.discovery_analysis_worker import (
    _runtime_failure_result,
    _worker_failure_result,
    merge_worker_exports,
)
from core.discovery_output_repair import (
    output_repair_message,
    repair_declared_outputs,
    unmet_output_contracts,
)
from core.discovery_result import format_result_block
from core.run_metrics import start_run_metrics

from .builders import _analysis_task, _parallel_task, _ParallelRoles

# Workers


def _stub_runner(live, stub, *, cancel=None):
    live["_discovery_worker_stub"] = {
        "hard_timeout_grace_s": 0.2,
        **stub,
    }
    return _make_subprocess_analysis_runner(
        live, {}, None, DiscoveryConfig().normalized(), None, cancel or threading.Event()
    )


def test_discovery_worker_uses_dedicated_prompt_without_chat_memory_or_nudges(
    monkeypatch,
):
    import graph

    def fail_if_generic_skill_catalogue_is_built(*_args, **_kwargs):
        raise AssertionError("Discovery workers must not load the generic skill catalogue")

    monkeypatch.setattr(
        graph,
        "_build_skill_messages",
        fail_if_generic_skill_catalogue_is_built,
    )
    analysis_data = {
        "_agent_prompt_profile": DISCOVERY_ANALYSIS_WORKER_PROFILE,
        "experiment_id": "discovery-worker-test",
        "analysis_context": {
            "experiment_design": {
                "assays": ["open_field"],
                "groups": {"A": "WT"},
            }
        },
        "conversation_memory": {
            "checkpoint": {"summary": "OLD CHAT MEMORY MUST NOT APPEAR"},
        },
        "skills_settings": {"skills/auto_enabled": True},
    }
    prepared = graph.prepare_agent_messages(
        [HumanMessage(content="Track proximity and select a threshold")],
        analysis_data,
        {},
    )
    system_text = "\n".join(
        str(message.content) for message in prepared if isinstance(message, SystemMessage)
    )

    assert "BehaveAgent's Discovery Mode analysis worker" in system_text
    assert "Discovery Compact Agent Context" in system_text
    assert "required informative figures" in system_text
    assert "OLD CHAT MEMORY MUST NOT APPEAR" not in system_text
    assert "## Conversation Memory" not in system_text
    assert "Recommended next action" not in system_text
    assert "## Request Notes" not in system_text
    assert "Ask one clarifying question" not in system_text


def test_discovery_worker_task_envelope_is_canonical_and_keeps_figures():
    config = DiscoveryConfig(max_vlm_calls=7).normalized()

    message = _discovery_analysis_worker_message("Concrete survey", config)

    assert "required informative figures" in message
    assert "at most 7 visual-inspection calls" in message
    assert "do not ask the user questions" in message
    assert message.endswith("Concrete survey")


def test_discovery_worker_dependency_failure_does_not_ask_the_user():
    from graph import _handle_dependency_request

    analysis_data = {
        "_agent_prompt_profile": DISCOVERY_ANALYSIS_WORKER_PROFILE,
    }
    message = _handle_dependency_request(
        "MISSING_DEPENDENCY_REQUEST package=example_pkg",
        analysis_data,
    )

    assert "example_pkg" in message
    assert "blocker" in message
    assert "Reply" not in message


def test_discovery_worker_evidence_summary_uses_one_bounded_final_message():
    final = "final evidence\n" + ("x" * 7000) + "\nANALYSIS_STATUS: complete"

    summary = _discovery_worker_evidence_summary(
        [AIMessage(content="intermediate chatter"), AIMessage(content=final)]
    )

    assert "intermediate chatter" not in summary
    assert "final evidence" in summary
    assert "worker evidence summary truncated" in summary
    assert summary.endswith("ANALYSIS_STATUS: complete")
    assert len(summary) <= 6000


def test_subprocess_workers_run_discovery_tasks_concurrently(tmp_path):
    live = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = _stub_runner(
        live,
        {
            "stub": True,
            "stub_seconds": 0.6,
            "stub_result": {
                "summary": "done",
                "status": "success",
                "artifact_ids": ["worker-result"],
            },
        },
    )
    lock = threading.Lock()
    running = most_at_once = 0

    @functools.wraps(runner)
    def counting_runner(*args, **kwargs):
        nonlocal running, most_at_once
        with lock:
            running += 1
            most_at_once = max(most_at_once, running)
        try:
            return runner(*args, **kwargs)
        finally:
            with lock:
                running -= 1

    tasks = [_parallel_task(f"h{i}-t1", f"h{i}") for i in (1, 2, 3)]
    discovery = DiscoveryRunner(
        analysis_data=live,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=8, literature_checks=0, parallel_analyses=3),
        role_client=_ParallelRoles(tasks),
        analysis_runner=counting_runner,
    )

    result = discovery.run()

    statuses = {t["id"]: t.get("status") for t in result.get("analysis_tasks", [])}
    assert statuses == {"h1-t1": "complete", "h2-t1": "complete", "h3-t1": "complete"}
    # Counting overlapping workers does not depend on the speed of the computer.
    assert most_at_once > 1


@pytest.fixture
def worker_processes(monkeypatch):
    processes = []
    launch = subprocess.Popen

    def record_process(args, **kwargs):
        child = launch(args, **kwargs)
        if "core.discovery_analysis_worker" in args:
            processes.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", record_process)
    return processes


def _assert_worker_stopped(processes):
    (worker,) = processes
    assert worker.poll() is not None
    assert worker.stdout.closed
    assert worker.stderr.closed


def test_worker_progress_ignores_non_event_output():
    from io import StringIO

    from core.discovery_analysis_worker import _forward_progress

    messages = []
    with StringIO('noise\nnull\n{}\n["debug"]\n{"text": "complete"}\n') as stream:
        _forward_progress(stream, messages.append)
    assert messages == ["complete"]


def test_cancelled_subprocess_worker_releases_pipes(tmp_path, worker_processes):
    live = {"experiment_root": str(tmp_path), "analysis_context": {}}
    cancel = threading.Event()
    runner = _stub_runner(live, {"stub": True, "stub_seconds": 8.0}, cancel=cancel)
    cancel.set()
    with pytest.raises(ExecutionCancelled):
        runner("prompt", live, None)
    _assert_worker_stopped(worker_processes)


def test_subprocess_worker_timeout_kills_child(tmp_path, worker_processes):
    live = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = _stub_runner(live, {"stub": True, "stub_seconds": 8.0})

    result = runner("prompt", live, None, timeout_s=1)

    assert result["status"] == "timed_out"
    _assert_worker_stopped(worker_processes)


def test_subprocess_worker_hard_timeout_recovers_latest_checkpoint(tmp_path):
    live = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = _stub_runner(
        live,
        {
            "stub": True,
            "stub_seconds": 8.0,
            "stub_checkpoint_result": {
                "summary": "Saved the completed table before final synthesis.",
                "status": "partial",
                "artifact_ids": ["derived_artifact:checkpoint:table"],
                "published_result_ids": ["checkpoint-result"],
                "exports": {
                    "derived_artifacts": [{"id": "derived_artifact:checkpoint:table", "revision": 1}],
                    "published_results": [{"id": "checkpoint-result", "revision": 1}],
                },
            },
        },
    )

    result = runner("prompt", live, None, timeout_s=1)

    assert result["status"] == "partial"
    assert "hard shutdown deadline" in result["summary"]
    versions = _discovery_durable_versions(live)
    assert "derived_artifact:checkpoint:table" in versions["artifact_ids"]
    assert "checkpoint-result" in versions["published_result_ids"]


def test_runtime_failure_result_preserves_durable_checkpoint(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.json"
    checkpoint_path.write_text(
        '{"summary":"saved","status":"partial","artifact_ids":["a1"],'
        '"published_result_ids":[],"exports":{"derived_artifacts":[]}}',
        encoding="utf-8",
    )

    result = _runtime_failure_result(
        {"checkpoint_path": str(checkpoint_path)},
        RuntimeError("Codex app-server stopped producing output."),
    )

    assert result["failure_kind"] == "runtime_transport"
    assert result["retryable"] is True
    assert result["durable_work"] is True
    assert result["status"] == "partial"
    assert result["artifact_ids"] == ["a1"]


def test_subprocess_worker_exports_merge_into_parent_memory(tmp_path, worker_processes):
    live = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = _stub_runner(
        live,
        {
            "stub": True,
            "stub_result": {
                "summary": "done",
                "status": "success",
                "artifact_ids": ["derived_artifact:x:table"],
                "published_result_ids": ["pub-1"],
            },
            "stub_exports": {
                "derived_artifacts": [{"id": "derived_artifact:x:table", "revision": 1}],
                "published_results": [{"id": "pub-1", "revision": 1}],
            },
        },
    )

    result = runner("prompt", live, None, timeout_s=30)
    _assert_worker_stopped(worker_processes)

    assert result["status"] == "success"
    versions = _discovery_durable_versions(live)
    assert "derived_artifact:x:table" in versions["artifact_ids"]
    assert "pub-1" in versions["published_result_ids"]


def test_worker_metrics_and_traces_merge_once_with_task_identity(tmp_path):
    live = {"experiment_root": str(tmp_path), "analysis_context": {}}
    parent = start_run_metrics(live, model="parent", fresh=True)
    exports = {
        "task_id": "h1-t2",
        "published_results": [{"id": "worker-result", "revision": 1}],
        "run_metrics": {
            "run_id": "worker-1",
            "tools": {
                "batches": 1,
                "latency_s_total": 2.5,
                "batch_records": [
                    {
                        "index": 1,
                        "tool_names": ["python_repl_tool"],
                        "latency_s": 2.5,
                    }
                ],
            },
            "llm": {
                "calls": 1,
                "latency_s_total": 1.25,
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "call_records": [{"index": 1, "model": "worker", "latency_s": 1.25}],
            },
        },
        "trace_files": {"tool_batches": ["worker/tool_batch_001.json"]},
    }

    merge_worker_exports(live, exports)
    merge_worker_exports(live, exports)

    assert len(parent["discovery_workers"]) == 1
    assert [item["id"] for item in live["analysis_context"]["python_repl_results"]] == ["worker-result"]
    assert parent["tools"]["batches"] == 1
    assert parent["llm"]["calls"] == 1
    assert parent["llm"]["total_tokens"] == 15
    assert parent["tools"]["batch_records"][0]["discovery_task_id"] == "h1-t2"
    assert parent["tools"]["batch_records"][0]["worker_run_id"] == "worker-1"
    assert live["analysis_context"]["trace_files"]["discovery_workers"]["h1-t2"] == {
        "tool_batches": ["worker/tool_batch_001.json"]
    }


def test_failed_worker_returns_exports_from_latest_checkpoint(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    exports = {
        "task_id": "h1-t1",
        "derived_artifacts": [{"id": "durable-table"}],
    }
    checkpoint.write_text(
        json.dumps(
            {
                "status": "partial",
                "summary": "published before failure",
                "artifact_ids": ["durable-table"],
                "published_result_ids": [],
                "exports": exports,
            }
        ),
        encoding="utf-8",
    )
    result = _worker_failure_result({"checkpoint_path": str(checkpoint)}, RuntimeError("reader disconnected"))
    assert result["status"] == "partial"
    assert result["artifact_ids"] == ["durable-table"]
    assert result["exports"] == exports


# Shared budgets


def _claim_visual_budget(analysis_data, maximum, queue):
    from core.discovery_resources import claim_discovery_visual_call

    queue.put(claim_discovery_visual_call(analysis_data, maximum))


def test_visual_budget_is_shared_across_processes(tmp_path):
    from core.discovery_resources import initialize_discovery_resources

    analysis_data = {
        "discovery": {
            "active": True,
            "run_dir": str(tmp_path),
        }
    }
    initialize_discovery_resources(analysis_data)
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    processes = [
        context.Process(target=_claim_visual_budget, args=(analysis_data, 1, queue)) for _ in range(3)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=10)
        assert process.exitcode == 0

    claims = [queue.get(timeout=2) for _ in processes]
    assert sum(bool(claimed) for claimed, _used in claims) == 1
    assert all(used == 1 for _claimed, used in claims)


def test_durable_visual_counter_ignores_generic_cached_tool_metrics(tmp_path):
    from core.discovery_resources import (
        claim_discovery_visual_call,
        initialize_discovery_resources,
    )

    analysis_data = {
        "discovery": {"active": True, "run_dir": str(tmp_path)},
        "run_metrics": {
            "tools": {
                "batch_records": [
                    {"tool_names": ["visual_inspect_tool"]},
                    {"tool_names": ["visual_inspect_tool"]},
                ]
            }
        },
    }
    initialize_discovery_resources(analysis_data)

    # Generic tool metrics cannot distinguish a cached registry read from an
    # actual VLM call. The durable claim counter can, and is authoritative.
    assert claim_discovery_visual_call(analysis_data, 1) == (True, 1)


def test_analysis_and_visual_budget_counters_share_one_durable_ledger(tmp_path):
    import json

    from core.discovery_resources import (
        claim_discovery_visual_call,
        initialize_discovery_resources,
        record_discovery_analysis_budget_usage,
    )

    analysis_data = {
        "discovery": {"active": True, "run_dir": str(tmp_path)},
    }
    initialize_discovery_resources(analysis_data)
    record_discovery_analysis_budget_usage(
        analysis_data,
        total=7,
        maximum=12,
        by_category={"landscape": 3, "decisive": 4},
        protected_reserve=2,
    )

    assert claim_discovery_visual_call(analysis_data, 3) == (True, 1)
    usage = json.loads((tmp_path / "budget_usage.json").read_text(encoding="utf-8"))
    assert usage == {
        "analysis_calls_by_category": {"decisive": 4, "landscape": 3},
        "analysis_calls_max": 12,
        "analysis_calls_remaining": 5,
        "analysis_calls_total": 7,
        "protected_decisive_reserve": 2,
        "visual_inspect_calls": 1,
    }


def test_live_visual_budget_override_extends_only_the_active_run(tmp_path):
    import json

    from core.discovery_resources import (
        claim_discovery_visual_call,
        discovery_visual_call_limit,
        initialize_discovery_resources,
    )

    analysis_data = {
        "discovery": {"active": True, "run_dir": str(tmp_path)},
    }
    initialize_discovery_resources(analysis_data)
    (tmp_path / "budget_overrides.json").write_text(
        json.dumps({"max_vlm_calls": 3}),
        encoding="utf-8",
    )

    assert discovery_visual_call_limit(analysis_data, 1) == 3
    assert claim_discovery_visual_call(analysis_data, 1) == (True, 1)
    assert claim_discovery_visual_call(analysis_data, 1) == (True, 2)
    assert claim_discovery_visual_call(analysis_data, 1) == (True, 3)
    assert claim_discovery_visual_call(analysis_data, 1) == (False, 3)

    inactive = {"discovery": {"active": False, "run_dir": str(tmp_path)}}
    assert discovery_visual_call_limit(inactive, 1) == 1


def test_run_local_execution_override_only_extends_active_run(tmp_path):
    import json

    from core.discovery_resources import discovery_execution_limits

    active = {"discovery": {"active": True, "run_dir": str(tmp_path)}}
    (tmp_path / "budget_overrides.json").write_text(
        json.dumps({"max_react_analyses": 102, "max_rounds": 18}),
        encoding="utf-8",
    )

    assert discovery_execution_limits(active, configured_downstream=72, configured_rounds=12) == {
        "max_react_analyses": 102,
        "max_rounds": 18,
    }
    assert discovery_execution_limits(active, configured_downstream=120, configured_rounds=20) == {
        "max_react_analyses": 120,
        "max_rounds": 20,
    }

    inactive = {"discovery": {"active": False, "run_dir": str(tmp_path)}}
    assert discovery_execution_limits(inactive, configured_downstream=72, configured_rounds=12) == {
        "max_react_analyses": 72,
        "max_rounds": 12,
    }


def _try_execution(root, queue):
    from core.discovery_resources import DiscoveryAlreadyRunning, discovery_execution

    try:
        with discovery_execution({"experiment_root": root}):
            queue.put("acquired")
    except DiscoveryAlreadyRunning:
        queue.put("blocked")


def test_execution_ownership_excludes_processes_and_releases_after_exit(tmp_path):
    from core.discovery_resources import discovery_execution

    data = {"experiment_root": str(tmp_path)}
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    with discovery_execution(data) as token:
        with discovery_execution(data) as nested:
            assert nested["id"] == token["id"]
        process = context.Process(target=_try_execution, args=(str(tmp_path), queue))
        process.start()
        process.join(10)
        assert process.exitcode == 0
        assert queue.get(timeout=2) == "blocked"
    assert "_discovery_execution" not in data
    process = context.Process(target=_try_execution, args=(str(tmp_path), queue))
    process.start()
    process.join(10)
    assert process.exitcode == 0
    assert queue.get(timeout=2) == "acquired"


def test_surviving_worker_retains_execution_ownership(tmp_path):
    import os
    import subprocess
    import sys

    import pytest

    from core.discovery_resources import (
        DiscoveryAlreadyRunning,
        discovery_execution,
        discovery_execution_fds,
    )

    if os.name != "posix":
        pytest.skip("POSIX descriptor inheritance")
    data = {"experiment_root": str(tmp_path)}
    with discovery_execution(data):
        worker = subprocess.Popen(
            [sys.executable, "-c", "import sys; print('ready', flush=True); sys.stdin.read()"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            pass_fds=discovery_execution_fds(data),
        )
        assert worker.stdout.readline().strip() == "ready"
    try:
        with pytest.raises(DiscoveryAlreadyRunning):
            with discovery_execution(data):
                pass
    finally:
        worker.communicate(timeout=10)
    with discovery_execution(data):
        pass


def test_slower_budget_write_cannot_overwrite_a_later_claim(tmp_path, monkeypatch):
    import json
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from core import discovery_resources
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    data = {"discovery": {"active": True, "run_dir": str(tmp_path)}}
    runner = DiscoveryRunner(analysis_data=data, config=DiscoveryConfig(max_react_analyses=8))
    first_started = threading.Event()
    second_written = threading.Event()
    record = discovery_resources.record_discovery_analysis_budget_usage

    def slow_first_write(analysis_data, **snapshot):
        if snapshot["total"] == 1:
            first_started.set()
            # Give a concurrent publication a chance to overtake this one.
            second_written.wait(timeout=0.3)
        record(analysis_data, **snapshot)
        if snapshot["total"] == 2:
            second_written.set()

    monkeypatch.setattr(discovery_resources, "record_discovery_analysis_budget_usage", slow_first_write)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(runner._claim_analysis_slot, "decisive")
        assert first_started.wait(timeout=3)
        second = pool.submit(runner._claim_analysis_slot, "decisive")
        assert first.result(timeout=3)
        assert second.result(timeout=3)

    usage = json.loads((tmp_path / "budget_usage.json").read_text(encoding="utf-8"))
    assert usage["analysis_calls_total"] == runner._analyses_used == 2
    assert usage["analysis_calls_by_category"] == {"decisive": 2}
    assert data["discovery_budget_usage"] == usage


# Output checks and reserves
# Worker output checks, shared measurement work and exploration reserves.


DEFINITION_HASH = "speed-turn-v1-3f9a"


CONTRACT = {
    "artifact_id": "t1__speed_table",
    "artifact_type": "animal_feature_table",
    "required_columns": ["animal_id", "speed"],
    "definition_hash": DEFINITION_HASH,
    "require_qa": False,
}


def _data(tmp_path):
    return {"experiment_root": str(tmp_path / "exp"), "analysis_context": {}}


def _table(tmp_path):
    path = tmp_path / "speed.csv"
    path.write_text("animal_id,speed\nm1,1.0\nm2,2.0\n", encoding="utf-8")
    return path


def _register(data, table, artifact_id, **extra):
    return register_derived_artifact(
        data,
        artifact_id,
        artifact_type="animal_feature_table",
        paths={"table": str(table)},
        columns=["animal_id", "speed"],
        **extra,
    )


def test_registration_turn_completes_an_unmet_output_contract(tmp_path):
    data = _data(tmp_path)
    table = _table(tmp_path)
    _register(data, table, "t1_speed")
    assert unmet_output_contracts(data, [CONTRACT])
    sent = []

    def run_turn(text):
        sent.append(text)
        _register(data, table, "t1__speed_table", definition_hash=DEFINITION_HASH)

    record = repair_declared_outputs(
        data, [CONTRACT], summary="done", artifact_ids=["t1_speed"], task_id="t1", run_turn=run_turn
    )

    assert record == {
        "attempted": True,
        "unmet_before": ["t1__speed_table"],
        "unmet_after": [],
        "repaired": True,
    }
    assert "Do not recompute" in sent[0]
    assert "t1_speed: artifact_type='animal_feature_table'" in sent[0]
    assert DEFINITION_HASH in sent[0]


def test_nothing_is_sent_when_outputs_are_registered_or_the_task_was_blocked(tmp_path):
    data = _data(tmp_path)
    table = _table(tmp_path)
    calls = []
    blocked = format_result_block(
        analysis_status="complete", evidence_disposition="protocol_blocked", blocker_kind="measurement"
    )

    assert (
        repair_declared_outputs(
            data, [CONTRACT], summary=blocked, artifact_ids=[], task_id="t1", run_turn=calls.append
        )
        == {}
    )
    _register(data, table, "t1__speed_table", definition_hash=DEFINITION_HASH)
    assert (
        repair_declared_outputs(
            data, [CONTRACT], summary="done", artifact_ids=[], task_id="t1", run_turn=calls.append
        )
        == {}
    )
    assert calls == []


def test_a_failed_registration_turn_keeps_the_finished_analysis(tmp_path):
    data = _data(tmp_path)

    def run_turn(_text):
        raise RuntimeError("model unavailable")

    record = repair_declared_outputs(
        data, [CONTRACT], summary="done", artifact_ids=[], task_id="t1", run_turn=run_turn
    )

    assert record["attempted"] is True and record["repaired"] is False
    assert record["error"] == "model unavailable"
    assert record["unmet_after"] == ["t1__speed_table"]


def test_strict_contract_names_the_exact_id(tmp_path):
    data = _data(tmp_path)
    strict = {**CONTRACT, "strict_artifact_id": True}

    text = output_repair_message(data, unmet_output_contracts(data, [strict]), artifact_ids=[], task_id="t1")

    assert "exactly this id: 't1__speed_table'" in text


def test_worker_runs_one_registration_turn_and_keeps_its_evidence_summary(tmp_path, monkeypatch):
    import graph
    from core.discovery_analysis_worker import _run_real

    table = _table(tmp_path)
    data = _data(tmp_path)
    final = "Speed differed by 0.4 cm/s (95% CI 0.1 to 0.7).\n" + format_result_block(
        analysis_status="complete", evidence_disposition="eligible"
    )
    turns = []

    def fake_stream(messages, context, _model, _settings, recursion_limit=60, **_kwargs):
        turns.append((messages[0].content, recursion_limit))
        if len(turns) == 1:
            _register(context, table, "t1_speed")
            yield {"agent": {"messages": [AIMessage(content=final)]}}
        else:
            _register(context, table, "t1__speed_table", definition_hash=DEFINITION_HASH)
            yield {"agent": {"messages": [AIMessage(content="Registered t1__speed_table.")]}}

    monkeypatch.setattr(graph, "stream_our_graph", fake_stream)
    result = _run_real(
        {
            "message": "analyse",
            "analysis_data": data,
            "settings": {},
            "model": None,
            "task_id": "t1",
            "timeout_s": 60,
            "output_contracts": [CONTRACT],
        }
    )

    assert len(turns) == 2 and "Output registration check" in turns[1][0]
    assert turns[1][1] < turns[0][1]
    assert result["status"] == "complete"
    assert result["summary"] == final
    assert result["output_repair"]["repaired"] is True
    assert {"t1_speed", "t1__speed_table"} <= set(result["artifact_ids"])


def test_scheduler_passes_output_contracts_to_runners_that_accept_them(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    seen = {}

    def runner(prompt, data, callbacks, **kwargs):
        seen.update(kwargs)
        return {"summary": "ok", "status": "complete"}

    runner.accepts_attempt = True
    runner.accepts_output_contracts = True
    discovery = DiscoveryRunner(
        analysis_data=_data(tmp_path),
        config=DiscoveryConfig(),
        role_client=object(),
        analysis_runner=runner,
    )

    discovery._execute_analysis("task", task_id="t1", timeout_s=10, output_contracts=[CONTRACT])

    assert seen["output_contracts"] == [CONTRACT] and seen["task_id"] == "t1"


def _consumer(task_id, hypothesis_id, columns, **contract):
    return _analysis_task(
        task_id,
        hypothesis_id,
        f"Question {task_id}",
        "Frozen estimator.",
        decision_role="decisive",
        definition_terms=["speed turn"],
        input_contracts=[
            {
                "artifact_id": f"{task_id}_input",
                "artifact_type": "animal_feature_table",
                "required_columns": columns,
                "definition_hash": DEFINITION_HASH,
                "scope": {"assay": "open_field"},
                **contract,
            }
        ],
    )


def test_tasks_needing_different_columns_of_one_table_share_one_preparation(tmp_path):
    from core.discovery import _synthesize_materialization_tasks

    planned = _synthesize_materialization_tasks(
        [
            _consumer("h1-speed", "h1", ["animal_id", "speed"]),
            _consumer("h2-turn", "h2", ["animal_id", "turn_rate"]),
        ],
        [],
        _data(tmp_path),
    )

    preparations = [task for task in planned if task["task_type"] == "data_preparation"]
    assert len(preparations) == 1
    prep = preparations[0]
    assert prep["output_contracts"][0]["required_columns"] == ["animal_id", "speed", "turn_rate"]
    assert prep["hypothesis_ids"] == ["h1", "h2"]
    assert prep["materialization_targets"] == ["h1-speed", "h2-turn"]
    for task_id in ("h1-speed", "h2-turn"):
        consumer = next(task for task in planned if task["id"] == task_id)
        assert consumer["depends_on"] == [prep["id"]]


def test_a_closure_chain_shares_one_preparation_with_the_union_of_its_entries(tmp_path):
    from core.discovery import _synthesize_materialization_tasks

    validity = _consumer("h1-validity", "h1", ["animal_id", "speed"], parameters={"derivative_rule": "sg11"})
    primary = _consumer("h1-primary", "h1", ["animal_id", "turn_rate"], parameters={"support_rule": "common"})
    primary["depends_on"] = ["h1-validity"]
    conflicting = _consumer("h1-other", "h1", ["animal_id", "turn_rate"], parameters={"support_rule": "full"})

    planned = _synthesize_materialization_tasks([validity, primary, conflicting], [], _data(tmp_path))

    preparations = [task for task in planned if task["task_type"] == "data_preparation"]
    assert len(preparations) == 2
    shared = next(task for task in preparations if task["synthesized_for"] == "h1-validity")
    output = shared["output_contracts"][0]
    assert output["parameters"] == {"derivative_rule": "sg11", "support_rule": "common"}
    assert output["required_columns"] == ["animal_id", "speed", "turn_rate"]
    assert shared["depends_on"] == []
    primary = next(task for task in planned if task["id"] == "h1-primary")
    assert primary["depends_on"] == ["h1-validity", shared["id"]]


def test_different_protocols_or_scopes_keep_separate_preparations(tmp_path):
    from core.discovery import _synthesize_materialization_tasks

    planned = _synthesize_materialization_tasks(
        [
            _consumer("h1-speed", "h1", ["animal_id", "speed"]),
            _consumer("h2-turn", "h2", ["animal_id", "turn_rate"], definition_hash="other-rule-v1"),
            _consumer("h3-turn", "h3", ["animal_id", "turn_rate"], scope={"assay": "novel_object"}),
        ],
        [],
        _data(tmp_path),
    )

    assert len([task for task in planned if task["task_type"] == "data_preparation"]) == 3


def test_a_pending_provider_that_covers_the_columns_is_reused(tmp_path):
    from core.discovery import _synthesize_materialization_tasks

    provider = _analysis_task(
        "prep-shared",
        "h1",
        "Materialize the table.",
        "Frozen rule.",
        task_type="data_preparation",
        decision_role="prerequisite",
        output_contracts=[
            {
                "artifact_id": "prep-shared__table",
                "artifact_type": "animal_feature_table",
                "required_columns": ["animal_id", "speed", "turn_rate"],
                "definition_hash": DEFINITION_HASH,
                "scope": {"assay": "open_field"},
            }
        ],
    )

    planned = _synthesize_materialization_tasks(
        [_consumer("h2-turn", "h2", ["animal_id", "turn_rate"])], [provider], _data(tmp_path)
    )

    assert [task["id"] for task in planned] == ["h2-turn"]
    assert planned[0]["depends_on"] == ["prep-shared"]


def test_a_preparation_is_never_shared_into_a_dependency_cycle(tmp_path):
    from core.discovery import _synthesize_materialization_tasks

    first = _consumer("h1-speed", "h1", ["animal_id", "speed"], artifact_id="x")
    first["depends_on"] = ["h2-turn"]
    second = _consumer("h2-turn", "h2", ["animal_id", "turn_rate"])

    planned = _synthesize_materialization_tasks([first, second], [], _data(tmp_path))

    preparations = [task for task in planned if task["task_type"] == "data_preparation"]
    assert len(preparations) == 2
    second_prep = next(task for task in preparations if task["synthesized_for"] == "h2-turn")
    assert "h2-turn" not in second_prep["depends_on"]


def test_finished_tasks_are_summarized_without_contracts():
    from core.discovery import _analysis_task_summaries

    done = _consumer("h1-speed", "h1", ["animal_id", "speed"], artifact_id="speed_input")
    done["status"] = "complete"
    done["output_contracts"] = [{"artifact_id": "h1-speed__effect", "artifact_type": "effect_table"}]
    done["result"] = {
        "status": "complete",
        "summary": "x" * 900,
        "artifact_ids": ["h1-speed__effect"],
        "published_result_ids": ["r1"],
    }
    pending = _consumer("h2-turn", "h2", ["animal_id", "turn_rate"])

    finished, open_task = _analysis_task_summaries([done, pending], finished_summary_chars=300)

    assert "input_contracts" not in finished and "output_contracts" not in finished
    assert finished["outputs"] == [{"artifact_id": "h1-speed__effect", "artifact_type": "effect_table"}]
    assert finished["result"]["artifact_ids"] == ["h1-speed__effect"]
    assert len(finished["result"]["summary"]) == 300
    assert open_task["input_contracts"][0]["required_columns"] == ["animal_id", "turn_rate"]
    assert len(json.dumps(finished)) < len(
        json.dumps(_analysis_task_summaries([{**done, "status": "partial"}])[0])
    )


def _runner(tmp_path, roles=None, **config):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    data = _data(tmp_path)
    runner = DiscoveryRunner(
        analysis_data=data,
        config=DiscoveryConfig(
            max_rounds=config.pop("max_rounds", 6),
            max_react_analyses=config.pop("max_react_analyses", 20),
            literature_checks=0,
            **config,
        ),
        role_client=roles or object(),
        analysis_runner=lambda *a, **k: {"summary": "ok", "status": "complete"},
    )
    state = start_discovery_run(data, runner.config)
    runner._active_state = state
    runner._apply_run_execution_limits(state)
    runner._init_exploration_reserve(state)
    return runner, state


def _hypothesis(hypothesis_id, verdict="untested", **extra):
    return {
        "id": hypothesis_id,
        "claim": f"Claim {hypothesis_id}",
        "priority": "high",
        "verdict": verdict,
        "closure_status": "open",
        "evidence": [{"round": 2, "direction": "contradicts", "note": f"Note {hypothesis_id}"}],
        **extra,
    }


def test_reserve_holds_slots_that_only_run_generated_hypotheses_can_spend(tmp_path):
    runner, state = _runner(tmp_path)
    state["hypotheses"] = [_hypothesis("h1"), _hypothesis("h9", origin="round_generated")]
    reserve = state["exploration_reserve"]
    assert reserve["size"] == 4 and reserve["status"] == "held"

    runner._analyses_used = 16
    assert not runner._claim_analysis_slot("decisive", task={"id": "h1-t", "hypothesis_ids": ["h1"]})
    assert runner._claim_analysis_slot("decisive", task={"id": "h9-t", "hypothesis_ids": ["h9"]})
    assert reserve["used"] == 1 and reserve["exploration_slots_used"] == 1

    runner._release_exploration_reserve(state, "test", 5)
    assert runner._claim_analysis_slot("decisive", task={"id": "h1-t", "hypothesis_ids": ["h1"]})


def test_small_budgets_keep_the_plain_schedule(tmp_path):
    _, state = _runner(tmp_path, max_react_analyses=8, max_rounds=3)

    assert state["exploration_reserve"]["status"] == "released"
    assert state["exploration_reserve"]["size"] == 0


def test_checkpoint_candidates_come_from_contradicted_unexplained_and_model_results():
    from core.discovery import _exploration_branch_candidates

    state = {
        "hypotheses": [
            _hypothesis("h1", "contradicted"),
            _hypothesis("h2", "partially_supported"),
            _hypothesis("h3", "inconclusive"),
        ],
        "rounds": [
            {
                "round": 2,
                "evidence_updates": [{"hypothesis_id": "h3"}],
                "unexplained_results": ["Freezing rose only after the second introduction."],
            }
        ],
        "model_board": [
            {
                "id": "m1",
                "explains": ["h1"],
                "discriminating_predictions": [
                    {
                        "prediction": "Approach latency separates the two accounts.",
                        "testable_now": True,
                        "if_this_account": "longer latency",
                        "if_rival": "shorter latency",
                    }
                ],
            }
        ],
    }

    candidates = _exploration_branch_candidates(state)

    assert [(item["action"], item["source_hypothesis_id"]) for item in candidates] == [
        ("rival", "h1"),
        ("child", "h3"),
        ("rival", "h1"),
    ]
    assert all(item["origin"] == "exploration_checkpoint" for item in candidates)
    assert not any("h3" in item["scientific_question"] and item["action"] != "child" for item in candidates)


class _HypothesisRoles:
    def __init__(self, propose=True):
        self.propose = propose
        self.calls = []

    def invoke(self, role, payload):
        self.calls.append((role, payload))
        if role != "hypothesis" or not self.propose:
            return {"themes": [], "hypotheses": []}
        branch = (payload.get("branch_requests") or [{}])[0]
        return {
            "themes": [],
            "hypotheses": [
                {
                    "id": "h9",
                    "claim": "A rival process explains the contradicted approach result.",
                    "priority": "high",
                    "biological_process": "approach",
                    "assay": "open_field",
                    "origin_branch_id": branch.get("id", ""),
                }
            ],
        }


def test_checkpoint_asks_once_and_admits_the_new_hypothesis(tmp_path):
    roles = _HypothesisRoles()
    runner, state = _runner(tmp_path, roles=roles)
    state["hypotheses"] = [
        _hypothesis("h1", "contradicted", admission_status="active"),
        _hypothesis("h2", "inconclusive", admission_status="active"),
        _hypothesis("h3", admission_status="active"),
    ]
    runner._analyses_used = 10

    proposed, new_ids = runner._prepare_hypothesis_frontier(state, 3)

    assert new_ids == ["h9"] and proposed[0]["origin"] == "round_generated"
    hypothesis_calls = [payload for role, payload in roles.calls if role == "hypothesis"]
    assert hypothesis_calls[0]["planning_stage"] == "round_branching"
    reserve = state["exploration_reserve"]
    assert reserve["checkpoint_round"] == 3 and reserve["checkpoint_hypothesis_ids"] == ["h9"]
    assert reserve["status"] == "held"
    assert runner._admit_hypothesis_frontier(state) == ["h9"]

    assert runner._prepare_hypothesis_frontier(state, 4) == ([], [])
    assert len([1 for role, _ in roles.calls if role == "hypothesis"]) == 1


def test_checkpoint_without_a_new_hypothesis_releases_the_reserve(tmp_path):
    runner, state = _runner(tmp_path, roles=_HypothesisRoles(propose=False))
    state["hypotheses"] = [_hypothesis("h1", "contradicted"), _hypothesis("h2", "inconclusive")]
    runner._analyses_used = 10

    assert runner._prepare_hypothesis_frontier(state, 3) == ([], [])

    reserve = state["exploration_reserve"]
    assert reserve["status"] == "released"
    assert reserve["released_reason"] == "the exploration checkpoint proposed no new hypothesis"
    assert all(item["status"] == "closed" for item in state["branch_requests"])


def test_reserve_is_released_late_in_the_run_when_nothing_was_proposed(tmp_path):
    runner, state = _runner(tmp_path)
    state["hypotheses"] = [_hypothesis("h1")]

    runner._update_exploration_reserve(state, 4)
    assert state["exploration_reserve"]["status"] == "held"
    runner._update_exploration_reserve(state, 5)
    assert state["exploration_reserve"]["status"] == "released"


def test_open_run_generated_hypotheses_without_work_release_the_reserve(tmp_path):
    runner, state = _runner(tmp_path, max_rounds=12)
    state["hypotheses"] = [_hypothesis("h1"), _hypothesis("h9", origin="round_generated")]

    for round_index in (4, 5):
        runner._update_exploration_reserve(state, round_index)
        assert state["exploration_reserve"]["status"] == "held"
    runner._update_exploration_reserve(state, 6)
    assert state["exploration_reserve"]["status"] == "released"


def test_run_generated_tasks_are_selected_first_while_the_reserve_holds(tmp_path):
    from core.discovery import _select_analysis_tasks

    hypotheses = [_hypothesis("h1"), _hypothesis("h9", origin="round_generated", priority="low")]
    tasks = [
        _analysis_task("h1-t", "h1", "q1", "m1"),
        _analysis_task("h9-t", "h9", "q9", "m9", priority="low"),
    ]

    plain = _select_analysis_tasks(tasks, hypotheses, 1)
    first = _select_analysis_tasks(tasks, hypotheses, 1, priority_hypothesis_ids={"h9"})

    assert [task["id"] for task in plain] == ["h1-t"]
    assert [task["id"] for task in first] == ["h9-t"]
