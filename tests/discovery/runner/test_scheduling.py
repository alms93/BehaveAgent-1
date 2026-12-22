"""Order, parallel work and completion of analyses."""

import json
from pathlib import Path

from ..builders import _analysis_task, _parallel_task, _ParallelRoles

# Scheduling
# Discovery scheduling tests.


def test_budget_reserve_blocks_optional_work_but_allows_closure_dependencies():
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    analysis_data = {"analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_react_analyses=4, parallel_analyses=3),
        role_client=object(),
        analysis_runner=lambda *args, **kwargs: {},
    )
    runner._active_state = {
        "hypotheses": [
            {
                "id": "h1",
                "priority": "high",
                "closure_status": "open",
                "verdict": "untested",
            },
            {
                "id": "h2",
                "priority": "medium",
                "closure_status": "open",
                "verdict": "untested",
            },
        ]
    }
    runner._analyses_used = 2

    assert runner._protected_decisive_reserve() == 2
    assert runner._claim_analysis_slot("supporting") is False
    assert runner._claim_analysis_slot("preparation") is True
    assert runner._claim_analysis_slot("decisive") is True
    assert runner._active_state["analysis_budget_usage"]["by_category"] == {
        "decisive": 1,
        "preparation": 1,
    }


def test_analysis_selection_covers_biological_processes_before_depth_and_prioritizes_science():
    from core.discovery import _select_analysis_tasks

    hypotheses = [
        {
            "id": "h1",
            "priority": "high",
            "scientific_importance": 5,
            "novelty": 1,
            "assay": "oft",
            "domain": "oft/locomotion",
            "biological_process": "arousal",
        },
        {
            "id": "h2",
            "priority": "high",
            "scientific_importance": 3,
            "novelty": 5,
            "assay": "oft",
            "domain": "oft/locomotion",
            "biological_process": "arousal",
        },
        {
            "id": "h3",
            "priority": "medium",
            "scientific_importance": 4,
            "novelty": 1,
            "assay": "not",
            "domain": "not/object",
            "biological_process": "recognition memory",
        },
    ]

    tasks = [
        _analysis_task("h1-t1", "h1", "q1", "m1"),
        _analysis_task("h2-t1", "h2", "q2", "m2"),
        _analysis_task("h3-t1", "h3", "q3", "m3", priority="medium"),
    ]
    selected = _select_analysis_tasks(tasks, hypotheses, 2)
    assert [item["id"] for item in selected] == ["h1-t1", "h3-t1"]

    selected = _select_analysis_tasks(tasks[:2], hypotheses[:2], 1)
    assert [item["id"] for item in selected] == ["h1-t1"]


def test_structured_director_direction_controls_next_analysis_priority():
    from core.discovery import _select_analysis_tasks

    hypotheses = [
        {
            "id": "h_primary",
            "priority": "high",
            "importance": 5,
            "assay": "oft",
            "domain": "oft/locomotion",
        },
        {
            "id": "h_followup",
            "priority": "medium",
            "importance": 3,
            "assay": "not",
            "domain": "not/object",
        },
    ]

    tasks = [
        _analysis_task("primary-t1", "h_primary", "primary", "method"),
        _analysis_task("followup-t1", "h_followup", "followup", "method", priority="medium"),
    ]
    selected = _select_analysis_tasks(
        tasks,
        hypotheses,
        1,
        next_directions=[
            {
                "hypothesis_id": "h_followup",
                "action": "confirm",
                "priority": "high",
                "reason": "This result would settle the current interpretation.",
            }
        ],
    )

    assert [item["id"] for item in selected] == ["followup-t1"]


def test_discovery_runner_prioritizes_scientific_importance_over_novelty(tmp_path, monkeypatch):
    from core import discovery as discovery_module
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    def offline_search(query):
        raise RuntimeError("offline in tests")

    monkeypatch.setattr(discovery_module, "_scholar_search", offline_search)

    class FakeRoleClient:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {
                            "id": "h_low",
                            "claim": "Canonical thigmotaxis is present.",
                            "novelty": 1,
                            "scientific_importance": 5,
                            "biological_process": "defensive space use",
                            "scientific_rationale": "Open-field wall use can reflect defensive exploration.",
                            "source_basis": ["assay_knowledge"],
                        },
                        {
                            "id": "h_high",
                            "claim": "Speed decorrelates from posture mid-session.",
                            "novelty": 5,
                            "scientific_importance": 3,
                            "biological_process": "behavioral state organization",
                            "scientific_rationale": "Landscape observation s1 motivates the contrast.",
                            "source_basis": ["data_observation"],
                            "data_motivation": "structure finding s1",
                        },
                    ]
                }
            if role == "analysis_planner":
                return {
                    "tasks": [
                        _analysis_task(
                            "h-low-t1",
                            "h_low",
                            "Is canonical thigmotaxis present?",
                            "Compare animal-level wall occupancy with uncertainty.",
                        )
                    ]
                }
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
            if role == "synthesis":
                return {"report": "# Discovery Report", "established_findings": []}
            raise AssertionError(f"unexpected role {role}")

    prompts = []

    def analysis_runner(prompt, analysis_data, callbacks=None):
        prompts.append(prompt)
        return {
            "summary": "done",
            "artifact_ids": [f"result-{len(prompts)}"],
        }

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=2),
        role_client=FakeRoleClient(),
        analysis_runner=analysis_runner,
    )

    result = runner.run()

    assert prompts[0].startswith("Landscape phase: construct_breadth")
    assert len(prompts[1:]) == 1
    assert "Is canonical thigmotaxis present?" in prompts[1]
    assert result["rounds"][0]["analyses"][0]["hypothesis_id"] == "h_low"
    merged = {item["id"]: item for item in result["hypotheses"]}
    assert merged["h_low"]["source_basis"] == ["assay_knowledge"]
    assert merged["h_high"]["source_basis"] == ["data_observation"]


class _PacingRoleClient:
    def __init__(self, hypothesis_count=8):
        self.hypothesis_count = hypothesis_count
        self.role_calls = []

    def invoke(self, role, payload):
        self.role_calls.append(role)
        if role == "operational_definitions":
            return {"definitions": []}
        if role == "hypothesis":
            return {
                "hypotheses": [
                    {
                        "id": f"h{index}",
                        "claim": f"claim {index}",
                        "priority": "high",
                        "biological_process": f"process {index}",
                        "assay": "assay",
                    }
                    for index in range(1, self.hypothesis_count + 1)
                ]
            }
        if role == "analysis_planner":
            existing = {item["id"] for item in payload.get("existing_tasks") or []}
            active_ids = {item["id"] for item in payload.get("hypotheses") or []}
            tasks = []
            for ordinal in range(1, self.hypothesis_count * 10 + 1):
                index = (ordinal - 1) % self.hypothesis_count + 1
                task_number = (ordinal - 1) // self.hypothesis_count + 1
                task_id = f"h{index}-t{task_number}"
                if task_id in existing or f"h{index}" not in active_ids:
                    continue
                tasks.append(
                    _analysis_task(
                        task_id,
                        f"h{index}",
                        f"question {index}",
                        f"method {index}",
                    )
                )
                if len(tasks) >= payload["max_new_tasks"]:
                    break
            return {"tasks": tasks}
        if role == "skeptic":
            return {"critiques": []}
        if role == "director":
            return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
        if role == "synthesis":
            return {"report": "# Discovery Report", "established_findings": []}
        return {}


def test_discovery_round_pacing_reserves_budget_for_final_round(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    def analysis_runner(prompt, analysis_data, callbacks=None):
        return {"summary": "done", "artifact_ids": ["paced-result"]}

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=3, max_react_analyses=6),
        role_client=_PacingRoleClient(),
        analysis_runner=analysis_runner,
    )

    result = runner.run()

    per_round = [len(entry["analyses"]) for entry in result["rounds"]]
    assert per_round == [3, 1, 2]
    assert max(per_round) == runner.config.parallel_analyses


def test_discovery_burst_pacing_funds_every_round(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    def analysis_runner(prompt, analysis_data, callbacks=None):
        return {"summary": "done", "artifact_ids": ["paced-result"]}

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=6, max_react_analyses=17, literature_checks=0),
        role_client=_PacingRoleClient(),
        analysis_runner=analysis_runner,
    )

    result = runner.run()

    per_round = [len(entry["analyses"]) for entry in result["rounds"]]
    assert per_round == [3, 3, 3, 3, 2, 3]
    assert all(count > 0 for count in per_round)


def test_discovery_skips_remaining_rounds_when_analysis_budget_is_exhausted(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    role_client = _PacingRoleClient()

    def analysis_runner(prompt, analysis_data, callbacks=None):
        return {"summary": "done", "artifact_ids": ["paced-result"]}

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=3, max_react_analyses=1),
        role_client=role_client,
        analysis_runner=analysis_runner,
    )

    result = runner.run()

    assert len(result["rounds"]) == 1
    assert result["analysis_budget_usage"]["downstream"]["remaining"] == 0
    assert result["final_report_path"]
    assert role_client.role_calls.count("hypothesis") == 1
    assert role_client.role_calls.count("synthesis") == 1


def test_analysis_scheduler_prioritizes_explanation_and_discrimination_before_feasibility():
    from core.discovery import _select_analysis_tasks

    hypotheses = [
        {
            "id": "biological",
            "claim": "Threat induces a distinct defensive state.",
            "assay": "threat",
            "domain": "threat/defense",
            "biological_process": "defensive action selection",
            "level": "primary",
            "priority": "high",
            "scientific_importance": 5,
            "explanatory_scope": 5,
            "discriminating_power": 5,
            "feasibility": 2,
        },
        {
            "id": "easy_metric",
            "claim": "Mean speed changes after threat.",
            "assay": "threat",
            "domain": "threat/defense",
            "biological_process": "defensive action selection",
            "level": "primary",
            "priority": "high",
            "scientific_importance": 2,
            "explanatory_scope": 1,
            "discriminating_power": 1,
            "feasibility": 5,
        },
    ]

    tasks = [
        _analysis_task(
            "biological-t1",
            "biological",
            "Does threat recruit a coordinated defensive state?",
            "Test one prespecified multimodal transition contrast.",
            computational_cost="high",
            estimated_minutes=20,
        ),
        _analysis_task(
            "metric-t1",
            "easy_metric",
            "Does mean speed change?",
            "Compare mean speed.",
            computational_cost="low",
            estimated_minutes=2,
        ),
    ]
    selected = _select_analysis_tasks(tasks, hypotheses, 1)
    assert selected[0]["id"] == "biological-t1"


def test_discovery_drops_registry_maintenance_and_prioritizes_decision_tasks():
    from core.discovery import _normalize_analysis_tasks, _select_analysis_tasks

    hypotheses = [
        {
            "id": "h1",
            "claim": "Knockout mice have higher path output.",
            "priority": "high",
            "level": "primary",
            "scientific_importance": 5,
            "discriminating_power": 5,
            "biological_process": "locomotion",
            "assay": "oft",
        }
    ]
    maintenance = _analysis_task(
        "h1-registry",
        "h1",
        "Reconcile every stale reference in the registry consumer census.",
        "Build another evidence-control overlay for registered consumers.",
        workstream="scientific",  # A weak planner must not bypass ownership.
        decision_role="decisive",
    )
    supporting = _analysis_task(
        "h1-context",
        "h1",
        "Describe the unadjusted group means.",
        "Summarize descriptive means.",
        task_type="descriptive",
        workstream="scientific",
        decision_role="supporting",
    )
    decisive = _analysis_task(
        "h1-decision",
        "h1",
        "Does the genotype contrast survive side adjustment?",
        "Fit the prespecified side-adjusted animal-level model.",
        workstream="scientific",
        decision_role="decisive",
    )

    normalized = _normalize_analysis_tasks([maintenance, supporting, decisive], hypotheses, max_tasks=3)

    assert [task["id"] for task in normalized] == ["h1-context", "h1-decision"]
    assert _select_analysis_tasks(normalized, hypotheses, 1)[0]["id"] == "h1-decision"


def test_drop_unschedulable_tasks_enforces_chain_horizon():
    from core.discovery import _drop_unschedulable_tasks

    existing = [_analysis_task("t0", "h1", "q0?", "m0.", status="complete")]
    a = _analysis_task("a", "h1", "qa?", "ma.", depends_on=["t0"])
    b = _analysis_task("b", "h1", "qb?", "mb.", depends_on=["a"])
    c = _analysis_task("c", "h1", "qc?", "mc.", depends_on=["b"])
    # remaining_rounds=1 -> horizon 2 links: a (1) and b (2) fit, c (3) does not.
    kept = _drop_unschedulable_tasks([a, b, c], existing, 1)
    assert [task["id"] for task in kept] == ["a", "b"]
    # Cycles can never be scheduled.
    d = _analysis_task("d", "h1", "qd?", "md.", depends_on=["e"])
    e = _analysis_task("e", "h1", "qe?", "me.", depends_on=["d"])
    assert _drop_unschedulable_tasks([d, e], existing, 5) == []
    missing = _analysis_task("missing", "h1", "qm?", "mm.", depends_on=["does-not-exist"])
    assert _drop_unschedulable_tasks([missing], existing, 5) == []


def test_select_analysis_tasks_final_round_partial_policy():
    from core.discovery import DISCOVERY_PARTIAL_REATTEMPT_MAX, _select_analysis_tasks

    hypotheses = [{"id": "h1", "verdict": "untested", "priority": "high", "domain": "oft/x"}]
    stuck = _analysis_task("t1", "h1", "q1?", "m1.", status="partial", attempts=1)
    dependent = _analysis_task("t2", "h1", "q2?", "m2.", depends_on=["t1"])
    exhausted = _analysis_task(
        "t3",
        "h1",
        "q3?",
        "m3.",
        status="partial",
        attempts=DISCOVERY_PARTIAL_REATTEMPT_MAX,
    )

    normal = _select_analysis_tasks([stuck, dependent, exhausted], hypotheses, 5)
    assert normal == []  # partials and partially-blocked dependents wait

    final = _select_analysis_tasks([stuck, dependent, exhausted], hypotheses, 5, include_partial=True)
    ids = [task["id"] for task in final]
    assert "t1" in ids and "t2" in ids and "t3" not in ids
    assert dependent["partial_prerequisites"] == ["t1"]


def test_scheduler_covers_untested_hypothesis_before_retry_depth():
    from core.discovery import _select_analysis_tasks

    hypotheses = [
        {
            "id": "tested",
            "verdict": "inconclusive",
            "priority": "high",
            "assay": "oft",
            "biological_process": "movement",
        },
        {
            "id": "untested",
            "verdict": "untested",
            "priority": "medium",
            "assay": "oft",
            "biological_process": "posture",
        },
    ]
    retry = _analysis_task(
        "tested-retry",
        "tested",
        "Repeat a robustness estimator?",
        "Run the bounded robustness estimator.",
        status="partial",
        attempts=1,
    )
    fresh = _analysis_task(
        "untested-primary",
        "untested",
        "Test the unexamined posture prediction?",
        "Run the primary animal-level estimator.",
    )

    selected = _select_analysis_tasks(
        [retry, fresh],
        hypotheses,
        1,
        include_partial=True,
        next_directions=[
            {
                "hypothesis_id": "tested",
                "priority": "high",
                "action": "Retry",
                "reason": "Requested previously",
            }
        ],
    )
    assert [task["id"] for task in selected] == ["untested-primary"]


def test_landscape_budget_does_not_consume_downstream_capacity():
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    runner = DiscoveryRunner(
        analysis_data={"analysis_context": {}},
        config=DiscoveryConfig(max_landscape_analyses=2, max_react_analyses=1),
        role_client=object(),
        analysis_runner=lambda *args, **kwargs: {},
    )
    runner._active_state = {"hypotheses": [], "analysis_tasks": []}

    assert runner._claim_analysis_slot("landscape") is True
    assert runner._claim_analysis_slot("landscape") is True
    assert runner._claim_analysis_slot("landscape") is False
    assert runner._landscape_analyses_used == 2
    assert runner._analyses_used == 0
    assert runner._claim_analysis_slot("decisive") is True
    assert runner._active_state["analysis_budget_usage"]["downstream"] == {
        "used": 1,
        "maximum": 1,
        "remaining": 0,
    }


def test_preparation_admission_reserves_its_paired_decisive_slot():
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    decisive = _analysis_task(
        "h5-primary",
        "h5",
        "Estimate the primary contrast.",
        "Use the frozen estimator.",
    )
    preparation = {
        **_analysis_task(
            "prep-h5",
            "h5",
            "Materialize inputs.",
            "Create the frozen table.",
            task_type="data_preparation",
            decision_role="prerequisite",
        ),
        "synthesized_for": "h5-primary",
    }
    decisive["depends_on"] = ["prep-h5"]
    runner = DiscoveryRunner(
        analysis_data={"analysis_context": {}},
        config=DiscoveryConfig(max_react_analyses=2),
        role_client=object(),
        analysis_runner=lambda *args, **kwargs: {},
    )
    runner._active_state = {
        "hypotheses": [
            {
                "id": "h5",
                "priority": "high",
                "closure_status": "open",
                "verdict": "untested",
            }
        ],
        "analysis_tasks": [preparation, decisive],
    }

    assert runner._claim_analysis_slot("preparation", task=preparation) is True
    assert runner._reserved_decisive_task_ids == {"h5-primary"}
    assert runner._claim_analysis_slot("supporting") is False
    assert runner._claim_analysis_slot("decisive", task=decisive) is True
    assert runner._reserved_decisive_task_ids == set()

    too_small = DiscoveryRunner(
        analysis_data={"analysis_context": {}},
        config=DiscoveryConfig(max_react_analyses=1),
        role_client=object(),
        analysis_runner=lambda *args, **kwargs: {},
    )
    too_small._active_state = runner._active_state
    assert too_small._claim_analysis_slot("preparation", task=preparation) is False


# Parallel analyses
# Discovery parallelism tests.


def _concurrency_probe(parallel_safe):
    import threading as threading_module
    import time as time_module

    lock = threading_module.Lock()
    stats = {"current": 0, "max": 0, "calls": 0}

    def runner(prompt, analysis_data, callbacks=None, **kwargs):
        with lock:
            stats["current"] += 1
            stats["calls"] += 1
            stats["max"] = max(stats["max"], stats["current"])
        time_module.sleep(0.12)
        with lock:
            stats["current"] -= 1
        return {
            "summary": "done",
            "status": "success",
            "artifact_ids": ["result"],
            "published_result_ids": [],
        }

    if parallel_safe:
        runner.parallel_safe = True
    return runner, stats


def test_discovery_parallel_analyses_run_concurrently(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    runner_fn, stats = _concurrency_probe(parallel_safe=True)
    tasks = [_parallel_task("h1-t1", "h1"), _parallel_task("h2-t1", "h2"), _parallel_task("h3-t1", "h3")]
    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=8, literature_checks=0, parallel_analyses=3),
        role_client=_ParallelRoles(tasks),
        analysis_runner=runner_fn,
    )

    result = runner.run()

    statuses = {t["id"]: t.get("status") for t in result.get("analysis_tasks", [])}
    assert statuses == {"h1-t1": "complete", "h2-t1": "complete", "h3-t1": "complete"}
    assert stats["max"] >= 2
    assert result["active_task_ids"] == []
    usage = json.loads((Path(result["run_dir"]) / "budget_usage.json").read_text(encoding="utf-8"))
    assert usage["analysis_calls_total"] == result["analysis_budget_usage"]["total"] == 4
    assert usage["analysis_calls_by_category"] == result["analysis_budget_usage"]["by_category"]


def test_discovery_parallel_requires_parallel_safe_runner(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    runner_fn, stats = _concurrency_probe(parallel_safe=False)
    tasks = [_parallel_task("h1-t1", "h1"), _parallel_task("h2-t1", "h2")]
    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=8, literature_checks=0, parallel_analyses=4),
        role_client=_ParallelRoles(tasks),
        analysis_runner=runner_fn,
    )

    result = runner.run()

    statuses = {t["id"]: t.get("status") for t in result.get("analysis_tasks", [])}
    assert statuses == {"h1-t1": "complete", "h2-t1": "complete"}
    assert stats["max"] == 1


def test_discovery_parallel_respects_analysis_budget(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    runner_fn, stats = _concurrency_probe(parallel_safe=True)
    tasks = [_parallel_task(f"h{i}-t1", f"h{i}") for i in (1, 2, 3)]
    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=2, literature_checks=0, parallel_analyses=3),
        role_client=_ParallelRoles(tasks),
        analysis_runner=runner_fn,
    )

    result = runner.run()

    statuses = [t.get("status") for t in result.get("analysis_tasks", [])]
    assert statuses == ["complete", "complete"]
    assert stats["calls"] == 3  # one landscape plus two downstream analyses


def test_interrupted_parallel_run_terminalizes_every_running_task(tmp_path):
    from core.discovery import (
        DISCOVERY_STATUS_CANCELLED,
        DiscoveryConfig,
        DiscoveryRunner,
    )

    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(parallel_analyses=3),
        analysis_runner=lambda *_args, **_kwargs: {},
    )
    state = {
        "run_dir": str(tmp_path),
        "analysis_tasks": [
            {"id": "h1-t1", "status": "running", "attempts": 1},
            {"id": "h2-t1", "status": "running", "attempts": 1},
            {"id": "h3-t1", "status": "complete", "attempts": 1},
        ],
        "active_task_id": "h2-t1",
        "active_task_ids": ["h1-t1", "h2-t1"],
        "in_progress_round": {"round": 2, "analyses": []},
    }

    runner._finalize_interrupted_run(state, DISCOVERY_STATUS_CANCELLED)

    assert [task["status"] for task in state["analysis_tasks"]] == [
        "partial",
        "partial",
        "complete",
    ]
    assert state["active_task_id"] == ""
    assert state["active_task_ids"] == []


# Completion
# Discovery completion tests.


def _completion_fake_roles(planner_tasks):
    class FakeRoleClient:
        def __init__(self):
            self.roles = []

        def invoke(self, role, payload):
            self.roles.append(role)
            if role == "operational_definitions":
                return {"definitions": [{"term": "movement", "definition": "d", "status": "provisional"}]}
            if role == "hypothesis":
                return {"hypotheses": [{"id": "h1", "claim": "c1", "priority": "high"}]}
            if role == "analysis_planner":
                return {"tasks": list(planner_tasks)}
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {
                    "direction_graph": {"nodes": [], "edges": []},
                    "next_directions": [],
                    "evidence_updates": [
                        {
                            "hypothesis_id": "h1",
                            "direction": "supports",
                            "note": "The recovered decisive task resolved the claim.",
                            "confidence": "medium",
                            "verdict": "supported",
                            "evidence_tier": "exploratory_same_data",
                        }
                    ],
                    "closure_updates": [
                        {
                            "hypothesis_id": "h1",
                            "closure_status": "closed_evidence",
                            "reason": "The prespecified task resolved the claim.",
                            "followup_kind": "none",
                        }
                    ],
                }
            if role == "theorist":
                return {"models": []}
            if role == "synthesis":
                return {"report": "# Discovery Report\n\nDone."}
            raise AssertionError(f"unexpected role {role}")

    return FakeRoleClient()


def test_chain_continuation_completes_dependent_in_same_round(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    client = _completion_fake_roles(
        [
            _analysis_task("h1-t1", "h1", "q1?", "prepare table."),
            _analysis_task("h1-t2", "h1", "q2?", "run inference.", depends_on=["h1-t1"]),
        ]
    )
    executed = []

    def fake_analysis_runner(prompt, analysis_data, callbacks=None):
        executed.append(prompt.splitlines()[0][:60])
        return {"summary": "analysis complete", "artifacts": ["plots/a.png"]}

    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            goal="Chain continuation",
            max_rounds=1,
            max_react_analyses=4,
        ),
        role_client=client,
        analysis_runner=fake_analysis_runner,
    )
    result = runner.run()

    statuses = {task["id"]: task["status"] for task in result["analysis_tasks"]}
    assert statuses == {"h1-t1": "complete", "h1-t2": "complete"}
    assert len(result["rounds"][0]["analyses"]) == 2


def test_completion_round_recovers_partial_critical_task(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    client = _completion_fake_roles([_analysis_task("h1-t1", "h1", "q1?", "measure.")])
    calls = {"n": 0}

    def fake_analysis_runner(prompt, analysis_data, callbacks=None):
        if prompt.startswith("Landscape phase:"):
            return {"summary": "landscape done", "artifacts": ["plots/l.png"]}
        calls["n"] += 1
        if calls["n"] == 1:
            return {"summary": "primary spec not estimable as written", "status": "partial"}
        return {"summary": "finished the remainder", "artifacts": ["plots/a.png"]}

    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            goal="Completion round",
            max_rounds=1,
            max_react_analyses=6,
        ),
        role_client=client,
        analysis_runner=fake_analysis_runner,
    )
    result = runner.run()

    assert calls["n"] == 2
    assert any(entry.get("kind") == "completion" for entry in result["rounds"])
    statuses = {task["id"]: task["status"] for task in result["analysis_tasks"]}
    assert statuses["h1-t1"] == "complete"
    assert result["completion"]["status"] == "complete"
    assert not result["completion"]["critical_incomplete_task_ids"]


def test_completion_round_sees_completed_prerequisite_in_full_ledger(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    config = DiscoveryConfig(max_rounds=1, max_react_analyses=3)
    state = start_discovery_run(analysis_data, config)
    state["hypotheses"] = [{"id": "h1", "claim": "c1", "priority": "high", "verdict": "untested"}]
    state["analysis_tasks"] = [
        _analysis_task("h1-prepare", "h1", "prepare?", "prepare.", status="complete"),
        _analysis_task(
            "h1-infer",
            "h1",
            "infer?",
            "infer.",
            depends_on=["h1-prepare"],
        ),
    ]
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=config,
        role_client=_completion_fake_roles([]),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "done",
            "artifact_ids": ["h1-infer-result"],
        },
    )

    record = runner._run_completion_round(state)

    assert record is not None
    assert record["status"] == "complete"
    statuses = {task["id"]: task["status"] for task in state["analysis_tasks"]}
    assert statuses == {"h1-prepare": "complete", "h1-infer": "complete"}


def test_completion_round_is_capped_to_parallel_analysis_width(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    config = DiscoveryConfig(
        max_rounds=1,
        max_react_analyses=10,
        parallel_analyses=2,
    )
    state = start_discovery_run(analysis_data, config)
    state["hypotheses"] = [
        {
            "id": f"h{index}",
            "claim": f"claim {index}",
            "priority": "high",
            "verdict": "untested",
            "biological_process": f"process {index}",
        }
        for index in range(5)
    ]
    state["analysis_tasks"] = [
        _analysis_task(
            f"h{index}-decision",
            f"h{index}",
            f"question {index}?",
            "one decisive analysis.",
            decision_role="decisive",
        )
        for index in range(5)
    ]
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=config,
        role_client=_completion_fake_roles([]),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "done",
            "artifact_ids": ["decision-result"],
        },
    )

    record = runner._run_completion_round(state)

    assert record is not None
    assert len(record["analyses"]) == 2
    statuses = [task["status"] for task in state["analysis_tasks"]]
    assert statuses.count("complete") == 2
    assert statuses.count("pending") == 3


def test_completion_distinguishes_empty_frontier_from_design_limited_completion():
    from core.discovery import _discovery_completion

    base = {
        "landscape_findings": {"status": "complete"},
        "analysis_tasks": [],
        "hypotheses": [],
        "design_triage": [],
    }
    empty = _discovery_completion(base, deadline_reached=False, analysis_budget_exhausted=False)
    assert empty["status"] == "partial"
    assert empty["outcome"] == "partial"
    assert "no scientific hypothesis frontier was produced" in empty["reasons"]

    design_limited = _discovery_completion(
        {
            **base,
            "hypotheses": [{"id": "h1", "claim": "untestable here"}],
            "design_triage": [{"hypothesis_id": "h1", "reason": "required intervention is absent"}],
        },
        deadline_reached=False,
        analysis_budget_exhausted=False,
    )
    assert design_limited["status"] == "complete"
    assert design_limited["outcome"] == "complete_with_limitations"
    assert design_limited["has_limitations"] is True


def test_discovery_defers_task_with_missing_frozen_protocol():
    from core.discovery import (
        _critical_incomplete_task_ids,
        _defer_unexecutable_analysis_tasks,
    )

    inference = _analysis_task(
        "infer-state-v2",
        "h1",
        "Does genotype alter the state?",
        "Fit the prespecified animal-level contrast.",
        workstream="scientific",
        decision_role="decisive",
        definition_terms=["behavior state"],
    )
    state = {
        "analysis_tasks": [inference],
        "definitions": [],
        "design_triage": [],
    }

    changed = _defer_unexecutable_analysis_tasks(state, round_index=4)

    assert [task["id"] for task in changed] == ["infer-state-v2"]
    assert inference["deferred_reason"] == "definition_missing"
    assert inference["status"] == "deferred"
    assert _critical_incomplete_task_ids(state["analysis_tasks"]) == []


def test_discovery_defers_superseded_task_revision_without_deleting_it():
    from core.discovery import _defer_unexecutable_analysis_tasks

    old = _analysis_task(
        "infer-genotype-score",
        "h1",
        "Does genotype shift the score?",
        "Fit the original contrast.",
        workstream="scientific",
        decision_role="decisive",
    )
    replacement = _analysis_task(
        "infer-genotype-score_v2",
        "h1",
        "Does genotype shift the score?",
        "Fit the corrected contrast.",
        workstream="scientific",
        decision_role="decisive",
        status="complete",
    )
    state = {
        "analysis_tasks": [old, replacement],
        "definitions": [],
        "design_triage": [],
    }

    changed = _defer_unexecutable_analysis_tasks(state, round_index=5)

    assert changed == [old]
    assert old["status"] == "deferred"
    assert old["deferred_reason"] == "superseded"
    assert old["superseded_by"] == "infer-genotype-score_v2"
    assert replacement["status"] == "complete"


def test_formally_deferred_decision_is_blocked_not_incomplete_completion():
    from core.discovery import _discovery_completion

    state = {
        "landscape_findings": {"status": "complete"},
        "hypotheses": [
            {
                "id": "h1",
                "claim": "A construct may organize behavior.",
                "priority": "high",
                "level": "primary",
                "verdict": "untested",
            }
        ],
        "analysis_tasks": [
            _analysis_task(
                "h1-decision",
                "h1",
                "Does the construct differ?",
                "Fit the registered model.",
                workstream="scientific",
                decision_role="decisive",
                status="deferred",
                deferred_reason="definition_missing",
            )
        ],
        "design_triage": [],
    }

    completion = _discovery_completion(state, deadline_reached=False, analysis_budget_exhausted=False)

    assert completion["status"] == "complete"
    assert completion["outcome"] == "complete_with_limitations"
    assert completion["critical_incomplete_task_ids"] == []
    assert completion["hypothesis_decision_coverage"]["blocked"] == ["h1"]


def test_completion_requires_decisive_coverage_not_just_finished_supporting_work():
    from core.discovery import _discovery_completion

    hypothesis = {
        "id": "h1",
        "claim": "Knockout mice have greater path output.",
        "priority": "high",
        "level": "primary",
        "verdict": "untested",
    }
    supporting = _analysis_task(
        "h1-context",
        "h1",
        "What are the group means?",
        "Describe group means.",
        task_type="descriptive",
        workstream="scientific",
        decision_role="supporting",
        status="complete",
    )
    state = {
        "landscape_findings": {"status": "complete"},
        "hypotheses": [hypothesis],
        "analysis_tasks": [supporting],
        "design_triage": [],
    }

    incomplete = _discovery_completion(state, deadline_reached=False, analysis_budget_exhausted=False)
    assert incomplete["status"] == "partial"
    assert incomplete["missing_decision_hypothesis_ids"] == ["h1"]

    state["analysis_tasks"].append(
        _analysis_task(
            "h1-decision",
            "h1",
            "Does the adjusted contrast persist?",
            "Fit the prespecified adjusted model.",
            workstream="scientific",
            decision_role="decisive",
            status="complete",
        )
    )
    tested = _discovery_completion(state, deadline_reached=False, analysis_budget_exhausted=False)
    assert tested["status"] == "partial"
    assert tested["hypothesis_decision_coverage"]["tested_inconclusive"] == ["h1"]

    hypothesis["verdict"] = "supported"
    hypothesis["closure_status"] = "closed_evidence"
    closed = _discovery_completion(state, deadline_reached=False, analysis_budget_exhausted=False)
    assert closed["status"] == "complete"
    assert closed["hypothesis_decision_coverage"]["resolved"] == ["h1"]


def test_completion_round_plans_and_executes_missing_decision_task(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    class CompletionPlanner:
        def invoke(self, role, payload):
            if role == "analysis_planner":
                assert payload["completion_round"] is True
                assert payload["missing_decision_hypothesis_ids"] == ["h1"]
                return {
                    "tasks": [
                        _analysis_task(
                            "h1-decision",
                            "h1",
                            "Does the adjusted effect persist?",
                            "Fit the prespecified adjusted animal-level model.",
                            workstream="scientific",
                            decision_role="decisive",
                        )
                    ],
                    "triage": [],
                }
            if role == "skeptic":
                return {"critiques": [], "standing_constraints": []}
            if role == "director":
                return {
                    "direction_graph": {"nodes": [], "edges": []},
                    "next_directions": [],
                    "evidence_updates": [],
                    "coverage_updates": [],
                }
            raise AssertionError(f"unexpected role {role}")

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    config = DiscoveryConfig(max_rounds=1, max_react_analyses=3)
    state = start_discovery_run(analysis_data, config)
    state["landscape_findings"] = {"status": "complete"}
    state["hypotheses"] = [
        {
            "id": "h1",
            "claim": "claim",
            "priority": "high",
            "level": "primary",
            "verdict": "untested",
        }
    ]
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=config,
        role_client=CompletionPlanner(),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "adjusted analysis finished",
            "artifact_ids": ["h1-decision-result"],
        },
    )

    record = runner._run_completion_round(state)

    assert record is not None
    assert record["kind"] == "completion"
    assert state["analysis_tasks"][0]["id"] == "h1-decision"
    assert state["analysis_tasks"][0]["status"] == "complete"


def test_discovery_stops_after_two_no_progress_rounds_once_decisions_are_covered(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    class Roles:
        def invoke(self, role, payload):
            if role == "scope_mapper":
                return {"assays": [], "cross_assay_questions": [], "literature_queries": []}
            if role == "landscape_curator":
                return {"landscape_summary": "baseline", "observations": [], "coverage_updates": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {
                            "id": "h1",
                            "claim": "claim",
                            "priority": "high",
                            "level": "primary",
                        }
                    ]
                }
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "analysis_planner":
                return {
                    "tasks": [
                        _analysis_task(
                            "h1-decision",
                            "h1",
                            "Does the effect persist?",
                            "Run the decisive model.",
                            workstream="scientific",
                            decision_role="decisive",
                        )
                    ],
                    "triage": [],
                }
            if role == "skeptic":
                return {"critiques": [], "standing_constraints": []}
            if role == "director":
                return {
                    "direction_graph": {"nodes": [], "edges": []},
                    "next_directions": [],
                    "evidence_updates": [],
                    "coverage_updates": [],
                }
            if role == "synthesis":
                return {"report": "# Report", "established_findings": []}
            if role == "theorist":
                return {"models": []}
            return {}

    result = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            max_rounds=5,
            max_react_analyses=8,
            literature_checks=0,
        ),
        role_client=Roles(),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "done",
            "artifact_ids": ["durable-result"],
        },
    ).run()

    scientific_rounds = [entry for entry in result["rounds"] if not entry.get("kind")]
    assert len(scientific_rounds) == 3
    assert [bool(entry.get("no_schedulable_work")) for entry in scientific_rounds] == [
        False,
        True,
        True,
    ]
    assert result["consecutive_no_schedulable_rounds"] == 2
    assert result["stop_reason"].startswith("No executable scientific task remained")
    assert result["stop_reason"].endswith("in 2 consecutive rounds.")
