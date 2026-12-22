"""Results kept, judged and recovered."""

import json
import threading
from pathlib import Path

import pytest

from core.discovery_result import format_result_block, parse_result_block, worker_result_fields

from .builders import _contract, _runner_with_state, _task

# Adjudication
# Discovery preflight, evidence retention, adjudication and recovery.


def _register_table(tmp_path, analysis_data, artifact_id, qa_status, qa_impact=None):
    from core.derived_artifact_registry import register_derived_artifact

    table = tmp_path / f"{artifact_id}.csv"
    table.write_text("mouse,E\nMouse1,0.3\n", encoding="utf-8")
    kwargs = {"qa_impact": qa_impact} if qa_impact else {}
    return register_derived_artifact(
        analysis_data,
        artifact_id,
        artifact_type="hypothesis_primary_result_table",
        paths={"table": str(table)},
        columns=["mouse", "E"],
        parameters={"definition_hash": "e3e7115671e7ba48"},
        status="complete",
        qa_status=qa_status,
        **kwargs,
    )


def test_free_text_qa_words_map_to_one_vocabulary():
    from core.derived_artifact_registry import normalize_qa_status

    assert normalize_qa_status("passed") == "PASS"
    assert normalize_qa_status("PASS: figure readable") == "PASS"
    assert normalize_qa_status("partial") == "PARTIAL"
    assert normalize_qa_status("measurement_blocked") == "FAIL"
    assert normalize_qa_status("science_critical") == "FAIL"
    assert normalize_qa_status("unknown") == "UNCERTAIN"
    assert normalize_qa_status("") == ""
    assert normalize_qa_status("something_new") == "SOMETHING_NEW"


def test_passed_qa_word_satisfies_a_contract_that_requires_qa(tmp_path):
    from core.discovery_contracts import (
        artifact_contract_mismatch_reasons,
        resolve_artifact_contract,
    )

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    _register_table(tmp_path, analysis_data, "h9_result_v2", "passed")
    contract = {
        "artifact_id": "h9_result_v2",
        "artifact_type": "hypothesis_primary_result_table",
        "definition_hash": "e3e7115671e7ba48",
        "required_columns": ["mouse", "E"],
        "require_qa": True,
    }
    record = resolve_artifact_contract(analysis_data, contract)
    assert record is not None and record["id"] == "h9_result_v2"
    assert artifact_contract_mismatch_reasons(analysis_data, contract) == [
        "the contract is satisfied by this record"
    ]


def test_failure_words_are_never_reusable_and_the_reason_names_the_field(tmp_path):
    from core.derived_artifact_registry import (
        derived_artifact_is_reusable,
        derived_artifact_reuse_problems,
    )

    assert not derived_artifact_is_reusable({"status": "accepted", "qa_status": "failed"})
    problems = derived_artifact_reuse_problems(
        {"status": "complete", "qa_status": "looks fine"}, require_qa=True
    )
    assert len(problems) == 1 and "qa_status 'looks fine'" in problems[0] and "PASS" in problems[0]
    partial = derived_artifact_reuse_problems(
        {"status": "complete", "qa_status": "partial", "qa_impact": "unknown"}, require_qa=True
    )
    assert partial and "cosmetic" in partial[0]


def test_task_allowance_counts_parallel_workers():
    from core.discovery import DiscoveryConfig, _analysis_timeout_seconds

    serial = DiscoveryConfig(goal="g", max_minutes=840, max_react_analyses=72, parallel_analyses=1)
    parallel = DiscoveryConfig(goal="g", max_minutes=840, max_react_analyses=72, parallel_analyses=5)
    assert _analysis_timeout_seconds(serial) == 1400
    assert _analysis_timeout_seconds(parallel) == 3600


def test_python_results_carry_a_wrap_up_notice_near_the_deadline():
    import time

    from core.repl import CustomPythonREPL

    repl = CustomPythonREPL()
    data = {"_discovery_task_runtime": {"timeout_s": 1000, "deadline_monotonic": time.monotonic() + 150}}
    repl._analysis_data = lambda: data
    assert "Discovery time notice" in repl._discovery_time_notice()
    data["_discovery_task_runtime"]["deadline_monotonic"] = time.monotonic() + 600
    assert repl._discovery_time_notice() == ""
    data.pop("_discovery_task_runtime")
    assert repl._discovery_time_notice() == ""


def _h9_state(task_status, result):
    return {
        "hypotheses": [{"id": "H9", "statement": "residual organisation"}],
        "definitions": [],
        "design_triage": [
            {
                "hypothesis_id": "H9",
                "reason": "Every eligible unit was analysed.",
                "blocker_type": "design",
                "round": 5,
            }
        ],
        "analysis_tasks": [
            {
                "id": "h9_primary_v2",
                "hypothesis_ids": ["H9"],
                "decision_role": "decisive",
                "task_type": "analysis",
                "status": task_status,
                "result": result,
            }
        ],
    }


def test_triage_does_not_defer_a_finished_analysis_with_unregistered_output():
    from core.discovery import _defer_unexecutable_analysis_tasks

    state = _h9_state(
        "partial",
        {
            "status": "partial",
            "summary": "Mean excess 0.312, 95% CI 0.257 to 0.367.",
            "published_result_ids": ["h9_primary"],
            "completion_contract_issues": ["1 declared output contract(s) were not satisfied"],
        },
    )
    assert _defer_unexecutable_analysis_tasks(state, round_index=5) == []
    assert state["analysis_tasks"][0]["status"] == "partial"


def test_deferral_keeps_the_earlier_result_readable():
    from core.discovery import _defer_unexecutable_analysis_tasks

    state = _h9_state(
        "partial",
        {
            "status": "partial",
            "summary": "Worker stopped before estimation; inputs saved.",
            "artifact_ids": ["h9_inputs"],
            "published_result_ids": [],
        },
    )
    changed = _defer_unexecutable_analysis_tasks(state, round_index=5)
    task = changed[0]
    assert task["status"] == "deferred"
    assert task["result_before_deferral"]["summary"].startswith("Worker stopped")
    assert "Result before deferral: Worker stopped" in task["result"]["summary"]
    assert task["result"]["artifact_ids"] == ["h9_inputs"]


def test_design_triage_holds_closure_while_a_decisive_result_is_unread():
    from core.discovery import _apply_design_triage_closure

    state = _h9_state(
        "partial",
        {
            "status": "partial",
            "published_result_ids": ["h9_primary"],
            "completion_contract_issues": ["registration"],
        },
    )
    _apply_design_triage_closure(
        state["hypotheses"], state["design_triage"], 5, tasks=state["analysis_tasks"]
    )
    hypothesis = state["hypotheses"][0]
    assert hypothesis.get("closure_status") in (None, "", "open")
    assert hypothesis["closure_held_for_result"] == "h9_primary_v2"


def test_reconciled_results_reach_the_director_once():
    from core.discovery import _reconciled_decisive_analyses

    state = _h9_state(
        "complete",
        {
            "status": "complete",
            "evidence_disposition": "eligible",
            "contract_reconciled": True,
            "summary": "Mean excess 0.312.",
        },
    )
    first = _reconciled_decisive_analyses(state, 6, [])
    assert [item["task_id"] for item in first] == ["h9_primary_v2"]
    assert first[0]["contract_reconciled"] is True
    assert _reconciled_decisive_analyses(state, 7, []) == []


def test_a_definition_that_later_passes_reopens_its_hypothesis_once():
    from core.discovery import _reopen_hypotheses_with_passing_definitions

    state = {
        "hypotheses": [
            {"id": "H2", "closure_status": "closed_design", "closure_reason": "radial preflight failed"},
            {"id": "H3", "closure_status": "closed_design", "closure_reason": "sync"},
            {"id": "H1", "closure_status": "closed_design", "closure_reason": "validity inconclusive"},
        ],
        "design_triage": [
            {"hypothesis_id": "H2", "blocker_type": "missing_data", "round": 1},
            {"hypothesis_id": "H3", "blocker_type": "construct", "round": 3},
            {"hypothesis_id": "H1", "blocker_type": "construct", "round": 2, "source_task_id": "h1_validity"},
        ],
        "definition_preflights": [
            {"term": "radial_v1", "status": "failed", "round": 1, "hypothesis_ids": ["H2", "H3"]},
            {"term": "radial_v3", "status": "passed", "round": 3, "hypothesis_ids": ["H2", "H3"]},
            {"term": "theta_v3", "status": "failed", "round": 3, "hypothesis_ids": ["H3"]},
            {"term": "alignment_v1", "status": "passed", "round": 1, "hypothesis_ids": ["H1"]},
        ],
    }
    assert _reopen_hypotheses_with_passing_definitions(state, 4) == ["h2"]
    by_id = {item["id"]: item for item in state["hypotheses"]}
    assert by_id["H2"]["closure_status"] == "open" and by_id["H2"]["reopened_round"] == 4
    assert by_id["H3"]["closure_status"] == "closed_design"
    assert by_id["H1"]["closure_status"] == "closed_design"
    assert [item["hypothesis_id"] for item in state["design_triage"]] == ["H3", "H1"]
    by_id["H2"]["closure_status"] = "closed_design"
    state["design_triage"].append({"hypothesis_id": "H2", "blocker_type": "construct", "round": 5})
    assert _reopen_hypotheses_with_passing_definitions(state, 6) == []


def _runner_stub(**values):
    from types import SimpleNamespace

    defaults = {"_max_rounds": 12, "_analyses_used": 33, "_max_react_analyses": 72, "_deadline": None}
    defaults.update(values)
    return SimpleNamespace(**defaults)


def test_a_stop_waits_once_for_the_exploration_checkpoint():
    from core.discovery import DiscoveryRunner

    state = {
        "exploration_reserve": {"status": "held", "size": 14, "checkpoint_round": 0},
        "consecutive_no_progress_rounds": 2,
        "hypotheses": [{"id": "H3", "verdict": "untested", "closure_status": "closed_design"}],
    }
    runner = _runner_stub()
    assert DiscoveryRunner._exploration_before_stop(runner, state, 6) is True
    assert state["consecutive_no_progress_rounds"] == 0
    assert state["exploration_reserve"]["force_checkpoint"] is True
    assert DiscoveryRunner._exploration_checkpoint_due(runner, state, 7) is True
    assert DiscoveryRunner._exploration_before_stop(runner, state, 7) is False
    spent = {"exploration_reserve": {"status": "held", "checkpoint_round": 0}}
    assert DiscoveryRunner._exploration_before_stop(_runner_stub(_analyses_used=72), spent, 6) is False


def test_blocked_hypotheses_become_reformulation_candidates():
    from core.discovery import _exploration_branch_candidates

    state = {
        "hypotheses": [
            {
                "id": "H3",
                "claim": "mPFC theta follows robot approach",
                "verdict": "untested",
                "closure_status": "closed_design",
                "closure_reason": "independent sync validation missing",
            },
            {"id": "H9", "claim": "residual organisation", "verdict": "partially_supported"},
        ],
        "rounds": [],
        "model_board": [],
        "branch_requests": [],
    }
    candidates = _exploration_branch_candidates(state)
    blocked = [item for item in candidates if item["source_hypothesis_id"] == "H3"]
    assert blocked and blocked[0]["action"] == "child"
    assert "sync validation missing" in blocked[0]["reason"]
    assert all(item["origin"] == "exploration_checkpoint" for item in candidates)


def test_failed_preflight_blockers_reach_the_definition_compiler_in_full():
    from core.discovery import _failed_applicability_blockers

    long_reason = "Independent synchronization within 0.1 s is unvalidated. " * 30
    state = {
        "definition_preflights": [
            {
                "term": "theta_v1",
                "status": "failed",
                "round": 1,
                "hypothesis_ids": ["H3"],
                "result": {"summary": long_reason},
            },
            {
                "term": "radial_v3",
                "status": "passed",
                "round": 3,
                "hypothesis_ids": ["H2"],
                "result": {"summary": "ok"},
            },
        ]
    }
    blockers = _failed_applicability_blockers(state)
    assert [item["term"] for item in blockers] == ["theta_v1"]
    assert len(blockers[0]["blocker"]) == 1200


_H9_REPLY = (
    "**Positive residual excess.** "
    + "Long explanation. " * 200
    + "\n\nDISCOVERY_RESULT:\n"
    + json.dumps(
        {
            "analysis_status": "complete",
            "scientific_outcome": "positive_residual_excess",
            "evidence_disposition": "eligible",
            "applicability_status": "passed",
            "qa_impact": "pass",
            "qa_scope": "multiple",
            "blocker_kind": "none",
            "primary_result": {
                "estimand": "equal-mouse mean residual excess",
                "estimate": 0.312,
                "interval_low": 0.257,
                "interval_high": 0.367,
                "interval_level": 0.95,
                "p_value": 2.99e-06,
                "n_units": 8,
                "unit_of_analysis": "mouse",
                "units": "Fisher-z RMS",
                "test": "one-sample t",
                "extra": "dropped",
            },
        }
    )
)


def test_primary_numbers_survive_summary_shortening():
    from core.discovery import _compact_analysis_result
    from core.discovery_result import parse_primary_result

    primary = parse_primary_result(_H9_REPLY)
    assert primary["estimate"] == 0.312 and primary["n_units"] == 8 and primary["p_value"] == 2.99e-06
    assert "extra" not in primary
    compact = _compact_analysis_result({"status": "complete", "summary": _H9_REPLY}, summary_chars=300)
    assert len(compact["summary"]) == 300
    assert compact["primary_result"]["interval_high"] == 0.367
    assert parse_primary_result("no block here") == {}


def test_report_writer_sees_a_deferred_decisive_result_with_its_numbers():
    from core.discovery import _compact_analysis_result, _decisive_result_digest

    state = {
        "analysis_tasks": [
            {
                "id": "h9_primary_v2",
                "hypothesis_ids": ["H9"],
                "decision_role": "decisive",
                "status": "deferred",
                "deferred_reason": "hypothesis_triaged",
                "result": {
                    "status": "deferred",
                    "summary": "Formal design triage made this analysis non-executable.",
                },
                "result_before_deferral": _compact_analysis_result(
                    {"status": "partial", "summary": _H9_REPLY}
                ),
            }
        ]
    }
    digest = _decisive_result_digest(state)
    assert digest[0]["task_id"] == "h9_primary_v2"
    assert digest[0]["primary_result"]["estimate"] == 0.312
    assert digest[0]["deferred_reason"] == "hypothesis_triaged"


def test_workers_receive_the_declared_design_facts_with_their_rule(tmp_path):
    from core.discovery import _declared_design_preamble
    from core.experiment_design import update_experiment_design

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    assert _declared_design_preamble(analysis_data) == ""
    update_experiment_design(
        analysis_data,
        {"lfp": {"alignment": "LFP sample 0 is video frame 0", "sampling_rate_hz": 1024}},
        replace=True,
        source="test protocol",
    )
    preamble = _declared_design_preamble(analysis_data)
    assert preamble.startswith("Declared design facts")
    assert "LFP sample 0 is video frame 0" in preamble
    assert "Never require independent verification of a declared fact" in preamble


def test_role_prompts_carry_the_declared_fact_and_gate_rules():
    from core.discovery import _role_system_prompt

    for role in (
        "landscape_planner",
        "hypothesis",
        "operational_definitions",
        "analysis_planner",
        "director",
        "synthesis",
    ):
        assert "Declared design facts are the facts the researcher states" in _role_system_prompt(role)
    definitions = _role_system_prompt("operational_definitions")
    assert "decidable with data available in this run" in definitions
    assert "fit inside the stage durations" in definitions
    assert "failed_applicability_blockers" in definitions
    assert (
        "takes synchronization, timing, and geometry that the design declares as given"
        in _role_system_prompt("landscape_planner")
    )


def test_preflight_manifest_lists_paths_and_columns_of_cited_artifacts(tmp_path):
    from core.discovery import _source_artifact_manifest

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    _register_table(tmp_path, analysis_data, "speed_windows_v1", "PASS")
    manifest = _source_artifact_manifest(analysis_data, ["speed_windows_v1", {"artifact_id": "missing_v1"}])
    assert manifest[0]["artifact_id"] == "speed_windows_v1"
    assert manifest[0]["columns"] == ["mouse", "E"] and manifest[0]["paths"]
    assert manifest[1] == {"artifact_id": "missing_v1", "registered": False}


def _planner_task(task_id, minutes):
    return {
        "id": task_id,
        "hypothesis_ids": ["H13"],
        "question": "Does separation modify the closing association?",
        "task_type": "inferential",
        "prediction": "Stronger at short separation.",
        "method": "Equal-mouse interaction.",
        "inputs": ["features"],
        "deliverables": ["result table"],
        "success_criteria": ["interval reported"],
        "estimated_minutes": minutes,
        "computational_cost": "medium",
        "priority": "high",
        "decision_role": "decisive",
        "depends_on": [],
        "input_contracts": [],
        "output_contracts": [],
        "decision_contract": None,
        "decision_component_ids": [],
    }


def test_long_time_estimates_are_clamped_and_schema_drops_are_reported():
    from core.discovery import (
        DISCOVERY_TASK_MAX_MINUTES,
        _AnalysisPlanOutput,
        _take_dropped_planner_tasks,
    )

    _take_dropped_planner_tasks()
    broken = _planner_task("h13_broken_v1", 20)
    broken["hypothesis_ids"] = []
    plan = _AnalysisPlanOutput.model_validate(
        {"tasks": [_planner_task("h13_interaction_v1", 45), broken], "triage": []}
    )
    assert [task.id for task in plan.tasks] == ["h13_interaction_v1"]
    assert plan.tasks[0].estimated_minutes == 45 <= DISCOVERY_TASK_MAX_MINUTES
    dropped = _take_dropped_planner_tasks()
    assert [item["task_id"] for item in dropped] == ["h13_broken_v1"]
    assert dropped[0]["reason"] == "schema_invalid" and "hypothesis" in dropped[0]["detail"]
    assert _take_dropped_planner_tasks() == []


def test_unexplained_results_are_attributed_to_the_hypothesis_they_describe():
    from core.discovery import _exploration_branch_candidates

    state = {
        "hypotheses": [
            {
                "id": "H1",
                "claim": "Robot-centre approach is followed by increased withdrawal.",
                "verdict": "inconclusive",
                "evidence": [{"note": "Adjusted closing coefficient for following outward velocity 0.130."}],
            },
            {
                "id": "H5",
                "claim": "Movement-associated field-power suppression is stronger in mPFC than in BLA.",
                "verdict": "inconclusive",
                "evidence": [{"note": "Paired mPFC-minus-BLA standardized slope difference -0.19."}],
            },
        ],
        "rounds": [
            {
                "round": 1,
                "evidence_updates": [{"hypothesis_id": "H1"}, {"hypothesis_id": "H5"}],
                "unexplained_results": [
                    "Robot closing predicts subsequent outward velocity in all eight mice.",
                    "All eight paired regional slope contrasts are negative.",
                    "H5 and H1 disagree on what H5 implies.",
                ],
            }
        ],
        "model_board": [],
        "branch_requests": [],
    }
    sources = [item["source_hypothesis_id"] for item in _exploration_branch_candidates(state)]
    assert sources == ["H1", "H5", "H5"]


def test_a_dependency_on_a_superseded_task_follows_its_replacement():
    from core.discovery import _defer_unexecutable_analysis_tasks

    def task(task_id, status="pending", depends_on=(), **extra):
        return {
            "id": task_id,
            "hypothesis_ids": ["H9"],
            "decision_role": "decisive",
            "status": status,
            "depends_on": list(depends_on),
            **extra,
        }

    state = {
        "hypotheses": [{"id": "H5"}, {"id": "H9"}],
        "definitions": [],
        "design_triage": [],
        "analysis_tasks": [
            task(
                "h5_family_decision_v2",
                status="deferred",
                superseded_by="h5_family_decision_v3",
                deferred_reason="superseded",
            ),
            task("h5_family_decision_v3"),
            task("h9_family_decision_v3", depends_on=["h5_family_decision_v3", "h5_family_decision_v2"]),
        ],
    }
    _defer_unexecutable_analysis_tasks(state, round_index=7)
    dependent = state["analysis_tasks"][2]
    assert dependent["status"] == "pending"
    assert dependent["depends_on"] == ["h5_family_decision_v3"]


def test_planner_rejections_are_isolated_between_runs():
    from contextvars import Context

    from core.discovery import _AnalysisPlanOutput, _take_dropped_planner_tasks

    def reject(task_id):
        task = _planner_task(task_id, 10)
        task["hypothesis_ids"] = []
        _AnalysisPlanOutput.model_validate({"tasks": [task], "triage": []})

    # Interleave validation and collection so a shared queue leaks across runs.
    first, second = Context(), Context()
    first.run(reject, "first")
    second.run(reject, "second")
    assert [r["task_id"] for r in first.run(_take_dropped_planner_tasks)] == ["first"]
    assert [r["task_id"] for r in second.run(_take_dropped_planner_tasks)] == ["second"]


def test_planner_malformed_contract_does_not_abort_valid_tasks():
    from core.discovery import _AnalysisPlanOutput, _take_dropped_planner_tasks

    broken = _planner_task("bad_contract", 10)
    broken["input_contracts"] = 42
    plan = _AnalysisPlanOutput.model_validate({"tasks": [broken, _planner_task("valid", 10)], "triage": []})
    assert [task.id for task in plan.tasks] == ["valid"]
    assert [entry["task_id"] for entry in _take_dropped_planner_tasks()] == ["bad_contract"]


def test_planner_defaults_leave_the_received_payload_unchanged():
    from copy import deepcopy

    from core.discovery import _AnalysisPlanOutput, _take_dropped_planner_tasks

    task = _planner_task("invalid", 10)
    task["input_contracts"] = [{"artifact_id": "table"}]
    task["decision_contract"] = {"role": "decisive"}
    payload = {"tasks": [task], "triage": []}
    before = deepcopy(payload)
    _AnalysisPlanOutput.model_validate(payload)
    _take_dropped_planner_tasks()
    assert payload == before


# Result contracts
# Discovery result contracts tests.


def test_free_text_never_marks_a_result_protocol_blocked():
    from core.discovery import (
        _evidence_disposition_note,
        _extract_evidence_disposition,
    )

    prose = {
        "status": "complete",
        "summary": (
            "The KO-HET contrast was not estimable for two animals; the remaining "
            "contrasts are reported.\n\nSCIENTIFIC_OUTCOME: inconclusive\n"
            "ANALYSIS_STATUS: complete"
        ),
    }
    assert _extract_evidence_disposition(prose) == "eligible"
    assert "not estimable" in _evidence_disposition_note(prose)

    structured = {
        "status": "complete",
        "summary": (
            "Inputs were incompatible.\n\nSCIENTIFIC_OUTCOME: blocked_missing_payload\n"
            "ANALYSIS_STATUS: complete"
        ),
    }
    assert _extract_evidence_disposition(structured) == "protocol_blocked"
    explicit = {
        "status": "complete",
        "summary": "EVIDENCE_DISPOSITION: eligible\nnot estimable for one animal",
    }
    assert _extract_evidence_disposition(explicit) == "eligible"
    assert _evidence_disposition_note(explicit) == ""


def test_input_contracts_require_qa_only_for_visual_artifacts():
    from core.discovery_contracts import normalize_artifact_contract

    table = normalize_artifact_contract({"artifact_type": "framewise_table", "artifact_id": "labels"})
    figure = normalize_artifact_contract({"artifact_type": "registered_figure", "artifact_id": "fig"})
    overridden = normalize_artifact_contract({"artifact_type": "registered_figure", "require_qa": False})
    assert table["require_qa"] is False
    assert figure["require_qa"] is True
    assert overridden["require_qa"] is False


def test_strict_artifact_contract_entries_restore_nested_runtime_mappings():
    from core.discovery import _ArtifactContract
    from core.discovery_contracts import normalize_artifact_contract

    normalized = normalize_artifact_contract(
        {
            "artifact_id": "labels",
            "artifact_type": "framewise_table",
            "scope_entries": [
                {"key": "assay", "value_json": '"open_field"'},
                {"key": "window_s", "value_json": "[0.0,1500.56]"},
            ],
            "parameter_entries": [
                {"key": "time_bin_s", "value_json": "1"},
                {
                    "key": "protocol",
                    "value_json": '{"bridge_gap_s":0.24,"group_blind":true}',
                },
            ],
        }
    )

    assert normalized["scope"] == {
        "assay": "open_field",
        "window_s": [0.0, 1500.56],
    }
    assert normalized["parameters"] == {
        "time_bin_s": 1,
        "protocol": {"bridge_gap_s": 0.24, "group_blind": True},
    }

    legacy = _ArtifactContract.model_validate(
        {
            "artifact_id": "labels",
            "artifact_type": "framewise_table",
            "definition_hash": "definition-h09",
            "required_columns": ["animal_id", "second", "label"],
            "scope": normalized["scope"],
            "parameters": normalized["parameters"],
            "require_qa": False,
            "description": "Legacy dictionary-shaped contract.",
        }
    )
    restored = normalize_artifact_contract(legacy.model_dump())

    assert restored["scope"] == normalized["scope"]
    assert restored["parameters"] == normalized["parameters"]


def test_legacy_string_scope_is_safe_during_artifact_contract_matching(tmp_path):
    from core.derived_artifact_registry import register_derived_artifact
    from core.discovery_contracts import artifact_satisfies_contract

    table = tmp_path / "animals.csv"
    table.write_text("animal_id,value\na,1\n", encoding="utf-8")
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    register_derived_artifact(
        analysis_data,
        "legacy_scoped_table",
        artifact_type="animal_table",
        paths={"table": str(table)},
        scope="all_animals_common_support",
        qa_status="PASS",
    )

    assert (
        artifact_satisfies_contract(
            analysis_data,
            {
                "artifact_id": "legacy_scoped_table",
                "artifact_type": "animal_table",
                "scope": {},
            },
        )
        is not None
    )
    assert (
        artifact_satisfies_contract(
            analysis_data,
            {
                "artifact_id": "legacy_scoped_table",
                "artifact_type": "animal_table",
                "scope": {"assay": "open_field"},
            },
        )
        is None
    )


def test_worker_qa_impact_marker_makes_partial_artifacts_reusable(tmp_path):
    from core.derived_artifact_registry import (
        apply_qa_impact_to_derived_artifacts,
        derived_artifact_is_reusable,
        get_derived_artifact,
        register_derived_artifact,
    )

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    table = tmp_path / "result.csv"
    table.write_text("animal,value\na,1\n", encoding="utf-8")
    register_derived_artifact(
        analysis_data,
        "task__result_table",
        artifact_type="animal_table",
        paths={"table": str(table)},
        qa_status="PARTIAL",
    )
    before = get_derived_artifact(analysis_data, "task__result_table")
    assert before["qa_impact"] == "unknown"
    assert derived_artifact_is_reusable(before, require_qa=True) is False

    updated = apply_qa_impact_to_derived_artifacts(
        analysis_data, ["task__result_table", "missing"], "cosmetic"
    )
    assert updated == ["task__result_table"]
    after = get_derived_artifact(analysis_data, "task__result_table")
    assert after["qa_impact"] == "cosmetic"
    assert derived_artifact_is_reusable(after, require_qa=True) is True

    assert (
        apply_qa_impact_to_derived_artifacts(analysis_data, ["task__result_table"], "science_critical") == []
    )
    assert get_derived_artifact(analysis_data, "task__result_table")["qa_impact"] == ("cosmetic")


def test_result_block_is_parsed_once_and_wins_over_legacy_markers():
    fenced = (
        "Result text.\n\nDISCOVERY_RESULT:\n```json\n"
        '{"analysis_status": "Complete", "scientific_outcome": "Supported_Direction",'
        ' "evidence_disposition": "eligible", "applicability_status": "not_applicable",'
        ' "qa_impact": "cosmetic", "extra": 1}\n```\n'
    )
    fields = parse_result_block(fenced)
    assert fields == {
        "analysis_status": "complete",
        "scientific_outcome": "supported_direction",
        "evidence_disposition": "eligible",
        "applicability_status": "not_applicable",
        "qa_impact": "cosmetic",
    }

    mixed = "ANALYSIS_STATUS: partial\nEVIDENCE_DISPOSITION: technical_only\n\n" + format_result_block(
        analysis_status="complete", qa_impact="pass"
    )
    merged = worker_result_fields(mixed)
    assert merged["analysis_status"] == "complete"
    assert merged["qa_impact"] == "pass"
    assert merged["evidence_disposition"] == "technical_only"

    assert parse_result_block("DISCOVERY_RESULT: not json") == {}
    assert parse_result_block('DISCOVERY_RESULT: {"analysis_status": "bogus"}') == {}
    assert worker_result_fields("no markers at all") == {}


def test_task_prompt_requests_one_result_block_instead_of_marker_lines():
    from core.discovery import _analysis_task_prompt

    prompt = _analysis_task_prompt(_task(), {"h1": {"id": "h1", "claim": "claim"}}, [], timeout_s=60)

    assert "DISCOVERY_RESULT:" in prompt
    assert "ANALYSIS_STATUS:" not in prompt
    assert "SCIENTIFIC_OUTCOME:" not in prompt
    assert "QA_IMPACT:" not in prompt


def test_extractors_read_the_result_block():
    from core.discovery import (
        _extract_applicability_status,
        _extract_evidence_disposition,
        _extract_qa_impact,
        _extract_qa_scope,
        _extract_scientific_outcome,
    )

    result = {
        "status": "complete",
        "summary": "Done.\n"
        + format_result_block(
            analysis_status="complete",
            scientific_outcome="inconclusive",
            evidence_disposition="eligible",
            applicability_status="passed",
            qa_impact="cosmetic",
            qa_scope="presentation",
        ),
    }
    assert _extract_scientific_outcome(result) == "inconclusive"
    assert _extract_evidence_disposition(result) == "eligible"
    assert _extract_applicability_status(result) == "passed"
    assert _extract_qa_impact(result) == "cosmetic"
    assert _extract_qa_scope(result) == "presentation"


def test_role_prompts_are_scoped_and_free_of_the_audited_contradictions():
    from core.discovery import _role_system_prompt

    compiler = _role_system_prompt("operational_definitions")
    planner = _role_system_prompt("analysis_planner")
    director = _role_system_prompt("director")
    theorist = _role_system_prompt("theorist")
    synthesis = _role_system_prompt("synthesis")

    protocol_sentence = "compile one prospective group-blind protocol"
    assert protocol_sentence in compiler
    for role in ("scope_mapper", "landscape_curator", "hypothesis", "theorist", "synthesis"):
        assert protocol_sentence not in _role_system_prompt(role)
    assert "Frozen and accepted definitions remain immutable" not in compiler
    assert "new versioned term" in compiler

    assert "genuine data, design, construct, or unavailable-modality blocker" in planner
    assert "sample-size, construct" not in planner
    assert "intersection-union" not in planner
    assert "per-mouse" not in planner
    assert "body-center locomotion" not in planner
    assert planner.count("never statistical evidence") == 1

    assert "never by rerunning the same rule" in director
    assert "allocation metadata" not in director
    assert "free-form direction graph" not in director
    assert director.count("workflow limitation") == 1

    assert "Set status=viable" not in theorist
    assert "leave status advisory" in theorist

    assert "directional_covered" in synthesis
    assert "settled_covered" not in synthesis
    assert "never listed as established" in synthesis
    for role in ("scope_mapper", "hypothesis", "director", "synthesis"):
        assert _role_system_prompt(role).count("strict output schema") == 1


def test_logical_contract_recovers_constant_table_definition_hash(tmp_path):
    from core.derived_artifact_registry import register_derived_artifact
    from core.discovery_contracts import artifact_satisfies_contract

    table = tmp_path / "feature.csv"
    table.write_text(
        "subject_id,value,definition_hash\na,1,frozen123\nb,2,frozen123\n",
        encoding="utf-8",
    )
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    register_derived_artifact(
        analysis_data,
        "shortened_physical_id_abcd1234",
        artifact_type="baseline_path_table",
        paths={"table": str(table)},
        columns=["subject_id", "value", "definition_hash"],
        qa_status="PASS",
    )

    resolved = artifact_satisfies_contract(
        analysis_data,
        {
            "artifact_id": "much_longer_logical_artifact_id",
            "artifact_type": "baseline_path_table",
            "definition_hash": "frozen123",
            "required_columns": ["subject_id", "value", "definition_hash"],
            "require_qa": True,
            "strict_artifact_id": False,
        },
    )

    assert resolved["id"] == "shortened_physical_id_abcd1234"


def test_planner_ledger_records_every_drop_and_feeds_the_correction(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    planner_payloads = []

    class Roles:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {"hypotheses": [{"id": "h1", "claim": "claim", "priority": "high"}]}
            if role == "analysis_planner":
                planner_payloads.append(payload)
                if len(planner_payloads) == 1:
                    return {
                        "tasks": [_task("orphan", depends_on=["never-planned"])],
                        "triage": [],
                    }
                return {"tasks": [_task("h1-decision")], "triage": []}
            if role == "director":
                return {"next_directions": []}
            if role == "synthesis":
                return {"report": "# Report"}
            return {}

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=2, literature_checks=0),
        role_client=Roles(),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "done",
            "artifact_ids": ["result"],
        },
    )

    result = runner.run()

    assert result["planning_rejections"][0]["reason"] == "missing_dependency"
    correction = planner_payloads[1]["empty_plan_correction"]
    assert correction["planning_contract_rejections"][0]["reason"] == "missing_dependency"
    assert planner_payloads[0]["planning_rejections"] == []
    ledger = [
        json.loads(line)
        for line in (Path(result["run_dir"]) / "planner_outputs.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [entry["stage"] for entry in ledger[:2]] == ["round", "round"]
    assert [entry["admitted_task_ids"] for entry in ledger[:2]] == [[], ["h1-decision"]]
    assert ledger[0]["emitted_tasks"][0]["id"] == "orphan"
    assert ledger[0]["rejections"][0]["missing_dependency_ids"] == ["never-planned"]
    assert result["rounds"][0]["analyses"]


def test_output_contracts_bind_inferential_results_too(tmp_path):
    from core.derived_artifact_registry import register_derived_artifact
    from core.discovery import _apply_materialization_completion_contract

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    contract = {
        "artifact_id": "upper_speed_phase_main_result_v1",
        "artifact_type": "registered_contrast_result",
        "required_columns": ["estimate", "ci_low", "ci_high"],
        "require_qa": True,
    }
    task = _task("h1-decision", output_contracts=[contract])

    partial = _apply_materialization_completion_contract(
        task,
        {"status": "complete", "summary": "done", "artifact_ids": ["some-figure"]},
        analysis_data,
    )
    assert partial["status"] == "partial"
    assert "no registered artifact is named 'upper_speed_phase_main_result_v1'" in partial["summary"]

    table = tmp_path / "contrast.csv"
    table.write_text("estimate,ci_low,ci_high\n0.1,0.05,0.15\n", encoding="utf-8")
    register_derived_artifact(
        analysis_data,
        "upper_speed_phase_main_result_v1",
        artifact_type="registered_contrast_result",
        paths={"table": str(table)},
        qa_status="PASS",
    )
    complete = _apply_materialization_completion_contract(
        task,
        {"status": "complete", "summary": "done", "artifact_ids": ["some-figure"]},
        analysis_data,
    )
    assert complete["status"] == "complete"
    assert complete["artifact_ids"] == ["some-figure", "upper_speed_phase_main_result_v1"]


def test_contract_failure_identity_ignores_scientific_narrative():
    from core.discovery import _failure_fingerprint

    contract = {"artifact_id": "features", "definition_hash": "v1", "required_columns": ["unit", "value"]}
    first = {
        "status": "partial",
        "summary": "A long scientific result.",
        "unresolved_output_contracts": [contract],
    }
    second = {
        **first,
        "summary": "Completely rephrased conclusions.",
        "completion_contract_issues": ["same missing provenance"],
    }
    assert _failure_fingerprint(first) == _failure_fingerprint(second)
    assert _failure_fingerprint(first) != _failure_fingerprint(
        {**first, "unresolved_output_contracts": [{**contract, "definition_hash": "v2"}]}
    )


def test_retry_receives_contract_failure_beyond_summary_prefix(tmp_path):
    prompts = []

    def worker(prompt, data, callbacks=None):
        prompts.append(prompt)
        return {"status": "complete", "summary": "Completed repair.", "artifact_ids": ["saved-table"]}

    runner, state = _runner_with_state(tmp_path, worker, [])
    task = {
        "id": "repair",
        "status": "partial",
        "task_type": "inferential",
        "hypothesis_ids": [],
        "result": {
            "status": "partial",
            "summary": "Scientific result. " * 100,
            "completion_contract_issues": ["Definition hash absent from saved-table"],
            "artifact_ids": ["saved-table"],
        },
    }
    state["analysis_tasks"] = [task]
    state["in_progress_round"] = {"analyses": []}
    runner._run_selected_task(state, task, [], {}, 1, parallel=False)
    assert len(prompts) == 1
    assert "Definition hash absent from saved-table" in prompts[0]
    assert "saved-table" in prompts[0]
    assert task["status"] == "complete"


def test_resolved_input_manifest_supplies_actual_path_and_schema(tmp_path):
    from core.derived_artifact_registry import register_derived_artifact
    from core.discovery import _analysis_task_prompt, _bind_resolved_input_contracts

    data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    table = tmp_path / "features.csv"
    table.write_text("unit,value\na,1\n")
    register_derived_artifact(data, "features", paths={"table": str(table)}, columns=["unit", "value"])
    task = {"id": "consumer", "input_contracts": [{"artifact_id": "features"}]}
    assert _bind_resolved_input_contracts(task, data) == []
    prompt = _analysis_task_prompt(task, {}, [], timeout_s=60)
    assert str(table) in prompt
    assert '"unit", "value"' in prompt


def test_unchanged_output_failure_stops_after_one_targeted_repair(tmp_path):
    calls = []

    def worker(prompt, data, callbacks=None):
        calls.append(prompt)
        return {
            "status": "complete",
            "summary": f"Rephrased scientific result {len(calls)}.",
            "artifact_ids": ["unregistered-output"],
        }

    runner, state = _runner_with_state(tmp_path, worker, [])
    task = {
        "id": "repair",
        "status": "pending",
        "task_type": "inferential",
        "hypothesis_ids": [],
        "output_contracts": [{"artifact_id": "required-output", "definition_hash": "v1"}],
    }
    state["analysis_tasks"] = [task]
    state["in_progress_round"] = {"analyses": []}
    runner._run_selected_task(state, task, [], {}, 1, parallel=False)
    assert task["status"] == "partial"
    assert task.get("retryable") is not False
    runner._run_selected_task(state, task, [], {}, 2, parallel=False)
    assert len(calls) == 2
    assert task["failure_repeat_count"] == 2
    assert task["retryable"] is False
    assert task["result"]["retryable"] is False
    assert "required-output" in calls[1]


@pytest.mark.parametrize(
    "disposition,applicability,qa,expected",
    [
        ("technical_only", "passed", "pass", "technical_complete"),
        ("technical_only", "not_applicable", "pass", "technical_complete"),
        ("technical_only", "failed", "pass", "protocol_blocked"),
        ("technical_only", "passed", "tool_failure", "mechanical_retry"),
        ("technical_only", "passed", "science_critical", "mechanical_retry"),
        ("eligible", "passed", "pass", "evidence_eligible"),
    ],
)
def test_completed_technical_results_do_not_require_biological_evidence(
    disposition, applicability, qa, expected
):
    from core.discovery import _decision_result_route

    result = dict(
        status="complete",
        evidence_disposition=disposition,
        applicability_status=applicability,
        qa_impact=qa,
        qa_scope="measurement",
        blocker_kind="none",
    )
    assert _decision_result_route(result) == expected


@pytest.mark.parametrize(
    "registered,qa,recovered_count",
    [
        (True, "pass", 1),
        (False, "pass", 0),
        (True, "science_critical", 0),
    ],
)
def test_recover_completed_technical_retry_requires_valid_durable_output(
    tmp_path, registered, qa, recovered_count
):
    from core.derived_artifact_registry import register_derived_artifact
    from core.discovery import (
        _decision_result_route,
        _recover_contract_completed_tasks_on_resume,
    )

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    if registered:
        table = tmp_path / "validity.csv"
        table.write_text("subject_id,valid\na,true\n")
        register_derived_artifact(
            analysis_data,
            "validity_table",
            artifact_type="validity_report",
            paths={"table": str(table)},
            columns=["subject_id", "valid"],
            qa_status="PASS",
        )
    task = dict(
        id="validity",
        task_type="construct_validation",
        decision_role="decisive",
        status="partial",
        attempts=3,
        mechanical_retry_reason="qa_impact=pass",
        output_contracts=[
            dict(
                artifact_id="validity_table",
                artifact_type="validity_report",
                required_columns=["subject_id", "valid"],
                require_qa=True,
            )
        ],
        result=dict(
            status="complete",
            evidence_disposition="technical_only",
            applicability_status="passed",
            qa_impact=qa,
            qa_scope="measurement",
            routing="mechanical_retry",
            completion_contract_issues=[],
        ),
    )
    state = {"analysis_tasks": [task], "hypotheses": [{"id": "h1", "verdict": "untested"}]}
    recovered = _recover_contract_completed_tasks_on_resume(state, analysis_data)
    assert len(recovered) == recovered_count
    assert state["hypotheses"][0]["verdict"] == "untested"
    assert task["attempts"] == 3
    if recovered_count:
        assert task["status"] == "complete"
        assert task["retryable"] is False
        assert _decision_result_route(task["result"], task) == "technical_complete"
        assert not _recover_contract_completed_tasks_on_resume(state, analysis_data)
    else:
        assert task["status"] == "partial"


# Resuming
# Discovery resume policies tests.


def test_coordinator_retry_helpers_recognise_lost_runtime_and_honour_cancel():
    from core.agent_runtime import (
        DISCOVERY_COORDINATOR_RETRY_DELAYS_S,
        _cancellable_sleep,
        _is_transient_runtime_error,
    )

    class CodexAppServerError(Exception):
        pass

    assert _is_transient_runtime_error(CodexAppServerError("x")) is True
    assert _is_transient_runtime_error(RuntimeError("Codex app-server stopped producing output.")) is True
    assert (
        _is_transient_runtime_error(
            RuntimeError("Codex app-server transport interrupted a definition preflight.")
        )
        is True
    )
    assert _is_transient_runtime_error(ValueError("bad schema")) is False
    assert list(DISCOVERY_COORDINATOR_RETRY_DELAYS_S) == sorted(DISCOVERY_COORDINATOR_RETRY_DELAYS_S)
    cancel = threading.Event()
    cancel.set()
    assert _cancellable_sleep(5.0, cancel) is True
    assert _cancellable_sleep(0.0, threading.Event()) is False


class _RoundCapRoleClient:
    def __init__(self):
        self.director_payloads = []

    def invoke(self, role, payload):
        if role == "director":
            self.director_payloads.append(payload)
        if role == "hypothesis":
            return {
                "hypotheses": [
                    {
                        "id": "h1",
                        "claim": "Group A moves more than group B.",
                        "priority": "high",
                        "biological_process": "locomotion",
                        "assay": "open field",
                    }
                ]
            }
        if role == "operational_definitions":
            return {"definitions": []}
        if role == "analysis_planner":
            if payload.get("completion_round"):
                return {"tasks": [], "triage": []}
            return {
                "tasks": [
                    _task(
                        "h1-decision",
                        "h1",
                        decision_contract=_contract(),
                    )
                ]
            }
        if role == "director":
            return {
                "critiques": [],
                "next_directions": [],
                "evidence_updates": [
                    {
                        "hypothesis_id": "h1",
                        "direction": "mixed",
                        "note": "interval spans zero",
                        "confidence": "low",
                        "verdict": "inconclusive",
                        "evidence_tier": "exploratory_same_data",
                    }
                ],
                "closure_updates": [
                    {
                        "hypothesis_id": "h1",
                        "closure_status": "open",
                        "reason": "one same-estimand follow-up could still resolve it",
                        "followup_kind": "same_estimand",
                    }
                ],
            }
        if role == "theorist":
            return {"models": []}
        if role == "synthesis":
            return {"report": "# Report", "established_findings": [], "verdict_reconciliation": []}
        return {}


def test_round_cap_closes_open_hypotheses_as_budget_closure(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    def analysis_runner(prompt, analysis_data, callbacks=None):
        return {
            "summary": "contrast 0.1 [-0.2, 0.4]\n\nSCIENTIFIC_OUTCOME: inconclusive\nANALYSIS_STATUS: complete",
            "artifact_ids": ["h1-decision__table"],
        }

    role_client = _RoundCapRoleClient()
    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=6, literature_checks=0),
        role_client=role_client,
        analysis_runner=analysis_runner,
    )

    result = runner.run()

    assert role_client.director_payloads
    assert all(
        "prompt" not in analysis
        for payload in role_client.director_payloads
        for analysis in payload["analyses"]
    )
    hypothesis = result["hypotheses"][0]
    assert hypothesis["verdict"] == "inconclusive"
    assert hypothesis["closure_status"] == "closed_budget"
    assert "round budget" in hypothesis["closure_reason"]
    assert result["completion"]["status"] == "complete"
    assert result["completion"]["hypothesis_decision_coverage"]["budget_closed"] == ["h1"]


def test_resume_replays_completed_burst_without_reexecuting_workers(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    director_payloads = []

    class Roles:
        def invoke(self, role, payload):
            if role == "director":
                director_payloads.append(payload)
                return {
                    "evidence_updates": [
                        {
                            "hypothesis_id": "h1",
                            "direction": "supports",
                            "note": "Recovered completed evidence.",
                            "confidence": "medium",
                            "verdict": "supported",
                            "evidence_tier": "exploratory_same_data",
                        }
                    ],
                    "closure_updates": [],
                    "next_directions": [],
                }
            if role == "theorist":
                return {"models": []}
            raise AssertionError(f"resume replay unexpectedly invoked {role}")

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=2, max_react_analyses=6, literature_checks=0),
        role_client=Roles(),
        analysis_runner=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("a replayed worker must not execute again")
        ),
    )
    state = start_discovery_run(analysis_data, runner.config)
    result = {
        "status": "complete",
        "summary": "Recovered.\n"
        + format_result_block(
            analysis_status="complete",
            evidence_disposition="eligible",
            applicability_status="passed",
            qa_impact="pass",
        ),
        "artifact_ids": ["recovered-artifact"],
        "published_result_ids": [],
    }
    task = _task("h1-decision", "h1", status="complete", result=result)
    task["analysis_slots_used"] = 1
    state.update(
        {
            "status": "partial",
            "scope_map": {"domains": ["locomotion"]},
            "theory_literature_complete": True,
            "landscape_findings": {"status": "complete", "summary": "complete"},
            "operational_definitions_initialized": True,
            "hypotheses": [
                {
                    "id": "h1",
                    "claim": "A differs from B.",
                    "verdict": "untested",
                    "closure_status": "open",
                }
            ],
            "analysis_tasks": [task],
            "in_progress_round": {
                "round": 1,
                "started_at": "2026-09-02T10:00:00+00:00",
                "analyses": [
                    {
                        "task_id": "h1-decision",
                        "hypothesis_ids": ["h1"],
                        "result": result,
                    }
                ],
            },
        }
    )

    resumed = runner._prepare_resume(state)
    assert resumed["in_progress_round"]["replay_pending"] is True
    round_record = runner._run_round(resumed, 1)

    assert ["deflationary_checks_required" in payload for payload in director_payloads] == [False]
    assert [item["task_id"] for item in director_payloads[0]["analyses"]] == ["h1-decision"]
    assert round_record["analyses"][0]["task_id"] == "h1-decision"
    assert resumed["hypotheses"][0]["verdict"] == "supported"
    assert resumed["in_progress_round"] == {}


def test_resume_carries_active_runtime_and_preflight_budget(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=10),
        role_client=object(),
    )
    state = start_discovery_run(analysis_data, runner.config)
    state.update(
        {
            "status": "partial",
            "started_at": "2026-09-02T10:00:00+00:00",
            "updated_at": "2026-09-02T10:02:00+00:00",
            "definition_preflights": [
                {"status": "passed", "analysis_slots_used": 1},
                {"status": "failed", "analysis_slots_used": 1},
                {"status": "runtime_interrupted", "analysis_slots_used": 0},
            ],
        }
    )
    state.pop("runtime_elapsed_s")
    state.pop("runtime_segment_started_at")

    resumed = runner._prepare_resume(state)

    assert resumed["runtime_elapsed_s"] == pytest.approx(120.0)
    assert runner._analyses_used == 2


def test_resume_rejects_silent_goal_replacement(tmp_path):
    from core.discovery import (
        DiscoveryConfig,
        DiscoveryResumeGoalMismatch,
        DiscoveryRunner,
        start_discovery_run,
    )

    analysis = {"experiment_root": str(tmp_path), "analysis_context": {}}
    state = start_discovery_run(analysis, DiscoveryConfig(goal="original"))
    runner = DiscoveryRunner(
        analysis_data=analysis,
        config=DiscoveryConfig(goal="replacement"),
        role_client=object(),
    )
    with pytest.raises(DiscoveryResumeGoalMismatch):
        runner._prepare_resume(state)
    confirmed = DiscoveryRunner(
        analysis_data=analysis,
        config=DiscoveryConfig(goal="replacement"),
        role_client=object(),
        allow_resume_goal_change=True,
    )._prepare_resume(state)
    assert confirmed["config"]["goal"] == "replacement"


def test_resume_recovers_task_downgraded_only_by_contract_registry(tmp_path):
    from core.derived_artifact_registry import register_derived_artifact
    from core.discovery import _recover_contract_completed_tasks_on_resume

    table = tmp_path / "feature.csv"
    table.write_text(
        "subject_id,value,definition_hash\na,1,frozen123\n",
        encoding="utf-8",
    )
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    register_derived_artifact(
        analysis_data,
        "shortened_physical_id_abcd1234",
        artifact_type="baseline_path_table",
        paths={"table": str(table)},
        columns=["subject_id", "value", "definition_hash"],
        qa_status="PASS",
    )
    task = {
        "id": "prep-baseline",
        "task_type": "data_preparation",
        "status": "partial",
        "definition_protocols": [{"term": "baseline path", "definition_hash": "frozen123"}],
        "output_contracts": [
            {
                "artifact_id": "much_longer_logical_artifact_id",
                "artifact_type": "baseline_path_table",
                "definition_hash": "not_supplied_in_payload",
                "required_columns": ["subject_id", "value", "definition_hash"],
                "require_qa": True,
                "strict_artifact_id": False,
            }
        ],
        "result": {
            "status": "partial",
            "summary": "Materialization complete.",
            "artifact_ids": [],
            "completion_contract_issues": [],
            "qa_impact": "pass",
        },
    }
    state = {"analysis_tasks": [task]}

    recovered = _recover_contract_completed_tasks_on_resume(state, analysis_data)

    assert recovered == [
        {
            "task_id": "prep-baseline",
            "artifact_ids": ["shortened_physical_id_abcd1234"],
        }
    ]
    assert task["status"] == "complete"
    assert task["result"]["status"] == "complete"
    assert task["result"]["completion_contract_issues"] == []
    assert task["output_contracts"][0]["definition_hash"] == "frozen123"


def test_budget_extension_reopens_only_budget_closed_work():
    from core.discovery import _reopen_budget_closed_work

    state = {
        "final_report_path": "/tmp/old-report.md",
        "hypotheses": [
            {
                "id": "h_budget",
                "verdict": "untested",
                "closure_status": "closed_budget",
                "closure_reason": "round budget ended",
            },
            {
                "id": "h_evidence",
                "verdict": "inconclusive",
                "closure_status": "closed_evidence",
                "closure_reason": "follow-up exhausted",
            },
        ],
        "analysis_tasks": [
            {
                "id": "budget-task",
                "hypothesis_ids": ["h_budget"],
                "status": "deferred",
                "deferred_reason": "hypotheses_closed",
                "deferred_detail": "closed",
                "result": {"status": "deferred"},
            },
            {
                "id": "evidence-task",
                "hypothesis_ids": ["h_evidence"],
                "status": "deferred",
                "deferred_reason": "hypotheses_closed",
                "result": {"status": "deferred"},
            },
            {
                "id": "superseded-task",
                "hypothesis_ids": ["h_budget"],
                "status": "deferred",
                "deferred_reason": "superseded",
                "result": {"status": "deferred"},
            },
        ],
    }

    continuation = _reopen_budget_closed_work(state)

    assert continuation["reopened_hypothesis_ids"] == ["h_budget"]
    assert continuation["reactivated_task_ids"] == ["budget-task"]
    assert state["hypotheses"][0]["closure_status"] == "open"
    assert state["hypotheses"][1]["closure_status"] == "closed_evidence"
    assert state["analysis_tasks"][0]["status"] == "pending"
    assert state["analysis_tasks"][1]["status"] == "deferred"
    assert state["analysis_tasks"][2]["status"] == "deferred"
    assert state["final_report_path"] == ""


def test_completion_round_repairs_partial_prerequisite_then_runs_dependent(tmp_path):
    from core.derived_artifact_registry import register_derived_artifact
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    table = tmp_path / "prepared.csv"
    contract = {
        "artifact_id": "prep-input",
        "artifact_type": "animal_table",
        "required_columns": ["animal_id", "value"],
    }
    calls = []

    def analysis_runner(prompt, data, callbacks=None):
        calls.append(prompt.splitlines()[0])
        if prompt.startswith("# Goal: prepare"):
            if calls.count("# Goal: prepare the table") == 1:
                return {"status": "partial", "summary": "registration skipped"}
            table.write_text("animal_id,value\na,1\n", encoding="utf-8")
            register_derived_artifact(
                data,
                "prep-input",
                artifact_type="animal_table",
                paths={"table": str(table)},
                qa_status="PASS",
            )
            return {
                "status": "complete",
                "summary": "registered",
                "artifact_ids": ["prep-input"],
            }
        return {"status": "complete", "summary": "decided", "artifact_ids": ["decision"]}

    class Roles:
        def invoke(self, role, payload):
            if role == "director":
                return {
                    "critiques": [],
                    "evidence_updates": [],
                    "closure_updates": [],
                    "next_directions": [],
                }
            return {}

    config = DiscoveryConfig(max_rounds=1, max_react_analyses=6, literature_checks=0)
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=config,
        role_client=Roles(),
        analysis_runner=analysis_runner,
    )
    state = start_discovery_run(analysis_data, config)
    state["hypotheses"] = [{"id": "h1", "claim": "c1", "priority": "high", "verdict": "untested"}]
    state["analysis_tasks"] = [
        _task(
            "prepare",
            task_type="data_preparation",
            decision_role="prerequisite",
            decision_contract={},
            question="prepare the table",
            output_contracts=[contract],
        ),
        _task("decide", depends_on=["prepare"], question="decide", input_contracts=[contract]),
    ]

    record = runner._run_completion_round(state)

    statuses = {task["id"]: task["status"] for task in state["analysis_tasks"]}
    assert statuses == {"prepare": "complete", "decide": "complete"}
    assert calls == [
        "# Goal: prepare the table",
        "# Goal: prepare the table",
        "# Goal: decide",
    ]
    assert record["status"] == "complete"


def test_prepared_fork_checkpoint_is_not_reported_as_unclean_shutdown(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    class Roles:
        def invoke(self, role, payload):
            return {}

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    config = DiscoveryConfig(max_rounds=1, max_react_analyses=2, literature_checks=0)
    runner = DiscoveryRunner(analysis_data=analysis_data, config=config, role_client=Roles())

    prepared = start_discovery_run(analysis_data, config)
    prepared["active"] = False
    runner._prepare_resume(prepared)
    assert not (Path(prepared["run_dir"]) / "failures.jsonl").exists()

    crashed = start_discovery_run(analysis_data, config)
    assert crashed["active"] is True
    runner._prepare_resume(crashed)
    records = [
        json.loads(line)
        for line in (Path(crashed["run_dir"]) / "failures.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [item["type"] for item in records] == ["unclean_shutdown_detected"]
