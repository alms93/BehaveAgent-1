"""Research directions, predictions and reports."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from core.discovery_reasoning import (
    apply_predictive_scores,
    assess_predictions,
    bind_task_predictions,
    model_branch_candidates,
    register_predictions,
    remaining_chain_minutes,
    scientific_opportunities,
    scientific_progress_metrics,
)

from .builders import _task

# Reasoning
# Scientific integrity regressions for Discovery's role boundaries and predictions.


def account(model_id="m1", verdict="supported"):
    return {
        "id": model_id,
        "account": "A biological explanation",
        "account_type": "biological",
        "manipulation_link": "The manipulation changes behavior",
        "assumptions": [],
        "depends_on_hypotheses": [],
        "status": "viable",
        "explains": ["h1"],
        "unexplained": ["Other processes remain unexplained"],
        "rival_of": [],
        "discriminating_predictions": [
            {
                "hypothesis_id": "h1",
                "prediction": "The planned contrast separates accounts",
                "if_this_account": "Positive" if verdict == "supported" else "Negative",
                "if_rival": "Negative" if verdict == "supported" else "Positive",
                "predicted_verdict": verdict,
                "testable_now": True,
            }
        ],
    }


def science_state():
    return {
        "hypotheses": [
            {
                "id": "h1",
                "verdict": "untested",
                "closure_status": "open",
                "origin_observation_ids": ["landscape_observation"],
            }
        ],
        "model_board": [account(), account("m2", "contradicted")],
        "analysis_tasks": [
            {
                "id": "t1",
                "hypothesis_ids": ["h1"],
                "decision_role": "decisive",
                "question": "Does the contrast differ?",
                "method": "animal-level contrast",
                "status": "pending",
                "estimated_minutes": 5,
                "depends_on": [],
            }
        ],
    }


def close_task(state, verdict="supported"):
    state["analysis_tasks"][0].update(
        status="complete",
        attempts=1,
        result={"status": "complete", "evidence_disposition": "eligible", "published_result_ids": ["r1"]},
    )
    state["hypotheses"][0].update(verdict=verdict, closure_status="closed_evidence")
    return [{"hypothesis_id": "h1", "verdict": verdict}]


def test_retrospective_fit_never_earns_predictive_leadership():
    state = science_state()
    close_task(state)
    register_predictions(state, state["model_board"], 2)
    assert all(p["registration_kind"] == "retrospective" for p in state["prediction_registry"])
    state["model_board"][0]["status"] = "provisionally_leading"
    apply_predictive_scores(state)
    assert state["model_board"][0]["status"] == "viable"
    assert state["model_board"][0]["predictive_consistency"]["consistent"] == 0


def test_predictions_bind_before_execution_and_score_once_after_closure():
    state = science_state()
    assert register_predictions(state, state["model_board"], 1) == 2
    assert len(scientific_opportunities(state)) == 1
    bind_task_predictions(state, state["analysis_tasks"][0])
    updates = close_task(state)
    assess_predictions(state, updates, 2)
    assess_predictions(state, updates, 3)
    assert len(state["prediction_assessments"]) == 2
    apply_predictive_scores(state)
    assert state["model_board"][0]["status"] == "provisionally_leading"
    assert state["model_board"][0]["leadership_basis"].endswith("same_data")
    assert state["model_board"][1]["predictive_consistency"]["inconsistent"] == 1
    assert all(a["evidence_tier"] == "exploratory_same_data" for a in state["prediction_assessments"])


def test_prediction_rewrites_preserve_history_and_do_not_inherit_credit():
    state = science_state()
    register_predictions(state, state["model_board"], 1)
    original = deepcopy(state["prediction_registry"])
    bind_task_predictions(state, state["analysis_tasks"][0])
    updates = close_task(state)
    assess_predictions(state, updates, 2)
    state["model_board"][0]["account"] = "A different explanation after seeing the results"
    register_predictions(state, state["model_board"], 2)
    assert state["prediction_registry"][:2] == original
    assert state["prediction_registry"][-1]["registration_kind"] == "retrospective"
    apply_predictive_scores(state)
    assert state["model_board"][0]["predictive_consistency"]["consistent"] == 0


@pytest.mark.parametrize("change", ["method", "input_contracts", "decision_contract"])
def test_changed_task_protocol_cannot_receive_prospective_credit(change):
    state = science_state()
    register_predictions(state, state["model_board"], 1)
    bind_task_predictions(state, state["analysis_tasks"][0])
    state["analysis_tasks"][0][change] = "changed after registration"
    assess_predictions(state, close_task(state), 2)
    assert not state["prediction_assessments"]


def test_resume_does_not_bind_predictions_to_a_previously_started_task():
    state = science_state()
    register_predictions(state, state["model_board"], 1)
    state["analysis_tasks"][0]["attempts"] = 1
    restored = json.loads(json.dumps(state))
    bind_task_predictions(restored, restored["analysis_tasks"][0])
    assert restored["analysis_tasks"][0]["prediction_bindings"] == []


def test_inconclusive_is_recorded_as_unresolved_not_a_prediction_failure():
    state = science_state()
    register_predictions(state, state["model_board"], 1)
    bind_task_predictions(state, state["analysis_tasks"][0])
    assess_predictions(state, close_task(state, "inconclusive"), 2)
    assert {a["outcome"] for a in state["prediction_assessments"]} == {"unresolved"}
    assert scientific_progress_metrics(state)["closed_inconclusive"] == 1


def test_incomplete_or_invalid_evidence_cannot_score_predictions():
    state = science_state()
    register_predictions(state, state["model_board"], 1)
    bind_task_predictions(state, state["analysis_tasks"][0])
    updates = close_task(state)
    state["analysis_tasks"][0]["result"]["qa_impact"] = "science_critical"
    assess_predictions(state, updates, 2)
    assert not state["prediction_assessments"]


def test_only_available_opposing_accounts_create_a_scheduling_opportunity():
    state = science_state()
    state["model_board"][1]["discriminating_predictions"][0]["testable_now"] = False
    register_predictions(state, state["model_board"], 1)
    assert not scientific_opportunities(state)
    state["model_board"][1]["discriminating_predictions"][0]["testable_now"] = True
    register_predictions(state, state["model_board"], 1)
    assert len(scientific_opportunities(state)) == 1
    state["model_board"][1]["status"] = "retired"
    assert not scientific_opportunities(state)


def test_chain_cost_counts_shared_prerequisites_once_and_penalizes_cycles():
    tasks = [
        {"id": "a", "estimated_minutes": 2, "depends_on": ["b", "c"]},
        {"id": "b", "estimated_minutes": 3, "depends_on": ["d"]},
        {"id": "c", "estimated_minutes": 4, "depends_on": ["d"]},
        {"id": "d", "estimated_minutes": 5},
    ]
    assert remaining_chain_minutes(tasks[0], tasks) == 14
    tasks[-1]["status"] = "complete"
    assert remaining_chain_minutes(tasks[0], tasks) == 9
    tasks[-1].update(status="pending", depends_on=["a"])
    assert remaining_chain_minutes(tasks[0], tasks) >= 10**6


def test_preparation_cost_includes_the_decision_it_enables():
    tasks = [
        {"id": "prep", "decision_role": "prerequisite", "estimated_minutes": 2},
        {"id": "decision", "decision_role": "decisive", "estimated_minutes": 20, "depends_on": ["prep"]},
    ]
    assert remaining_chain_minutes(tasks[0], tasks) == 22
    tasks.append(
        {
            "id": "smaller_decision",
            "decision_role": "decisive",
            "estimated_minutes": 5,
            "depends_on": ["prep"],
        }
    )
    assert remaining_chain_minutes(tasks[0], tasks) == 7


def test_scheduler_prefers_recorded_rival_comparison_at_equal_scientific_priority():
    from core.discovery import _select_analysis_tasks

    hypotheses = [
        {"id": hid, "priority": "high", "verdict": "untested", "level": "primary"} for hid in ("h1", "h2")
    ]
    tasks = [
        {
            "id": "t" + hid,
            "hypothesis_ids": [hid],
            "status": "pending",
            "decision_role": "decisive",
            "task_type": "inferential",
            "priority": "high",
        }
        for hid in ("h1", "h2")
    ]
    chosen = _select_analysis_tasks(tasks, hypotheses, 1, scientific_comparisons=[{"hypothesis_id": "h2"}])
    assert chosen[0]["hypothesis_ids"] == ["h2"]


def test_compiler_does_not_receive_observed_effects_through_shared_context(tmp_path, monkeypatch):
    import core.experiment_design as design
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    monkeypatch.setattr(
        design,
        "get_experiment_design",
        lambda data: {
            "experimental_unit": "animal",
            "sample_sizes": {"control": 10, "treated": 10},
            "results": {"effect_size": "FORBIDDEN_OUTCOME"},
        },
    )
    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path)}, config=DiscoveryConfig(), role_client=object()
    )
    monkeypatch.setattr(runner, "_discovery_context_prompt", lambda: "FORBIDDEN_OUTCOME")
    state = science_state()
    state["observations"] = [
        {
            "id": "o1",
            "artifact_ids": [],
            "observation": "FORBIDDEN_OUTCOME",
            "biological_relevance": "FORBIDDEN_OUTCOME",
        }
    ]
    packet = runner._role_payload("operational_definitions", state)
    assert "FORBIDDEN_OUTCOME" not in json.dumps(packet)
    assert "animal" in packet["compact_agent_context"]
    assert packet["information_policy"]["observed_outcomes_withheld"]
    assert state["observations"][0]["observation"] == "FORBIDDEN_OUTCOME"


def review_case(tmp_path, client):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path)},
        config=DiscoveryConfig(max_rounds=3),
        role_client=client,
    )
    runner._active_state = {
        "analysis_tasks": [{"id": "t1", "method": "animal-level contrast"}],
        "scientific_reviews": [],
        "run_dir": str(tmp_path),
        "reasoning_version": 1,
    }
    payload = {
        "hypotheses": [{"id": "h1", "claim": "Treatment changes the outcome", "verdict": "SECRET_VERDICT"}],
        "analyses": [
            {
                "task_id": "t1",
                "hypothesis_ids": ["h1"],
                "status": "complete",
                "published_result_ids": ["r1"],
                "summary": "SECRET_VERDICT",
            }
        ],
        "evidence_context": [
            {
                "hypothesis_id": "h1",
                "published_results": [
                    {
                        "id": "r1",
                        "metrics": {"n_animals": 10, "n_inference_units": 10000},
                        "notes": ["SECRET_VERDICT"],
                    }
                ],
            }
        ],
    }
    proposal = {
        "evidence_updates": [{"hypothesis_id": "h1", "verdict": "supported", "note": "SECRET_VERDICT"}]
    }
    return runner, payload, proposal


class Reviewer:
    def __init__(self, *, fail=False, reference="r1", defect_kind="replication_unit", component_ids=None):
        self.calls = 0
        self.fail = fail
        self.reference = reference
        self.defect_kind = defect_kind
        self.component_ids = component_ids or []

    def invoke(self, role, payload):
        assert role == "scientific_reviewer"
        assert "SECRET_VERDICT" not in json.dumps(payload)
        self.calls += 1
        if self.fail:
            raise RuntimeError("review service unavailable")
        return {
            "assessments": [
                {
                    "task_id": "t1",
                    "hypothesis_id": "h1",
                    "severity": "high",
                    "issue": "Frames were treated as independent animals",
                    "evidence_refs": [self.reference],
                    "defect_kind": self.defect_kind,
                    "decision_component_ids": self.component_ids,
                }
            ]
        }


def test_review_is_conclusion_blind_cached_and_cannot_be_overturned_by_synthesis(tmp_path):
    from core.discovery import _apply_evidence_updates, _apply_verdict_reconciliation

    client = Reviewer()
    runner, payload, proposal = review_case(tmp_path, client)
    result = runner._review_director_proposal(payload, proposal)
    assert result["evidence_updates"][0]["verdict"] == "inconclusive"
    assert result["closure_updates"][0]["closure_status"] == "closed_design"
    runner._review_director_proposal(payload, proposal)
    assert client.calls == 1
    hypotheses = [{"id": "h1", "verdict": "untested"}]
    _apply_evidence_updates(hypotheses, result["evidence_updates"], 1)
    _apply_verdict_reconciliation(
        hypotheses,
        [
            {
                "id": "h1",
                "final_verdict": "supported",
                "reason": "The synthesis prefers support",
                "published_result_ids": ["r1"],
            }
        ],
        published_result_ids={"r1"},
    )
    assert hypotheses[0]["verdict"] == "inconclusive"
    assert proposal["evidence_updates"][0]["verdict"] == "supported"


def test_unavailable_review_is_durable_and_does_not_retry_or_fail_the_run(tmp_path):
    client = Reviewer(fail=True)
    runner, payload, proposal = review_case(tmp_path, client)
    runner._review_director_proposal(payload, proposal)
    runner._active_state = json.loads((tmp_path / "state.json").read_text())
    result = runner._review_director_proposal(payload, proposal)
    assert client.calls == 1
    assert runner._active_state["scientific_reviews"][0]["status"] == "unavailable"
    assert "not completed" in result["evidence_updates"][0]["note"]


def test_review_cannot_veto_using_an_invented_evidence_reference(tmp_path):
    runner, payload, proposal = review_case(tmp_path, Reviewer(reference="invented_result"))
    result = runner._review_director_proposal(payload, proposal)
    assert result["evidence_updates"][0]["verdict"] == "supported"


def test_trace_off_still_records_reasoning_costs(tmp_path):
    runner, _, _ = review_case(tmp_path, Reviewer())
    runner.config.trace_level = "off"
    for _ in range(2):
        runner._record_role_call("theorist", {"x": 1}, {"models": []}, elapsed_s=2.5, retried=False)
    metrics = runner._active_state["reasoning_metrics"]["roles"]["theorist"]
    assert metrics["calls"] == 2 and metrics["elapsed_s"] == 5
    assert metrics["unchanged_outputs"] == 1


def test_runtime_checkpoints_prediction_bindings_after_input_resolution_before_worker(tmp_path, monkeypatch):
    import core.discovery as discovery

    state = science_state()
    state.update(run_dir=str(tmp_path), reasoning_version=1)
    register_predictions(state, state["model_board"], 1)
    runner = discovery.DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path)},
        config=discovery.DiscoveryConfig(),
        role_client=object(),
    )
    runner._active_state = state
    task = state["analysis_tasks"][0]
    monkeypatch.setattr(
        discovery,
        "_bind_resolved_input_contracts",
        lambda task, data: task.update(input_contracts=[{"resolved_artifact_id": "actual_table"}]),
    )
    monkeypatch.setattr(discovery, "_analysis_task_prompt", lambda *args, **kwargs: "Run frozen analysis")

    def execute(*args, **kwargs):
        from core.discovery_reasoning import task_protocol_fingerprint

        persisted = json.loads((tmp_path / "state.json").read_text())
        bindings = persisted["analysis_tasks"][0]["prediction_bindings"]
        assert len(bindings) == 2
        assert bindings[0]["protocol_fingerprint"] == task_protocol_fingerprint(task)
        raise RuntimeError("simulated process interruption after durable registration")

    monkeypatch.setattr(runner, "_execute_analysis", execute)
    with pytest.raises(RuntimeError, match="simulated process interruption"):
        runner._run_selected_task(state, task, [], {"h1": state["hypotheses"][0]}, 1, parallel=False)


def test_new_model_predictions_reach_existing_branching_without_repeating_settled_questions():
    from core.discovery import _merge_branch_requests

    state = science_state()
    close_task(state)
    prediction = state["model_board"][0]["discriminating_predictions"][0]
    prediction.update(hypothesis_id="", prediction="Does the temporal ordering separate the accounts?")
    candidates = model_branch_candidates(state)
    assert len(candidates) == 1
    state["branch_requests"] = _merge_branch_requests([], candidates, 2)
    assert state["branch_requests"][0]["status"] == "pending"
    assert not model_branch_candidates(state)


def test_unavailable_data_or_inconclusive_parent_does_not_generate_model_branch():
    state = science_state()
    close_task(state, "inconclusive")
    p = state["model_board"][0]["discriminating_predictions"][0]
    p["hypothesis_id"] = ""
    assert not model_branch_candidates(state)
    state["hypotheses"][0]["verdict"] = "supported"
    p["testable_now"] = False
    assert not model_branch_candidates(state)


def test_review_budget_does_not_block_adjudication(tmp_path):
    client = Reviewer()
    runner, payload, proposal = review_case(tmp_path, client)
    runner._active_state["reasoning_metrics"] = {"scientific_review_batches": 3}
    result = runner._review_director_proposal(payload, proposal)
    assert client.calls == 0
    assert result["evidence_updates"][0]["verdict"] == "supported"
    assert "not completed" in result["evidence_updates"][0]["note"]


def test_review_cache_invalidates_for_changed_numerical_evidence(tmp_path):
    client = Reviewer()
    runner, payload, proposal = review_case(tmp_path, client)
    runner._review_director_proposal(payload, proposal)
    payload["evidence_context"][0]["published_results"][0]["metrics"]["n_inference_units"] = 10
    runner._review_director_proposal(payload, proposal)
    assert client.calls == 2


def test_report_exposes_review_limits_and_escapes_review_text(tmp_path):
    from core.discovery_report import _reasoning_audit_html

    state = science_state()
    state.update(
        reasoning_version=1,
        scientific_reviews=[
            {
                "status": "complete",
                "assessments": [{"severity": "high", "hypothesis_id": "h1", "issue": "<script>bad</script>"}],
            }
        ],
    )
    report = _reasoning_audit_html(state)
    assert "neither constitutes independent replication" in report
    assert "&lt;script&gt;" in report and "<script>" not in report


def test_same_evidence_does_not_repeat_theory_call_even_during_final_refresh(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    calls = []

    class Client:
        def invoke(self, role, payload):
            calls.append(role)
            return {"models": [account()]}

    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path)}, config=DiscoveryConfig(), role_client=Client()
    )
    state = science_state()
    state["run_dir"] = str(tmp_path)
    runner._active_state = state
    updates = close_task(state)
    runner._update_live_model_board(state, 1, evidence_updates=updates)
    runner._update_live_model_board(state, 2, evidence_updates=updates, force=True)
    assert calls == ["theorist"]
    assert state["reasoning_metrics"]["theorist_skipped_unchanged"] == 1


@pytest.mark.parametrize("kind", ["optional_robustness", "interpretation_limit", "none"])
def test_review_cannot_turn_optional_robustness_into_a_critical_gate(tmp_path, kind):
    runner, payload, proposal = review_case(tmp_path, Reviewer(defect_kind=kind))
    result = runner._review_director_proposal(payload, proposal)
    assert result["evidence_updates"][0]["verdict"] == "supported"
    assert result["critiques"][0]["severity"] == "medium"


@pytest.mark.parametrize("required", [False, True])
def test_protocol_critical_review_must_identify_a_bound_required_component(tmp_path, required):
    runner, payload, proposal = review_case(
        tmp_path, Reviewer(defect_kind="protocol_violation", component_ids=["primary"])
    )
    runner._active_state["analysis_tasks"][0].update(
        decision_component_ids=["primary"],
        definition_protocols=[{"term": "rule", "definition_hash": "hash"}],
    )
    payload["frozen_definition_protocols"] = [
        {
            "term": "rule",
            "definition_hash": "hash",
            "definition": "Prespecified measurement and contrast",
            "required_decision_components": [
                {"id": "primary", "required_for_closure": required, "hypothesis_ids": ["h1"]}
            ],
        }
    ]
    result = runner._review_director_proposal(payload, proposal)
    assert result["evidence_updates"][0]["verdict"] == ("inconclusive" if required else "supported")


def test_malformed_model_reference_cannot_silently_become_a_new_scientific_branch():
    state = science_state()
    close_task(state)
    model = state["model_board"][0]
    model["discriminating_predictions"][0]["hypothesis_id"] = ""
    model["normalization_warnings"] = ["Dropped unknown prediction hypothesis id: invented_alias"]
    assert not model_branch_candidates(state)


def test_legacy_resume_imports_predictions_as_retrospective_without_changing_frozen_policy(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    data = {"experiment_root": str(tmp_path)}
    config = DiscoveryConfig(validation_mode="strict")
    state = start_discovery_run(data, config)
    state.pop("reasoning_version")
    state.update(hypotheses=science_state()["hypotheses"], model_board=[account()])
    runner = DiscoveryRunner(
        analysis_data=data, config=DiscoveryConfig(validation_mode="exploratory"), role_client=object()
    )
    resumed = runner._prepare_resume(state)
    assert resumed["prediction_registry"]
    assert all(p["registration_kind"] == "retrospective" for p in resumed["prediction_registry"])
    assert runner.config.validation_mode == "strict"
    assert resumed["model_board"][0]["leadership_basis"] == "none"


# Research directions
# Discovery frontier tests.


def test_empty_landscape_curation_stays_uncommitted_and_recurates_from_full_handoff(
    tmp_path,
):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    curator_payloads = []

    class Roles:
        def invoke(self, role, payload):
            if role == "landscape_curator":
                curator_payloads.append(payload)
                return {
                    "landscape_summary": "Curated.",
                    "observations": [],
                    "coverage_updates": [],
                }
            return {}

    long_summary = "full-landscape-detail " * 220
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_react_analyses=1, literature_checks=0),
        role_client=Roles(),
        analysis_runner=lambda *_args, **_kwargs: {
            "status": "complete",
            "summary": long_summary,
            "artifact_ids": ["landscape-artifact"],
            "published_result_ids": [],
        },
    )
    state = start_discovery_run(analysis_data, runner.config)
    state["scope_map"] = {
        "experiment_summary": "experiment",
        "assays": [],
        "cross_assay_questions": [],
        "unknowns": [],
    }

    assert runner._run_landscape_exploration(state) is True
    persisted = json.loads((Path(state["run_dir"]) / "state.json").read_text())
    assert persisted["landscape_findings"] == {}
    assert persisted["landscape_curation_pending"] is True
    assert runner._run_landscape_exploration(state) is True
    assert len(curator_payloads) == 2

    supplied = curator_payloads[0]["landscape_analysis"]["surveys"][0]["summary"]
    stored = json.loads((Path(state["run_dir"]) / "landscape_plan.json").read_text())[0]["result"]["summary"]
    assert supplied == long_summary
    assert len(stored) == 2000


def test_branch_hypothesis_priority_has_parent_and_medium_floor():
    from core.discovery import _ensure_hypothesis_theme_links

    parent = {
        "id": "parent",
        "claim": "parent claim",
        "priority": "high",
        "theme_id": "theme",
    }
    branch = {
        "id": "branch-1",
        "source_hypothesis_id": "parent",
        "action": "rival",
        "priority": "low",
    }
    proposed = [
        {
            "id": "child",
            "claim": "child claim",
            "priority": "low",
            "origin_branch_id": "branch-1",
        }
    ]

    _themes, linked = _ensure_hypothesis_theme_links(
        [{"id": "theme", "priority": "high"}],
        proposed,
        existing_hypotheses=[parent],
        pending_branches=[branch],
    )

    assert linked[0]["parent_id"] == "parent"
    assert linked[0]["priority"] == "high"


_GRIN2A_DESIGN = {
    "experimental_factors": {
        "genotype": ["wild type", "Grin2a heterozygous", "Grin2a homozygous knockout"],
        "paired_phase": ["pre_object_baseline", "object_present_post_introduction"],
        "required_interaction": "genotype by paired_phase",
    }
}


def _frontier_hypothesis(hypothesis_id, claim, contrasted, **overrides):
    entry = {
        "id": hypothesis_id,
        "claim": claim,
        "biological_process": "locomotion",
        "scientific_rationale": "landscape pattern",
        "source_basis": ["data_observation"],
        "alternative_explanations": ["time"],
        "predictions": [
            {
                "prediction": claim,
                "expected_pattern": "positive",
                "falsifying_pattern": "null",
                "modalities": ["tracking"],
            }
        ],
        "falsifying_result": "null interval",
        "interpretation_limits": "fixed order",
        "priority": "high",
        "level": "primary",
        "estimand_type": "main_effect",
        "contrasted_factors": list(contrasted),
        "scientific_importance": 4,
    }
    entry.update(overrides)
    return entry


def test_goal_factors_come_from_the_design_and_classify_hypotheses(monkeypatch):
    from core import discovery
    from core.discovery import _annotate_goal_alignment, _goal_design_factors

    monkeypatch.setattr(discovery, "get_experiment_design", lambda data: _GRIN2A_DESIGN)
    goal = "Identify robust ways in which Grin2a genotype shapes mouse behavior."
    factors = _goal_design_factors(goal, {})
    assert list(factors) == ["genotype"]
    assert _goal_design_factors("Describe locomotion.", {}) == {}

    hypotheses = [
        _frontier_hypothesis(
            "h_phase",
            "The paired phase transition raises upper-tail speed irrespective of genotype.",
            ["paired_phase"],
        ),
        _frontier_hypothesis(
            "h_interaction",
            "Knockout blunts the phase increase.",
            ["genotype", "paired_phase"],
            estimand_type="interaction",
        ),
        _frontier_hypothesis(
            "h_undeclared",
            "Knockout mice spend more time close to the object.",
            [],
            priority="medium",
        ),
        _frontier_hypothesis(
            "h_low",
            "Phase reduces pose switching.",
            ["paired_phase"],
            priority="low",
        ),
    ]

    off_goal = _annotate_goal_alignment(hypotheses, factors)

    assert off_goal == ["h_phase"]
    assert [item["goal_alignment"] for item in hypotheses] == [
        "context",
        "primary",
        "primary",
        "context",
    ]
    assert _annotate_goal_alignment(hypotheses, factors, exempt_estimands={"main_effect"}) == []


def test_initial_frontier_is_anchored_to_the_goal_factor(tmp_path, monkeypatch):
    from core import discovery
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    monkeypatch.setattr(discovery, "get_experiment_design", lambda data: _GRIN2A_DESIGN)
    hypothesis_payloads = []
    frontier = [
        _frontier_hypothesis("h_speed_phase", "Phase raises speed in every genotype.", ["paired_phase"]),
        _frontier_hypothesis(
            "h_edge_phase", "Phase raises edge allocation.", ["paired_phase"], scientific_importance=2
        ),
        _frontier_hypothesis(
            "h_pose_phase", "Phase reduces pose switching.", ["paired_phase"], scientific_importance=3
        ),
        _frontier_hypothesis(
            "h_ko_speed",
            "Knockout blunts the phase increase in speed.",
            ["genotype", "paired_phase"],
            estimand_type="interaction",
        ),
    ]

    class Roles:
        def invoke(self, role, payload):
            if role == "hypothesis":
                hypothesis_payloads.append(payload)
                return {"themes": [], "hypotheses": [dict(item) for item in frontier]}
            return {}

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    config = DiscoveryConfig(
        goal="Identify robust ways in which Grin2a genotype shapes mouse behavior.",
        max_rounds=1,
        max_react_analyses=2,
        literature_checks=0,
    )
    runner = DiscoveryRunner(analysis_data=analysis_data, config=config, role_client=Roles())
    state = start_discovery_run(analysis_data, config)

    runner._prepare_hypothesis_frontier(state, 1)

    assert hypothesis_payloads[0]["goal_factors"] == [
        {"factor": "genotype", "levels": _GRIN2A_DESIGN["experimental_factors"]["genotype"]}
    ]
    correction = hypothesis_payloads[1]["goal_anchoring_correction"]
    assert correction["off_goal_hypothesis_ids"] == ["h_speed_phase", "h_edge_phase", "h_pose_phase"]
    assert correction["allowed_context_hypotheses"] == 1
    priorities = {item["id"]: item["priority"] for item in state["hypotheses"]}
    assert priorities == {
        "h_speed_phase": "high",
        "h_edge_phase": "low",
        "h_pose_phase": "low",
        "h_ko_speed": "high",
    }
    anchoring = state["goal_anchoring"]
    assert anchoring["corrected_frontier"] is True
    assert anchoring["demoted_hypothesis_ids"] == ["h_pose_phase", "h_edge_phase"]
    assert {item["id"]: item["goal_alignment"] for item in state["hypotheses"]}["h_ko_speed"] == "primary"


def test_planner_cap_counts_hypotheses_and_missing_components_are_requested():
    from core.discovery import _normalize_analysis_tasks, _unplanned_closure_components

    hypotheses = [{"id": "h1", "claim": "c1"}, {"id": "h2", "claim": "c2"}]
    primary = _task("h1-primary")
    sensitivity = _task("h1-sens", depends_on=["h1-primary"])
    other = _task("h2-primary", hypothesis_id="h2")
    rejections = []

    kept = _normalize_analysis_tasks(
        [primary, sensitivity, other],
        hypotheses,
        max_tasks=8,
        max_hypotheses=1,
        rejections=rejections,
    )

    assert [task["id"] for task in kept] == ["h1-primary", "h1-sens"]
    assert rejections == [
        {"task_id": "h2-primary", "reason": "hypothesis_cap_exceeded", "max_new_hypotheses": 1}
    ]

    state = {
        "definitions": [
            {
                "term": "upper speed",
                "hypothesis_ids": ["h1"],
                "required_decision_components": [
                    {
                        "id": "primary",
                        "description": "main contrast",
                        "component_type": "primary",
                        "required_for_closure": True,
                    },
                    {
                        "id": "coverage",
                        "description": "coverage sensitivity",
                        "component_type": "sensitivity",
                        "required_for_closure": True,
                    },
                ],
            }
        ],
        "analysis_tasks": [
            _task(
                "h1-primary",
                definition_terms=["upper speed"],
                decision_component_ids=["primary"],
            )
        ],
    }
    assert [item["component_id"] for item in _unplanned_closure_components(state, {"h1"})] == ["coverage"]
    assert _unplanned_closure_components(state, set()) == []


def test_planner_is_asked_to_complete_the_closure_set_in_the_same_round(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    planner_payloads = []

    class Roles:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {
                    "definitions": [
                        {
                            "term": "upper speed",
                            "definition": "90th percentile body-center speed over [0,900) s.",
                            "status": "frozen",
                            "rationale": "convention",
                            "hypothesis_ids": ["h1"],
                            "source_artifact_ids": [],
                            "exact_protocol_reuse": False,
                            "applicability_required": False,
                            "minimum_eligible_fraction": 0.8,
                            "recompile_of": "",
                            "required_decision_components": [
                                {
                                    "id": "phase_main",
                                    "description": "main contrast",
                                    "component_type": "primary",
                                    "required_for_closure": True,
                                },
                                {
                                    "id": "coverage_check",
                                    "description": "coverage sensitivity",
                                    "component_type": "sensitivity",
                                    "required_for_closure": True,
                                },
                            ],
                        }
                    ]
                }
            if role == "hypothesis":
                return {"hypotheses": [{"id": "h1", "claim": "claim", "priority": "high"}]}
            if role == "analysis_planner":
                planner_payloads.append(payload)
                if "closure_set_completion" in payload:
                    return {
                        "tasks": [
                            _task(
                                "h1-coverage",
                                depends_on=["h1-primary"],
                                definition_terms=["upper speed"],
                                decision_component_ids=["coverage_check"],
                            )
                        ],
                        "triage": [],
                    }
                return {
                    "tasks": [
                        _task(
                            "h1-primary",
                            definition_terms=["upper speed"],
                            decision_component_ids=["phase_main"],
                        )
                    ],
                    "triage": [],
                }
            if role == "director":
                return {"next_directions": []}
            if role == "synthesis":
                return {"report": "# Report"}
            return {}

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(
            validation_mode="strict", max_rounds=1, max_react_analyses=4, literature_checks=0
        ),
        role_client=Roles(),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "done",
            "artifact_ids": ["result"],
        },
    )

    result = runner.run()

    assert planner_payloads[0]["max_new_hypotheses"] == planner_payloads[0]["max_new_tasks"] // 4
    completion = planner_payloads[1]["closure_set_completion"]
    assert [item["component_id"] for item in completion] == ["coverage_check"]
    statuses = {task["id"]: task["status"] for task in result["analysis_tasks"]}
    assert statuses == {"h1-primary": "complete", "h1-coverage": "complete"}


def test_model_board_counts_open_hypotheses_with_directional_evidence():
    from core.discovery import _score_model_consistency

    board = [
        {
            "id": "gain",
            "status": "viable",
            "explains": ["h_open", "h_closed"],
            "discriminating_predictions": [
                {"hypothesis_id": "h_open", "predicted_verdict": "supported"},
                {"hypothesis_id": "h_closed", "predicted_verdict": "supported"},
                {"hypothesis_id": "h_null", "predicted_verdict": "supported"},
            ],
        }
    ]
    hypotheses = [
        {
            "id": "h_open",
            "verdict": "inconclusive",
            "closure_status": "open",
            "directional_status": "supports_prediction",
        },
        {"id": "h_closed", "verdict": "contradicted", "closure_status": "closed_evidence"},
        {"id": "h_null", "verdict": "not_supported", "closure_status": "closed_evidence"},
    ]

    scored = _score_model_consistency(board, hypotheses, 3)

    consistency = scored[0]["consistency"]
    assert consistency["directionally_tested"] == 2
    assert consistency["directionally_consistent"] == 1
    assert consistency["directionally_inconsistent"] == 1
    assert consistency["provisional_tested"] == 1
    assert consistency["directional_total"] == 2
    assert scored[0]["status"] == "weakened"


def test_role_calls_are_recorded_at_every_trace_level_except_off(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    class Roles:
        def invoke(self, role, payload):
            return {"hypotheses": [{"id": "h1"}, {"id": "h2"}], "report": "x" * 500}

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    records = {}
    for trace_level in ("errors", "full", "off"):
        config = DiscoveryConfig(
            max_rounds=1, max_react_analyses=1, literature_checks=0, trace_level=trace_level
        )
        runner = DiscoveryRunner(analysis_data=analysis_data, config=config, role_client=Roles())
        state = start_discovery_run(analysis_data, config)
        runner._active_state = state
        runner._invoke_role("hypothesis", {"goal": "g"})
        ledger = Path(state["run_dir"]) / "role_calls.jsonl"
        records[trace_level] = (
            [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
            if ledger.exists()
            else []
        )

    assert records["off"] == []
    compact = records["errors"][0]
    assert compact["role"] == "hypothesis"
    assert compact["output"]["hypotheses"] == {"count": 2, "ids": ["h1", "h2"]}
    assert len(compact["output"]["report"]) == 300
    assert "payload" not in compact
    full = records["full"][0]
    assert full["payload"] == {"goal": "g"}
    assert full["output"]["report"] == "x" * 500


def test_landscape_fork_carries_full_source_records_and_files(tmp_path):
    from core import discovery as discovery_module
    from core import state_store
    from core.derived_artifact_registry import (
        derived_artifact_validation_issues,
        get_derived_artifact,
        register_derived_artifact,
    )
    from core.discovery import (
        DiscoveryConfig,
        start_discovery_from_landscape,
        start_discovery_run,
    )
    from core.discovery_contracts import artifact_satisfies_contract

    source_root = tmp_path / "source"
    source_data = {"experiment_root": str(source_root), "analysis_context": {}}
    config = DiscoveryConfig(max_react_analyses=10, max_rounds=2)
    source = start_discovery_run(source_data, config, run_id="source-run")
    table = source_root / "derived" / "landscape" / "table.csv"
    table.parent.mkdir(parents=True)
    table.write_text("animal_id,value\na,1\n", encoding="utf-8")
    full_record = register_derived_artifact(
        source_data,
        "landscape-artifact",
        artifact_type="animal_table",
        paths={"table": str(table)},
        parameters={"threshold": 0.4},
        qa_status="PASS",
    )
    source["scope_map"] = {"domains": [{"id": "paired/movement"}]}
    source["observations"] = [
        {
            "id": "obs-1",
            "domain": "paired/movement",
            "observation": "A movement pattern.",
            "evidence_status": "complete",
            "source_analysis_id": "survey-1",
            "artifact_ids": ["landscape-artifact"],
            "published_result_ids": ["landscape-result"],
        }
    ]
    source["landscape_findings"] = {
        "status": "complete",
        "breadth_gate": {"passed": True},
        "observation_ids": ["obs-1"],
        "artifact_ids": ["landscape-artifact"],
        "coverage_updates": [],
    }
    discovery_module._checkpoint_discovery_state(source)
    source_dir = source_root / "long_term_memory" / "discovery" / "source-run"
    (source_dir / "landscape_plan.json").write_text(
        json.dumps([{"id": "survey-1", "status": "complete", "attempts": 1, "analysis_slots_used": 1}]),
        encoding="utf-8",
    )
    checkpoint_dir = source_dir / "worker_checkpoints" / "landscape_survey-1"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "attempt-001.json").write_text(
        json.dumps(
            {
                "exports": {
                    "published_results": [{"id": "landscape-result", "data": {"x": 1}}],
                    "derived_artifacts": [
                        {
                            "id": "landscape-artifact",
                            "qa_status": "PASS",
                            "record_path": full_record["record_path"],
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    target_root = tmp_path / "target"
    target_data = {"experiment_root": str(target_root), "analysis_context": {}}
    forked = start_discovery_from_landscape(
        target_data,
        config,
        source_run_dir=source_dir,
        excluded_definition_ids=[],
        run_id="forked-run",
    )

    imported = get_derived_artifact(target_data, "landscape-artifact")
    imported_table = Path(imported["paths"]["table"])
    assert imported_table.is_file()
    assert imported_table.is_relative_to(target_root)
    assert imported["columns"] == ["animal_id", "value"]
    assert imported["parameters"] == {"threshold": 0.4}
    assert imported["source_record_path"] == full_record["record_path"]
    assert forked["landscape_import"]["artifact_file_warnings"] == []
    assert (
        artifact_satisfies_contract(
            target_data,
            {
                "artifact_id": "landscape-artifact",
                "artifact_type": "animal_table",
                "required_columns": ["animal_id"],
                "parameters": {"threshold": 0.4},
            },
        )["id"]
        == "landscape-artifact"
    )
    assert derived_artifact_validation_issues(target_data) == []

    orphan_path = target_root / "long_term_memory" / "derived" / "registry" / "orphan.json"
    orphan = {
        "id": "orphan",
        "status": "complete",
        "qa_status": "PASS",
        "record_path": str(orphan_path),
        "paths": None,
    }
    orphan_path.write_text(json.dumps(orphan), encoding="utf-8")
    state_store.memory(target_data)["derived_artifacts"]["orphan"] = orphan
    assert [item["type"] for item in derived_artifact_validation_issues(target_data)] == ["missing_paths"]


def test_hypothesis_admission_preserves_breadth_and_advances_after_closure(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path)},
        config=DiscoveryConfig(parallel_analyses=1, max_react_analyses=10),
        role_client=object(),
    )
    state = {
        "hypotheses": [
            {"id": "h1", "priority": "high", "closure_status": "open"},
            {"id": "h2", "priority": "medium", "closure_status": "open"},
        ]
    }
    assert runner._admit_hypothesis_frontier(state) == ["h1"]
    assert state["hypothesis_admission"]["queued_ids"] == ["h2"]
    assert runner._admit_hypothesis_frontier(state) == []
    state["hypotheses"][0]["closure_status"] = "closed_design"
    assert runner._admit_hypothesis_frontier(state) == ["h2"]
    assert len(state["hypotheses"]) == 2


def test_preparation_admission_reserves_entire_dependency_chain(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path)},
        config=DiscoveryConfig(max_react_analyses=2),
        role_client=object(),
    )
    prep = {"id": "prep", "task_type": "data_preparation", "status": "pending", "synthesized_for": "decision"}
    other = {"id": "other", "task_type": "data_preparation", "status": "pending"}
    decision = {
        "id": "decision",
        "decision_role": "decisive",
        "status": "pending",
        "depends_on": ["prep", "other"],
    }
    runner._active_state = {"analysis_tasks": [prep, other, decision]}
    assert not runner._claim_analysis_slot("preparation", task=prep)
    assert runner._analyses_used == 0
    runner._max_react_analyses = 3
    assert runner._claim_analysis_slot("preparation", task=prep)
    assert runner._reserved_decisive_task_ids == {"other", "decision"}
    prep["status"] = "complete"
    assert runner._claim_analysis_slot("preparation", task=other)
    other["status"] = "complete"
    assert runner._claim_analysis_slot("decisive", task=decision)
    other["status"] = "pending"
    saved_state = runner._active_state
    runner._active_state = None
    runner._rebuild_materialization_reservations(saved_state)
    assert runner._reserved_decisive_task_ids == {"other", "decision"}


# Reports


def _make_run(tmp_path: Path, *, with_figures: bool = True) -> Path:
    experiment_root = tmp_path / "MyExperiment"
    run_dir = experiment_root / "long_term_memory" / "discovery" / "discovery-test-run"
    run_dir.mkdir(parents=True)
    state = {
        "run_id": "discovery-test-run",
        "status": "complete",
        "started_at": "2026-08-20T10:00:00+00:00",
        "updated_at": "2026-08-20T11:00:00+00:00",
        "completion": {
            "outcome": "complete_with_limitations",
            "limitations": ["one contrast was design-limited"],
        },
        "config": {
            "profile": "high",
            "max_rounds": 6,
            "max_react_analyses": 24,
            "goal": "Find the phenotype.",
        },
        "rounds": [
            {
                "round": 1,
                "analyses": [
                    {
                        "task_id": "test_speed_difference",
                        "hypothesis_id": "h1",
                        "result": {
                            "status": "complete",
                            "artifact_ids": ["speed_profiles_v1_artifacts"],
                        },
                    },
                ],
            }
        ],
        "analysis_tasks": [
            {
                "id": "test_speed_difference",
                "hypothesis_ids": ["h1"],
                "question": "Does Group B move more than Group A?",
                "task_type": "inferential",
                "decision_role": "decisive",
                "status": "complete",
                "result": {
                    "status": "complete",
                    "artifact_ids": ["speed_profiles_v1_artifacts"],
                },
            }
        ],
        "research_themes": [
            {
                "id": "theme_locomotion",
                "question": "How does the manipulation alter locomotor organization?",
                "biological_scope": "locomotion",
            }
        ],
        "hypotheses": [
            {
                "id": "h1",
                "claim": "Group B moves more.",
                "verdict": "supported",
                "confidence": "high",
                "priority": "high",
                "theme_id": "theme_locomotion",
                "origin": "landscape_generated",
                "evidence": [{"evidence_tier": "held_out", "direction": "supports"}],
            },
            {
                "id": "h2",
                "claim": "Group A is unaffected.",
                "verdict": "untested",
                "confidence": "low",
                "priority": "high",
                "theme_id": "theme_locomotion",
                "parent_id": "h1",
                "origin": "round_generated",
            },
        ],
    }
    (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
    (run_dir / "final_report.md").write_text(
        "# Discovery Report\n\n## Findings\n\nGroup B moved more (`speed_profiles_v1`).\n\n"
        "| Assay | Result |\n|---|---|\n| OFT | signal |\n",
        encoding="utf-8",
    )
    artifacts = []
    if with_figures:
        import cv2

        figure_dir = experiment_root / "derived_artifacts" / "speed_profiles"
        figure_dir.mkdir(parents=True)
        referenced = figure_dir / "speeds.png"
        unrelated = figure_dir / "unrelated.png"
        image = np.full((40, 60, 3), 200, dtype=np.uint8)
        cv2.imwrite(str(referenced), image)
        cv2.imwrite(str(unrelated), image)
        artifacts = [
            {
                "label": "speed_profiles_v1",
                "key": "plot",
                "path": str(referenced),
                "exists": True,
                "qa_status": "PASS",
            },
            {"label": "some_other_thing_v9", "key": "plot", "path": str(unrelated), "exists": True},
        ]
    (experiment_root / "long_term_memory" / "artifacts.json").write_text(
        json.dumps({"artifacts": artifacts}), encoding="utf-8"
    )
    return run_dir


def test_report_html_contains_overview_ledger_and_referenced_figures(tmp_path):
    from core.discovery_report import build_discovery_report_html

    run_dir = _make_run(tmp_path)

    html_path = build_discovery_report_html(run_dir)

    text = html_path.read_text(encoding="utf-8")
    assert html_path.name == "final_report.html"
    assert "MyExperiment" in text
    assert "discovery-test-run" in text
    assert "1 of 24" in text
    assert "Group B moves more." in text
    assert "complete_with_limitations" in text
    assert "one contrast was design-limited" in text
    assert "verdict-supported" in text
    assert "How does the manipulation alter locomotor organization?" in text
    assert "organizational theme (no verdict)" in text
    assert "held_out" in text
    assert "child of h1" in text
    assert "<table>" in text and "OFT" in text
    assert text.count("data:image/png;base64,") == 2
    assert "Hypothesis evidence synthesis" in text
    assert "assembled from completed registered evidence without recomputation" in text
    synthesis_path = run_dir / "hypothesis_evidence_figures" / "h1_evidence_synthesis.png"
    assert synthesis_path.exists()
    manifest = json.loads(
        (run_dir / "hypothesis_evidence_figures" / "manifest.json").read_text(encoding="utf-8")
    )
    assert [item["hypothesis_id"] for item in manifest["figures"]] == ["h1"]
    assert "speed_profiles_v1" in text
    assert "some_other_thing_v9" not in text


def test_report_html_without_figures_or_registry(tmp_path):
    from core.discovery_report import build_discovery_report_html

    run_dir = _make_run(tmp_path, with_figures=False)

    text = build_discovery_report_html(run_dir).read_text(encoding="utf-8")

    assert "data:image" not in text
    assert "Hypothesis evidence ledger" in text


def test_generate_discovery_report_survives_pdf_failure(tmp_path, monkeypatch):
    import core.discovery_report as discovery_report

    run_dir = _make_run(tmp_path, with_figures=False)

    def _broken(html_path, pdf_path):
        raise RuntimeError("no renderer here")

    monkeypatch.setattr(discovery_report, "render_pdf", _broken)

    outputs = discovery_report.generate_discovery_report(run_dir)

    assert Path(outputs["html_path"]).exists()
    assert outputs["pdf_path"] is None
    assert "no renderer" in outputs["pdf_error"]


def test_render_pdf_produces_a_real_pdf(tmp_path):
    from core.discovery_report import build_discovery_report_html, render_pdf

    run_dir = _make_run(tmp_path)
    html_path = build_discovery_report_html(run_dir)

    pdf_path = render_pdf(html_path, run_dir / "final_report.pdf")

    data = pdf_path.read_bytes()
    assert data.startswith(b"%PDF")
    assert len(data) > 5_000


def test_report_labels_optional_validation_as_recommended(tmp_path):
    from core.discovery_report import build_discovery_report_html

    run = _make_run(tmp_path, with_figures=False)
    state = json.loads((run / "state.json").read_text())
    state["config"]["validation_mode"] = "exploratory"
    state["robustness_recommendations"] = [
        {
            "hypothesis_id": "h1",
            "alternative_kind": "shared_driver",
            "rationale": "Check sensitivity to <speed>.",
        }
    ]
    (run / "state.json").write_text(json.dumps(state))
    html = build_discovery_report_html(run).read_text()
    assert "exploratory" in html
    assert "not evidence of completed validation" in html
    assert "&lt;speed&gt;" in html
