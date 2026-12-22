"""Decision gates, statistics and alternative explanations."""

import copy
import json

import pytest

from core.discovery_result import format_result_block
from core.discovery_statistics import compile_validation_policy

from .builders import _adjusted_component, _contract, _edge_definition, _task

# Decision gates
# Discovery decision gates tests.


def test_underpowered_decisive_task_runs_with_interpretation_guards():
    from core.discovery import (
        _bind_frozen_definition_protocols,
        _task_decision_contract_issues,
        _task_decision_contract_warnings,
    )

    task = _task()
    assert _task_decision_contract_issues(task) == []
    warnings = _task_decision_contract_warnings(task)
    assert "minimum_detectable_effect_exceeds_meaningful_effect" in warnings
    assert "expected_interval_too_wide_for_meaningful_effect" in warnings

    rejections = []
    bound = _bind_frozen_definition_protocols([task], [], rejections)

    assert rejections == []
    assert [item["id"] for item in bound] == ["t1"]
    contract = bound[0]["decision_contract"]
    assert contract["null_interpretable"] is False
    assert contract["verdict_rule"] == "prespecified_decision_rule"
    assert set(warnings) <= set(contract["precision_warnings"])


def test_estimation_only_is_a_valid_decisive_task_and_new_data_is_not():
    from core.discovery import (
        _bind_frozen_definition_protocols,
        _task_decision_contract_issues,
    )

    estimation = _task(
        decision_contract=_contract(
            resolution="estimation_only",
            decision_structure="estimation",
            error_control="estimation_only",
        )
    )
    assert _task_decision_contract_issues(estimation) == []
    bound = _bind_frozen_definition_protocols([estimation], [], [])
    assert bound[0]["decision_contract"]["verdict_rule"] == ("interval_vs_meaningful_effect")

    new_data = _task(decision_contract=_contract(resolution="requires_new_data"))
    assert "decisive_task_requires_new_data" in _task_decision_contract_issues(new_data)
    compound = _task(decision_contract=_contract(contrast_count=4))
    assert "compound_contrasts_declared_as_single_decision" in (_task_decision_contract_issues(compound))
    assert _task_decision_contract_issues(_task(decision_contract=None)) == ["missing_decision_contract"]


def test_familywise_conjunction_is_a_warning_not_a_rejection():
    from core.discovery import (
        _task_decision_contract_issues,
        _task_decision_contract_warnings,
    )

    task = _task(
        decision_contract=_contract(
            contrast_count=4,
            direction="greater",
            decision_structure="conjunction",
            error_control="familywise",
        )
    )
    assert _task_decision_contract_issues(task) == []
    assert "directional_conjunction_prefer_intersection_union" in (_task_decision_contract_warnings(task))


def test_protocol_binding_keeps_the_compiler_rule_and_is_idempotent():
    from core.discovery import _freeze_definition_batch

    compiler_rule = "Median speed per animal over the common support, contrasted by group."
    payload = {"primitives": ["body-center smoothing", "arena normalization"]}
    frozen, warnings = _freeze_definition_batch(
        [],
        [
            {
                "term": "group speed contrast",
                "definition": compiler_rule,
                "rationale": "prospective convention",
                "canonical_protocol_artifact_id": "locomotor_protocol_v1",
                "canonical_protocol_payload": payload,
                "protocol_binding": "primitives",
            }
        ],
    )
    assert warnings == []
    definition = frozen[0]
    assert definition["definition"].startswith(compiler_rule)
    assert "locomotor_protocol_v1" in definition["definition"]
    assert definition["compiler_definition"] == compiler_rule
    assert definition["preflight"]["status"] == "passed"

    refrozen, _ = _freeze_definition_batch(frozen, [])
    assert refrozen[0]["definition"] == definition["definition"]
    assert refrozen[0]["definition_hash"] == definition["definition_hash"]

    exact, _ = _freeze_definition_batch(
        [],
        [
            {
                "term": "opportunity enrichment",
                "definition": "Apply the accepted opportunity protocol.",
                "rationale": "exact reuse",
                "canonical_protocol_artifact_id": "opportunity_protocol_v2",
                "canonical_protocol_payload": payload,
                "protocol_binding": "exact",
            }
        ],
    )
    assert exact[0]["definition"].startswith(
        "Apply accepted protocol artifact `opportunity_protocol_v2` exactly."
    )
    assert exact[0]["preflight"]["status"] == "accepted_protocol_reuse"
    assert exact[0]["applicability_required"] is False


def test_provenance_binds_only_protocols_the_compiler_cited(tmp_path):
    from core.derived_artifact_registry import register_derived_artifact
    from core.discovery_contracts import bind_definition_provenance

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    protocol = tmp_path / "route_protocol_v1.json"
    protocol.write_text(json.dumps({"grid": "20x20"}), encoding="utf-8")
    register_derived_artifact(
        analysis_data,
        "route_protocol_v1",
        artifact_type="analysis_protocol",
        paths={"protocol": str(protocol)},
        qa_status="PASS",
    )
    hypotheses = [{"id": "h1", "origin_observation_ids": ["o1"]}]
    observations = [{"id": "o1", "artifact_ids": ["route_protocol_v1"]}]

    undeclared, warnings = bind_definition_provenance(
        [
            {
                "term": "elapsed-time speed slope",
                "definition": "Slope of speed over eligible one-second bins.",
                "hypothesis_ids": ["h1"],
                "source_artifact_ids": [],
                "exact_protocol_reuse": False,
                "applicability_required": False,
            }
        ],
        analysis_data=analysis_data,
        hypotheses=hypotheses,
        observations=observations,
    )
    assert warnings == []
    assert "canonical_protocol_artifact_id" not in undeclared[0]
    assert undeclared[0]["context_artifact_ids"] == ["route_protocol_v1"]
    assert undeclared[0]["protocol_binding"] == ""
    assert undeclared[0]["applicability_required"] is True

    declared, warnings = bind_definition_provenance(
        [
            {
                "term": "route reciprocity",
                "definition": "Directed transition reciprocity on the protocol grid.",
                "hypothesis_ids": ["h1"],
                "source_artifact_ids": ["route_protocol_v1"],
                "exact_protocol_reuse": False,
                "applicability_required": False,
            }
        ],
        analysis_data=analysis_data,
        hypotheses=hypotheses,
        observations=observations,
    )
    assert warnings == []
    assert declared[0]["canonical_protocol_artifact_id"] == "route_protocol_v1"
    assert declared[0]["protocol_binding"] == "primitives"

    exact, warnings = bind_definition_provenance(
        [
            {
                "term": "route reciprocity exact",
                "definition": "Apply the protocol.",
                "hypothesis_ids": ["h1"],
                "source_artifact_ids": ["route_protocol_v1"],
                "exact_protocol_reuse": True,
                "applicability_required": True,
            }
        ],
        analysis_data=analysis_data,
        hypotheses=hypotheses,
        observations=observations,
    )
    assert exact[0]["protocol_binding"] == "exact"


def test_untested_verdict_does_not_consume_the_decisive_follow_up():
    from core.discovery import _apply_evidence_updates

    hypothesis = {"id": "h1", "verdict": "untested", "closure_status": "open"}
    _apply_evidence_updates(
        [hypothesis],
        [{"hypothesis_id": "h1", "direction": "mixed", "verdict": "untested"}],
        1,
    )
    assert not hypothesis.get("decisive_evidence_count")
    _apply_evidence_updates(
        [hypothesis],
        [{"hypothesis_id": "h1", "direction": "mixed", "verdict": "inconclusive"}],
        2,
    )
    assert hypothesis["decisive_evidence_count"] == 1


def test_closure_reserve_is_shared_by_rounds_and_chain_continuation(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(max_rounds=6, max_react_analyses=18, parallel_analyses=3),
        role_client=object(),
        analysis_runner=lambda prompt, analysis_data, callbacks=None: {},
    )
    assert runner._closure_reserve(1, 18) == 3
    assert runner._closure_reserve(6, 5) == 0
    assert runner._closure_reserve(3, 1) == 1


def test_goal_coverage_requires_interaction_when_goal_asks_for_modulation():
    from core.discovery import _hypothesis_goal_coverage_issues

    goal = "Test whether the novel object modulates the effect of treatment on exploration."
    issues = _hypothesis_goal_coverage_issues(goal, [{"id": "h1", "estimand_type": "within_condition"}])
    assert issues == [
        "missing_main_effect_hypothesis",
        "missing_interaction_hypothesis",
    ]
    assert (
        _hypothesis_goal_coverage_issues(
            goal,
            [
                {"id": "h1", "estimand_type": "main_effect"},
                {"id": "h2", "estimand_type": "interaction"},
            ],
        )
        == []
    )
    assert _hypothesis_goal_coverage_issues("Describe locomotion.", []) == []


def test_budget_closure_is_a_limitation_not_a_truncation():
    from core.discovery import _discovery_completion

    state = {
        "hypotheses": [
            {
                "id": "h1",
                "claim": "claim",
                "priority": "high",
                "level": "primary",
                "verdict": "inconclusive",
                "closure_status": "closed_budget",
            }
        ],
        "analysis_tasks": [_task("h1-decision", "h1", status="complete", priority="high")],
        "design_triage": [],
        "landscape_findings": {"status": "complete"},
    }
    completion = _discovery_completion(state, deadline_reached=False, analysis_budget_exhausted=True)
    assert completion["status"] == "complete"
    assert completion["outcome"] == "complete_with_limitations"
    assert any("execution budget" in item for item in completion["limitations"])


def test_director_closure_updates_require_runtime_authority():
    from core.discovery import _apply_closure_updates

    hypotheses = [
        {
            "id": hypothesis_id,
            "claim": hypothesis_id,
            "verdict": verdict,
            "closure_status": "open",
        }
        for hypothesis_id, verdict in (
            ("unadjudicated", "supported"),
            ("adjudicated", "supported"),
            ("triaged", "untested"),
            ("untriaged", "untested"),
            ("budget", "supported"),
        )
    ]
    _apply_closure_updates(
        hypotheses,
        [
            {
                "hypothesis_id": "unadjudicated",
                "closure_status": "closed_evidence",
                "reason": "not adjudicated this round",
            },
            {
                "hypothesis_id": "adjudicated",
                "closure_status": "closed_evidence",
                "reason": "adjudicated this round",
            },
            {
                "hypothesis_id": "triaged",
                "closure_status": "closed_design",
                "reason": "formal triage exists",
            },
            {
                "hypothesis_id": "untriaged",
                "closure_status": "closed_design",
                "reason": "no formal triage exists",
            },
            {
                "hypothesis_id": "budget",
                "closure_status": "closed_budget",
                "reason": "the director cannot own the budget",
            },
        ],
        3,
        adjudicated_hypothesis_ids={"adjudicated", "budget"},
        triaged_hypothesis_ids={"triaged"},
    )

    by_id = {item["id"]: item for item in hypotheses}
    assert by_id["adjudicated"]["closure_status"] == "closed_evidence"
    assert by_id["triaged"]["closure_status"] == "closed_design"
    assert by_id["unadjudicated"]["closure_status"] == "open"
    assert by_id["untriaged"]["closure_status"] == "open"
    assert by_id["budget"]["closure_status"] == "open"


def test_synthesis_can_weaken_but_needs_resolved_evidence_to_upgrade():
    from core.discovery import _apply_verdict_reconciliation

    hypotheses = [
        {
            "id": "weakened",
            "claim": "claim",
            "verdict": "supported",
            "closure_status": "closed_evidence",
        },
        {
            "id": "unresolved-citation",
            "claim": "claim",
            "verdict": "confounded",
            "closure_status": "closed_evidence",
        },
        {
            "id": "resolved-citation",
            "claim": "claim",
            "verdict": "confounded",
            "closure_status": "closed_evidence",
        },
    ]
    _apply_verdict_reconciliation(
        hypotheses,
        [
            {
                "id": "weakened",
                "final_verdict": "inconclusive",
                "reason": "The final audit found unresolved ambiguity.",
                "published_result_ids": [],
            },
            {
                "id": "unresolved-citation",
                "final_verdict": "supported",
                "reason": "This cites a result that does not exist.",
                "published_result_ids": ["missing-result"],
            },
            {
                "id": "resolved-citation",
                "final_verdict": "supported",
                "reason": "A published sensitivity result excluded the confound.",
                "published_result_ids": ["published-result"],
            },
        ],
        published_result_ids={"published-result"},
    )

    by_id = {item["id"]: item for item in hypotheses}
    assert by_id["weakened"]["verdict"] == "inconclusive"
    assert by_id["weakened"]["closure_status"] == "awaiting_triage"
    assert by_id["unresolved-citation"]["verdict"] == "confounded"
    assert by_id["resolved-citation"]["verdict"] == "supported"
    assert by_id["resolved-citation"]["verdict_overturn_published_result_ids"] == ["published-result"]


def test_synthesis_recomputes_completion_after_weakening(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    class Roles:
        def invoke(self, role, payload):
            if role == "hypothesis":
                return {"hypotheses": [{"id": "h1", "claim": "A differs from B."}]}
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "analysis_planner":
                return {"tasks": [_task("h1-decision", "h1")]}
            if role == "director":
                return {
                    "evidence_updates": [
                        {
                            "hypothesis_id": "h1",
                            "direction": "supports",
                            "note": "The primary estimate excluded zero.",
                            "confidence": "medium",
                            "verdict": "supported",
                            "evidence_tier": "exploratory_same_data",
                        }
                    ],
                    "closure_updates": [],
                    "deflationary_checks": [
                        {
                            "hypothesis_id": "h1",
                            "source_task_id": "h1-decision",
                            "alternative_kind": "none",
                            "covariate": "",
                            "covariate_timing": "unknown",
                            "covariate_role": "unknown",
                            "method": "",
                            "rationale": "The estimate is already baseline-adjusted.",
                        }
                    ],
                    "next_directions": [],
                }
            if role == "theorist":
                return {"models": []}
            if role == "synthesis":
                return {
                    "report": "# Report",
                    "established_findings": [],
                    "verdict_reconciliation": [
                        {
                            "id": "h1",
                            "final_verdict": "inconclusive",
                            "overturns_ledger": True,
                            "reason": "The final audit found unresolved ambiguity.",
                            "published_result_ids": [],
                        }
                    ],
                }
            return {}

    def analysis_runner(prompt, analysis_data, callbacks=None):
        return {
            "status": "complete",
            "summary": "Completed.\n"
            + format_result_block(
                analysis_status="complete",
                evidence_disposition="eligible",
                applicability_status="passed",
                qa_impact="pass",
            ),
            "artifact_ids": ["result"],
            "published_result_ids": [],
        }

    result = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            max_rounds=1,
            max_react_analyses=2,
            parallel_analyses=1,
            literature_checks=0,
        ),
        role_client=Roles(),
        analysis_runner=analysis_runner,
    ).run()

    assert result["hypotheses"][0]["verdict"] == "inconclusive"
    assert result["completion"]["status"] == "partial"
    assert result["completion"]["hypothesis_decision_coverage"]["tested_inconclusive"] == ["h1"]


def test_parallel_decisions_count_once_per_hypothesis_per_round():
    from core.discovery import _apply_evidence_updates

    hypothesis = {"id": "h1", "verdict": "untested", "decisive_evidence_count": 0}
    updates = [
        {"hypothesis_id": "h1", "verdict": "inconclusive", "direction": "mixed"},
        {"hypothesis_id": "h1", "verdict": "supported", "direction": "supports"},
    ]
    _apply_evidence_updates([hypothesis], updates, 2)
    assert hypothesis["decisive_evidence_count"] == 1
    assert hypothesis["decisive_evidence_rounds"] == [2]
    _apply_evidence_updates([hypothesis], [updates[0]], 3)
    assert hypothesis["decisive_evidence_count"] == 2


def test_stop_reason_skips_round_loop_on_resume(tmp_path, monkeypatch):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    roles = []

    class Roles:
        def invoke(self, role, payload):
            roles.append(role)
            if role == "synthesis":
                return {
                    "report": "# Report",
                    "established_findings": [],
                    "verdict_reconciliation": [],
                }
            raise AssertionError(f"stopped run unexpectedly invoked {role}")

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=3, max_react_analyses=6, literature_checks=0),
        role_client=Roles(),
    )
    state = start_discovery_run(analysis_data, runner.config)
    state["status"] = "partial"
    state["stop_reason"] = "No executable scientific task remained."
    monkeypatch.setattr(
        runner,
        "_run_round",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("the round loop must remain stopped")),
    )

    result = runner.run(resume_state=state)

    assert roles == ["synthesis"]
    assert result["stop_reason"] == "No executable scientific task remained."


def test_pending_tasks_defer_for_closed_hypotheses_and_superseded_definitions():
    from core.discovery import _defer_unexecutable_analysis_tasks

    closed_task = _task("closed-task", "closed")
    superseded_definition_task = _task(
        "old-definition-task",
        "open",
        definition_terms=["old rule"],
    )
    completed_history = _task(
        "completed-history",
        "closed",
        status="timed_out",
    )
    state = {
        "hypotheses": [
            {
                "id": "closed",
                "claim": "closed",
                "verdict": "supported",
                "closure_status": "closed_evidence",
            },
            {
                "id": "open",
                "claim": "open",
                "verdict": "untested",
                "closure_status": "open",
            },
        ],
        "definitions": [
            {"term": "old rule", "superseded_by": "old rule v2"},
            {"term": "old rule v2"},
        ],
        "analysis_tasks": [closed_task, superseded_definition_task, completed_history],
        "design_triage": [],
    }

    changed = _defer_unexecutable_analysis_tasks(state, round_index=4)

    assert {item["id"]: item["deferred_reason"] for item in changed} == {
        "closed-task": "hypotheses_closed",
        "old-definition-task": "definition_superseded",
    }
    assert completed_history["status"] == "timed_out"


def test_task_cap_counts_chains_and_records_every_drop():
    from core.discovery import _drop_unschedulable_tasks, _normalize_analysis_tasks

    hypotheses = [{"id": "h1", "claim": "claim", "priority": "high"}]
    prep = _task(
        "prep",
        task_type="data_preparation",
        decision_role="prerequisite",
        decision_contract={},
    )
    decisive = _task("decide", depends_on=["prep"])
    extra = _task("extra")
    broken = _task("broken", deliverables=[])
    rejections = []

    kept = _normalize_analysis_tasks(
        [decisive, prep, extra, broken],
        hypotheses,
        max_tasks=1,
        rejections=rejections,
    )

    assert [task["id"] for task in kept] == ["decide", "prep"]
    assert {(item["task_id"], item["reason"]) for item in rejections} == {
        ("extra", "task_cap_exceeded"),
        ("broken", "missing_required_fields"),
    }

    ghost = _task("ghost", depends_on=["never-planned"])
    drops = []
    assert _drop_unschedulable_tasks([ghost], [], 3, rejections=drops) == []
    assert drops == [
        {
            "task_id": "ghost",
            "reason": "missing_dependency",
            "missing_dependency_ids": ["never-planned"],
        }
    ]


def test_pending_decision_task_never_completes_its_component():
    from core.discovery import _decision_component_status

    state = {
        "definitions": [
            {
                "term": "upper speed",
                "hypothesis_ids": ["h1"],
                "required_decision_components": [
                    {
                        "id": "phase_main",
                        "description": "main effect",
                        "component_type": "primary",
                        "required_for_closure": True,
                    }
                ],
            }
        ],
        "analysis_tasks": [
            {
                "id": "planned-only",
                "hypothesis_ids": ["h1"],
                "task_type": "inferential",
                "decision_role": "decisive",
                "definition_terms": ["upper speed"],
                "decision_component_ids": ["phase_main"],
                "status": "pending",
            }
        ],
    }

    assert [item["status"] for item in _decision_component_status(state)] == ["incomplete"]


def test_nonestimable_result_requires_durable_disposition(tmp_path):
    from core.discovery import (
        _apply_materialization_completion_contract,
        _apply_task_completion_contract,
        _decision_result_route,
    )

    task = {"task_type": "inferential", "output_contracts": [{"artifact_id": "unestimable-coefficients"}]}
    result = {
        "status": "complete",
        "summary": "Insufficient independent units.",
        "blocker_kind": "estimability",
        "evidence_disposition": "protocol_blocked",
    }
    missing = _apply_task_completion_contract(task, result)
    assert missing["status"] == "partial"
    result["published_result_ids"] = ["estimability-audit"]
    completed = _apply_materialization_completion_contract(
        task, _apply_task_completion_contract(task, result), {}
    )
    assert completed["terminal_disposition"] is True
    assert _decision_result_route(completed, task) == "protocol_blocked"


def test_resource_blocker_is_not_scientific_design_triage():
    from core.discovery import _decision_result_route

    result = {
        "status": "complete",
        "evidence_disposition": "protocol_blocked",
        "blocker_kind": "resource",
        "qa_impact": "pass",
        "artifact_ids": ["budget-audit"],
    }
    assert _decision_result_route(result) == "mechanical_retry"


def test_queued_hypothesis_cannot_bypass_admission_in_planner_output():
    from core.discovery import _normalize_analysis_tasks

    hypotheses = [{"id": "h1", "admission_status": "queued"}]
    rejections = []
    tasks = [
        {
            "id": "t1",
            "hypothesis_ids": ["h1"],
            "question": "A versus B?",
            "method": "permutation",
            "deliverables": ["table"],
            "success_criteria": ["published"],
        }
    ]
    assert _normalize_analysis_tasks(tasks, hypotheses, max_tasks=3, rejections=rejections) == []
    assert rejections[0]["reason"] == "invalid_hypothesis_links"


# Statistics


def _definition():
    return {
        "term": "activity",
        "definition": "Mean activity per animal",
        "hypothesis_ids": ["h1"],
        "required_decision_components": [
            {
                "id": "primary",
                "description": "Mean contrast",
                "component_type": "primary",
                "required_for_closure": True,
            },
            {
                "id": "validity",
                "description": "Valid tracking",
                "component_type": "construct_validation",
                "required_for_closure": True,
            },
            {
                "id": "influence",
                "description": "Leave-one-animal-out estimates",
                "component_type": "influence",
                "required_for_closure": True,
            },
            {
                "id": "all_conditions",
                "description": "Effect in every condition",
                "component_type": "sensitivity",
                "required_for_closure": True,
                "closure_basis": "claim_scope",
                "closure_rationale": "The claim explicitly applies to every condition.",
            },
        ],
    }


def test_exploratory_policy_retains_validity_and_claim_requirements():
    original = _definition()
    result = compile_validation_policy([original], "exploratory")[0]
    assert [c["required_for_closure"] for c in result["required_decision_components"]] == [
        True,
        True,
        False,
        True,
    ]
    assert original == _definition()
    strict = compile_validation_policy([original], "strict")[0]
    assert all(c["required_for_closure"] for c in strict["required_decision_components"])


def test_existing_frozen_requirements_are_never_weakened():
    definition = {**_definition(), "definition_hash": "already-frozen"}
    assert compile_validation_policy([definition], "exploratory") == [definition]
    definition = {**_definition(), "exact_protocol_reuse": True}
    assert compile_validation_policy([definition], "exploratory") == [definition]


def test_validation_config_round_trip_and_settings():
    from core.agent_runtime import discovery_config_from_settings
    from core.discovery import DiscoveryConfig

    assert DiscoveryConfig().normalized().validation_mode == "exploratory"
    config = DiscoveryConfig(profile="max", validation_mode="strict")
    assert DiscoveryConfig.from_dict(config.to_dict()).validation_mode == "strict"
    assert discovery_config_from_settings({"discovery/validation_mode": "strict"}).validation_mode == "strict"
    with pytest.raises(ValueError, match="validation mode"):
        DiscoveryConfig(validation_mode="unknown").normalized()


def test_optional_robustness_cannot_block_valid_primary_adjudication():
    from core.discovery import _guard_evidence_updates_for_decision_components

    original = _definition()
    original["required_decision_components"] = [
        original["required_decision_components"][0],
        original["required_decision_components"][2],
    ]
    state = {
        "definitions": compile_validation_policy([original], "exploratory"),
        "analysis_tasks": [
            {
                "id": "primary",
                "status": "complete",
                "definition_terms": ["activity"],
                "hypothesis_ids": ["h1"],
                "decision_component_ids": ["primary"],
                "result": {"status": "complete", "evidence_disposition": "eligible", "qa_impact": "pass"},
            },
        ],
    }
    updates = [{"hypothesis_id": "h1", "verdict": "supported", "direction": "supports"}]
    guarded, blocked = _guard_evidence_updates_for_decision_components(state, updates, [])
    assert not blocked and guarded[0]["verdict"] == "supported"
    state["definitions"] = compile_validation_policy([original], "strict")
    guarded, blocked = _guard_evidence_updates_for_decision_components(state, updates, [])
    assert blocked == {"h1"} and guarded[0]["verdict"] == "inconclusive"
    # Even an inconclusive verdict cannot bypass a required missing component.
    guarded, blocked = _guard_evidence_updates_for_decision_components(
        state, [{**updates[0], "verdict": "inconclusive"}], []
    )
    assert blocked == {"h1"}


def test_same_data_evidence_cannot_be_promoted_by_director():
    from core.discovery import _guard_evidence_updates_for_decision_components

    updates = [{"hypothesis_id": "h1", "verdict": "supported", "evidence_tier": "independent_replication"}]
    analyses = [{"hypothesis_ids": ["h1"], "evidence_tier": "exploratory_same_data"}]
    guarded, _ = _guard_evidence_updates_for_decision_components({}, updates, analyses)
    assert guarded[0]["evidence_tier"] == "exploratory_same_data"
    assert "no independently documented validation" in guarded[0]["note"]


def test_exploratory_inconclusive_result_closes_without_automatic_reanalysis():
    from core.discovery import _apply_closure_updates

    hypothesis = {
        "id": "h1",
        "verdict": "inconclusive",
        "closure_status": "awaiting_triage",
        "decisive_evidence_count": 1,
    }
    strict = copy.deepcopy(hypothesis)
    _apply_closure_updates(
        [hypothesis],
        [],
        1,
        adjudicated_hypothesis_ids={"h1"},
        triaged_hypothesis_ids=set(),
        validation="exploratory",
    )
    assert hypothesis["closure_status"] == "closed_evidence"
    _apply_closure_updates(
        [strict], [], 1, adjudicated_hypothesis_ids={"h1"}, triaged_hypothesis_ids=set(), validation="strict"
    )
    assert strict["closure_status"] == "open"


def test_exploratory_alternative_check_is_recorded_without_another_worker(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, _deflation_hold_reasons

    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path)}, config=DiscoveryConfig(), role_client=object()
    )
    state = {
        "config": runner.config.to_dict(),
        "hypotheses": [{"id": "h1", "verdict": "supported"}],
        "analysis_tasks": [],
    }
    check = {
        "hypothesis_id": "h1",
        "alternative_kind": "shared_driver",
        "covariate": "speed",
        "rationale": "May reflect overall movement.",
    }
    assert runner._ensure_deflationary_checks(state, {"deflationary_checks": [check]}, [], [], 1) == []
    assert state["robustness_recommendations"] == [check]
    assert state["hypotheses"][0]["deflationary_status"] == "recommended"
    assert not _deflation_hold_reasons(state)


@pytest.mark.parametrize("saved_mode", [None, "strict", "exploratory"])
def test_resume_preserves_saved_validation_policy(tmp_path, saved_mode):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    state = start_discovery_run(data, DiscoveryConfig(validation_mode=saved_mode or "strict"))
    if saved_mode is None:
        del state["config"]["validation_mode"]
    runner = DiscoveryRunner(
        analysis_data=data, config=DiscoveryConfig(validation_mode="exploratory"), role_client=object()
    )
    resumed = runner._prepare_resume(state)
    assert resumed["config"]["validation_mode"] == (saved_mode or "strict")
    assert runner.config.validation_mode == (saved_mode or "strict")


# Alternative explanations
# Discovery alternative explanations tests.


def _supported_state():
    source = _task(
        "h1-decision",
        status="complete",
        decision_contract=_contract(estimand="KO minus WT change in upper speed"),
        definition_terms=["upper speed"],
        definition_protocols=[{"term": "upper speed", "definition_hash": "abc"}],
        inputs=["animal-phase speed table"],
    )
    source["result"] = {"status": "complete", "summary": "supported", "artifact_ids": ["r"]}
    return {
        "run_dir": "",
        "hypotheses": [
            {
                "id": "h1",
                "claim": "Knockout blunts the phase increase.",
                "priority": "high",
                "verdict": "supported",
                "closure_status": "closed_evidence",
            }
        ],
        "analysis_tasks": [source],
    }


def test_deflationary_check_becomes_a_decisive_task_that_holds_closure():
    from core.discovery import (
        _apply_closure_updates,
        _deflation_pending_hypothesis_ids,
        _merge_analysis_tasks,
        _select_analysis_tasks,
        _synthesize_deflationary_tasks,
    )

    state = _supported_state()
    analyses = [{"task_id": "h1-decision", "hypothesis_ids": ["h1"], "result": {"status": "complete"}}]
    updates = [{"hypothesis_id": "h1", "direction": "supports", "verdict": "supported"}]
    check = {
        "hypothesis_id": "h1",
        "source_task_id": "h1-decision",
        "alternative_kind": "baseline_coupling",
        "covariate": "pre-object 90th percentile speed",
        "covariate_timing": "pre_exposure",
        "covariate_role": "confounder",
        "method": "Fit the change score on genotype with the pre-object level as a covariate.",
        "rationale": "Higher knockout baseline could compress the change.",
    }

    twins = _synthesize_deflationary_tasks(state, [check], analyses, updates, 1)

    assert len(twins) == 1
    twin = twins[0]
    assert twin["deflationary_of"] == "h1-decision"
    assert twin["depends_on"] == ["h1-decision"]
    assert twin["decision_role"] == "decisive"
    assert twin["definition_terms"] == ["upper speed"]
    adjustment = twin["decision_contract"]["adjustment_variables"][-1]
    assert adjustment["name"] == check["covariate"]
    assert adjustment["use"] == "sensitivity_only"
    assert twin["decision_contract"]["estimand"].endswith("conditioned on pre-object 90th percentile speed")
    assert state["deflationary_checks"][0]["task_id"] == twin["id"]
    assert _synthesize_deflationary_tasks(state, [check], analyses, updates, 1) == []

    state["analysis_tasks"] = _merge_analysis_tasks(state["analysis_tasks"], twins)
    pending = _deflation_pending_hypothesis_ids(state)
    assert pending == {"h1"}
    _apply_closure_updates(
        state["hypotheses"],
        [
            {
                "hypothesis_id": "h1",
                "closure_status": "closed_evidence",
                "reason": "done",
                "followup_kind": "none",
            }
        ],
        1,
        adjudicated_hypothesis_ids={"h1"},
        triaged_hypothesis_ids=set(),
        deflation_pending_hypothesis_ids=pending,
    )
    assert state["hypotheses"][0]["closure_status"] == "open"
    assert "deflationary check" in state["hypotheses"][0]["closure_reason"]

    selected = _select_analysis_tasks(state["analysis_tasks"], state["hypotheses"], 1, include_partial=True)
    assert [task["id"] for task in selected] == [twin["id"]]


def test_strict_deflationary_twin_runs_without_claiming_causal_explanation(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    director_payloads = []
    prompts = []

    class Roles:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {"id": "h1", "claim": "Knockout blunts the phase increase.", "priority": "high"}
                    ]
                }
            if role == "analysis_planner":
                return {"tasks": [_task("h1-decision")], "triage": []}
            if role == "director":
                director_payloads.append(payload)
                analyses = payload.get("analyses") or []
                if any(item.get("deflationary_of") for item in analyses):
                    return {
                        "evidence_updates": [
                            {
                                "hypothesis_id": "h1",
                                "direction": "contradicts",
                                "note": "The contrast vanished after baseline adjustment.",
                                "confidence": "medium",
                                "verdict": "confounded",
                                "evidence_tier": "exploratory_same_data",
                            }
                        ],
                        "closure_updates": [
                            {
                                "hypothesis_id": "h1",
                                "closure_status": "closed_evidence",
                                "reason": "confounded by baseline",
                                "followup_kind": "none",
                            }
                        ],
                        "next_directions": [],
                    }
                return {
                    "evidence_updates": [
                        {
                            "hypothesis_id": "h1",
                            "direction": "supports",
                            "note": "KO change is smaller.",
                            "confidence": "medium",
                            "verdict": "supported",
                            "evidence_tier": "exploratory_same_data",
                        }
                    ],
                    "closure_updates": [
                        {
                            "hypothesis_id": "h1",
                            "closure_status": "closed_evidence",
                            "reason": "supported",
                            "followup_kind": "none",
                        }
                    ],
                    "deflationary_checks": [
                        {
                            "hypothesis_id": "h1",
                            "source_task_id": "h1-decision",
                            "alternative_kind": "baseline_coupling",
                            "covariate": "pre-object speed",
                            "covariate_timing": "pre_exposure",
                            "covariate_role": "confounder",
                            "method": "Adjust the change score for the pre-object level.",
                            "rationale": "Baseline differs by genotype.",
                        }
                    ],
                    "next_directions": [],
                }
            if role == "synthesis":
                return {"report": "# Report"}
            return {}

    def analysis_runner(prompt, data, callbacks=None):
        prompts.append(prompt.splitlines()[0])
        return {"summary": "done", "artifact_ids": ["result"]}

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(
            validation_mode="strict", max_rounds=2, max_react_analyses=4, literature_checks=0
        ),
        role_client=Roles(),
        analysis_runner=analysis_runner,
    )

    result = runner.run()

    hypothesis = result["hypotheses"][0]
    twin = next(task for task in result["analysis_tasks"] if task.get("deflationary_of"))
    assert twin["status"] == "complete"
    assert any(line.startswith("# Goal: Does the registered result of h1-decision") for line in prompts)
    assert hypothesis["verdict"] == "inconclusive"
    assert hypothesis["closure_status"] == "closed_evidence"
    assert len(director_payloads) == 2
    assert result["deflationary_checks"][0]["covariate"] == "pre-object speed"
    assert result["rounds"][0]["hypotheses"] or result["rounds"][0]["analyses"]


def test_unlicensed_adjustment_is_downgraded_before_the_preflight_hash_is_stamped(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    prompts = []

    def analysis_runner(prompt, data, callbacks=None):
        prompts.append(prompt)
        if prompt.startswith("Discovery operational-definition applicability preflight"):
            return {
                "summary": "Eligibility computed.\n\n"
                + format_result_block(
                    analysis_status="complete",
                    evidence_disposition="technical_only",
                    qa_impact="pass",
                    applicability_status="passed",
                ),
                "artifact_ids": ["eligibility"],
            }
        return {"summary": "done", "artifact_ids": ["result"]}

    definition = {
        **_edge_definition(_adjusted_component("unknown", "association")),
        "rationale": "convention",
        "source_artifact_ids": [],
        "exact_protocol_reuse": False,
        "applicability_required": True,
        "minimum_eligible_fraction": 0.8,
        "recompile_of": "",
    }

    class Roles:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": [dict(definition)]}
            if role == "hypothesis":
                return {"hypotheses": [{"id": "h1", "claim": "claim", "priority": "high"}]}
            if role == "analysis_planner":
                return {
                    "tasks": [
                        _task(
                            "h1-decision",
                            definition_terms=["distance-adjusted edge allocation"],
                            decision_component_ids=["edge_phase_path_adjusted"],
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
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=4, literature_checks=0),
        role_client=Roles(),
        analysis_runner=analysis_runner,
    )

    result = runner.run()

    frozen = result["definitions"][0]
    component = frozen["required_decision_components"][0]
    assert component["adjustment_variables"][0]["use"] == "sensitivity_only"
    preflight_prompt = next(p for p in prompts if p.startswith("Discovery operational-definition"))
    stamped = preflight_prompt.split("Definition hash: ", 1)[1].splitlines()[0]
    assert stamped == frozen["definition_hash"]
    assert result["definition_preflights"][0]["candidate_hash"] == frozen["definition_hash"]
    assert "component_primary_adjustment_downgraded" in [
        item["type"] for item in result["definition_compile_warnings"]
    ]
    assert {task["id"]: task["status"] for task in result["analysis_tasks"]} == {"h1-decision": "complete"}


def _twin_task(role, timing, covariate="post-minus-pre path length"):
    return {
        "id": "deflate-h1-decision",
        "hypothesis_ids": ["h1"],
        "deflationary_of": "h1-decision",
        "deflationary_covariate": covariate,
        "decision_contract": {
            "adjustment_variables": [
                {
                    "name": covariate,
                    "timing": timing,
                    "causal_role": role,
                    "use": "sensitivity_only",
                    "rationale": "",
                }
            ]
        },
    }


def test_adjustment_attenuation_alone_never_establishes_a_causal_explanation():
    from core.discovery import _guard_deflationary_verdicts, _record_deflationary_status

    analyses = [
        {"task_id": "deflate-h1-decision", "hypothesis_ids": ["h1"], "deflationary_of": "h1-decision"}
    ]
    update = {"hypothesis_id": "h1", "direction": "contradicts", "verdict": "confounded", "note": "vanished."}

    def verdict_for(role, timing):
        return _guard_deflationary_verdicts(
            {"analysis_tasks": [_twin_task(role, timing)]}, [dict(update)], analyses
        )[0]

    mediated = verdict_for("mediator", "concurrent")
    assert mediated["verdict"] == "inconclusive"
    assert "does not establish mediation or confounding" in mediated["note"]
    assert verdict_for("outcome", "post_exposure")["verdict"] == "inconclusive"
    assert verdict_for("confounder", "pre_exposure")["verdict"] == "inconclusive"
    assert verdict_for("confounder", "time_invariant")["verdict"] == "inconclusive"
    assert verdict_for("technical", "concurrent")["verdict"] == "inconclusive"
    for role, timing in (
        ("unknown", "concurrent"),
        ("effect_modifier", "concurrent"),
        ("confounder", "concurrent"),
        ("unknown", "post_exposure"),
        ("unknown", "unknown"),
    ):
        licensed = verdict_for(role, timing)
        assert licensed["verdict"] == "inconclusive", (role, timing)
        assert "cannot license confounding" in licensed["note"]

    state = {
        "hypotheses": [{"id": "h1", "verdict": "supported"}, {"id": "h2", "verdict": "supported"}],
        "analysis_tasks": [],
    }
    updates = [
        {"hypothesis_id": "h1", "direction": "supports", "verdict": "supported"},
        {"hypothesis_id": "h2", "direction": "supports", "verdict": "supported"},
    ]
    checks = [{"hypothesis_id": "h1", "alternative_kind": "none", "rationale": "already baseline-adjusted"}]
    assert _record_deflationary_status(state, updates, checks, []) == ["h2"]
    assert state["hypotheses"][0]["deflationary_status"] == "none_applicable"
    assert state["hypotheses"][0]["deflationary_note"] == "already baseline-adjusted"


def test_empty_deflationary_waiver_is_rejected_and_cannot_release_closure():
    from core.discovery import _DirectorOutput, _record_deflationary_status

    empty_waiver = {
        "hypothesis_id": "h1",
        "source_task_id": "h1-decision",
        "alternative_kind": "none",
        "covariate": "",
        "covariate_timing": "unknown",
        "covariate_role": "unknown",
        "method": "",
        "rationale": "",
    }
    payload = _DirectorOutput.model_validate(
        {
            "critiques": [],
            "standing_constraints": [],
            "next_directions": [],
            "branch_requests": [],
            "unexplained_results": [],
            "evidence_updates": [],
            "coverage_updates": [],
            "closure_updates": [],
            "deflationary_checks": [empty_waiver],
        }
    ).model_dump()
    assert payload["deflationary_checks"] == []

    state = {
        "hypotheses": [{"id": "h1", "verdict": "supported"}],
        "analysis_tasks": [],
    }
    updates = [
        {
            "hypothesis_id": "h1",
            "direction": "supports",
            "verdict": "supported",
        }
    ]
    assert _record_deflationary_status(state, updates, [empty_waiver], []) == ["h1"]
    assert "deflationary_status" not in state["hypotheses"][0]


def _deflation_roles(second_call_checks):
    director_payloads = []

    class Roles:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {"id": "h1", "claim": "Knockout blunts the phase increase.", "priority": "high"}
                    ]
                }
            if role == "analysis_planner":
                return {"tasks": [_task("h1-decision")], "triage": []}
            if role == "director":
                director_payloads.append(payload)
                if "deflationary_checks_required" in payload:
                    return {"deflationary_checks": list(second_call_checks)}
                return {
                    "evidence_updates": [
                        {
                            "hypothesis_id": "h1",
                            "direction": "supports",
                            "note": "KO change is smaller.",
                            "confidence": "medium",
                            "verdict": "supported",
                            "evidence_tier": "exploratory_same_data",
                        }
                    ],
                    "closure_updates": [
                        {
                            "hypothesis_id": "h1",
                            "closure_status": "closed_evidence",
                            "reason": "supported",
                            "followup_kind": "none",
                        }
                    ],
                    "next_directions": [],
                }
            if role == "synthesis":
                return {"report": "# Report"}
            return {}

    return Roles(), director_payloads


def test_missing_deflationary_check_is_requested_once_then_scheduled(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    roles, director_payloads = _deflation_roles(
        [
            {
                "hypothesis_id": "h1",
                "source_task_id": "h1-decision",
                "alternative_kind": "baseline_coupling",
                "covariate": "pre-object speed",
                "covariate_timing": "pre_exposure",
                "covariate_role": "confounder",
                "method": "Adjust for the pre-object level.",
                "rationale": "Baseline differs by genotype.",
            }
        ]
    )
    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            validation_mode="strict", max_rounds=1, max_react_analyses=2, literature_checks=0
        ),
        role_client=roles,
        analysis_runner=lambda prompt, data, callbacks=None: {"summary": "done", "artifact_ids": ["r"]},
    )

    result = runner.run()

    assert director_payloads[1]["deflationary_checks_required"]["hypothesis_ids"] == ["h1"]
    twin = next(task for task in result["analysis_tasks"] if task.get("deflationary_of") == "h1-decision")
    assert twin["status"] == "complete"
    hypothesis = result["hypotheses"][0]
    assert hypothesis["deflationary_status"] == "completed"
    assert result["deflationary_checks"][0]["covariate"] == "pre-object speed"


def test_absent_deflationary_check_holds_closure_until_the_run_ends(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, _apply_closure_updates

    roles, director_payloads = _deflation_roles([])
    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            validation_mode="strict", max_rounds=1, max_react_analyses=2, literature_checks=0
        ),
        role_client=roles,
        analysis_runner=lambda prompt, data, callbacks=None: {"summary": "done", "artifact_ids": ["r"]},
    )

    result = runner.run()

    assert len(director_payloads) == 2
    hypothesis = result["hypotheses"][0]
    assert hypothesis["verdict"] == "supported"
    assert hypothesis["deflationary_status"] == "not_declared"
    assert hypothesis["closure_status"] == "closed_budget"
    assert "No deflationary check has been declared" in hypothesis["closure_reason"]
    assert not any(task.get("deflationary_of") for task in result["analysis_tasks"])
    assert not any(entry.get("kind") == "completion" for entry in result["rounds"]), (
        "a held verdict must not be re-planned as a missing decision"
    )

    held = {"id": "h9", "verdict": "supported", "deflationary_status": "not_declared"}
    _apply_closure_updates(
        [held],
        [
            {
                "hypothesis_id": "h9",
                "closure_status": "closed_evidence",
                "reason": "x",
                "followup_kind": "none",
            }
        ],
        2,
        adjudicated_hypothesis_ids={"h9"},
        triaged_hypothesis_ids=set(),
        deflation_pending_hypothesis_ids={"h9": "held for a reason"},
    )
    assert held["closure_status"] == "open"
    assert held["closure_reason"] == "held for a reason"
