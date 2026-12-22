"""Definitions, decision contracts, evidence and the model board."""

import json
from pathlib import Path

from ..builders import _analysis_task, _resolvable_decision_contract

# Definitions
# Discovery definitions tests.


def test_operational_protocol_is_frozen_without_user_gate():
    from core.discovery import _freeze_definition_batch

    frozen, warnings = _freeze_definition_batch(
        [],
        [
            {
                "term": "object investigation",
                "definition": "Nose-to-object distance <= 10 px for at least 2 frames.",
                "status": "provisional",
                "rationale": "Prospective group-blind assay convention.",
            }
        ],
    )

    assert warnings == []
    assert frozen[0]["status"] == "frozen"
    assert frozen[0]["source_status"] == "provisional"
    assert frozen[0]["definition_hash"]
    assert frozen[0]["preflight"] == {"status": "passed", "issues": []}


def test_dataset_registry_seeds_definitions_and_findings_across_runs(tmp_path, monkeypatch):
    from core.discovery import DiscoveryConfig, start_discovery_run

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))

    video = tmp_path / "videos" / "trial_1.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"0" * 128)
    analysis_data = {
        "experiment_root": str(tmp_path / "exp1"),
        "video_metadata": {"videos": {"v1": {"path": str(video)}}},
    }

    state = start_discovery_run(analysis_data, DiscoveryConfig())
    assert state["dataset_fingerprint"]
    assert state["review_policy"] == []
    assert state["carried_definitions"] == []

    from core.discovery import _registry_record_run

    state["definitions"] = [
        {"term": "turning", "definition": "axis heading change", "status": "frozen", "rationale": "r"},
        {"term": "draft", "definition": "x", "status": "provisional", "rationale": "r"},
    ]
    analysis_data["discovery_established_findings"] = [
        {
            "id": "h3",
            "claim": "temporal shape differs",
            "verdict": "established",
            "evidence_tier": "held_out",
            "verification_scope": "replicated_or_held_out",
            "run_id": state["run_id"],
        }
    ]
    _registry_record_run(analysis_data, state)

    # Default: a fresh run over the same videos is an independent replication
    # and inherits nothing, even though registry memory exists.
    analysis_data_2 = {
        "experiment_root": str(tmp_path / "exp2"),
        "video_metadata": {"videos": {"v1": {"path": str(video)}}},
    }
    state_2 = start_discovery_run(analysis_data_2, DiscoveryConfig())
    assert state_2["dataset_fingerprint"] == state["dataset_fingerprint"]
    assert state_2["carried_definitions"] == []
    assert "discovery_established_findings" not in analysis_data_2

    # Opt-in: dataset_memory=True inherits definitions and findings.
    analysis_data_3 = {
        "experiment_root": str(tmp_path / "exp3"),
        "video_metadata": {"videos": {"v1": {"path": str(video)}}},
    }
    state_3 = start_discovery_run(analysis_data_3, DiscoveryConfig(dataset_memory=True))
    carried = state_3["carried_definitions"]
    assert [item["term"] for item in carried] == ["turning"]
    assert state_3["definitions"][0]["status"] == "frozen"
    findings = analysis_data_3["discovery_established_findings"]
    assert any(item.get("claim") == "temporal shape differs" for item in findings)


def test_dataset_fingerprint_includes_registered_multimodal_source_data(tmp_path):
    from core.discovery import _dataset_fingerprint

    video_a = tmp_path / "copy-a" / "trial.mp4"
    video_b = tmp_path / "copy-b" / "trial.mp4"
    video_a.parent.mkdir()
    video_b.parent.mkdir()
    video_a.write_bytes(b"same-video")
    video_b.write_bytes(b"same-video")
    lfp_a = tmp_path / "copy-a" / "trial.npy"
    lfp_b = tmp_path / "copy-b" / "trial.npy"
    lfp_a.write_bytes(b"first-lfp")
    lfp_b.write_bytes(b"first-lfp")

    def dataset(video, lfp):
        return {
            "video_metadata": {"videos": {"v": {"path": str(video)}}},
            "analysis_context": {"data_files": [{"path": str(lfp), "kind": "array_data"}]},
        }

    fingerprint = _dataset_fingerprint(dataset(video_a, lfp_a))
    assert fingerprint == _dataset_fingerprint(dataset(video_b, lfp_b))
    lfp_b.write_bytes(b"other-lfp")
    assert fingerprint != _dataset_fingerprint(dataset(video_b, lfp_b))


def test_frozen_protocol_binding_adds_hash_without_validator_dependency():
    from core.discovery import _bind_frozen_definition_protocols, _freeze_definition

    definition = _freeze_definition(
        {
            "term": "freezing",
            "definition": "Body-center speed <= 30 px/s for at least 15 frames.",
            "rationale": "Prospective group-blind convention.",
        }
    )
    infer_a = _analysis_task(
        "infer-a",
        "h1",
        "Does freezing differ by condition?",
        "Apply the rule at the animal level.",
        definition_terms=["freezing"],
    )
    infer_b = _analysis_task(
        "infer-b",
        "h1",
        "Does freezing change across the session?",
        "Animal-level slope.",
        definition_terms=["freezing"],
    )

    planned = _bind_frozen_definition_protocols([infer_a, infer_b], [definition])

    assert [task["id"] for task in planned] == ["infer-a", "infer-b"]
    assert all(task["depends_on"] == [] for task in planned)
    assert all(
        task["definition_protocols"]
        == [{"term": "freezing", "definition_hash": definition["definition_hash"]}]
        for task in planned
    )


def test_unknown_definition_term_is_rejected_without_blocking_run():
    from core.discovery import _bind_frozen_definition_protocols, _freeze_definition

    definitions = [
        _freeze_definition(
            {
                "term": "population and within-neuron developmental slopes",
                "definition": "Estimate population and neuron-centered age slopes.",
                "rationale": "Prespecified model.",
            }
        )
    ]
    inference = _analysis_task(
        "infer-v1",
        "h1",
        "Does the V1 phenotype change with age?",
        "Estimate the prespecified rat-balanced contrast.",
        definition_terms=["quality/yield-adjusted V1 within/composition decomposition"],
    )
    rejections = []

    planned = _bind_frozen_definition_protocols([inference], definitions, planning_rejections=rejections)

    assert planned == []
    assert rejections == [
        {
            "task_id": "infer-v1",
            "reason": "unknown_operational_definition_terms",
            "unknown_terms": ["quality/yield-adjusted V1 within/composition decomposition"],
        }
    ]


def test_definition_term_references_are_canonicalized():
    from core.discovery import _bind_frozen_definition_protocols, _freeze_definition

    definitions = [
        _freeze_definition(
            {
                "term": "Population and within-neuron developmental slopes",
                "definition": "Estimate population and neuron-centered age slopes.",
                "rationale": "Prespecified model.",
            }
        )
    ]
    inference = _analysis_task(
        "infer-v1",
        "h1",
        "Does the V1 phenotype change with age?",
        "Estimate the prespecified rat-balanced contrast.",
        definition_terms=["  population and within-neuron developmental slopes  "],
    )

    planned = _bind_frozen_definition_protocols([inference], definitions)

    assert planned[0]["definition_terms"] == ["Population and within-neuron developmental slopes"]


def test_rejected_unknown_definition_term_triggers_single_planner_retry(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    planner_payloads = []

    class FakeRoleClient:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {
                    "definitions": [
                        {
                            "term": "freezing",
                            "definition": "Sustained near-zero body-center movement.",
                            "status": "accepted",
                        }
                    ]
                }
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {
                            "id": "h1",
                            "claim": "Animals may show early-session freezing.",
                            "priority": "high",
                        }
                    ]
                }
            if role == "analysis_planner":
                planner_payloads.append(payload)
                if len(planner_payloads) == 1:
                    return {
                        "tasks": [
                            _analysis_task(
                                "h1-invalid",
                                "h1",
                                "Does body-center speed support early-session freezing?",
                                "Summarize first-minute immobility at the animal level.",
                                definition_terms=["adjusted freezing decomposition"],
                            )
                        ],
                        "triage": [],
                    }
                return {
                    "tasks": [
                        _analysis_task(
                            "h1-t1",
                            "h1",
                            "Does body-center speed support early-session freezing?",
                            "Summarize first-minute immobility at the animal level.",
                            definition_terms=["freezing"],
                        )
                    ]
                }
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {"next_directions": []}
            if role == "synthesis":
                return {"report": "# Discovery Report\n\nDone."}
            raise AssertionError(f"unexpected role {role}")

    def fake_analysis_runner(prompt, analysis_data, callbacks=None):
        return {"summary": "analysis complete", "artifacts": ["plots/h1.png"]}

    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            goal="Discover freezing patterns",
            max_rounds=1,
            max_react_analyses=1,
        ),
        role_client=FakeRoleClient(),
        analysis_runner=fake_analysis_runner,
    )

    result = runner.run()

    assert len(planner_payloads) == 2
    correction = planner_payloads[1].get("empty_plan_correction")
    assert correction
    assert correction["unresolved_untriaged_hypothesis_ids"] == ["h1"]
    assert correction["allowed_definition_terms"] == ["freezing"]
    assert correction["planning_contract_rejections"][0]["unknown_terms"] == [
        "adjusted freezing decomposition"
    ]
    assert result["planning_rejections"][0]["task_id"] == "h1-invalid"
    round_record = result["rounds"][0]
    assert round_record["analyses"]
    assert not round_record.get("no_schedulable_work")


def test_triaged_hypotheses_do_not_trigger_planner_retry(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    planner_calls = []

    class FakeRoleClient:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {
                            "id": "h1",
                            "claim": "Underpowered contrast.",
                            "priority": "high",
                        }
                    ]
                }
            if role == "analysis_planner":
                planner_calls.append(payload)
                return {
                    "tasks": [],
                    "triage": [
                        {
                            "hypothesis_id": "h1",
                            "reason": "Realized n cannot resolve the contrast.",
                        }
                    ],
                }
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {"next_directions": []}
            if role == "synthesis":
                return {"report": "# Discovery Report\n\nDone."}
            raise AssertionError(f"unexpected role {role}")

    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            goal="Discover freezing patterns",
            max_rounds=1,
            max_react_analyses=2,
        ),
        role_client=FakeRoleClient(),
        analysis_runner=lambda prompt, analysis_data, callbacks=None: {
            "summary": "landscape complete",
            "artifact_ids": ["landscape-result"],
        },
    )

    result = runner.run()

    assert len(planner_calls) == 1
    assert result["rounds"][0].get("no_schedulable_work") is False
    assert result["hypotheses"][0]["closure_status"] == "closed_design"


def test_resume_migrates_legacy_definition_validator_without_gating_science():
    from core.discovery import _migrate_legacy_definition_workflow

    validator = _analysis_task(
        "qa-freezing",
        "h1",
        "Validate freezing?",
        "Legacy threshold sweep.",
        task_type="qa",
        validates_definition_terms=["freezing"],
    )
    inference = _analysis_task(
        "infer-freezing",
        "h1",
        "Does freezing differ?",
        "Apply the frozen protocol.",
        definition_terms=["freezing"],
        depends_on=["qa-freezing"],
    )
    state = {
        "definitions": [
            {
                "term": "freezing",
                "definition": "Body-center speed <= 30 px/s for 15 frames.",
                "status": "provisional",
                "rationale": "Legacy rule.",
            }
        ],
        "analysis_tasks": [validator, inference],
        "definition_validations": [],
        "definition_validation_history": [],
    }
    analysis_data = {"pending_actions": {"discovery_operational_definition_review": {"run_id": "old"}}}

    _migrate_legacy_definition_workflow(state, analysis_data)

    assert state["definitions"][0]["status"] == "frozen"
    assert validator["status"] == "deferred"
    assert validator["deferred_reason"] == "legacy_definition_validation_removed"
    assert inference["depends_on"] == []
    assert "definition_validations" not in state
    assert analysis_data["pending_actions"] == {}


def test_task_completion_contract_requires_a_durable_output():
    from core.discovery import _analysis_result_status, _apply_task_completion_contract

    task = _analysis_task("h1-t1", "h1", "q?", "m.")
    incomplete = _apply_task_completion_contract(
        task, {"status": "complete", "summary": "calculation finished"}
    )
    assert _analysis_result_status(incomplete) == "partial"
    assert incomplete["completion_contract_issues"]

    complete = _apply_task_completion_contract(
        task,
        {
            "status": "complete",
            "summary": "calculation finished",
            "published_result_ids": ["h1-t1-result"],
        },
    )
    assert _analysis_result_status(complete) == "complete"


def test_frozen_definition_is_immediately_schedulable():
    from core.discovery import _freeze_definition, _select_analysis_tasks

    hypothesis = [{"id": "h1", "verdict": "untested", "priority": "high"}]
    definition = _freeze_definition(
        {
            "term": "freezing",
            "definition": "Speed <= 30 px/s for at least 15 frames.",
            "rationale": "Prospective group-blind convention.",
        }
    )
    inference = _analysis_task(
        "infer-freezing",
        "h1",
        "Does freezing differ?",
        "Animal-level test.",
        definition_terms=["freezing"],
    )

    selected = _select_analysis_tasks([inference], hypothesis, 1, definitions=[definition])

    assert [task["id"] for task in selected] == ["infer-freezing"]


def test_frozen_definition_cannot_be_replaced_by_later_proposal():
    from core.discovery import _freeze_definition_batch

    original, _ = _freeze_definition_batch(
        [],
        [
            {
                "term": "freezing",
                "definition": "Speed <= 30 px/s for at least 15 frames.",
                "rationale": "Primary convention.",
            }
        ],
    )
    merged, warnings = _freeze_definition_batch(
        original,
        [
            {
                "term": "freezing",
                "definition": "Speed <= 50 px/s for at least 5 frames.",
                "rationale": "Outcome-adaptive alternative.",
            }
        ],
    )

    assert merged[0]["definition"] == original[0]["definition"]
    assert warnings[0]["type"] == "frozen_definition_redefinition_ignored"


# Decision contracts
# Discovery decision contracts tests.


def test_decision_contract_preflight_separates_unsafe_designs_from_precision_cautions():
    from core.discovery import (
        _task_decision_contract_issues,
        _task_decision_contract_warnings,
    )

    valid = _analysis_task(
        "valid",
        "h1",
        "Are all directional components positive?",
        "Apply the prespecified intersection-union decision.",
        decision_contract=_resolvable_decision_contract(
            contrast_count=4,
            direction="greater",
            decision_structure="conjunction",
            error_control="intersection_union",
        ),
    )
    assert _task_decision_contract_issues(valid) == []
    assert _task_decision_contract_warnings(valid) == []

    bonferroni = dict(valid)
    bonferroni["decision_contract"] = _resolvable_decision_contract(
        contrast_count=4,
        direction="greater",
        decision_structure="conjunction",
        error_control="familywise",
    )
    assert _task_decision_contract_issues(bonferroni) == []
    assert "directional_conjunction_prefer_intersection_union" in (
        _task_decision_contract_warnings(bonferroni)
    )

    imprecise = dict(valid)
    imprecise["decision_contract"] = _resolvable_decision_contract(
        smallest_meaningful_effect=1.0,
        expected_ci_half_width=1.2,
        minimum_detectable_effect=1.5,
    )
    assert _task_decision_contract_issues(imprecise) == []
    warnings = _task_decision_contract_warnings(imprecise)
    assert "minimum_detectable_effect_exceeds_meaningful_effect" in warnings
    assert "expected_interval_too_wide_for_meaningful_effect" in warnings

    mislabeled = dict(valid)
    mislabeled["decision_contract"] = _resolvable_decision_contract(
        contrast_count=3,
        decision_structure="single",
    )
    assert "compound_contrasts_declared_as_single_decision" in (_task_decision_contract_issues(mislabeled))


def test_decision_contract_rejects_post_exposure_confounder_adjustment():
    from core.discovery import _task_decision_contract_issues

    task = _analysis_task(
        "causal-guard",
        "h1",
        "Does exposure change the outcome?",
        "Estimate the total effect with a prespecified model.",
        decision_contract=_resolvable_decision_contract(
            estimand_kind="total_effect",
            adjustment_variables=[
                {
                    "name": "concurrent object movement",
                    "timing": "concurrent",
                    "causal_role": "confounder",
                    "use": "primary_adjustment",
                    "rationale": "It was imbalanced across exposure groups.",
                }
            ],
        ),
    )

    assert any(
        issue.startswith("non_preexposure_confounder:") for issue in _task_decision_contract_issues(task)
    )

    task["decision_contract"]["adjustment_variables"][0].update(causal_role="technical")
    assert _task_decision_contract_issues(task) == []

    task["decision_contract"]["adjustment_variables"][0].update(causal_role="feedback")
    assert any(
        issue.startswith("feedback_in_primary_adjustment:") for issue in _task_decision_contract_issues(task)
    )


def test_required_decision_component_blocks_terminal_closure():
    from core.discovery import (
        _apply_closure_updates,
        _apply_evidence_updates,
        _guard_evidence_updates_for_decision_components,
    )

    hypothesis = {
        "id": "h1",
        "verdict": "untested",
        "closure_status": "open",
        "evidence": [],
    }
    state = {
        "hypotheses": [hypothesis],
        "definitions": [
            {
                "term": "behavior rule v1",
                "status": "frozen",
                "hypothesis_ids": ["h1"],
                "required_decision_components": [
                    {
                        "id": "primary",
                        "description": "Primary animal-level contrast.",
                        "component_type": "primary",
                        "required_for_closure": True,
                    },
                    {
                        "id": "influence",
                        "description": "Prespecified influence analysis.",
                        "component_type": "influence",
                        "required_for_closure": True,
                    },
                ],
            }
        ],
        "analysis_tasks": [
            {
                "id": "primary-task",
                "hypothesis_ids": ["h1"],
                "definition_terms": ["behavior rule v1"],
                "decision_component_ids": ["primary"],
                "decision_role": "decisive",
                "status": "complete",
                "result": {
                    "status": "complete",
                    "artifact_ids": ["result"],
                    "evidence_disposition": "eligible",
                    "qa_impact": "pass",
                },
            }
        ],
    }
    analyses = [
        {
            "task_id": "primary-task",
            "hypothesis_ids": ["h1"],
            "decision_contract": _resolvable_decision_contract(),
        }
    ]
    updates, blocked = _guard_evidence_updates_for_decision_components(
        state,
        [
            {
                "hypothesis_id": "h1",
                "direction": "supports",
                "directional_status": "supports_prediction",
                "meaningfulness_status": "above_threshold",
                "note": "The primary contrast supports the prediction.",
                "confidence": "medium",
                "verdict": "supported",
                "evidence_tier": "exploratory_same_data",
            }
        ],
        analyses,
    )

    assert blocked == {"h1"}
    assert updates[0]["verdict"] == "inconclusive"
    _apply_evidence_updates([hypothesis], updates, 1)
    _apply_closure_updates(
        [hypothesis],
        [
            {
                "hypothesis_id": "h1",
                "closure_status": "closed_evidence",
                "reason": "Primary result completed.",
                "followup_kind": "none",
            }
        ],
        1,
        adjudicated_hypothesis_ids={"h1"},
        triaged_hypothesis_ids=set(),
        component_blocked_hypothesis_ids=blocked,
    )
    assert hypothesis["closure_status"] == "open"
    assert hypothesis["directional_status"] == "supports_prediction"


def test_scientific_decision_component_requires_evidence_eligible_result():
    from core.discovery import _decision_component_status

    state = {
        "definitions": [
            {
                "term": "investigation rule",
                "status": "frozen",
                "hypothesis_ids": ["h1"],
                "required_decision_components": [
                    {
                        "id": "primary",
                        "description": "Primary animal-level contrast.",
                        "component_type": "primary",
                        "required_for_closure": True,
                    }
                ],
            }
        ],
        "analysis_tasks": [
            {
                "id": "primary-task",
                "hypothesis_ids": ["h1"],
                "definition_terms": ["investigation rule"],
                "decision_component_ids": ["primary"],
                "decision_role": "decisive",
                "status": "complete",
                "result": {
                    "status": "complete",
                    "evidence_disposition": "technical_only",
                    "qa_impact": "pass",
                },
            }
        ],
    }

    assert _decision_component_status(state)[0]["status"] == "incomplete"
    state["analysis_tasks"][0]["result"]["evidence_disposition"] = "eligible"
    assert _decision_component_status(state)[0]["status"] == "complete"


def test_missing_exact_input_contract_synthesizes_one_materialization_prerequisite(
    tmp_path,
):
    from core.discovery import (
        _select_analysis_tasks,
        _synthesize_materialization_tasks,
    )

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    contract = {
        "artifact_id": "h09_exact_second_labels",
        "artifact_type": "framewise_table",
        "definition_hash": "definition-h09",
        "required_columns": ["animal_id", "second", "label"],
        "scope": {"assay": "open_field"},
        "parameters": {"time_bin_s": 1},
        "require_qa": True,
        "description": "Exact one-second labels required by the dependent transition analysis.",
    }
    decisive = _analysis_task(
        "h14-transition",
        "h14",
        "Do label transitions differ by genotype?",
        "Fit the prespecified transition model to exact one-second labels.",
        input_contracts=[contract],
    )

    planned = _synthesize_materialization_tasks([decisive], [], analysis_data)

    prep = next(task for task in planned if task["task_type"] == "data_preparation")
    dependent = next(task for task in planned if task["id"] == "h14-transition")
    prep_contract = prep["output_contracts"][0]
    assert prep_contract["artifact_id"].startswith(prep["id"] + "__")
    assert prep_contract["artifact_type"] == contract["artifact_type"]
    assert prep_contract["required_columns"] == contract["required_columns"]
    assert prep_contract["scope"] == contract["scope"]
    assert prep_contract["parameters"] == contract["parameters"]
    assert prep_contract["strict_artifact_id"] is False
    assert dependent["depends_on"] == [prep["id"]]
    selected = _select_analysis_tasks(
        planned,
        [{"id": "h14", "priority": "high", "verdict": "untested"}],
        2,
        analysis_data=analysis_data,
    )
    assert [task["id"] for task in selected] == [prep["id"]]


def test_replanning_cannot_rewrite_an_admitted_task_or_duplicate_its_preparation(
    tmp_path,
):
    from core.discovery import (
        _merge_analysis_tasks,
        _synthesize_materialization_tasks,
    )

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    first_contract = {
        "artifact_id": "logical_primary",
        "artifact_type": "animal_table",
        "required_columns": ["animal_id", "primary_value"],
        "parameters": {"threshold": 0.4},
    }
    first = _analysis_task(
        "h2-primary",
        "h2",
        "Estimate the primary contrast.",
        "Use the frozen primary estimator.",
        input_contracts=[first_contract],
    )
    ledger = _merge_analysis_tasks([], _synthesize_materialization_tasks([first], [], analysis_data))

    changed = _analysis_task(
        "h2-primary",
        "h2",
        "Estimate a rewritten contrast.",
        "Use a different estimator.",
        input_contracts=[
            {
                **first_contract,
                "required_columns": ["animal_id", "different_value"],
                "parameters": {"threshold": 0.6},
            }
        ],
    )
    second_plan = _synthesize_materialization_tasks([changed], ledger, analysis_data)
    ledger = _merge_analysis_tasks(ledger, second_plan)

    preparations = [task for task in ledger if task["task_type"] == "data_preparation"]
    decisive = next(task for task in ledger if task["id"] == "h2-primary")
    assert len(preparations) == 1
    assert decisive["question"] == "Estimate the primary contrast."
    assert decisive["method"] == "Use the frozen primary estimator."
    assert decisive["input_contracts"][0]["parameters"] == {"threshold": 0.4}
    assert decisive["depends_on"] == [preparations[0]["id"]]
    assert preparations[0]["materialization_lineage"] == "materialize:h2-primary"


def test_planner_task_inventory_keeps_complete_artifact_contracts():
    from core.discovery import _analysis_task_summaries

    task = _analysis_task(
        "h3-primary",
        "h3",
        "Estimate the contrast.",
        "Use the frozen estimator.",
        input_contracts=[
            {
                "artifact_id": "input-table",
                "artifact_type": "animal_table",
                "required_columns": ["animal_id", "value"],
                "scope": {"assay": "oft"},
                "parameters": {"threshold": 0.4},
            }
        ],
        output_contracts=[
            {
                "artifact_id": "effect-table",
                "artifact_type": "effect_table",
                "required_columns": ["estimate", "ci_low", "ci_high"],
            }
        ],
    )

    summary = _analysis_task_summaries([task])[0]

    assert summary["input_contracts"][0]["required_columns"] == [
        "animal_id",
        "value",
    ]
    assert summary["input_contracts"][0]["parameters"] == {"threshold": 0.4}
    assert summary["output_contracts"][0]["artifact_type"] == "effect_table"


def test_materialization_success_requires_and_binds_declared_durable_output(
    tmp_path,
):
    from core.derived_artifact_registry import register_derived_artifact
    from core.discovery import (
        _apply_materialization_completion_contract,
        _bind_resolved_input_contracts,
    )

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    contract = {
        "artifact_id": "logical-animal-table",
        "artifact_type": "animal_table",
        "required_columns": ["animal_id", "value"],
        "scope": {"assay": "oft"},
        "parameters": {"threshold": 0.4},
        "require_qa": True,
    }
    preparation = {
        "id": "prep-h4",
        "task_type": "data_preparation",
        "output_contracts": [contract],
    }
    missing = _apply_materialization_completion_contract(
        preparation,
        {"status": "complete", "artifact_ids": ["unrelated"]},
        analysis_data,
    )
    assert missing["status"] == "partial"

    table = tmp_path / "prepared.csv"
    table.write_text("animal_id,value\na,1\n", encoding="utf-8")
    register_derived_artifact(
        analysis_data,
        "physical-prepared-table",
        artifact_type="animal_table",
        paths={"table": str(table)},
        scope={"assay": "oft"},
        parameters={"threshold": 0.4},
        columns=["animal_id", "value"],
        qa_status="PASS",
    )
    completed = _apply_materialization_completion_contract(
        preparation,
        {"status": "complete", "artifact_ids": []},
        analysis_data,
    )
    dependent = {"input_contracts": [contract]}

    assert completed["status"] == "complete"
    assert completed["artifact_ids"] == ["physical-prepared-table"]
    assert _bind_resolved_input_contracts(dependent, analysis_data) == []
    assert dependent["input_contracts"][0]["resolved_artifact_id"] == ("physical-prepared-table")


def test_logical_artifact_contract_resolves_compatible_immutable_id(tmp_path):
    from core.derived_artifact_registry import register_derived_artifact
    from core.discovery_contracts import artifact_satisfies_contract

    table = tmp_path / "animals.csv"
    table.write_text("animal_id,value\na,1\n", encoding="utf-8")
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    register_derived_artifact(
        analysis_data,
        "producer_owned_table",
        artifact_type="animal_table",
        paths={"table": str(table)},
        scope={"assay": "open_field"},
        parameters={"time_bin_s": 1},
        columns=["animal_id", "value"],
        qa_status="PASS",
    )
    logical = {
        "artifact_id": "planner_preferred_name",
        "artifact_type": "animal_table",
        "required_columns": ["animal_id", "value"],
        "scope": {"assay": "open_field"},
        "parameters": {"time_bin_s": 1},
        "require_qa": True,
        "strict_artifact_id": False,
    }

    resolved = artifact_satisfies_contract(analysis_data, logical)
    assert resolved["id"] == "producer_owned_table"
    assert artifact_satisfies_contract(analysis_data, {**logical, "strict_artifact_id": True}) is None


def test_presentation_only_qa_does_not_block_numerical_evidence():
    from core.discovery import _decision_result_route, _reconcile_result_qa

    inferential = _analysis_task(
        "effect",
        "h1",
        "Is the contrast directional?",
        "Estimate the animal-level contrast.",
    )
    result = {
        "status": "complete",
        "artifact_ids": ["effect-table", "effect-figure"],
        "evidence_disposition": "eligible",
        "applicability_status": "passed",
        "qa_impact": "science_critical",
        "qa_scope": "presentation",
    }

    reconciled = _reconcile_result_qa(inferential, result)
    assert reconciled["reported_qa_impact"] == "science_critical"
    assert reconciled["qa_impact"] == "cosmetic"
    assert _decision_result_route(reconciled, inferential) == "evidence_eligible"

    qa_task = {**inferential, "task_type": "qa", "workstream": "construct_validation"}
    assert _decision_result_route(result, qa_task) == "mechanical_retry"


# Evidence
# Discovery evidence tests.


def test_evidence_branch_is_durably_linked_and_consumed_next_round(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    hypothesis_payloads = []
    planner_payloads = []

    class FakeRoleClient:
        def __init__(self):
            self.hypothesis_rounds = 0
            self.plan_rounds = 0

        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                hypothesis_payloads.append(payload)
                self.hypothesis_rounds += 1
                if self.hypothesis_rounds == 2:
                    branch_id = payload["branch_requests"][0]["id"]
                    return {
                        "themes": [],
                        "hypotheses": [
                            {
                                "id": "h2",
                                "claim": "The temporal effect is concentrated in long bouts.",
                                "priority": "high",
                                "parent_id": "h1",
                                "origin_branch_id": branch_id,
                            }
                        ],
                    }
                return {
                    "themes": [
                        {
                            "id": "theme_temporal_state",
                            "question": "How does behavioral state change over time?",
                            "biological_scope": "temporal state organization",
                            "rationale": "The landscape showed structured bout timing.",
                            "observation_ids": [],
                            "priority": "high",
                        }
                    ],
                    "hypotheses": [
                        {
                            "id": "h1",
                            "claim": "Bout-duration structure reflects changing behavioral state.",
                            "priority": "high",
                            "theme_id": "theme_temporal_state",
                        }
                    ],
                }
            if role == "analysis_planner":
                planner_payloads.append(payload)
                self.plan_rounds += 1
                hypothesis_id = "h1" if self.plan_rounds == 1 else "h2"
                return {
                    "tasks": [
                        _analysis_task(
                            f"{hypothesis_id}-t1",
                            hypothesis_id,
                            "Does bout-duration structure change across the session?",
                            "Estimate the prespecified animal-level temporal contrast.",
                        )
                    ]
                }
            if role == "director":
                if self.plan_rounds == 1:
                    return {
                        "critiques": [],
                        "standing_constraints": [],
                        "next_directions": [],
                        "evidence_updates": [
                            {
                                "hypothesis_id": "h1",
                                "direction": "supports",
                                "note": "Bout structure changed over time.",
                                "confidence": "medium",
                                "verdict": "partially_supported",
                                "evidence_tier": "exploratory_same_data",
                            }
                        ],
                        "coverage_updates": [],
                        "branch_requests": [
                            {
                                "source_hypothesis_id": "h1",
                                "action": "decompose",
                                "scientific_question": "Is the effect concentrated in long bouts?",
                                "reason": "The aggregate result was heterogeneous.",
                                "priority": "high",
                            },
                            {
                                "source_hypothesis_id": "ghost",
                                "action": "child",
                                "scientific_question": "A hallucinated branch?",
                                "reason": "No completed evidence exists.",
                                "priority": "high",
                            },
                        ],
                        "unexplained_results": ["Bout-length heterogeneity"],
                    }
                return {
                    "critiques": [],
                    "standing_constraints": [],
                    "next_directions": [],
                    "evidence_updates": [
                        {
                            "hypothesis_id": "h2",
                            "direction": "supports",
                            "note": "Long bouts carried the temporal effect.",
                            "confidence": "high",
                            "verdict": "supported",
                            "evidence_tier": "held_out",
                        }
                    ],
                    "coverage_updates": [],
                    "branch_requests": [],
                    "unexplained_results": [],
                }
            if role == "theorist":
                return {
                    "models": [
                        {
                            "id": "model_temporal_state",
                            "account": "A changing latent state reorganizes bout duration.",
                            "manipulation_link": "Within-session time is the experimental contrast.",
                            "explains": ["h1"],
                            "unexplained": ["Whether long bouts carry the effect."],
                            "assumptions": [],
                            "depends_on_hypotheses": [],
                            "rival_of": "",
                            "discriminating_predictions": [],
                            "status": "viable",
                            "retirement_reason": "",
                            "account_type": "biological",
                        }
                    ]
                }
            if role == "synthesis":
                return {
                    "report": "# Discovery Report",
                    "established_findings": [],
                    "verdict_reconciliation": [],
                }
            raise AssertionError(f"unexpected role {role}")

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=2, max_react_analyses=5),
        role_client=FakeRoleClient(),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "completed",
            "status": "complete",
            "artifact_ids": ["result"],
            "published_result_ids": [],
        },
    )

    result = runner.run()

    assert hypothesis_payloads[0]["planning_stage"] == "initial_seeding"
    assert hypothesis_payloads[1]["planning_stage"] == "round_branching"
    branch = result["branch_requests"][0]
    assert len(result["branch_requests"]) == 1
    assert branch["status"] == "consumed"
    hypotheses = {item["id"]: item for item in result["hypotheses"]}
    assert hypotheses["h2"]["parent_id"] == "h1"
    assert hypotheses["h2"]["theme_id"] == "theme_temporal_state"
    assert hypotheses["h2"]["origin_branch_id"] == branch["id"]
    assert planner_payloads[1]["model_board"][0]["id"] == "model_temporal_state"
    assert result["hypothesis_generation_rounds"][1]["consumed_branch_ids"] == [branch["id"].lower()]


def test_uncited_branch_request_remains_pending(tmp_path):
    from core.discovery import (
        DiscoveryConfig,
        DiscoveryRunner,
        _merge_branch_requests,
        start_discovery_run,
    )

    class Roles:
        def invoke(self, role, payload):
            assert role == "hypothesis"
            return {
                "themes": [],
                "hypotheses": [
                    {
                        "id": "h2",
                        "claim": "An unrelated hypothesis.",
                        "priority": "high",
                        "origin_branch_id": "branch_wrong",
                    }
                ],
            }

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=2),
        role_client=Roles(),
    )
    state = start_discovery_run(analysis_data, runner.config)
    state["research_themes"] = [
        {
            "id": "theme_state",
            "question": "How does state change?",
            "biological_scope": "state",
            "rationale": "test",
            "observation_ids": [],
            "priority": "high",
        }
    ]
    state["hypotheses"] = [
        {
            "id": "h1",
            "claim": "State changes.",
            "priority": "high",
            "theme_id": "theme_state",
        }
    ]
    state["branch_requests"] = _merge_branch_requests(
        [],
        [
            {
                "source_hypothesis_id": "h1",
                "action": "child",
                "scientific_question": "Which component changes?",
                "reason": "The parent was mixed.",
                "priority": "high",
            }
        ],
        1,
    )

    proposed, new_ids = runner._prepare_hypothesis_frontier(state, 2)

    assert proposed == [] and new_ids == []
    assert state["branch_requests"][0]["status"] == "pending"
    assert [item["id"] for item in state["hypotheses"]] == ["h1"]


def test_scientific_graph_is_derived_from_canonical_foreign_keys():
    from core.discovery import _derive_scientific_direction_graph

    graph = _derive_scientific_direction_graph(
        {
            "research_themes": [{"id": "theme1", "question": "Why?"}],
            "observations": [{"id": "obs1", "observation": "Pattern"}],
            "definitions": [{"term": "bout"}],
            "hypotheses": [
                {
                    "id": "h1",
                    "claim": "Claim",
                    "theme_id": "theme1",
                    "origin_observation_ids": ["obs1"],
                }
            ],
            "analysis_tasks": [
                {
                    "id": "task1",
                    "question": "Test?",
                    "hypothesis_ids": ["h1"],
                    "definition_terms": ["bout"],
                }
            ],
            "model_board": [
                {
                    "id": "model1",
                    "account": "Account",
                    "explains": ["h1"],
                    "depends_on_hypotheses": ["h1"],
                }
            ],
        }
    )
    edges = {(item["source"], item["target"], item["type"]) for item in graph["edges"]}
    assert {
        ("theme1", "h1", "contains"),
        ("obs1", "h1", "motivates"),
        ("h1", "task1", "tested_by"),
        ("definition:bout", "task1", "used_by"),
        ("model1", "h1", "explains"),
        ("model1", "h1", "requires"),
    }.issubset(edges)


def test_same_data_findings_remain_exploratory_across_discovery_runs(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner
    from core.session_runtime import TRANSIENT_ANALYSIS_DATA_KEYS

    hypothesis_payloads = []

    class FakeRoleClient:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                hypothesis_payloads.append(payload)
                return {
                    "hypotheses": [
                        {
                            "id": "h1",
                            "claim": "Speed drops sharply in the first minute.",
                            "priority": "high",
                        }
                    ]
                }
            if role == "analysis_planner":
                return {
                    "tasks": [
                        _analysis_task(
                            "h1-t1",
                            "h1",
                            "Does speed drop in the first minute?",
                            "Estimate the prespecified animal-level contrast.",
                        )
                    ]
                }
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
                            "note": "The prespecified contrast was present.",
                            "confidence": "high",
                            "verdict": "supported",
                            "evidence_tier": "held_out",
                        }
                    ],
                }
            if role == "synthesis":
                return {
                    "report": "# Discovery Report",
                    "established_findings": [
                        {
                            "id": "h1",
                            "claim": "Speed drops sharply in the first minute.",
                            "verdict": "supported",
                        }
                    ],
                }
            raise AssertionError(f"unexpected role {role}")

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}

    def run_once(*, dataset_memory=False):
        return DiscoveryRunner(
            analysis_data=analysis_data,
            config=DiscoveryConfig(
                max_rounds=1,
                max_react_analyses=2,
                dataset_memory=dataset_memory,
            ),
            role_client=FakeRoleClient(),
            analysis_runner=lambda prompt, data, callbacks=None: {
                "summary": "landscape complete",
                "status": "complete",
                "artifact_ids": ["landscape"],
                "published_result_ids": [],
            },
        ).run()

    first = run_once()
    assert not analysis_data.get("discovery_established_findings")
    assert first["hypotheses"][0]["evidence"][0]["evidence_tier"] == "exploratory_same_data"
    assert hypothesis_payloads[0]["established_findings"] == []
    second = run_once(dataset_memory=True)
    assert second["run_id"] != first["run_id"]
    assert hypothesis_payloads[1]["established_findings"] == []
    assert not analysis_data.get("discovery_established_findings")
    assert "discovery_established_findings" not in TRANSIENT_ANALYSIS_DATA_KEYS


def test_established_findings_capped_at_forty(tmp_path):
    from core.discovery import _record_established_findings

    analysis_data = {
        "experiment_root": str(tmp_path),
        "analysis_context": {},
        "discovery_established_findings": [
            {"id": f"old{i}", "claim": f"old claim {i}", "verdict": "established", "run_id": "old-run"}
            for i in range(45)
        ],
    }
    _record_established_findings(
        analysis_data,
        [
            {
                "id": "new",
                "claim": "A genuinely new finding.",
                "verdict": "supported",
                "evidence_tier": "held_out",
            }
        ],
        run_id="new-run",
    )

    findings = analysis_data["discovery_established_findings"]
    assert len(findings) == 40
    assert findings[-1]["claim"] == "A genuinely new finding."
    assert findings[-1]["verdict"] == "established"


def test_director_evidence_updates_apply_to_hypothesis_ledger(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    class FakeRoleClient:
        def __init__(self):
            self.planning_round = 0
            self.director_round = 0

        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {
                            "id": "h1",
                            "claim": "Speed drops in the first minute.",
                            "priority": "high",
                        }
                    ]
                }
            if role == "analysis_planner":
                self.planning_round += 1
                return {
                    "tasks": [
                        _analysis_task(
                            f"h1-t{self.planning_round}",
                            "h1",
                            "Does early-session speed decrease?",
                            "Estimate the animal-level first-minute contrast.",
                        )
                    ]
                }
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                self.director_round += 1
                update = (
                    {
                        "hypothesis_id": "h1",
                        "direction": "supports",
                        "note": "Speed dropped 40% within 60 s.",
                        "confidence": "medium",
                        "verdict": "untested",
                    }
                    if self.director_round == 1
                    else {
                        "hypothesis_id": "h1",
                        "direction": "supports",
                        "note": "Replicated across all subjects.",
                        "confidence": "high",
                        "verdict": "supported",
                    }
                )
                return {
                    "direction_graph": {"nodes": [], "edges": []},
                    "next_directions": [],
                    "evidence_updates": [update],
                }
            if role == "synthesis":
                return {"report": "# Discovery Report", "established_findings": []}
            raise AssertionError(f"unexpected role {role}")

    def analysis_runner(prompt, analysis_data, callbacks=None):
        return {"summary": "done", "artifact_ids": ["result"]}

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    result = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=2, max_react_analyses=4),
        role_client=FakeRoleClient(),
        analysis_runner=analysis_runner,
    ).run()

    merged = {item["id"]: item for item in result["hypotheses"]}
    assert merged["h1"]["verdict"] == "supported"
    assert merged["h1"]["confidence"] == "high"
    assert merged["h1"]["evidence"] == [
        {
            "round": 1,
            "direction": "supports",
            "note": "Speed dropped 40% within 60 s.",
            "evidence_tier": "exploratory_same_data",
            "directional_status": "supports_prediction",
            "meaningfulness_status": "unresolved",
        },
        {
            "round": 2,
            "direction": "supports",
            "note": "Replicated across all subjects.",
            "evidence_tier": "exploratory_same_data",
            "directional_status": "supports_prediction",
            "meaningfulness_status": "unresolved",
        },
    ]
    assert result["rounds"][0]["evidence_updates"][0]["hypothesis_id"] == "h1"


def test_timed_out_task_cannot_change_verdict_or_establish_finding(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    roles_seen = []

    class FakeRoleClient:
        def invoke(self, role, payload):
            roles_seen.append(role)
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {
                            "id": "h1",
                            "claim": "Threat evokes a coordinated defensive state.",
                            "priority": "high",
                        }
                    ]
                }
            if role == "analysis_planner":
                return {
                    "tasks": [
                        _analysis_task(
                            "h1-t1",
                            "h1",
                            "Does threat evoke a coordinated defensive state?",
                            "Estimate one prespecified animal-level state contrast.",
                        )
                    ]
                }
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
                            "note": "The worker claimed a positive result.",
                            "confidence": "high",
                            "verdict": "supported",
                        }
                    ],
                }
            if role == "synthesis":
                return {
                    "report": "# Discovery Report",
                    "established_findings": [
                        {
                            "id": "h1",
                            "claim": "Threat evokes a coordinated defensive state.",
                            "verdict": "supported",
                        }
                    ],
                    "verdict_reconciliation": [
                        {
                            "id": "h1",
                            "final_verdict": "supported",
                            "overturns_ledger": True,
                            "reason": "The partial output looked persuasive.",
                        }
                    ],
                }
            if role == "theorist":
                if payload.get("bootstrap_accounts"):
                    assert not payload.get("round_evidence_updates")
                    return {"models": []}
                raise AssertionError("partial analyses must not update the live model board")
            raise AssertionError(f"unexpected role {role}")

    calls = 0

    def analysis_runner(prompt, analysis_data, callbacks=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "summary": "landscape complete",
                "status": "complete",
                "artifact_ids": ["landscape"],
                "published_result_ids": [],
            }
        return {
            "summary": "worker exceeded its allowance",
            "status": "timed_out",
            "artifact_ids": [],
            "published_result_ids": [],
        }

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    result = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=2),
        role_client=FakeRoleClient(),
        analysis_runner=analysis_runner,
    ).run()

    assert result["status"] == "partial"
    assert result["analysis_tasks"][0]["status"] == "timed_out"
    assert result["hypotheses"][0]["verdict"] == "untested"
    assert result["rounds"][0]["evidence_updates"] == []
    assert roles_seen.count("theorist") == 1  # Initial accounts only; no update from timed-out work.
    assert analysis_data.get("discovery_established_findings") in (None, [])


def test_synthesis_verdict_reconciliation_updates_ledger_and_findings(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    synthesis_payloads = []

    class FakeRoleClient:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {"id": "h1", "claim": "Mutants shorten wall-following bouts."},
                        {"id": "h2", "claim": "Center time increases across the session."},
                        {"id": "h3", "claim": "Rearing precedes locomotion onsets."},
                    ]
                }
            if role == "analysis_planner":
                return {
                    "tasks": [
                        _analysis_task(
                            "h1-t1",
                            "h1",
                            "Do mutants shorten wall-following bouts?",
                            "Estimate the prespecified animal-level group contrast.",
                        )
                    ]
                }
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {
                    "direction_graph": {"nodes": [], "edges": []},
                    "next_directions": [],
                    "evidence_updates": [
                        {
                            "hypothesis_id": "h1",
                            "direction": "mixed",
                            "note": "Possible arena-side confound.",
                            "confidence": "low",
                            "verdict": "confounded",
                            "evidence_tier": "held_out",
                        }
                    ],
                }
            if role == "synthesis":
                synthesis_payloads.append(payload)
                return {
                    "report": "# Discovery Report",
                    "established_findings": [
                        {
                            "id": "h1",
                            "claim": "Mutants shorten wall-following bouts.",
                            "verdict": "supported",
                        }
                    ],
                    "verdict_reconciliation": [
                        {
                            "id": "h1",
                            "final_verdict": "supported",
                            "overturns_ledger": True,
                            "reason": "Confound excluded by covariate analysis.",
                            "published_result_ids": ["covariate-result"],
                        },
                        {
                            "id": "h2",
                            "final_verdict": "contradicted",
                            "overturns_ledger": True,
                            "reason": "Effect reversed after normalization.",
                        },
                        {
                            "id": "ghost",
                            "final_verdict": "supported",
                            "overturns_ledger": True,
                            "reason": "unknown id",
                        },
                        {
                            "id": "h3",
                            "final_verdict": "plausible",
                            "overturns_ledger": False,
                            "reason": "",
                        },
                    ],
                }
            raise AssertionError(f"unexpected role {role}")

    analysis_data = {
        "experiment_root": str(tmp_path),
        "analysis_context": {
            "python_repl_results": [{"id": "covariate-result"}],
        },
    }
    result = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=2),
        role_client=FakeRoleClient(),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "completed",
            "status": "complete",
            "artifact_ids": ["result"],
            "published_result_ids": [],
        },
    ).run()

    ledger = {entry["id"]: entry for entry in synthesis_payloads[0]["evidence_ledger"]}
    assert set(ledger) == {"h1", "h2", "h3"}
    assert ledger["h1"]["verdict"] == "confounded"
    assert ledger["h1"]["confidence"] == "low"
    assert ledger["h1"]["evidence_tiers"] == ["exploratory_same_data"]
    assert ledger["h2"]["verdict"] == "untested"

    merged = {item["id"]: item for item in result["hypotheses"]}
    assert merged["h1"]["verdict"] == "supported"
    assert merged["h1"]["verdict_overturn_reason"] == "Confound excluded by covariate analysis."
    # Synthesis cannot overturn a hypothesis that had no completed evidence task.
    assert merged["h2"]["verdict"] == "untested"
    assert merged["h3"]["verdict"] == "untested"

    assert not analysis_data.get("discovery_established_findings")

    saved = {
        item["id"]: item["verdict"]
        for item in json.loads((Path(result["run_dir"]) / "hypotheses.json").read_text())
    }
    assert saved["h1"] == "supported"
    assert saved["h2"] == "untested"


def test_branch_requests_receive_stable_ids_and_deduplicate():
    from core.discovery import _merge_branch_requests

    request = {
        "source_hypothesis_id": "h1",
        "action": "rival",
        "scientific_question": "Does the opposing pattern explain the result?",
        "reason": "h1 was contradicted",
        "priority": "high",
    }
    first = _merge_branch_requests([], [request, request], 2)
    second = _merge_branch_requests(first, [request], 3)

    assert len(first) == len(second) == 1
    assert first[0]["id"].startswith("branch_")
    assert first[0]["status"] == "pending"
    assert first[0]["created_round"] == 2


def test_coverage_updates_preserve_all_durable_artifact_references():
    from core.discovery import _apply_coverage_updates

    ledger = {
        "oft/locomotion": {
            "domain_id": "oft/locomotion",
            "status": "surveyed",
            "artifact_ids": ["baseline_table"],
        }
    }
    _apply_coverage_updates(
        ledger,
        [
            {
                "domain_id": "oft/locomotion",
                "status": "signal",
                "summary": "Follow-up confirmed the group pattern.",
                "artifact_ids": ["followup_table", "baseline_table"],
            }
        ],
    )

    assert ledger["oft/locomotion"]["status"] == "signal"
    assert ledger["oft/locomotion"]["artifact_ids"] == [
        "baseline_table",
        "followup_table",
    ]


def test_exploratory_same_data_support_is_not_promoted_to_established_memory():
    from core.discovery import _validated_established_findings

    proposed = [{"id": "h1", "claim": "A supported exploratory pattern."}]
    hypothesis = {
        "id": "h1",
        "claim": "A supported exploratory pattern.",
        "verdict": "supported",
        "evidence": [
            {
                "direction": "supports",
                "evidence_tier": "exploratory_same_data",
            }
        ],
    }
    assert _validated_established_findings(proposed, [hypothesis], {"h1"}) == []

    hypothesis["evidence"].append({"direction": "supports", "evidence_tier": "held_out"})
    validated = _validated_established_findings(proposed, [hypothesis], {"h1"})
    assert validated[0]["evidence_tier"] == "held_out"


# Model board
# Discovery model board tests.


def _model_account(
    mid,
    *,
    account="a causal account",
    link="knockout raises drive",
    explains=(),
    unexplained=("gap",),
    depends=(),
    status="viable",
):
    return {
        "id": mid,
        "account": account,
        "manipulation_link": link,
        "explains": list(explains),
        "unexplained": list(unexplained),
        "assumptions": [],
        "depends_on_hypotheses": list(depends),
        "rival_of": "",
        "discriminating_predictions": [],
        "status": status,
        "retirement_reason": "",
    }


def test_model_board_normalization_enforces_humility_anchor_and_caps():
    from core.discovery import (
        DISCOVERY_MODEL_BOARD_LIVE_CAP,
        DISCOVERY_MODEL_PREDICTIONS_CAP,
        _normalize_model_board,
    )

    hubris = _model_account("m1", unexplained=())
    unanchored = _model_account("m2", link="")
    good = _model_account("m3")
    good["discriminating_predictions"] = [
        {
            "prediction": f"p{i}",
            "if_this_account": "x",
            "if_rival": "y",
            "hypothesis_id": "",
            "testable_now": True,
        }
        for i in range(DISCOVERY_MODEL_PREDICTIONS_CAP + 3)
    ]
    flood = [_model_account(f"f{i}") for i in range(DISCOVERY_MODEL_BOARD_LIVE_CAP + 2)]

    board = _normalize_model_board([hubris, unanchored, good] + flood)
    ids = [entry["id"] for entry in board]
    assert "m1" not in ids and "m2" not in ids and "m3" in ids
    live = [entry for entry in board if entry["status"] != "retired"]
    assert len(live) == DISCOVERY_MODEL_BOARD_LIVE_CAP
    kept = next(entry for entry in board if entry["id"] == "m3")
    assert len(kept["discriminating_predictions"]) == DISCOVERY_MODEL_PREDICTIONS_CAP


def test_model_board_normalization_removes_conflicting_one_way_rival_link():
    from core.discovery import _normalize_model_board

    first = _model_account("m1")
    second = _model_account("m2")
    third = _model_account("m3")
    first["rival_of"] = "m2"
    second["rival_of"] = "m3"
    third["rival_of"] = "m2"

    board = {item["id"]: item for item in _normalize_model_board([first, second, third])}

    assert board["m1"]["rival_of"] == ""
    assert board["m2"]["rival_of"] == "m3"
    assert board["m3"]["rival_of"] == "m2"


def test_model_scoring_counts_settled_verdicts_and_retires_contradicted_dependencies():
    from core.discovery import (
        _retire_models_with_contradicted_dependencies,
        _score_model_consistency,
    )

    hypotheses = [
        {"id": "h1", "verdict": "contradicted"},
        {"id": "h2", "verdict": "supported"},
        {"id": "h3", "verdict": "confounded"},
        {"id": "h4", "verdict": "untested"},
    ]
    board = [
        _model_account("m1", explains=("h1", "h2", "h3"), depends=("h2",)),
        _model_account("m2", explains=("h3", "h4"), depends=("h1",)),
    ]
    board = _score_model_consistency(
        _retire_models_with_contradicted_dependencies(board, hypotheses), hypotheses, 4
    )
    m1 = next(entry for entry in board if entry["id"] == "m1")
    m2 = next(entry for entry in board if entry["id"] == "m2")
    # Only supported and contradicted outcomes enter directional scoring.
    assert m1["consistency"] == {
        "directional_covered": 2,
        "directionally_tested": 0,
        "directionally_consistent": 0,
        "directionally_inconsistent": 0,
        "provisional_tested": 0,
        "directional_total": 2,
        "round": 4,
    }
    assert m1["status"] == "viable"
    assert m2["status"] == "retired" and "h1" in m2["retirement_reason"]
    assert m2["consistency"]["directional_covered"] == 0


def test_model_scoring_uses_directional_predictions_not_only_coverage():
    from core.discovery import _score_model_consistency

    hypotheses = [
        {"id": "h1", "verdict": "supported"},
        {"id": "h2", "verdict": "contradicted"},
    ]
    account = _model_account("m1", explains=("h1", "h2"))
    account["discriminating_predictions"] = [
        {"hypothesis_id": "h1", "predicted_verdict": "supported"},
        {"hypothesis_id": "h2", "predicted_verdict": "supported"},
    ]

    scored = _score_model_consistency([account], hypotheses, 3)[0]["consistency"]
    assert scored["directional_covered"] == 2
    assert scored["directionally_tested"] == 2
    assert scored["directionally_consistent"] == 1
    assert scored["directionally_inconsistent"] == 1

    account["discriminating_predictions"].append({"hypothesis_id": "h1", "predicted_verdict": "contradicted"})
    rescored = _score_model_consistency([account], hypotheses, 4)[0]["consistency"]
    assert rescored["directionally_tested"] == 1


def test_registry_carries_active_model_board_only_when_opted_in(tmp_path, monkeypatch):
    from core.discovery import (
        DiscoveryConfig,
        _registry_record_run,
        start_discovery_run,
    )

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    video = tmp_path / "videos" / "trial_9.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"1" * 64)
    analysis_data = {
        "experiment_root": str(tmp_path / "exp1"),
        "video_metadata": {"videos": {"v1": {"path": str(video)}}},
    }
    state = start_discovery_run(analysis_data, DiscoveryConfig())
    state["model_board"] = [
        _model_account("m1"),
        _model_account("m2", status="retired"),
    ]
    _registry_record_run(analysis_data, state)

    fresh = start_discovery_run(
        {
            "experiment_root": str(tmp_path / "exp2"),
            "video_metadata": {"videos": {"v1": {"path": str(video)}}},
        },
        DiscoveryConfig(),
    )
    assert fresh["model_board"] == []

    continued = start_discovery_run(
        {
            "experiment_root": str(tmp_path / "exp3"),
            "video_metadata": {"videos": {"v1": {"path": str(video)}}},
        },
        DiscoveryConfig(dataset_memory=True),
    )
    assert [entry["id"] for entry in continued["model_board"]] == ["m1"]


def test_theorist_composes_scored_model_board_after_settled_verdicts(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    roles_called = []

    class FakeRoleClient:
        def invoke(self, role, payload):
            roles_called.append(role)
            if role == "operational_definitions":
                return {"definitions": [{"term": "movement", "definition": "d", "status": "provisional"}]}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {"id": "h1", "claim": "c1", "priority": "high"},
                        {"id": "h2", "claim": "c2", "priority": "high"},
                        {"id": "h3", "claim": "c3", "priority": "high"},
                    ]
                }
            if role == "analysis_planner":
                return {
                    "tasks": [
                        _analysis_task("h1-t1", "h1", "q1?", "method one."),
                        _analysis_task("h2-t1", "h2", "q2?", "method two."),
                        _analysis_task("h3-t1", "h3", "q3?", "method three."),
                    ]
                }
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {
                    "direction_graph": {"nodes": [], "edges": []},
                    "next_directions": [],
                    "evidence_updates": [
                        {
                            "hypothesis_id": "h1",
                            "direction": "contradicts",
                            "note": "n",
                            "confidence": "high",
                            "verdict": "contradicted",
                        },
                        {
                            "hypothesis_id": "h2",
                            "direction": "supports",
                            "note": "n",
                            "confidence": "high",
                            "verdict": "supported",
                        },
                        {
                            "hypothesis_id": "h3",
                            "direction": "mixed",
                            "note": "n",
                            "confidence": "low",
                            "verdict": "confounded",
                        },
                    ],
                }
            if role == "theorist":
                return {
                    "models": [
                        _model_account("m1", explains=("h1", "h2"), depends=("h2",)),
                        _model_account("m2", link=""),
                        _model_account("m3", explains=("h3",), depends=("h1",)),
                    ]
                }
            if role == "synthesis":
                return {"report": "# Discovery Report\n\nDone."}
            raise AssertionError(f"unexpected role {role}")

    def fake_analysis_runner(prompt, analysis_data, callbacks=None):
        return {"summary": "analysis complete", "artifacts": ["plots/a.png"]}

    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            goal="Compose accounts",
            max_rounds=2,
            max_react_analyses=6,
        ),
        role_client=FakeRoleClient(),
        analysis_runner=fake_analysis_runner,
    )
    result = runner.run()

    assert "theorist" in roles_called
    assert "skeptic" not in roles_called
    board = result["model_board"]
    ids = {entry["id"]: entry for entry in board}
    assert "m2" not in ids  # missing manipulation anchor
    assert ids["m1"]["status"] == "viable"
    assert ids["m1"]["consistency"] == {
        "directional_covered": 2,
        "directionally_tested": 0,
        "directionally_consistent": 0,
        "directionally_inconsistent": 0,
        "provisional_tested": 0,
        "directional_total": 2,
        "round": 2,
    }
    assert ids["m3"]["status"] == "retired" and "h1" in ids["m3"]["retirement_reason"]
    run_dir = tmp_path / "long_term_memory" / "discovery" / result["run_id"]
    assert json.loads((run_dir / "model_board.json").read_text())
