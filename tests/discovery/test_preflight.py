"""Definition checks before Discovery uses them."""

import json
import threading
from pathlib import Path

import pytest

from core.discovery_result import format_result_block

from .builders import (
    _adjusted_component,
    _contract,
    _edge_definition,
    _RecompileRoleClient,
    _runner_with_state,
    _task,
)

# Preflight
# Discovery preflight tests.


def _preflight_runner(outcomes):
    calls = []

    def runner(prompt, analysis_data, callbacks=None):
        calls.append(prompt)
        status = outcomes.pop(0) if outcomes else "passed"
        return {
            "summary": "Eligibility computed.\n\n"
            + format_result_block(
                analysis_status="complete",
                evidence_disposition="technical_only",
                qa_impact="pass",
                applicability_status=status,
            ),
            "artifact_ids": [f"eligibility_{len(calls)}"],
        }

    runner.calls = calls
    return runner


def _novel_rule(term="opportunity enrichment", hypothesis_ids=("h1",)):
    return {
        "term": term,
        "definition": (
            "Rotate the object mask about the arena centre; an animal is eligible only "
            "when the full mask stays inside the arena for 80% of frames."
        ),
        "status": "frozen",
        "rationale": "prospective convention",
        "hypothesis_ids": list(hypothesis_ids),
        "source_artifact_ids": [],
        "exact_protocol_reuse": False,
        "applicability_required": True,
        "minimum_eligible_fraction": 0.8,
    }


def _parallel_preflight_probe():
    lock = threading.Lock()
    release = threading.Event()
    stats = {"active": 0, "maximum": 0, "calls": 0}

    def analysis_runner(prompt, _analysis_data, _callbacks=None):
        term = prompt.split("Candidate term: ", 1)[1].splitlines()[0]
        with lock:
            stats["active"] += 1
            stats["calls"] += 1
            stats["maximum"] = max(stats["maximum"], stats["active"])
            if stats["active"] >= 3:
                release.set()
        release.wait(1.0)
        with lock:
            stats["active"] -= 1
        return {
            "status": "complete",
            "summary": f"Applicability passed for {term}.",
            "artifact_ids": [f"artifact-{term}"],
            "published_result_ids": [],
            "applicability_status": "passed",
            "qa_impact": "pass",
        }

    analysis_runner.parallel_safe = True
    return analysis_runner, stats


def test_definition_preflights_use_parallel_safe_runner_and_preserve_order(tmp_path):
    analysis_runner, stats = _parallel_preflight_probe()
    runner, state = _runner_with_state(tmp_path, analysis_runner, [])
    definitions = [_novel_rule(term) for term in ("rule a", "rule b", "rule c")]

    accepted, failures = runner._preflight_candidate_definitions(state, definitions, 1)

    assert failures == []
    assert [item["term"] for item in accepted] == ["rule a", "rule b", "rule c"]
    assert stats == {"active": 0, "maximum": 3, "calls": 6}
    assert {item["status"] for item in state["definition_preflights"]} == {"passed"}
    persisted = json.loads((Path(state["run_dir"]) / "state.json").read_text())
    assert len(persisted["definition_preflights"]) == 3


def test_definition_preflight_parallel_one_is_the_serial_opt_out(tmp_path):
    from core.discovery import DiscoveryConfig

    analysis_runner, stats = _parallel_preflight_probe()
    runner, state = _runner_with_state(tmp_path, analysis_runner, [])
    runner.config = DiscoveryConfig(
        max_rounds=3,
        max_react_analyses=8,
        literature_checks=0,
        parallel_analyses=1,
    ).normalized()
    definitions = [_novel_rule(term) for term in ("rule a", "rule b", "rule c")]

    accepted, failures = runner._preflight_candidate_definitions(state, definitions, 1)

    assert failures == []
    assert [item["term"] for item in accepted] == ["rule a", "rule b", "rule c"]
    assert stats == {"active": 0, "maximum": 1, "calls": 6}


def test_parallel_preflight_transport_loss_preserves_completed_peer(tmp_path):
    from core.discovery import (
        DiscoveryConfig,
        DiscoveryRuntimeInterrupted,
    )
    from core.discovery_result import RUNTIME_TRANSPORT_FAILURE_KIND

    started = threading.Barrier(2)

    def analysis_runner(prompt, _analysis_data, _callbacks=None):
        started.wait(timeout=1.0)
        if "Candidate term: broken rule" in prompt:
            return {
                "status": "failed",
                "summary": "Codex app-server stopped producing output.",
                "error": "Codex app-server stopped producing output.",
                "failure_kind": RUNTIME_TRANSPORT_FAILURE_KIND,
                "retryable": True,
                "durable_work": False,
                "artifact_ids": [],
                "published_result_ids": [],
            }
        return {
            "status": "complete",
            "summary": "Applicability passed.",
            "artifact_ids": ["durable-peer-artifact"],
            "published_result_ids": [],
            "applicability_status": "passed",
            "qa_impact": "pass",
        }

    analysis_runner.parallel_safe = True
    runner, state = _runner_with_state(tmp_path, analysis_runner, [])
    runner.config = DiscoveryConfig(
        max_rounds=3,
        max_react_analyses=8,
        literature_checks=0,
        parallel_analyses=2,
    ).normalized()

    with pytest.raises(DiscoveryRuntimeInterrupted):
        runner._preflight_candidate_definitions(
            state,
            [_novel_rule("good rule"), _novel_rule("broken rule")],
            1,
        )

    records = {item["term"]: item for item in state["definition_preflights"]}
    assert records["good rule"]["status"] == "passed"
    assert records["broken rule"]["status"] == "runtime_interrupted"
    assert records["broken rule"]["analysis_slots_used"] == 0
    assert runner._analyses_used == 2
    persisted = json.loads((Path(state["run_dir"]) / "state.json").read_text())
    persisted_records = {item["term"]: item for item in persisted["definition_preflights"]}
    assert persisted_records["good rule"]["status"] == "passed"
    assert persisted_records["broken rule"]["status"] == "runtime_interrupted"


def test_failed_preflight_gets_one_label_blind_rewrite_before_triage(tmp_path):
    hypotheses = [
        {
            "id": "h1",
            "claim": "claim",
            "priority": "high",
            "verdict": "untested",
            "closure_status": "open",
            "evidence": [],
        }
    ]
    runner, state = _runner_with_state(tmp_path, _preflight_runner(["failed", "passed"]), hypotheses)

    accepted, failures = runner._preflight_candidate_definitions(state, [_novel_rule()], 1)
    assert accepted == []
    assert [item["definition"]["term"] for item in failures] == ["opportunity enrichment"]

    recompiled, triage = runner._recompile_definitions(state, failures, 1, {})

    assert triage == []
    assert [item["term"] for item in recompiled] == ["opportunity enrichment v2"]
    assert recompiled[0]["recompile_of"] == "opportunity enrichment"
    assert recompiled[0]["applicability_preflight"]["status"] == "passed"
    assert state["definition_recompiles"][0]["lineage"] == "opportunity enrichment"
    assert len(runner.analysis_runner.calls) == 3


def test_definition_schema_carries_explicit_recompile_lineage():
    from core.discovery import _Definition, _DefinitionsOutput

    schema = _Definition.model_json_schema()

    assert "recompile_of" in schema["properties"]
    assert "recompile_of" in schema["required"]

    definition = {
        "term": "rule v2",
        "definition": "Apply the exact frozen rule.",
        "status": "frozen",
        "rationale": "label-blind repair",
        "hypothesis_ids": ["h1"],
        "source_artifact_ids": [],
        "exact_protocol_reuse": False,
        "applicability_required": True,
        "minimum_eligible_fraction": 0.8,
        "recompile_of": "rule v1",
    }
    with pytest.raises(ValueError, match="recompile_of lineage may appear only once"):
        _DefinitionsOutput.model_validate(
            {
                "definitions": [
                    definition,
                    {**definition, "term": "different rule v2"},
                ]
            }
        )


def test_batched_recompile_keeps_shared_hypotheses_in_separate_lineages(tmp_path):
    hypotheses = [
        {
            "id": "h1",
            "claim": "claim",
            "priority": "high",
            "verdict": "untested",
            "closure_status": "open",
            "evidence": [],
        }
    ]
    runner, state = _runner_with_state(
        tmp_path,
        _preflight_runner(["failed", "failed", "passed", "passed"]),
        hypotheses,
    )
    originals = [
        _novel_rule("shared support", ("h1",)),
        _novel_rule("condition-specific contrast", ("h1",)),
    ]
    _accepted, failures = runner._preflight_candidate_definitions(state, originals, 1)

    recompiled, triage = runner._recompile_definitions(state, failures, 1, {})

    assert triage == []
    assert {item["term"]: item["recompile_of"] for item in recompiled} == {
        "shared support v2": "shared support",
        "condition-specific contrast v2": "condition-specific contrast",
    }
    assert {item["replacement_term"]: item["lineage"] for item in state["definition_recompiles"]} == {
        "shared support v2": "shared support",
        "condition-specific contrast v2": "condition-specific contrast",
    }


def test_recompile_never_infers_missing_lineage_from_shared_hypotheses(tmp_path):
    class MissingLineageRoleClient(_RecompileRoleClient):
        def invoke(self, role, payload):
            result = super().invoke(role, payload)
            if role == "operational_definitions":
                for definition in result["definitions"]:
                    definition.pop("recompile_of", None)
            return result

    hypotheses = [
        {
            "id": "h1",
            "claim": "claim",
            "priority": "high",
            "verdict": "untested",
            "closure_status": "open",
            "evidence": [],
        }
    ]
    runner, state = _runner_with_state(tmp_path, _preflight_runner(["failed", "failed"]), hypotheses)
    runner.role_client = MissingLineageRoleClient()
    originals = [
        _novel_rule("shared support", ("h1",)),
        _novel_rule("condition-specific contrast", ("h1",)),
    ]
    _accepted, failures = runner._preflight_candidate_definitions(state, originals, 1)

    recompiled, _triage = runner._recompile_definitions(state, failures, 1, {})

    assert recompiled == []
    assert state.get("definition_recompiles") == []
    assert {item["issue"] for item in state["definition_compile_warnings"]} == {"missing_recompile_of"}


def test_second_preflight_failure_closes_the_hypothesis_by_design(tmp_path):
    hypotheses = [
        {
            "id": "h1",
            "claim": "claim",
            "priority": "high",
            "verdict": "untested",
            "closure_status": "open",
            "evidence": [],
        }
    ]
    runner, state = _runner_with_state(tmp_path, _preflight_runner(["failed", "failed"]), hypotheses)
    _accepted, failures = runner._preflight_candidate_definitions(state, [_novel_rule()], 1)
    recompiled, triage = runner._recompile_definitions(state, failures, 1, {})

    assert recompiled == []
    assert [item["hypothesis_id"] for item in triage] == ["h1"]
    assert triage[0]["blocker_type"] == "construct"


def test_runtime_preflight_is_requeued_without_recompile_or_budget_charge(tmp_path):
    from core.discovery import DiscoveryRuntimeInterrupted
    from core.discovery_result import RUNTIME_TRANSPORT_FAILURE_KIND

    def interrupted(*_args, **_kwargs):
        return {
            "status": "failed",
            "summary": "Codex app-server stopped producing output.",
            "error": "Codex app-server stopped producing output.",
            "failure_kind": RUNTIME_TRANSPORT_FAILURE_KIND,
            "retryable": True,
            "durable_work": False,
            "artifact_ids": [],
            "published_result_ids": [],
        }

    hypotheses = [
        {
            "id": "h1",
            "claim": "claim",
            "priority": "high",
            "verdict": "untested",
            "closure_status": "open",
            "evidence": [],
        }
    ]
    runner, state = _runner_with_state(tmp_path, interrupted, hypotheses)

    with pytest.raises(DiscoveryRuntimeInterrupted):
        runner._preflight_candidate_definitions(state, [_novel_rule()], 1)

    assert runner._analyses_used == 0
    assert state["definitions_need_retry"] is True
    assert state["definition_preflights"][0]["status"] == "runtime_interrupted"
    assert state["definition_preflights"][0]["analysis_slots_used"] == 0
    assert state.get("definition_recompiles") in (None, [])
    assert state.get("design_triage") == []
    assert state["hypotheses"][0]["closure_status"] == "open"


def test_resume_migration_reopens_legacy_transport_triage(tmp_path):
    hypotheses = [
        {
            "id": "h1",
            "claim": "claim",
            "priority": "high",
            "verdict": "untested",
            "closure_status": "closed_design",
            "closure_reason": "No replacement passed: Codex app-server stopped producing output.",
            "evidence": [],
        }
    ]
    runner, state = _runner_with_state(tmp_path, _preflight_runner([]), hypotheses)
    runtime_result = {
        "status": "failed",
        "summary": "Analysis worker failed: Codex app-server stopped producing output.",
        "error": "Codex app-server stopped producing output.",
    }
    state["definition_preflights"] = [{"candidate_hash": "x", "status": "failed", "result": runtime_result}]
    state["definition_recompiles"] = [{"lineage": "rule v1", "reason": runtime_result["summary"]}]
    state["design_triage"] = [{"hypothesis_id": "h1", "reason": runtime_result["summary"]}]

    assert runner._migrate_runtime_transport_failures(state) is True
    assert state["definition_preflights"] == []
    assert state.get("definition_recompiles") in (None, [])
    assert state["design_triage"] == []
    assert state["hypotheses"][0]["closure_status"] == "open"
    assert state["definitions_need_retry"] is True
    assert len(state["runtime_interruptions"]) == 3


def test_protocol_blocked_decision_settles_without_repeating_preflight(tmp_path):
    from core.discovery import _freeze_definition_batch

    hypotheses = [
        {
            "id": "h1",
            "claim": "claim",
            "priority": "high",
            "verdict": "untested",
            "closure_status": "open",
            "evidence": [],
        }
    ]
    runner, state = _runner_with_state(tmp_path, _preflight_runner(["failed", "passed"]), hypotheses)
    state["definitions"], _ = _freeze_definition_batch([], [_novel_rule()])
    task_by_id = {
        "t1": {
            "id": "t1",
            "hypothesis_ids": ["h1"],
            "definition_terms": ["opportunity enrichment"],
            "decision_role": "decisive",
            "task_type": "inferential",
        }
    }
    blocked = [
        {
            "task_id": "t1",
            "hypothesis_ids": ["h1"],
            "result": {
                "status": "complete",
                "summary": "Only 1 of 30 units was eligible.\n\n"
                + format_result_block(
                    analysis_status="complete",
                    scientific_outcome="protocol_blocked",
                    evidence_disposition="protocol_blocked",
                ),
                "artifact_ids": ["t1__eligibility"],
            },
        }
    ]

    triage = runner._route_ineligible_decision_analyses(state, blocked, task_by_id, 2)

    assert [item["hypothesis_id"] for item in triage] == ["h1"]
    assert state["hypotheses"][0]["verdict"] == "inconclusive"
    assert task_by_id["t1"]["status"] == "complete"
    assert task_by_id["t1"]["retryable"] is False
    assert len(state["definitions"]) == 1
    assert runner.role_client.role_calls == []
    assert not state.get("definition_preflights")


def test_qa_failures_retry_without_recompiling_or_closing_hypotheses(tmp_path):
    from core.discovery import _decision_result_route, _freeze_definition_batch

    hypotheses = [
        {
            "id": "h1",
            "claim": "claim",
            "priority": "high",
            "verdict": "untested",
            "closure_status": "open",
        }
    ]
    runner, state = _runner_with_state(tmp_path, _preflight_runner([]), hypotheses)
    state["definitions"], _ = _freeze_definition_batch([], [_novel_rule()])
    result = {
        "status": "complete",
        "summary": "The eligibility plot renderer failed.\n\n"
        + format_result_block(
            analysis_status="complete",
            scientific_outcome="protocol_blocked",
            evidence_disposition="protocol_blocked",
            applicability_status="failed",
            qa_impact="tool_failure",
        ),
        "artifact_ids": ["broken-plot"],
    }
    analysis = {"task_id": "t1", "hypothesis_ids": ["h1"], "result": result}
    task = {
        "id": "t1",
        "status": "complete",
        "result": dict(result),
        "definition_terms": ["opportunity enrichment"],
    }
    task_by_id = {"t1": task}

    assert _decision_result_route(result) == "mechanical_retry"
    runner._requeue_mechanical_decision_analyses([analysis], task_by_id)
    triage = runner._route_ineligible_decision_analyses(state, [analysis], task_by_id, 2)

    assert triage == []
    assert task["status"] == "partial"
    assert task["result"]["routing"] == "mechanical_retry"
    assert hypotheses[0]["closure_status"] == "open"
    assert "protocol_block_count" not in hypotheses[0]
    assert state.get("definition_recompiles") in (None, [])
    assert runner.role_client.role_calls == []


def test_preflight_budget_boundary_still_synthesizes_a_report(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    roles = []

    class Roles:
        def invoke(self, role, payload):
            roles.append(role)
            if role == "landscape_curator":
                return {
                    "landscape_summary": "Landscape complete.",
                    "observations": [],
                    "coverage_updates": [],
                }
            if role == "hypothesis":
                return {"hypotheses": [{"id": "h1", "claim": "A differs from B.", "priority": "high"}]}
            if role == "operational_definitions":
                first = _novel_rule()
                second = {
                    **_novel_rule(),
                    "term": "secondary eligibility rule",
                    "definition": (
                        "Require a second label-blind eligibility check with at least 80% valid frames."
                    ),
                }
                return {"definitions": [first, second]}
            if role == "synthesis":
                return {
                    "report": "# Budget-limited report",
                    "established_findings": [],
                    "verdict_reconciliation": [],
                }
            if role == "theorist":
                return {"models": []}
            return {}

    result = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            max_rounds=1,
            max_react_analyses=1,
            parallel_analyses=1,
            literature_checks=0,
        ),
        role_client=Roles(),
        analysis_runner=lambda prompt, *_args, **_kwargs: (
            {
                "status": "complete",
                "summary": "Applicability passed.",
                "artifact_ids": ["preflight-artifact"],
                "published_result_ids": [],
                "applicability_status": "passed",
                "qa_impact": "pass",
            }
            if prompt.startswith("Discovery operational-definition applicability preflight")
            else {
                "status": "complete",
                "summary": "Landscape complete.",
                "artifact_ids": ["landscape-artifact"],
                "published_result_ids": [],
            }
        ),
    ).run()

    assert "synthesis" in roles
    assert result["final_report_path"].endswith("final_report.md")
    assert result["status"] != "blocked"
    assert result["hypotheses"][0]["closure_status"] == "closed_budget"
    assert result["definition_preflights"][-1]["status"] == "budget_exhausted"


def test_superseded_definitions_are_not_ready_and_planner_tasks_citing_them_are_rejected():
    from core.discovery import (
        _bind_frozen_definition_protocols,
        _freeze_definition_batch,
        _task_definitions_ready,
    )

    definitions, _ = _freeze_definition_batch(
        [],
        [_novel_rule(), _novel_rule(term="opportunity enrichment v2")],
    )
    definitions[0]["superseded_by"] = "opportunity enrichment v2"
    stale = _task(definition_terms=["opportunity enrichment"])
    fresh = _task(task_id="t2", definition_terms=["opportunity enrichment v2"])

    assert _task_definitions_ready(stale, definitions) is False
    assert _task_definitions_ready(fresh, definitions) is True
    rejections = []
    bound = _bind_frozen_definition_protocols([stale, fresh], definitions, rejections)
    assert [item["id"] for item in bound] == ["t2"]
    assert rejections[0]["reason"] == "superseded_operational_definition_terms"


def test_preflight_prompt_names_the_frozen_hash_and_registers_a_reusable_table(
    tmp_path,
):
    from core.derived_artifact_registry import register_derived_artifact
    from core.discovery import (
        _definition_protocol_manifest,
        _freeze_definition,
        _reusable_input_table_id,
    )

    analysis_runner = _preflight_runner(["passed"])
    runner, state = _runner_with_state(tmp_path, analysis_runner, [])
    definition = _novel_rule("rule a")
    frozen_hash = _freeze_definition(dict(definition))["definition_hash"]

    accepted, failures = runner._preflight_candidate_definitions(state, [definition], 1)

    assert failures == []
    prompt = analysis_runner.calls[0]
    assert f"Definition hash: {frozen_hash}" in prompt
    assert "_feature_table" in prompt
    assert state["definition_preflights"][-1]["input_table_artifact_id"] == ""
    assert [item["type"] for item in state["definition_compile_warnings"]] == [
        "preflight_input_table_missing"
    ]

    table = tmp_path / "rule_a.csv"
    table.write_text("unit_id,value\na,1\n", encoding="utf-8")
    register_derived_artifact(
        runner.analysis_data,
        "eligibility_1",
        artifact_type="rule_a_feature_table",
        paths={"table": str(table)},
        parameters={"definition_hash": frozen_hash},
        qa_status="PASS",
    )
    stale = tmp_path / "stale.csv"
    stale.write_text("unit_id,value\na,1\n", encoding="utf-8")
    register_derived_artifact(
        runner.analysis_data,
        "eligibility_stale",
        artifact_type="rule_a_feature_table",
        paths={"table": str(stale)},
        parameters={"definition_hash": frozen_hash},
        qa_status="PASS",
    )
    stale.unlink()
    accepted[0]["applicability_preflight"]["result"]["artifact_ids"] = [
        "eligibility_stale",
        "eligibility_1",
    ]
    manifest = _definition_protocol_manifest(accepted, analysis_data=runner.analysis_data)
    entries = manifest[0]["applicability_artifacts"]
    assert [entry["artifact_id"] for entry in entries] == ["eligibility_1"]
    assert entries[0]["columns"] == ["unit_id", "value"]
    assert entries[0]["hash_matches_frozen"] is True
    assert "applicability_artifacts" not in _definition_protocol_manifest(accepted)[0]
    assert (
        _reusable_input_table_id(runner.analysis_data, ["eligibility_stale", "eligibility_1"], frozen_hash)
        == "eligibility_1"
    )


def test_passed_preflight_without_its_table_gets_one_repair_call(tmp_path):
    from core.derived_artifact_registry import register_derived_artifact

    calls = []

    def analysis_runner(prompt, analysis_data, callbacks=None):
        calls.append(prompt)
        artifact_ids = [f"eligibility_{len(calls)}"]
        if "registered no reusable _feature_table" in prompt:
            frozen_hash = prompt.split("Definition hash: ", 1)[1].splitlines()[0]
            table = tmp_path / "rule_a_table.csv"
            table.write_text("unit_id,value\na,1\n", encoding="utf-8")
            register_derived_artifact(
                analysis_data,
                "rule_a_feature_table_v1",
                artifact_type="rule_a_feature_table",
                paths={"table": str(table)},
                parameters={"definition_hash": frozen_hash},
                qa_status="PASS",
            )
            artifact_ids = ["rule_a_feature_table_v1"]
        return {
            "summary": "Eligibility computed.\n\n"
            + format_result_block(
                analysis_status="complete",
                evidence_disposition="technical_only",
                qa_impact="pass",
                applicability_status="passed",
            ),
            "artifact_ids": artifact_ids,
        }

    runner, state = _runner_with_state(tmp_path, analysis_runner, [])
    accepted, failures = runner._preflight_candidate_definitions(state, [_novel_rule("rule a")], 1)

    assert failures == [] and len(accepted) == 1
    assert len(calls) == 2
    assert "do not recompute eligibility" in calls[1]
    record = state["definition_preflights"][-1]
    assert record["status"] == "passed"
    assert record["input_table_retry"] is True
    assert record["input_table_artifact_id"] == "rule_a_feature_table_v1"
    assert record["analysis_slots_used"] == 2
    assert record["result"]["artifact_ids"] == ["eligibility_1", "rule_a_feature_table_v1"]
    assert runner._analyses_used == 2
    assert [item["type"] for item in state["definition_compile_warnings"]] == []


def test_preflight_without_decision_leaves_only_its_definition_undecided(tmp_path):
    """A preflight that hits its deadline must not stop the run or the other preflights."""

    def analysis_runner(prompt, _analysis_data, _callbacks=None):
        term = prompt.split("Candidate term: ", 1)[1].splitlines()[0]
        if term == "slow rule":
            return {
                "status": "partial",
                "summary": "Analysis reached its task deadline before producing a final response.",
                "artifact_ids": [],
                "published_result_ids": [],
            }
        return {
            "status": "complete",
            "summary": f"Applicability passed for {term}.",
            "artifact_ids": [f"artifact-{term}"],
            "published_result_ids": [],
            "applicability_status": "passed",
            "qa_impact": "pass",
        }

    for parallel in (1, 3):
        from core.discovery import DiscoveryConfig

        analysis_runner.parallel_safe = True
        runner, state = _runner_with_state(tmp_path / f"p{parallel}", analysis_runner, [])
        runner.config = DiscoveryConfig(
            max_rounds=3, max_react_analyses=12, literature_checks=0, parallel_analyses=parallel
        ).normalized()
        definitions = [
            _novel_rule("rule a", ("h1",)),
            _novel_rule("slow rule", ("h2",)),
            _novel_rule("rule c", ("h3",)),
        ]

        accepted, failures = runner._preflight_candidate_definitions(state, definitions, 2)

        assert [item["term"] for item in accepted] == ["rule a", "rule c"]
        assert failures == []
        undecided = state["definition_preflights_undecided"]
        assert [item["term"] for item in undecided] == ["slow rule"]
        assert undecided[0]["hypothesis_ids"] == ["h2"]
        assert "deadline" in undecided[0]["reason"]
        statuses = {item["term"]: item["status"] for item in state["definition_preflights"]}
        assert statuses == {"rule a": "passed", "slow rule": "incomplete", "rule c": "passed"}


# Bound protocols
# Discovery protocol binding tests.


def test_definition_manifest_is_bounded_and_outcome_blind():
    from core.discovery import (
        DISCOVERY_DEFINITION_MANIFEST_MAX_ITEMS,
        _definition_hypothesis_cards,
        _definition_protocol_manifest,
    )

    manifest = _definition_protocol_manifest(
        [{"term": f"term-{index}", "definition": "x" * 6000} for index in range(100)]
    )
    assert len(manifest) <= DISCOVERY_DEFINITION_MANIFEST_MAX_ITEMS
    assert len(json.dumps(manifest).encode("utf-8")) <= 48 * 1024 + 7000
    cards = _definition_hypothesis_cards(
        [{"id": "h1", "claim": "claim", "evidence": ["secret outcome"], "verdict": "supported"}]
    )
    assert "evidence" not in cards[0]
    assert "verdict" not in cards[0]


def test_definition_context_embeds_only_registered_protocol_json(tmp_path):
    from core.analysis_sdk import AnalysisSDK
    from core.discovery_contracts import definition_source_context

    table = tmp_path / "animal_summary.json"
    protocol = tmp_path / "object_protocol.json"
    table.write_text(json.dumps({"secret_rows": [1, 2, 3]}), encoding="utf-8")
    protocol.write_text(json.dumps({"translations": 8}), encoding="utf-8")
    analysis = {"experiment_root": str(tmp_path), "analysis_context": {}}
    sdk = AnalysisSDK(analysis)
    sdk.register_derived_artifact("animal-summary", artifact_type="result_table", paths={"json": str(table)})
    sdk.register_derived_artifact(
        "object-protocol-v2",
        artifact_type="analysis_protocol",
        paths={"protocol": str(protocol)},
    )
    context = definition_source_context(
        analysis,
        [{"id": "h1", "origin_observation_ids": ["o1"]}],
        [
            {
                "id": "o1",
                "artifact_ids": ["animal-summary", "object-protocol-v2"],
            }
        ],
    )
    manifests = {item["id"]: item for item in context["source_artifact_manifests"]}
    assert "protocol_payload" not in manifests["animal-summary"]
    assert manifests["object-protocol-v2"]["protocol_payload"] == {"translations": 8}


def test_frozen_component_declarations_license_and_govern_planner_contracts():
    from core.discovery import (
        _bind_frozen_definition_protocols,
        _definition_component_contract_issues,
        _downgrade_unresolved_component_adjustments,
        _freeze_definition,
    )

    definition = _freeze_definition(_edge_definition(_adjusted_component("mediator", "direct_effect")))
    assert _definition_component_contract_issues(definition) == []

    planner_variable = {
        "name": "post-minus-pre path length",
        "timing": "concurrent",
        "causal_role": "unknown",
        "use": "primary_adjustment",
        "rationale": "",
    }
    unlinked = _task(
        "bare",
        decision_contract=_contract(estimand_kind="association", adjustment_variables=[planner_variable]),
    )
    rejections = []
    assert _bind_frozen_definition_protocols([unlinked], [definition], rejections) == []
    assert rejections[0]["issues"] == ["causally_unresolved_primary_adjustment:post-minus-pre_path_length"]

    cited = _task(
        "edge-decision",
        definition_terms=["distance-adjusted edge allocation"],
        decision_component_ids=["edge_phase_path_adjusted"],
        decision_contract=_contract(estimand_kind="association", adjustment_variables=[planner_variable]),
    )
    bound = _bind_frozen_definition_protocols([cited], [definition], rejections)
    assert [task["id"] for task in bound] == ["edge-decision"]
    contract = bound[0]["decision_contract"]
    assert contract["estimand_kind"] == "direct_effect"
    assert contract["adjustment_variables"][0]["causal_role"] == "mediator"
    assert bound[0]["definition_bound_adjustments"] == ["post-minus-pre path length"]

    unlicensed = _edge_definition(_adjusted_component("unknown", "association"))
    assert _definition_component_contract_issues(unlicensed) == [
        {
            "component_id": "edge_phase_path_adjusted",
            "issues": ["causally_unresolved_primary_adjustment:post-minus-pre_path_length"],
        }
    ]
    warnings = _downgrade_unresolved_component_adjustments(unlicensed)
    assert warnings[0]["type"] == "component_primary_adjustment_downgraded"
    assert (
        unlicensed["required_decision_components"][0]["adjustment_variables"][0]["use"] == "sensitivity_only"
    )
    assert _definition_component_contract_issues(unlicensed) == []


def test_frozen_hashes_ignore_absent_component_declarations():
    from core.discovery import _definition_fingerprint

    legacy = {
        "term": "upper speed",
        "definition": "90th percentile body-center speed.",
        "required_decision_components": [
            {
                "id": "phase_main",
                "description": "main effect",
                "component_type": "primary",
                "required_for_closure": True,
            }
        ],
    }
    declared = {
        **legacy,
        "required_decision_components": [
            {
                **legacy["required_decision_components"][0],
                "hypothesis_ids": ["h_main"],
                "estimand_kind": "unspecified",
                "adjustment_variables": [],
            }
        ],
    }
    assert _definition_fingerprint(declared) == _definition_fingerprint(legacy)


def test_component_scope_is_explicit_and_shared_definitions_are_asked_to_scope():
    from core.discovery import (
        _definition_component_scope_issues,
        _missing_required_decision_components,
        _settle_component_scopes,
    )

    definition = {
        "term": "upper speed",
        "hypothesis_ids": ["h_main", "h_interaction"],
        "required_decision_components": [
            {
                "id": "phase_main",
                "description": "main effect",
                "component_type": "primary",
                "required_for_closure": True,
            },
            {
                "id": "ko_vs_wt",
                "description": "interaction contrast",
                "component_type": "primary",
                "required_for_closure": True,
                "hypothesis_ids": ["h_interaction"],
            },
            {
                "id": "coverage_check",
                "description": "coverage sensitivity",
                "component_type": "sensitivity",
                "required_for_closure": True,
            },
        ],
    }
    state = {
        "definitions": [definition],
        "analysis_tasks": [
            {
                "id": "interaction-task",
                "hypothesis_ids": ["h_interaction"],
                "task_type": "inferential",
                "decision_role": "decisive",
                "definition_terms": ["upper speed"],
                "decision_component_ids": ["ko_vs_wt"],
                "status": "complete",
                "result": {
                    "status": "complete",
                    "summary": "done",
                    "artifact_ids": ["result"],
                    "evidence_disposition": "eligible",
                    "qa_impact": "pass",
                },
            }
        ],
    }

    interaction = _missing_required_decision_components(state, "h_interaction")
    assert [item["component_id"] for item in interaction] == ["phase_main", "coverage_check"]
    main = _missing_required_decision_components(state, "h_main")
    assert [item["component_id"] for item in main] == ["phase_main", "coverage_check"]
    assert _definition_component_scope_issues(definition) == [
        {
            "component_id": "phase_main",
            "issues": ["unscoped_primary_component_on_shared_definition"],
        }
    ]
    assert [item["type"] for item in _settle_component_scopes(definition)] == [
        "component_scope_defaulted_to_all"
    ]

    definition["required_decision_components"][0]["hypothesis_ids"] = ["h_main"]
    assert [
        item["component_id"] for item in _missing_required_decision_components(state, "h_interaction")
    ] == ["coverage_check"]
    assert _definition_component_scope_issues(definition) == []
    assert _definition_component_scope_issues({**definition, "hypothesis_ids": ["h_main"]}) == [
        {
            "component_id": "ko_vs_wt",
            "issues": ["component_scope_unknown_hypothesis:h_interaction"],
        }
    ]

    definition["required_decision_components"][0]["hypothesis_ids"] = ["h_typo"]
    assert _missing_required_decision_components(state, "h_main") == [
        item
        for item in _missing_required_decision_components(state, "h_main")
        if item["component_id"] != "phase_main"
    ]
    assert _definition_component_scope_issues(definition) == [
        {
            "component_id": "phase_main",
            "issues": ["component_scope_unknown_hypothesis:h_typo"],
        }
    ]
    warnings = _settle_component_scopes(definition)
    assert [item["type"] for item in warnings] == [
        "component_scope_unknown_hypothesis_dropped",
        "component_scope_defaulted_to_all",
    ]
    assert warnings[0]["dropped_hypothesis_ids"] == ["h_typo"]
    assert definition["required_decision_components"][0]["hypothesis_ids"] == []
    assert [item["component_id"] for item in _missing_required_decision_components(state, "h_main")] == [
        "phase_main",
        "coverage_check",
    ]
    assert [
        item["component_id"] for item in _missing_required_decision_components(state, "h_interaction")
    ] == ["phase_main", "coverage_check"]


def test_registry_infers_columns_and_contract_mismatch_names_the_failing_field(
    tmp_path,
):
    from core.derived_artifact_registry import (
        get_derived_artifact,
        register_derived_artifact,
    )
    from core.discovery import _apply_materialization_completion_contract
    from core.discovery_contracts import (
        artifact_contract_mismatch_reasons,
        artifact_satisfies_contract,
    )

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    table = tmp_path / "animal_phase.csv"
    table.write_text("subject_id,phase,q90_speed_u_s\na,pre,0.1\n", encoding="utf-8")
    register_derived_artifact(
        analysis_data,
        "prep__animal_phase_table",
        artifact_type="animal_phase_feature_table",
        paths={"table": str(table)},
        parameters={"definition_hash": "abc123"},
        qa_status="PASS",
    )
    record = get_derived_artifact(analysis_data, "prep__animal_phase_table")
    assert record["columns"] == ["subject_id", "phase", "q90_speed_u_s"]

    contract = {
        "artifact_id": "prep__animal_phase_table",
        "artifact_type": "animal_phase_feature_table",
        "definition_hash": "abc123",
        "required_columns": ["subject_id", "phase", "q90_speed_u_s"],
    }
    assert artifact_satisfies_contract(analysis_data, contract)["id"] == ("prep__animal_phase_table")

    wider = {
        **contract,
        "required_columns": [*contract["required_columns"], "genotype"],
        "definition_hash": "other",
    }
    reasons = artifact_contract_mismatch_reasons(analysis_data, wider)
    assert any("required columns missing ['genotype']" in item for item in reasons)
    assert any("definition_hash 'other' is not recorded" in item for item in reasons)
    assert artifact_contract_mismatch_reasons(
        analysis_data, {**contract, "artifact_id": "never_registered"}
    ) == [
        "no registered artifact is named 'never_registered'; 1 registered "
        "artifact(s) of type 'animal_phase_feature_table' exist and none "
        "satisfies the contract"
    ]

    partial = _apply_materialization_completion_contract(
        {"id": "prep", "task_type": "data_preparation", "output_contracts": [wider]},
        {"status": "complete", "artifact_ids": ["prep__animal_phase_table"]},
        analysis_data,
    )
    assert partial["status"] == "partial"
    assert "required columns missing ['genotype']" in partial["summary"]


def test_protocol_hash_placeholder_binds_to_frozen_task_protocol():
    from core.discovery import _bind_frozen_definition_protocols

    task = _task(
        definition_terms=["source-stratified baseline path rate v1"],
        input_contracts=[],
        output_contracts=[
            {
                "artifact_id": "preferred_table",
                "artifact_type": "baseline_path_table",
                "definition_hash": "not_supplied_in_payload",
                "strict_artifact_id": False,
            }
        ],
    )
    definitions = [
        {
            "term": "source-stratified baseline path rate v1",
            "definition": "Use one animal-level row per source.",
            "definition_hash": "frozen123",
            "status": "frozen",
        }
    ]

    bound = _bind_frozen_definition_protocols([task], definitions, [])

    assert bound[0]["output_contracts"][0]["definition_hash"] == "frozen123"
