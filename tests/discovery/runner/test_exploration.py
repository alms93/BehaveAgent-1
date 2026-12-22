"""Surveys, hypotheses and their dependencies."""

import json
from pathlib import Path

import pytest

from ..builders import _analysis_task, _parallel_task, _ParallelRoles

# Surveys
# Discovery landscape tests.


def test_scope_and_landscape_exploration_run_before_hypotheses(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    payloads = {}
    prompts = []

    class FakeRoleClient:
        def invoke(self, role, payload):
            payloads[role] = payload
            if role == "scope_mapper":
                return {
                    "experiment_summary": "Open-field cohort",
                    "assays": [
                        {
                            "assay": "oft",
                            "experimental_unit": "animal",
                            "entities": ["mouse", "arena"],
                            "available_modalities": ["tracking"],
                            "domains": [
                                {
                                    "id": "oft/locomotion",
                                    "domain": "locomotion",
                                    "primary_question": "Do groups differ in locomotion?",
                                    "rationale": "Primary assay outcome",
                                    "data_ready": True,
                                }
                            ],
                        }
                    ],
                    "cross_assay_questions": [],
                    "unknowns": [],
                }
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "landscape_curator":
                return {
                    "landscape_summary": "Locomotion differs across groups.",
                    "coverage_updates": [
                        {
                            "domain_id": "oft/locomotion",
                            "status": "signal",
                            "summary": "Group-level speed signal",
                            "analysis_id": "landscape",
                            "artifact_ids": ["landscape_table"],
                        }
                    ],
                }
            if role == "hypothesis":
                return {"hypotheses": []}
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
            if role == "synthesis":
                return {"report": "# Discovery Report"}
            raise AssertionError(f"unexpected role {role}")

    def analysis_runner(prompt, analysis_data, callbacks=None):
        prompts.append(prompt)
        return {
            "summary": "Group-level speed differs.",
            "artifact_ids": ["landscape_table"],
            "published_result_ids": ["landscape_metrics"],
        }

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=1),
        role_client=FakeRoleClient(),
        analysis_runner=analysis_runner,
    )

    result = runner.run()

    assert prompts[0].startswith("Landscape phase: construct_breadth")
    assert "Phenotype landscape pass" in prompts[0]
    assert "publish_result()" in prompts[0]
    landscape = payloads["hypothesis"]["landscape_findings"]
    assert landscape["summary"].startswith("No evidence-bound observation from a completed landscape worker")
    assert result["landscape_findings"]["summary"] == ("Locomotion differs across groups.")
    assert result["landscape_findings"]["artifact_ids"] == ["landscape_table"]
    assert result["coverage_ledger"]["oft/landscape"]["status"] == "surveyed"

    run_dir = tmp_path / "long_term_memory" / "discovery" / result["run_id"]
    rounds = [json.loads(line) for line in (run_dir / "rounds.jsonl").read_text().splitlines()]
    assert rounds[0]["round"] == 0
    assert rounds[0]["kind"] == "phenotype_landscape"


def test_deep_landscape_plans_multimodal_surveys(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    planner_calls = {}

    class Roles(_ParallelRoles):
        def invoke(self, role, payload):
            if role == "landscape_planner":
                planner_calls["max_surveys"] = payload.get("max_surveys")
                return {
                    "surveys": [
                        {
                            "id": "s1",
                            "phase": "modality_readiness",
                            "domain_ids": [],
                            "construct_families": [],
                            "modalities": ["experiment data"],
                            "prompt": "verify sources",
                        },
                        {
                            "id": "s2",
                            "phase": "construct_breadth",
                            "domain_ids": ["experiment/general_behavior"],
                            "construct_families": ["movement organization"],
                            "modalities": ["experiment data"],
                            "prompt": "survey movement",
                        },
                        {
                            "id": "s3",
                            "phase": "domain_integration",
                            "domain_ids": ["experiment/general_behavior"],
                            "construct_families": ["movement organization"],
                            "modalities": ["experiment data"],
                            "prompt": "integrate behavior",
                        },
                    ]
                }
            return super().invoke(role, payload)

    executed = []

    def runner(prompt, analysis_data, callbacks=None, **kw):
        executed.append(prompt[:20])
        return {
            "summary": "seen",
            "status": "success",
            "artifact_ids": [f"landscape-{len(executed)}"],
            "published_result_ids": [],
        }

    result = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            max_rounds=1,
            max_landscape_analyses=4,
            max_react_analyses=16,
            literature_checks=0,
            discovery_depth="deep",
        ),
        role_client=Roles([_parallel_task("h1-t1", "h1")]),
        analysis_runner=runner,
    ).run()

    # Custom runs use their explicit landscape budget in one wave.
    assert planner_calls["max_surveys"] == 4
    assert len([p for p in executed if p.startswith("Landscape phase:")]) == 3
    landscape = result.get("landscape_findings") or {}
    assert landscape["phase_counts"] == {
        "modality_readiness": 1,
        "construct_breadth": 1,
        "domain_integration": 1,
    }
    assert landscape["breadth_gate"]["passed"] is True


def test_max_landscape_has_independent_sixteen_plus_eight_budget(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(profile="max"),
        role_client=_ParallelRoles([]),
    )

    assert runner._landscape_budgets() == (16, 8)
    assert runner.config.max_react_analyses == 72


def test_max_landscape_runs_distinct_curator_informed_expansion(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    planner_calls = []

    class Roles:
        def invoke(self, role, payload):
            if role == "scope_mapper":
                return {
                    "experiment_summary": "Tracking assay",
                    "assays": [
                        {
                            "assay": "assay",
                            "available_modalities": ["tracking"],
                            "domains": [
                                {
                                    "id": "assay/movement",
                                    "domain": "movement",
                                    "data_ready": True,
                                    "biological_processes": ["movement organization"],
                                }
                            ],
                        }
                    ],
                }
            if role == "landscape_planner":
                stage = payload.get("planning_stage") or "initial"
                planner_calls.append((stage, payload.get("max_surveys")))
                assert "required_domain_ids" not in payload
                assert payload["candidate_domains"][0]["id"] == "assay/movement"
                assert payload["available_modalities"] == ["tracking"]
                if stage == "adaptive_expansion":
                    assert payload["initial_coverage_updates"]
                    assert all("prompt" not in item for item in payload["initial_landscape_plan"])
                    return {
                        "surveys": [
                            {
                                "id": "another_readiness",
                                "phase": "modality_readiness",
                                "domain_ids": [],
                                "construct_families": [],
                                "modalities": ["tracking"],
                                "prompt": "repeat readiness",
                            },
                            {
                                "id": "movement_duplicate",
                                "phase": "construct_breadth",
                                "domain_ids": ["assay/movement"],
                                "construct_families": ["movement organization"],
                                "modalities": ["tracking"],
                                "prompt": "repeat movement",
                            },
                            {
                                "id": "heterogeneity",
                                "phase": "construct_breadth",
                                "domain_ids": ["assay/movement"],
                                "construct_families": ["individual heterogeneity"],
                                "modalities": ["tracking"],
                                "prompt": "survey heterogeneity",
                            },
                            {
                                "id": "unexplained_integration",
                                "phase": "domain_integration",
                                "domain_ids": ["assay/movement"],
                                "construct_families": ["unexplained organization"],
                                "modalities": ["tracking"],
                                "prompt": "integrate unexplained structure",
                            },
                        ]
                    }
                return {
                    "surveys": [
                        {
                            "id": "ready",
                            "phase": "modality_readiness",
                            "domain_ids": [],
                            "construct_families": [],
                            "modalities": ["tracking"],
                            "prompt": "verify tracking",
                        },
                        {
                            "id": "movement",
                            "phase": "construct_breadth",
                            "domain_ids": ["assay/movement"],
                            "construct_families": ["movement organization"],
                            "modalities": ["tracking"],
                            "prompt": "survey movement",
                        },
                        {
                            "id": "integrate",
                            "phase": "domain_integration",
                            "domain_ids": ["assay/movement"],
                            "construct_families": ["movement organization"],
                            "modalities": ["tracking"],
                            "prompt": "integrate movement",
                        },
                    ]
                }
            if role == "landscape_curator":
                return {
                    "landscape_summary": "Movement landscape surveyed.",
                    "observations": [],
                    "coverage_updates": [
                        {
                            "domain_id": "assay/movement",
                            "status": "signal",
                            "summary": "Movement structure observed.",
                            "analysis_id": "landscape",
                            "artifact_ids": ["movement"],
                        }
                    ],
                }
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {"hypotheses": []}
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {
                    "direction_graph": {"nodes": [], "edges": []},
                    "next_directions": [],
                }
            if role == "synthesis":
                return {"report": "# Report", "established_findings": []}
            return {}

    def analysis_runner(prompt, analysis_data, callbacks=None, **kwargs):
        artifact = "movement" if "assay/movement" in prompt else "readiness"
        return {
            "summary": "complete",
            "status": "complete",
            "artifact_ids": [artifact],
            "published_result_ids": [],
        }

    result = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(profile="max", literature_checks=0),
        role_client=Roles(),
        analysis_runner=analysis_runner,
    ).run()

    assert planner_calls == [("initial", 16), ("adaptive_expansion", 8)]
    landscape = result["landscape_findings"]
    assert landscape["initial_survey_budget"] == 16
    assert landscape["adaptive_survey_budget"] == 8
    assert landscape["initial_survey_count"] == 3
    assert landscape["adaptive_survey_count"] == 2
    assert landscape["survey_count"] == 5
    assert [
        item["id"] for item in landscape["survey_manifest"] if item["plan_stage"] == "adaptive_expansion"
    ] == ["heterogeneity", "unexplained_integration"]
    run_dir = Path(result["run_dir"])
    expansion = json.loads((run_dir / "landscape_expansion_plan.json").read_text())
    assert [item["id"] for item in expansion] == [
        "heterogeneity",
        "unexplained_integration",
    ]


def test_landscape_plan_gaps_do_not_bind_scope_mapper_domains():
    from core.discovery import _landscape_plan_gaps, _normalize_landscape_surveys

    scope = {
        "assays": [
            {
                "assay": "assay",
                "available_modalities": ["tracking", "neural"],
                "domains": [
                    {"id": "assay/movement", "data_ready": True},
                    {"id": "assay/neural_state", "data_ready": True},
                ],
            }
        ]
    }
    incomplete = [
        {
            "id": "ready",
            "phase": "modality_readiness",
            "domain_ids": [],
            "construct_families": [],
            "modalities": ["tracking"],
            "prompt": "verify tracking",
        },
        {
            "id": "movement",
            "phase": "construct_breadth",
            "domain_ids": ["assay/agent_selected_activity"],
            "construct_families": ["agent-selected activity organization"],
            "modalities": ["tracking"],
            "prompt": "survey movement",
        },
    ]

    normalized = _normalize_landscape_surveys(
        incomplete,
        scope,
        max_surveys=4,
    )

    gaps = _landscape_plan_gaps(normalized, scope, max_surveys=4)

    assert normalized[1]["domain_ids"] == ["assay/agent_selected_activity"]
    assert gaps["missing_readiness_modalities"] == ["neural"]
    assert gaps["missing_phases"] == ["domain_integration"]


def test_landscape_coverage_requires_domain_linked_execution_evidence():
    from core.discovery import (
        _landscape_breadth_gate,
        _validated_landscape_coverage_updates,
    )

    planned = [
        {
            "id": "activity",
            "phase": "construct_breadth",
            "domain_ids": ["assay/agent_selected_activity"],
        },
        {
            "id": "configuration",
            "phase": "construct_breadth",
            "domain_ids": ["assay/agent_selected_configuration"],
        },
    ]
    results = [
        {
            "survey_id": "movement",
            "phase": "construct_breadth",
            "domain_ids": ["assay/agent_selected_activity"],
            "status": "complete",
            "artifact_ids": ["movement_table"],
        }
    ]
    proposed = [
        {
            "domain_id": "assay/agent_selected_activity",
            "status": "signal",
            "summary": "Movement differs.",
            "artifact_ids": ["movement_table", "unrelated_table"],
        },
        {
            "domain_id": "assay/agent_selected_configuration",
            "status": "signal",
            "summary": "Posture differs despite never being surveyed.",
            "artifact_ids": ["unrelated_table"],
        },
    ]

    updates = _validated_landscape_coverage_updates(planned, results, proposed)
    by_id = {item["domain_id"]: item for item in updates}

    assert by_id["assay/agent_selected_activity"]["status"] == "signal"
    assert by_id["assay/agent_selected_activity"]["artifact_ids"] == ["movement_table"]
    assert by_id["assay/agent_selected_configuration"]["status"] == "unexamined"
    gate = _landscape_breadth_gate(updates, planned_surveys=planned, results=results)
    assert gate["passed"] is True
    assert gate["hypothesis_eligible_domain_ids"] == ["assay/agent_selected_activity"]
    assert gate["missing_domain_ids"] == ["assay/agent_selected_configuration"]


def test_completed_but_blocked_landscape_domain_cannot_seed_hypotheses():
    from core.discovery import (
        _landscape_breadth_gate,
        _validated_landscape_coverage_updates,
    )

    planned = [
        {
            "id": "blocked_domain",
            "phase": "construct_breadth",
            "domain_ids": ["assay/blocked"],
        }
    ]
    results = [
        {
            "survey_id": "blocked_domain",
            "phase": "construct_breadth",
            "domain_ids": ["assay/blocked"],
            "status": "complete",
            "artifact_ids": ["blocker-report"],
        }
    ]
    updates = _validated_landscape_coverage_updates(
        planned,
        results,
        [
            {
                "domain_id": "assay/blocked",
                "status": "blocked",
                "summary": "Required source data are unavailable.",
                "artifact_ids": ["blocker-report"],
            }
        ],
    )

    gate = _landscape_breadth_gate(
        updates,
        planned_surveys=planned,
        results=results,
    )
    assert gate["passed"] is False
    assert gate["hypothesis_eligible_domain_ids"] == []
    assert gate["unresolved_domain_ids"] == ["assay/blocked"]


def test_landscape_resume_skips_completed_surveys(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    config = DiscoveryConfig(
        max_rounds=1,
        max_landscape_analyses=2,
        max_react_analyses=8,
        literature_checks=0,
        discovery_depth="deep",
        profile="custom",
    )
    state = start_discovery_run(analysis_data, config)
    state["scope_map"] = {
        "assays": [
            {
                "assay": "assay",
                "available_modalities": ["tracking"],
                "domains": [],
            }
        ]
    }
    state["coverage_ledger"] = {}
    plan = [
        {
            "id": "completed_survey",
            "phase": "construct_breadth",
            "domain_ids": ["assay/activity"],
            "construct_families": ["activity"],
            "modalities": ["tracking"],
            "prompt": "Measure activity.",
            "status": "complete",
            "attempts": 1,
            "plan_stage": "initial",
            "result": {
                "status": "complete",
                "summary": "Already complete.",
                "artifact_ids": ["activity-table"],
                "published_result_ids": [],
            },
        },
        {
            "id": "pending_survey",
            "phase": "construct_breadth",
            "domain_ids": ["assay/configuration"],
            "construct_families": ["configuration"],
            "modalities": ["tracking"],
            "prompt": "Measure configuration.",
            "status": "pending",
            "attempts": 0,
            "plan_stage": "initial",
        },
    ]
    (Path(state["run_dir"]) / "landscape_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    calls = []

    class Roles:
        def invoke(self, role, payload):
            assert role == "landscape_curator"
            return {
                "landscape_summary": "Two domains surveyed.",
                "observations": [],
                "coverage_updates": [
                    {
                        "domain_id": "assay/activity",
                        "status": "signal",
                        "summary": "Activity measured.",
                        "analysis_id": "landscape:completed_survey",
                        "artifact_ids": ["activity-table"],
                    },
                    {
                        "domain_id": "assay/configuration",
                        "status": "signal",
                        "summary": "Configuration measured.",
                        "analysis_id": "landscape:pending_survey",
                        "artifact_ids": ["configuration-table"],
                    },
                ],
            }

    def analysis_runner(prompt, analysis_data, callbacks=None, **kwargs):
        calls.append(prompt)
        return {
            "summary": "Configuration complete.",
            "status": "complete",
            "artifact_ids": ["configuration-table"],
            "published_result_ids": [],
        }

    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=config,
        role_client=Roles(),
        analysis_runner=analysis_runner,
    )

    assert runner._run_landscape_exploration(state) is True
    assert len(calls) == 1
    persisted = json.loads((Path(state["run_dir"]) / "landscape_plan.json").read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in persisted}
    assert by_id["completed_survey"]["attempts"] == 1
    assert by_id["pending_survey"]["attempts"] == 1
    assert by_id["pending_survey"]["status"] == "complete"


def test_landscape_executes_readiness_constructs_then_integration(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    phases = []

    class Roles:
        def invoke(self, role, payload):
            if role == "scope_mapper":
                return {
                    "experiment_summary": "Multimodal assay",
                    "assays": [
                        {
                            "assay": "assay",
                            "available_modalities": ["tracking", "neural"],
                            "domains": [
                                {
                                    "id": "assay/movement",
                                    "domain": "movement",
                                    "data_ready": True,
                                },
                                {
                                    "id": "assay/neural_state",
                                    "domain": "neural state",
                                    "data_ready": True,
                                },
                            ],
                        }
                    ],
                }
            if role == "landscape_planner":
                return {
                    "surveys": [
                        {
                            "id": "ready",
                            "phase": "modality_readiness",
                            "domain_ids": [],
                            "construct_families": [],
                            "modalities": ["tracking", "neural"],
                            "prompt": "verify sources",
                        },
                        {
                            "id": "movement",
                            "phase": "construct_breadth",
                            "domain_ids": ["assay/movement"],
                            "construct_families": ["locomotion"],
                            "modalities": ["tracking"],
                            "prompt": "survey movement",
                        },
                        {
                            "id": "neural",
                            "phase": "construct_breadth",
                            "domain_ids": ["assay/neural_state"],
                            "construct_families": ["neural events"],
                            "modalities": ["neural"],
                            "prompt": "survey neural events",
                        },
                        {
                            "id": "integrate",
                            "phase": "domain_integration",
                            "domain_ids": [
                                "assay/movement",
                                "assay/neural_state",
                            ],
                            "construct_families": [
                                "locomotion",
                                "neural events",
                            ],
                            "modalities": ["tracking", "neural"],
                            "prompt": "integrate modalities",
                        },
                    ]
                }
            if role == "landscape_curator":
                return {
                    "landscape_summary": "Both domains received broad coverage.",
                    "observations": [],
                    "coverage_updates": [
                        {
                            "domain_id": "assay/movement",
                            "status": "surveyed",
                            "summary": "Movement surveyed.",
                            "analysis_id": "landscape",
                            "artifact_ids": ["movement"],
                        },
                        {
                            "domain_id": "assay/neural_state",
                            "status": "surveyed",
                            "summary": "Neural state surveyed.",
                            "analysis_id": "landscape",
                            "artifact_ids": ["neural"],
                        },
                    ],
                }
            if role == "hypothesis":
                return {"hypotheses": []}
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {
                    "direction_graph": {"nodes": [], "edges": []},
                    "next_directions": [],
                }
            if role == "synthesis":
                return {"report": "# Report"}
            return {}

    def analysis_runner(prompt, analysis_data, callbacks=None, **kwargs):
        phase = prompt.splitlines()[0].split(": ", 1)[1]
        phases.append(phase)
        artifact = {
            "modality_readiness": "readiness",
            "construct_breadth": ("movement" if "assay/movement" in prompt else "neural"),
            "domain_integration": "integration",
        }[phase]
        return {
            "summary": f"{phase} complete",
            "status": "complete",
            "artifact_ids": [artifact],
            "published_result_ids": [],
        }

    result = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            max_rounds=1,
            max_landscape_analyses=4,
            max_react_analyses=16,
            literature_checks=0,
            discovery_depth="deep",
        ),
        role_client=Roles(),
        analysis_runner=analysis_runner,
    ).run()

    assert phases == [
        "modality_readiness",
        "construct_breadth",
        "construct_breadth",
        "domain_integration",
    ]
    landscape = result["landscape_findings"]
    assert landscape["breadth_gate"]["passed"] is True
    assert landscape["used_fallback_plan"] is False
    assert landscape["plan_gaps"] == {
        "missing_readiness_modalities": [],
        "missing_phases": [],
    }


def test_incomplete_landscape_breadth_withholds_hypothesis_formation(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    calls = []

    class Roles:
        def invoke(self, role, payload):
            calls.append(role)
            if role == "scope_mapper":
                return {
                    "experiment_summary": "Assay",
                    "assays": [
                        {
                            "assay": "assay",
                            "available_modalities": ["tracking"],
                            "domains": [
                                {
                                    "id": "assay/movement",
                                    "domain": "movement",
                                    "data_ready": True,
                                }
                            ],
                        }
                    ],
                }
            if role == "landscape_curator":
                return {
                    "landscape_summary": "The survey failed.",
                    "observations": [],
                    "coverage_updates": [],
                }
            if role == "synthesis":
                return {"report": "# Partial report"}
            if role == "hypothesis":
                raise AssertionError("Hypotheses must not be formed from an incomplete landscape.")
            return {}

    def failed_landscape(prompt, analysis_data, callbacks=None, **kwargs):
        return {
            "summary": "Analysis failed.",
            "status": "failed",
            "artifact_ids": [],
            "published_result_ids": [],
        }

    result = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            max_rounds=1,
            max_react_analyses=4,
            literature_checks=0,
            discovery_depth="quick",
        ),
        role_client=Roles(),
        analysis_runner=failed_landscape,
    ).run()

    assert "hypothesis" not in calls
    assert result["rounds"][0]["landscape_breadth_incomplete"] is True
    assert result["landscape_findings"]["breadth_gate"]["missing_domain_ids"] == ["assay/landscape"]
    assert result["status"] == "partial"


def test_no_progress_does_not_stop_before_hypothesis_frontier_exists(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    class Roles:
        def invoke(self, role, payload):
            if role == "scope_mapper":
                return {
                    "assays": [],
                    "cross_assay_questions": [],
                    "literature_queries": [],
                }
            if role == "landscape_curator":
                return {
                    "landscape_summary": "No survey completed.",
                    "observations": [],
                    "coverage_updates": [],
                }
            if role == "hypothesis":
                raise AssertionError("An evidence-free landscape must not seed hypotheses.")
            if role == "synthesis":
                return {"report": "# Partial report", "established_findings": []}
            return {}

    result = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            max_rounds=3,
            max_react_analyses=10,
            literature_checks=0,
            discovery_depth="quick",
        ),
        role_client=Roles(),
        analysis_runner=lambda prompt, data, callbacks=None, **kwargs: {
            "summary": "Landscape worker failed.",
            "status": "failed",
            "artifact_ids": [],
            "published_result_ids": [],
        },
    ).run()

    scientific_rounds = [record for record in result["rounds"] if not record.get("kind")]
    assert len(scientific_rounds) == 3
    assert result["hypotheses"] == []
    assert result["hypothesis_generation_rounds"] == []
    assert not result.get("stop_reason", "").startswith("Two consecutive rounds")


def test_quick_depth_keeps_single_landscape_pass(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    executed = []

    def runner(prompt, analysis_data, callbacks=None, **kw):
        executed.append(prompt)
        return {
            "summary": "done",
            "status": "success",
            "artifact_ids": ["result"],
            "published_result_ids": [],
        }

    DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            max_rounds=1, max_react_analyses=4, literature_checks=0, discovery_depth="quick"
        ),
        role_client=_ParallelRoles([_parallel_task("h1-t1", "h1")]),
        analysis_runner=runner,
    ).run()

    assert sum(1 for p in executed if p.startswith("Landscape phase:")) == 1
    assert "Phenotype landscape pass" in executed[0]


# Hypotheses
# Discovery hypotheses tests.


def test_hypothesis_normalization_clamps_verdicts_confidence_and_evidence():
    from core.discovery import _normalize_hypotheses

    normalized = _normalize_hypotheses(
        [
            {
                "id": "h1",
                "claim": "claim one",
                "grounded_in": "s1",
                "verdict": "Supported",
                "confidence": "HIGH",
                "evidence": [
                    {"round": "2", "direction": "SUPPORTS", "note": "n" * 300},
                    {"direction": "sideways", "note": "odd"},
                    "not-a-dict",
                ],
                "competes_with": "h2",
                "discriminating_prediction": "If h1: speed drops; if h2: speed rises.",
            },
            {
                "id": "h2",
                "claim": "claim two",
                "verdict": "bogus",
                "confidence": "extreme",
                "competes_with": "h9",
            },
        ]
    )

    h1, h2 = normalized
    assert h1["verdict"] == "supported"
    assert h1["confidence"] == "high"
    assert h1["evidence"] == [
        {
            "round": 2,
            "direction": "supports",
            "note": "n" * 200,
            "evidence_tier": "exploratory_same_data",
            "directional_status": "supports_prediction",
            "meaningfulness_status": "unresolved",
        },
        {
            "round": 0,
            "direction": "mixed",
            "note": "odd",
            "evidence_tier": "exploratory_same_data",
            "directional_status": "unresolved",
            "meaningfulness_status": "unresolved",
        },
    ]
    assert h1["competes_with"] == "h2"
    assert h1["discriminating_prediction"] == "If h1: speed drops; if h2: speed rises."
    assert h2["verdict"] == "untested"
    assert h2["confidence"] == "low"
    assert h2["evidence"] == []
    assert h2["competes_with"] == ""


def test_contradicted_claims_are_carried_as_prior_outcomes_not_findings(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, _role_system_prompt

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
                            "claim": "Freezing increases across the session.",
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
                            "Does freezing increase across the session?",
                            "Estimate the animal-level within-session freezing trend.",
                        )
                    ]
                }
            if role == "director":
                return {
                    "direction_graph": {"nodes": [], "edges": []},
                    "next_directions": [],
                    "evidence_updates": [
                        {
                            "hypothesis_id": "h1",
                            "direction": "contradicts",
                            "note": "Freezing decreased instead.",
                            "confidence": "high",
                            "verdict": "contradicted",
                        }
                    ],
                }
            if role == "synthesis":
                return {"report": "# Discovery Report", "established_findings": []}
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
                "summary": "completed",
                "status": "complete",
                "artifact_ids": ["result"],
                "published_result_ids": [],
            },
        ).run()

    first = run_once()
    assert analysis_data.get("discovery_established_findings") in (None, [])
    outcomes = analysis_data["discovery_hypothesis_outcomes"]
    assert len(outcomes) == 1
    assert outcomes[0]["claim"] == "Freezing increases across the session."
    assert outcomes[0]["verdict"] == "contradicted"
    assert outcomes[0]["closure_status"] == "closed_evidence"
    assert outcomes[0]["evidence_tiers"] == ["exploratory_same_data"]
    assert outcomes[0]["run_id"] == first["run_id"]

    run_once(dataset_memory=True)
    assert hypothesis_payloads[0]["prior_hypothesis_outcomes"] == []
    assert hypothesis_payloads[1]["prior_hypothesis_outcomes"] == outcomes

    prompt = _role_system_prompt("hypothesis")
    assert "prior_hypothesis_outcomes" in prompt
    assert "supported and contradicted outcomes" in prompt


def test_competing_pair_consumes_one_slot_with_joint_discriminating_analysis(tmp_path, monkeypatch):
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
                            "id": "h1",
                            "claim": "Pauses reflect risk assessment.",
                            "priority": "high",
                            "novelty": 4,
                            "grounded_in": "structure finding s1",
                            "competes_with": "h2",
                            "discriminating_prediction": (
                                "If h1: pauses cluster near the open arm; if h2: pauses are uniform."
                            ),
                        },
                        {
                            "id": "h2",
                            "claim": "Pauses reflect motor fatigue.",
                            "priority": "high",
                            "novelty": 4,
                            "grounded_in": "structure finding s1",
                        },
                    ]
                }
            if role == "analysis_planner":
                return {
                    "tasks": [
                        _analysis_task(
                            "h1-h2-t1",
                            "h1",
                            "Do pause locations favor risk assessment over motor fatigue?",
                            "Compare the prespecified open-arm spatial distribution against a uniform alternative.",
                            hypothesis_ids=["h1", "h2"],
                            task_type="discriminating",
                            prediction=(
                                "If h1: pauses cluster near the open arm; if h2: pauses are uniform."
                            ),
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
            "artifact_ids": [f"joint-result-{len(prompts)}"],
        }

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=2),
        role_client=FakeRoleClient(),
        analysis_runner=analysis_runner,
    )

    result = runner.run()

    analyses = result["rounds"][0]["analyses"]
    assert len(analyses) == 1
    joint = analyses[0]
    assert joint["hypothesis_id"] == "h1"
    assert joint["hypothesis_ids"] == ["h1", "h2"]
    assert "Pauses reflect risk assessment." in joint["prompt"]
    assert "Pauses reflect motor fatigue." in joint["prompt"]
    assert "If h1: pauses cluster near the open arm; if h2: pauses are uniform." in joint["prompt"]
    assert "Do pause locations favor risk assessment over motor fatigue?" in joint["prompt"]
    assert "answer one primary question" in joint["prompt"]
    assert prompts[0].startswith("Landscape phase: construct_breadth")
    assert prompts[1:] == [joint["prompt"]]
    # Landscape and downstream work are counted independently.
    assert runner._landscape_analyses_used == 1
    assert runner._analyses_used == 1


def test_hypothesis_frontier_is_not_regenerated_without_a_branch_request(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, _role_system_prompt

    payloads = {}

    class FakeRoleClient:
        def invoke(self, role, payload):
            payloads.setdefault(role, []).append(payload)
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {"hypotheses": [{"id": "h1", "claim": "A bounded claim.", "priority": "high"}]}
            if role == "analysis_planner":
                return {
                    "tasks": [],
                    "triage": [
                        {
                            "hypothesis_id": "h1",
                            "reason": "The required modality is unavailable.",
                            "blocker_type": "unavailable_modality",
                        }
                    ],
                }
            if role == "director":
                return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
            if role == "synthesis":
                return {"report": "# Discovery Report", "established_findings": []}
            raise AssertionError(f"unexpected role {role}")

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=2, max_react_analyses=2),
        role_client=FakeRoleClient(),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "Landscape complete.",
            "artifact_ids": ["landscape-result"],
        },
    ).run()

    assert len(payloads["hypothesis"]) == 1
    assert len(payloads["operational_definitions"]) == 1
    assert payloads["hypothesis"][0]["planning_stage"] == "initial_seeding"

    hypothesis_prompt = _role_system_prompt("hypothesis")
    assert "round_branching" in hypothesis_prompt
    assert "do not re-emit existing hypotheses" in hypothesis_prompt

    planner_prompt = _role_system_prompt("analysis_planner")
    assert "On an execution_round" in planner_prompt
    assert "next_directions" in planner_prompt

    director_prompt = _role_system_prompt("director")
    assert "completion_round" in director_prompt
    assert "do not create branches" in director_prompt


def test_carried_directions_captured_from_prior_completed_run(tmp_path):
    from core.discovery import DiscoveryConfig, start_discovery_run

    analysis_data = {
        "experiment_root": str(tmp_path),
        "discovery": {
            "status": "complete",
            "next_directions": [f"  direction {i}  " for i in range(15)] + [""],
        },
    }
    state = start_discovery_run(analysis_data, DiscoveryConfig(dataset_memory=True))
    assert state["carried_directions"] == [
        {
            "hypothesis_id": "",
            "action": "follow_up",
            "priority": "medium",
            "reason": f"direction {i}",
        }
        for i in range(10)
    ]

    analysis_data = {
        "experiment_root": str(tmp_path),
        "discovery": {"status": "blocked", "next_directions": ["leftover"]},
    }
    state = start_discovery_run(analysis_data, DiscoveryConfig())
    assert state["carried_directions"] == []


def test_carried_directions_reach_round_one_generation_payload(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, _role_system_prompt

    hypothesis_payloads = []

    class FakeRoleClient:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                hypothesis_payloads.append(payload)
                return {"hypotheses": [{"id": "h1", "claim": "Lap asymmetry changes.", "priority": "high"}]}
            if role == "analysis_planner":
                return {
                    "tasks": [
                        _analysis_task(
                            "h1-t1",
                            "h1",
                            "Does lap asymmetry change?",
                            "Estimate the animal-level asymmetry contrast.",
                        )
                    ]
                }
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {
                    "direction_graph": {"nodes": [], "edges": []},
                    "next_directions": ["Quantify lap asymmetry for h1."],
                }
            if role == "synthesis":
                return {"report": "# Discovery Report", "established_findings": []}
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

    run_once()
    second = run_once(dataset_memory=True)

    assert "carried_directions" not in hypothesis_payloads[0]
    expected = [
        {
            "hypothesis_id": "",
            "action": "follow_up",
            "priority": "medium",
            "reason": "Quantify lap asymmetry for h1.",
        }
    ]
    assert hypothesis_payloads[1]["carried_directions"] == expected
    assert second["carried_directions"] == expected

    prompt = _role_system_prompt("hypothesis")
    assert "carried_directions" in prompt
    assert "previous discovery run" in prompt


def test_initial_frontier_cap_is_reflected_in_synthesis_ledger(tmp_path):
    from core.discovery import (
        DISCOVERY_INITIAL_HYPOTHESIS_MAX,
        DiscoveryConfig,
        DiscoveryRunner,
    )

    synthesis_payloads = []

    class FakeRoleClient:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {"id": f"h{i}", "claim": f"claim {i}", "priority": "medium", "novelty": 1}
                        for i in range(1, 26)
                    ]
                }
            if role == "analysis_planner":
                return {
                    "tasks": [],
                    "triage": [
                        {
                            "hypothesis_id": item["id"],
                            "reason": "No executable assay is supplied in this frontier-only test.",
                            "blocker_type": "unavailable_modality",
                        }
                        for item in payload.get("hypotheses") or []
                    ],
                }
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
            if role == "synthesis":
                synthesis_payloads.append(payload)
                return {"report": "# Discovery Report", "established_findings": []}
            raise AssertionError(f"unexpected role {role}")

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=1),
        role_client=FakeRoleClient(),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "Landscape complete.",
            "artifact_ids": ["landscape-result"],
        },
    ).run()

    payload = synthesis_payloads[0]
    assert len(payload["hypotheses"]) == DISCOVERY_INITIAL_HYPOTHESIS_MAX
    assert len(payload["evidence_ledger"]) == DISCOVERY_INITIAL_HYPOTHESIS_MAX
    assert payload["evidence_ledger"][0]["id"] == "h1"
    assert payload["evidence_ledger"][0]["verdict"] == "untested"
    assert payload["evidence_ledger"][0]["confidence"] == "low"


def test_scientific_hypothesis_schema_replaces_metric_first_contract():
    from core.discovery import _Hypothesis

    properties = _Hypothesis.model_json_schema()["properties"]
    assert {
        "biological_process",
        "scientific_rationale",
        "source_basis",
        "alternative_explanations",
        "predictions",
        "falsifying_result",
        "scientific_importance",
        "explanatory_scope",
        "discriminating_power",
        "feasibility",
    }.issubset(properties)
    assert "importance" not in properties
    assert "testability" not in properties
    assert "grounded_in" not in properties
    assert "prior_driven" not in properties
    assert "analysis_prompt" not in properties
    assert "descriptive" not in properties["level"]["enum"]

    payload = {
        "id": "h1",
        "claim": "Threat induces a distinct defensive state.",
        "biological_process": "defensive action selection",
        "scientific_rationale": "Threat can recruit coordinated defensive responses.",
        "source_basis": ["assay_knowledge"],
        "theory_basis": ["defensive-state theory"],
        "literature_connections": [],
        "data_motivation": "",
        "alternative_explanations": [],
        "predictions": [
            {
                "prediction": "Behavior and neural activity change together.",
                "expected_pattern": "A coordinated multimodal transition.",
                "falsifying_pattern": "Only speed changes continuously.",
                "modalities": ["video", "LFP"],
            }
        ],
        "falsifying_result": "No coordinated transition is observed.",
        "required_modalities": ["video", "LFP"],
        "interpretation_limits": "The design does not establish subjective fear.",
        "priority": "high",
        "novelty": 3,
        "scientific_importance": 5,
        "explanatory_scope": 5,
        "discriminating_power": 5,
        "feasibility": 3,
        "assay": "threat",
        "domain": "threat/defense",
        "level": "primary",
        "theme_id": "theme_defense",
        "parent_id": "",
        "origin": "a_priori",
        "origin_observation_ids": [],
        "origin_branch_id": "",
        "competes_with": "",
        "discriminating_prediction": "State model predicts coordination; movement model does not.",
        "literature_query": "mouse threat defensive states neural dynamics",
        "estimand_type": "interaction",
    }
    with pytest.raises(ValueError, match="alternative explanation"):
        _Hypothesis.model_validate(payload)

    payload["alternative_explanations"] = ["A continuous movement account."]
    payload["predictions"].append(
        {
            "prediction": "The transition generalizes to a second context.",
            "expected_pattern": "The same transition appears in another context.",
            "falsifying_pattern": "The effect remains context-specific.",
            "modalities": ["video"],
        }
    )
    with pytest.raises(ValueError, match="exactly one"):
        _Hypothesis.model_validate(payload)


def test_scope_literature_and_observations_seed_hypotheses_before_operationalization(tmp_path, monkeypatch):
    from core import discovery as discovery_module
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    events = []
    hypothesis_payloads = []
    definition_payloads = []

    def fake_search(query):
        events.append(("literature", query))
        return [
            {
                "title": "Defensive state transitions during threat",
                "year": 2024,
                "snippet": "Threat-evoked behavior reflects competing defensive states.",
            }
        ]

    monkeypatch.setattr(discovery_module, "_scholar_search", fake_search)

    class FakeRoleClient:
        def invoke(self, role, payload):
            events.append(("role", role))
            if role == "scope_mapper":
                return {
                    "experiment_summary": "Threat assay with behavior and neural recordings.",
                    "biological_system": "mouse defensive behavior",
                    "literature_queries": ["mouse threat escape defensive states neural dynamics"],
                    "cross_assay_questions": [],
                    "unknowns": [],
                    "assays": [
                        {
                            "assay": "threat",
                            "assay_purpose": "Probe defensive action selection.",
                            "experimental_unit": "trial",
                            "entities": ["mouse", "threat"],
                            "available_modalities": ["video", "LFP"],
                            "biological_processes": ["defensive action selection"],
                            "theoretical_frameworks": ["state transition"],
                            "domains": [
                                {
                                    "id": "threat/defense",
                                    "domain": "defense",
                                    "primary_question": "How does defensive behavior change?",
                                    "biological_question": "Which defensive process organizes behavior?",
                                    "biological_processes": ["defensive action selection"],
                                    "competing_explanations": [
                                        "discrete defensive states",
                                        "continuous movement scaling",
                                    ],
                                    "rationale": "Behavior and LFP can distinguish alternatives.",
                                    "data_ready": True,
                                    "blocked_reason": "",
                                    "entities": ["mouse", "threat"],
                                    "evidence_sources": ["video", "LFP"],
                                    "relevant_modalities": ["video", "LFP"],
                                    "literature_query": "mouse defensive state threat LFP behavior",
                                }
                            ],
                        }
                    ],
                }
            if role == "landscape_curator":
                return {
                    "landscape_summary": "Movement and neural activity covary around threat.",
                    "observations": [
                        {
                            "id": "o1",
                            "assay": "threat",
                            "domain": "threat/landscape",
                            "observation": "Movement and LFP power change around threat.",
                            "biological_relevance": "The modalities may index a shared defensive transition.",
                            "modalities": ["video", "LFP"],
                            "source_analysis_id": "landscape:landscape_breadth",
                            "artifact_ids": ["landscape_table"],
                            "published_result_ids": [],
                            "interpretation_limits": "Covariation alone does not identify fear or a discrete state.",
                        }
                    ],
                    "coverage_updates": [],
                }
            if role == "hypothesis":
                hypothesis_payloads.append(payload)
                return {"hypotheses": []}
            if role == "operational_definitions":
                definition_payloads.append(payload)
                return {"definitions": []}
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {
                    "direction_graph": {"nodes": [], "edges": []},
                    "next_directions": [],
                    "evidence_updates": [],
                    "coverage_updates": [],
                }
            if role == "synthesis":
                return {
                    "report": "# Discovery Report",
                    "established_findings": [],
                    "verdict_reconciliation": [],
                }
            raise AssertionError(role)

    def landscape_runner(prompt, analysis_data, callbacks=None):
        assert prompt.startswith("Landscape phase: construct_breadth")
        assert "Phenotype landscape pass" in prompt
        return {
            "summary": "Movement and LFP change around threat.",
            "artifact_ids": ["landscape_table"],
            "published_result_ids": [],
        }

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    result = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(
            max_rounds=1,
            max_react_analyses=1,
            literature_checks=2,
        ),
        role_client=FakeRoleClient(),
        analysis_runner=landscape_runner,
    ).run()

    literature_index = events.index(("literature", "mouse threat escape defensive states neural dynamics"))
    hypothesis_index = events.index(("role", "hypothesis"))
    assert literature_index < hypothesis_index
    assert hypothesis_payloads[0]["theory_literature"][0]["checked"] is True
    assert hypothesis_payloads[0]["observations"][0]["id"] == "o1"
    assert hypothesis_payloads[0]["observations"][0]["evidence_status"] == "complete"
    assert hypothesis_payloads[0]["observations"][0]["source_analysis_id"] == ("landscape:landscape_breadth")
    assert definition_payloads[0]["hypotheses"] == []
    assert result["observations"][0]["interpretation_limits"].startswith("Covariation")
    observations_path = tmp_path / "long_term_memory" / "discovery" / result["run_id"] / "observations.json"
    assert json.loads(observations_path.read_text())[0]["id"] == "o1"


def test_landscape_observations_require_completed_bound_worker_evidence():
    from core.discovery import _validated_landscape_observations

    surveys = [
        {
            "id": "movement",
            "phase": "construct_breadth",
            "domain_ids": ["oft/movement"],
        }
    ]
    results = [
        {
            "task_id": "landscape:movement_complete",
            "survey_id": "movement_complete",
            "phase": "construct_breadth",
            "domain_ids": ["oft/movement"],
            "status": "complete",
            "artifact_ids": ["movement_table", "movement_figure"],
            "published_result_ids": ["movement_metrics"],
        },
        {
            "task_id": "landscape:movement_partial",
            "survey_id": "movement_partial",
            "phase": "construct_breadth",
            "domain_ids": ["oft/movement"],
            "status": "partial",
            "artifact_ids": ["partial_figure"],
            "published_result_ids": [],
        },
    ]

    def observation(observation_id, source, artifacts):
        return {
            "id": observation_id,
            "assay": "oft",
            "domain": "oft/movement",
            "observation": "Movement differs across animals.",
            "biological_relevance": "This bears on movement regulation.",
            "modalities": ["video"],
            "source_analysis_id": source,
            "artifact_ids": artifacts,
            "published_result_ids": [],
            "interpretation_limits": "Descriptive only.",
        }

    canonical, provisional = _validated_landscape_observations(
        surveys,
        results,
        [
            observation(
                "complete",
                "landscape:movement_complete",
                ["movement_table", "invented_artifact"],
            ),
            observation(
                "partial",
                "landscape:movement_partial",
                ["partial_figure"],
            ),
            observation("unbound", "landscape:missing", ["movement_table"]),
            observation(
                "no_verified_evidence",
                "landscape:movement_complete",
                ["invented_artifact"],
            ),
        ],
    )

    assert [item["id"] for item in canonical] == ["complete"]
    assert canonical[0]["artifact_ids"] == ["movement_table"]
    assert canonical[0]["evidence_status"] == "complete"
    assert [item["id"] for item in provisional] == ["partial"]
    assert provisional[0]["evidence_status"] == "partial"
    assert provisional[0]["provisional"] is True


def test_hypothesis_context_excludes_provisional_landscape_notes(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1),
        role_client=object(),
    )
    state = start_discovery_run(analysis_data, runner.config)
    state["observations"] = [
        {
            "id": "canonical",
            "source_analysis_id": "landscape:complete",
            "evidence_status": "complete",
            "artifact_ids": ["figure"],
        }
    ]
    state["provisional_landscape_notes"] = [
        {
            "id": "partial",
            "source_analysis_id": "landscape:partial",
            "evidence_status": "partial",
            "artifact_ids": ["partial_figure"],
        }
    ]
    state["landscape_findings"] = {
        "summary": "PARTIAL NARRATIVE MUST NOT ENTER HYPOTHESIS CONTEXT",
        "canonical_summary": "Canonical completed observation.",
    }

    payload = runner._role_payload("hypothesis", state)

    assert [item["id"] for item in payload["observations"]] == ["canonical"]
    assert "provisional_landscape_notes" not in payload
    assert payload["landscape_findings"]["summary"] == ("Canonical completed observation.")


def test_definitions_reinvoked_for_adaptive_hypotheses(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    definitions_payloads = []
    hypothesis_calls = {"n": 0}

    class FakeRoleClient:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                definitions_payloads.append(payload)
                return {
                    "definitions": [
                        {
                            "term": f"term{len(definitions_payloads)}",
                            "definition": "d",
                            "status": "provisional",
                        }
                    ]
                }
            if role == "hypothesis":
                hypothesis_calls["n"] += 1
                board = [{"id": "h1", "claim": "c1", "priority": "high"}]
                if hypothesis_calls["n"] >= 2:
                    board = [{"id": "h2", "claim": "c2", "priority": "high"}]
                return {"hypotheses": board}
            if role == "analysis_planner":
                hypothesis_id = "h1" if hypothesis_calls["n"] == 1 else "h2"
                return {"tasks": [_analysis_task(f"{hypothesis_id}-t1", hypothesis_id, "q?", "m.")]}
            if role == "director":
                hypothesis_id = "h1" if hypothesis_calls["n"] == 1 else "h2"
                return {
                    "next_directions": [],
                    "evidence_updates": [
                        {
                            "hypothesis_id": hypothesis_id,
                            "direction": "supports",
                            "note": "decisive result",
                            "confidence": "high",
                            "verdict": "supported",
                        }
                    ],
                    "branch_requests": (
                        [
                            {
                                "source_hypothesis_id": "h1",
                                "action": "child",
                                "scientific_question": "Does a child mechanism explain c1?",
                                "reason": "h1 was supported",
                                "priority": "high",
                            }
                        ]
                        if hypothesis_id == "h1"
                        else []
                    ),
                }
            if role == "theorist":
                return {"models": []}
            if role == "synthesis":
                return {"report": "# Discovery Report\n\nDone."}
            raise AssertionError(f"unexpected role {role}")

    def fake_analysis_runner(prompt, analysis_data, callbacks=None):
        return {"summary": "analysis complete", "artifacts": ["plots/a.png"]}

    runner = DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path), "analysis_context": {}},
        config=DiscoveryConfig(
            goal="Adaptive definitions",
            max_rounds=3,
            max_react_analyses=6,
        ),
        role_client=FakeRoleClient(),
        analysis_runner=fake_analysis_runner,
    )
    runner.run()

    assert len(definitions_payloads) == 2
    assert "new_hypothesis_ids" not in definitions_payloads[0]
    assert definitions_payloads[1]["new_hypothesis_ids"] == ["h2"]


def test_inconclusive_hypothesis_gets_one_bounded_followup_before_closure():
    from core.discovery import (
        _apply_closure_updates,
        _apply_evidence_updates,
        _hypothesis_decision_coverage,
    )

    hypothesis = {
        "id": "h1",
        "claim": "A prespecified contrast differs from zero.",
        "priority": "high",
        "level": "primary",
        "verdict": "untested",
        "closure_status": "open",
        "evidence": [],
    }
    task = _analysis_task(
        "h1-decision",
        "h1",
        "Is the contrast resolved?",
        "Estimate the prespecified animal-level contrast.",
        status="complete",
    )
    update = {
        "hypothesis_id": "h1",
        "direction": "mixed",
        "note": "The interval spans effects in both directions.",
        "confidence": "low",
        "verdict": "inconclusive",
        "evidence_tier": "exploratory_same_data",
    }

    _apply_evidence_updates([hypothesis], [update], 1)
    _apply_closure_updates(
        [hypothesis],
        [],
        1,
        adjudicated_hypothesis_ids={"h1"},
        triaged_hypothesis_ids=set(),
    )

    assert hypothesis["closure_status"] == "open"
    assert hypothesis["decisive_evidence_count"] == 1
    coverage = _hypothesis_decision_coverage(
        {"hypotheses": [hypothesis], "analysis_tasks": [task], "design_triage": []}
    )
    assert coverage["tested_inconclusive"] == ["h1"]
    assert coverage["resolved"] == []

    _apply_evidence_updates([hypothesis], [update], 2)
    _apply_closure_updates(
        [hypothesis],
        [
            {
                "hypothesis_id": "h1",
                "closure_status": "open",
                "reason": "Try the same estimand once more.",
                "followup_kind": "same_estimand",
            }
        ],
        2,
        adjudicated_hypothesis_ids={"h1"},
        triaged_hypothesis_ids=set(),
    )

    assert hypothesis["closure_status"] == "closed_evidence"
    coverage = _hypothesis_decision_coverage(
        {"hypotheses": [hypothesis], "analysis_tasks": [task], "design_triage": []}
    )
    assert coverage["closed_inconclusive"] == ["h1"]


# Dependencies between hypotheses
# Hypotheses that need another hypothesis's result wait for it (discovery run 003: H11 needed the H3 estimator).


def _runner(tmp_path, parallel=2):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    return DiscoveryRunner(
        analysis_data={"experiment_root": str(tmp_path)},
        config=DiscoveryConfig(parallel_analyses=parallel, max_react_analyses=20),
        role_client=object(),
    )


def _decisive_task(task_id, hypothesis_id, status="pending"):
    return {
        "id": task_id,
        "hypothesis_ids": [hypothesis_id],
        "task_type": "inferential",
        "decision_role": "decisive",
        "status": status,
    }


def test_dependency_links_drop_unknown_ids_self_links_and_cycles():
    from core.discovery import _settle_hypothesis_dependency_links

    hypotheses = [
        {"id": "H1", "depends_on_hypotheses": ["h2"]},
        {"id": "H2", "depends_on_hypotheses": ["H1", "H2", "H9"]},
        {"id": "H3", "depends_on_hypotheses": "h1"},
        {"id": "H4"},
    ]
    notes = _settle_hypothesis_dependency_links(hypotheses)

    assert [item["depends_on_hypotheses"] for item in hypotheses] == [["H2"], [], ["H1"], []]
    assert [(note["hypothesis_id"], note["dropped_dependency"], note["reason"]) for note in notes] == [
        ("H2", "H1", "cycle"),
        ("H2", "H2", "self"),
        ("H2", "H9", "unknown_hypothesis"),
    ]
    assert _settle_hypothesis_dependency_links(hypotheses) == []


def test_a_dependent_hypothesis_waits_until_its_upstream_has_a_decisive_result(tmp_path):
    from core.discovery import _normalize_analysis_tasks

    runner = _runner(tmp_path)
    state = {
        "hypotheses": [
            {"id": "H3", "priority": "high", "closure_status": "open"},
            {"id": "H11", "priority": "high", "closure_status": "open", "depends_on_hypotheses": ["H3"]},
        ]
    }
    assert runner._admit_hypothesis_frontier(state, 1) == ["H3"]
    h11 = state["hypotheses"][1]
    assert h11["admission_status"] == "queued"
    assert h11["dependency_status"] == "waiting" and h11["waiting_on"] == ["H3"]
    assert state["hypothesis_admission"]["queued_ids"] == ["H11"]
    assert state["hypothesis_admission"]["waiting_on_dependencies"] == {"H11": ["H3"]}

    # The planner cannot schedule work for a held hypothesis.
    rejected = []
    planned = _normalize_analysis_tasks(
        [
            {
                "id": "h11_primary",
                "hypothesis_ids": ["H11"],
                "question": "Is the H3 effect a waveform artefact?",
                "task_type": "inferential",
                "method": "re-estimate H3 on artefact-free cycles",
                "deliverables": ["table"],
                "success_criteria": ["estimate with interval"],
                "estimated_minutes": 5,
            }
        ],
        state["hypotheses"],
        max_tasks=4,
        rejections=rejected,
    )
    assert planned == []

    # A pending or supporting H3 task is not a result; a completed decisive one is.
    state["analysis_tasks"] = [
        _decisive_task("h3_primary", "H3"),
        {"id": "h3_describe", "hypothesis_ids": ["H3"], "task_type": "descriptive", "status": "complete"},
    ]
    assert runner._admit_hypothesis_frontier(state, 2) == []
    assert h11["dependency_status"] == "waiting"

    state["analysis_tasks"][0]["status"] = "complete"
    assert runner._admit_hypothesis_frontier(state, 3) == ["H11"]
    assert h11["admission_status"] == "active"
    assert h11["dependency_status"] == "ready"
    assert h11["upstream_task_ids"] == ["h3_primary"]
    assert [event["event"] for event in state["hypothesis_dependency_events"]] == ["waiting", "ready"]


def test_an_evidence_verdict_counts_as_the_upstream_result(tmp_path):
    runner = _runner(tmp_path)
    state = {
        "hypotheses": [
            {"id": "H3", "verdict": "supported", "closure_status": "closed_evidence"},
            {"id": "H11", "priority": "high", "closure_status": "open", "depends_on_hypotheses": ["H3"]},
        ]
    }
    assert runner._admit_hypothesis_frontier(state, 4) == ["H11"]
    assert state["hypotheses"][1]["dependency_status"] == "ready"


def test_a_dependent_closes_with_the_reason_named_and_reopens_with_its_upstream(tmp_path):
    runner = _runner(tmp_path, parallel=3)
    state = {
        "hypotheses": [
            {
                "id": "H3",
                "priority": "high",
                "closure_status": "closed_design",
                "closure_reason": "independent synchronisation within 0.1 s missing",
            },
            {"id": "H11", "priority": "high", "closure_status": "open", "depends_on_hypotheses": ["H3"]},
            {"id": "H12", "priority": "low", "closure_status": "open", "depends_on_hypotheses": ["H11"]},
        ]
    }
    assert runner._admit_hypothesis_frontier(state, 2) == []
    _h3, h11, h12 = state["hypotheses"]
    assert h11["closure_status"] == "closed_design" and h11["closed_by_dependency"] == ["H3"]
    assert "H3 (independent synchronisation within 0.1 s missing)" in h11["closure_reason"]
    assert h12["closure_status"] == "closed_design" and h12["closed_by_dependency"] == ["H11"]

    # H3 reopens (for example when its definition passes): the chain reopens and waits again.
    state["hypotheses"][0]["closure_status"] = "open"
    assert runner._admit_hypothesis_frontier(state, 3) == ["H3"]
    assert h11["closure_status"] == "open" and h11["reopened_round"] == 3
    assert h12["closure_status"] == "open"
    assert h11["dependency_status"] == "waiting" and h12["dependency_status"] == "waiting"
    assert "closed_by_dependency" not in h11 and "closed_by_dependency" not in h12
    assert sorted(state["hypothesis_admission"]["queued_ids"]) == ["H11", "H12"]


def test_a_budget_closed_upstream_closes_the_dependent_for_budget_and_both_reopen(tmp_path):
    from core.discovery import _reopen_budget_closed_work

    runner = _runner(tmp_path)
    state = {
        "run_dir": str(tmp_path),
        "hypotheses": [
            {
                "id": "H3",
                "priority": "high",
                "closure_status": "closed_budget",
                "closure_reason": "budget ended",
            },
            {"id": "H11", "priority": "high", "closure_status": "open", "depends_on_hypotheses": ["H3"]},
        ],
    }
    runner._admit_hypothesis_frontier(state, 5)
    h11 = state["hypotheses"][1]
    assert h11["closure_status"] == "closed_budget"

    reopened = _reopen_budget_closed_work(state)
    assert reopened["reopened_hypothesis_ids"] == ["h11", "h3"]
    assert runner._admit_hypothesis_frontier(state, 6) == ["H3"]
    assert h11["closure_status"] == "open" and h11["dependency_status"] == "waiting"
    assert "closed_by_dependency" not in h11


def test_started_work_is_never_held_back(tmp_path):
    runner = _runner(tmp_path)
    state = {
        "hypotheses": [
            {"id": "H3", "priority": "high", "closure_status": "open"},
            {"id": "H11", "priority": "high", "closure_status": "open", "depends_on_hypotheses": ["H3"]},
        ],
        "analysis_tasks": [_decisive_task("h11_primary", "H11")],
    }
    runner._admit_hypothesis_frontier(state, 7)
    assert state["hypotheses"][1]["admission_status"] == "active"
    assert "H11" not in state["hypothesis_admission"]["queued_ids"]


def test_schema_cards_graph_and_normalization_carry_the_dependency():
    from core.discovery import (
        _compact_hypothesis_cards,
        _definition_hypothesis_cards,
        _derive_scientific_direction_graph,
        _HypothesesOutput,
        _Hypothesis,
        _normalize_hypotheses,
        _planning_hypothesis_cards,
    )

    assert (
        "depends_on_hypotheses" in _HypothesesOutput.model_json_schema()["$defs"]["_Hypothesis"]["required"]
    )
    payload = {
        "id": "H11",
        "claim": "The H3 effect is a waveform artefact.",
        "biological_process": "theta",
        "scientific_rationale": "Sharp waveforms inflate band power.",
        "source_basis": ["assay_knowledge"],
        "theory_basis": [],
        "literature_connections": [],
        "data_motivation": "",
        "alternative_explanations": ["H3"],
        "predictions": [
            {"prediction": "p", "expected_pattern": "e", "falsifying_pattern": "f", "modalities": ["lfp"]}
        ],
        "falsifying_result": "f",
        "required_modalities": ["lfp"],
        "interpretation_limits": "l",
        "priority": "high",
        "novelty": 3,
        "scientific_importance": 3,
        "explanatory_scope": 3,
        "discriminating_power": 3,
        "feasibility": 3,
        "assay": "threat",
        "domain": "neural",
        "level": "creative",
        "theme_id": "T1",
        "parent_id": "H3",
        "origin": "a_priori",
        "origin_observation_ids": [],
        "origin_branch_id": "",
        "competes_with": "H3",
        "discriminating_prediction": "d",
        "literature_query": "q",
        "estimand_type": "main_effect",
    }
    assert _Hypothesis.model_validate(payload).depends_on_hypotheses == []
    assert _Hypothesis.model_validate({**payload, "depends_on_hypotheses": ["H3"]}).depends_on_hypotheses == [
        "H3"
    ]

    normalized = _normalize_hypotheses(
        [{"id": "H11", "claim": "rival", "depends_on_hypotheses": [" H3 ", "H3", ""]}]
    )
    assert normalized[0]["depends_on_hypotheses"] == ["H3"]

    hypothesis = {
        "id": "H11",
        "depends_on_hypotheses": ["H3"],
        "upstream_task_ids": ["h3_primary"],
        "dependency_status": "ready",
    }
    assert _planning_hypothesis_cards([hypothesis])[0]["upstream_task_ids"] == ["h3_primary"]
    assert _definition_hypothesis_cards([hypothesis])[0]["depends_on_hypotheses"] == ["H3"]
    assert _compact_hypothesis_cards([hypothesis])[0]["dependency_status"] == "ready"

    graph = _derive_scientific_direction_graph(
        {
            "hypotheses": [
                {"id": "H3", "claim": "a"},
                {"id": "H11", "claim": "b", "depends_on_hypotheses": ["H3"]},
            ]
        }
    )
    assert {"source": "H11", "target": "H3", "type": "depends_on"} in graph["edges"]


def test_a_discovery_run_tests_the_dependent_only_after_its_upstream_result(tmp_path):
    """End to end with fake roles: H2 needs H1's result, so it is defined and planned only after H1's decisive task."""
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    calls = []

    def task(task_id, hypothesis_id, question, **extra):
        return {
            "id": task_id,
            "hypothesis_ids": [hypothesis_id],
            "question": question,
            "task_type": "inferential",
            "prediction": question,
            "method": "Estimate the prespecified animal-level contrast.",
            "inputs": ["accepted derived artifacts"],
            "deliverables": ["one durable result table"],
            "success_criteria": ["publish the prespecified result with uncertainty"],
            "estimated_minutes": 5,
            "computational_cost": "low",
            "priority": "high",
            "depends_on": [],
            "status": "pending",
            "attempts": 0,
            "decision_contract": {
                "estimand": "contrast",
                "contrast_count": 1,
                "direction": "two_sided",
                "decision_structure": "single",
                "error_control": "single_test",
                "smallest_meaningful_effect": 1.0,
                "expected_ci_half_width": 0.5,
                "minimum_detectable_effect": 0.5,
                "precision_basis": "pilot",
                "resolution": "resolvable",
                "adaptive": False,
                "estimand_kind": "association",
                "adjustment_variables": [],
            },
            "decision_component_ids": [],
            **extra,
        }

    class FakeRoleClient:
        def invoke(self, role, payload):
            calls.append((role, payload))
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {"id": "h1", "claim": "Theta power rises during approach.", "priority": "high"},
                        {
                            "id": "h2",
                            "claim": "The theta rise is a waveform artefact of h1's estimator.",
                            "priority": "high",
                            "depends_on_hypotheses": ["h1"],
                        },
                    ]
                }
            if role == "analysis_planner":
                ids = {item.get("id") for item in payload.get("hypotheses") or []}
                tasks = []
                if "h1" in ids:
                    tasks.append(task("h1-t1", "h1", "Does theta power rise during approach?"))
                if "h2" in ids:
                    tasks.append(
                        task(
                            "h2-t1",
                            "h2",
                            "Does the h1 estimate survive artefact-free cycles?",
                            depends_on=["h1-t1"],
                        )
                    )
                return {"tasks": tasks}
            if role in {"skeptic", "scientific_reviewer"}:
                return {"critiques": []}
            if role == "director":
                return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
            if role == "synthesis":
                return {"report": "# Discovery Report\n\nDone."}
            return {}

    prompts = []

    def fake_analysis_runner(prompt, analysis_data, callbacks=None):
        prompts.append(prompt)
        return {"summary": "analysis complete", "artifacts": ["plots/result.png"]}

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(
            goal="Find theta structure", max_rounds=3, max_react_analyses=4, parallel_analyses=2
        ),
        role_client=FakeRoleClient(),
        analysis_runner=fake_analysis_runner,
    )
    result = runner.run()

    definition_calls = [payload for role, payload in calls if role == "operational_definitions"]
    assert [item["id"] for item in definition_calls[0]["hypotheses"]] == ["h1"]
    planner_calls = [payload for role, payload in calls if role == "analysis_planner"]
    assert [item["id"] for item in planner_calls[0]["hypotheses"]] == ["h1"]
    h2_cards = [
        item for payload in planner_calls for item in payload.get("hypotheses") or [] if item["id"] == "h2"
    ]
    assert h2_cards and h2_cards[0]["upstream_task_ids"] == ["h1-t1"]
    order = [p for p in prompts if "theta power rise" in p or "artefact-free cycles" in p]
    assert len(order) == 2 and "theta power rise" in order[0] and "artefact-free cycles" in order[1]
    events = [(e["hypothesis_id"], e["event"]) for e in result["hypothesis_dependency_events"]]
    assert events[:2] == [("h2", "waiting"), ("h2", "ready")]
