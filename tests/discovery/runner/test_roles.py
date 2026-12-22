"""Role prompts, their context and literature checks."""

import json

import pytest

# Role clients
# Discovery role clients tests.


def test_discovery_role_prompts_require_budgeted_representative_visual_sampling():
    from core.discovery import _role_system_prompt

    # The visual budget binds the roles that plan visual work.
    for role in ("landscape_planner", "analysis_planner"):
        prompt = _role_system_prompt(role)
        assert "never instruct the analysis agent to inspect every video one by one" in prompt
        assert "at most three representative images" in prompt
        assert "targeted anomalies or downstream QA" in prompt
    # Roles that never plan visual work do not carry the budget block.
    for role in ("hypothesis", "operational_definitions"):
        assert "at most three representative images" not in _role_system_prompt(role)


def test_discovery_prompts_require_frame_grounded_figures_for_spatial_claims():
    from core.discovery import _role_system_prompt

    planner = _role_system_prompt("analysis_planner")

    assert "frame-grounded figure" in planner
    assert "one registered effect or group figure" in planner
    assert "never statistical evidence" in planner

    director = _role_system_prompt("director")

    assert "without a frame-grounded figure" in director
    assert "incompletely validated" in director

    synthesis = _role_system_prompt("synthesis")

    assert "at least one figure artifact id" in synthesis


def test_role_prompts_encode_evidence_verdicts_strong_inference_and_literature():
    from core.discovery import _role_system_prompt

    hypothesis_prompt = _role_system_prompt("hypothesis")
    assert "competes_with" in hypothesis_prompt
    assert "discriminating_prediction" in hypothesis_prompt
    assert "exactly one primary prediction" in hypothesis_prompt
    assert "origin_branch_id" in hypothesis_prompt

    director_prompt = _role_system_prompt("director")
    assert "evidence_updates" in director_prompt
    assert "most change current conclusions" in director_prompt
    assert "evidence_tier" in director_prompt
    assert "Never turn nonsignificance into contradiction" in director_prompt

    synthesis_prompt = _role_system_prompt("synthesis")
    assert "existing biological theories" in synthesis_prompt
    assert "context rather than evidence" in synthesis_prompt
    assert "Do not infer novelty" in synthesis_prompt


def test_role_prompts_encode_science_first_hypotheses_and_live_branching():
    from core.discovery import _role_system_prompt

    hypothesis_prompt = _role_system_prompt("hypothesis")
    assert "biological or behavioral process" in hypothesis_prompt
    assert "source_basis" in hypothesis_prompt
    assert "alternative explanation" in hypothesis_prompt
    assert "falsifying" in hypothesis_prompt
    assert "research themes" in hypothesis_prompt
    assert "novelty" in hypothesis_prompt
    assert "round_branching" in hypothesis_prompt

    director_prompt = _role_system_prompt("director")
    assert "construct validity" in director_prompt
    assert "stated alternatives" in director_prompt
    assert "Novelty is metadata" in director_prompt
    assert "breadth before depth" in director_prompt
    assert "branch_request" in director_prompt

    theorist_prompt = _role_system_prompt("theorist")
    assert "After every evidence-bearing round" in theorist_prompt
    assert "competing" in theorist_prompt


def test_role_prompts_treat_missing_calibration_as_caveat_not_blocker():
    from core.discovery import _role_system_prompt

    # The calibration rule reaches the roles that plan or compile measurements.
    for role in ("analysis_planner", "operational_definitions"):
        prompt = _role_system_prompt(role)
        assert "Missing physical calibration does not block within-experiment relative findings" in prompt
        assert "setup-normalized units" in prompt
    for role in ("synthesis", "theorist", "scope_mapper"):
        assert "Missing physical calibration" not in _role_system_prompt(role)


def test_discovery_reasoning_effort_settings_specs():
    from core.runtime_settings import setting_specs

    specs = setting_specs()
    role = specs["discovery/role_reasoning_effort"]
    analysis = specs["discovery/analysis_reasoning_effort"]
    assert role.default == "xhigh"
    assert analysis.default == "medium"
    assert role.choices == ("low", "medium", "high", "xhigh")
    assert analysis.choices == ("low", "medium", "high", "xhigh")
    assert role.category == "discovery"
    assert analysis.category == "discovery"


def test_discovery_role_client_uses_role_effort_setting(monkeypatch):
    from core import discovery as discovery_module

    captured = {}

    def fake_create_runtime_llm(model_name, temperature=0.0, reasoning_effort=None, **kwargs):
        captured["reasoning_effort"] = reasoning_effort
        captured["output_schema"] = kwargs.get("output_schema")
        return object()

    monkeypatch.setattr(discovery_module, "create_runtime_llm", fake_create_runtime_llm)
    client = discovery_module.DiscoveryRoleClient(
        "gpt-test",
        analysis_data={"reasoning_effort": "low"},
        settings={"discovery/role_reasoning_effort": "xhigh"},
    )
    client._get_llm("hypothesis")

    assert captured["reasoning_effort"] == "xhigh"
    assert "hypotheses" in captured["output_schema"]["properties"]


def test_discovery_role_client_falls_back_to_analysis_data_effort(monkeypatch):
    from core import discovery as discovery_module

    captured = {}

    def fake_create_runtime_llm(model_name, temperature=0.0, reasoning_effort=None, **kwargs):
        captured["reasoning_effort"] = reasoning_effort
        return object()

    monkeypatch.setattr(discovery_module, "create_runtime_llm", fake_create_runtime_llm)
    analysis_data = {"reasoning_effort": "low"}
    client = discovery_module.DiscoveryRoleClient(
        "gpt-test",
        analysis_data=analysis_data,
        settings={"discovery/role_reasoning_effort": "  "},
    )
    analysis_data["reasoning_effort"] = "medium"
    client._get_llm("hypothesis")

    assert captured["reasoning_effort"] == "low"


def test_discovery_role_client_caps_inherited_xhigh_effort(monkeypatch):
    from core import discovery as discovery_module

    captured = {}

    def fake_create_runtime_llm(model_name, temperature=0.0, reasoning_effort=None, **kwargs):
        captured["reasoning_effort"] = reasoning_effort
        return object()

    monkeypatch.setattr(discovery_module, "create_runtime_llm", fake_create_runtime_llm)
    client = discovery_module.DiscoveryRoleClient(
        "gpt-test",
        analysis_data={"reasoning_effort": "xhigh"},
        settings={},
    )
    client._get_llm("hypothesis")

    assert captured["reasoning_effort"] == "high"


def test_discovery_role_client_validates_structured_content_blocks(monkeypatch):
    from langchain_core.messages import AIMessage

    from core import discovery as discovery_module

    class FakeStructuredLLM:
        def invoke(self, messages):
            return AIMessage(
                content=[
                    {
                        "type": "text",
                        "text": json.dumps({"definitions": []}),
                    }
                ]
            )

    monkeypatch.setattr(
        discovery_module,
        "create_runtime_llm",
        lambda *args, **kwargs: FakeStructuredLLM(),
    )
    client = discovery_module.DiscoveryRoleClient("gpt-5.6-sol")

    assert client.invoke("operational_definitions", {}) == {"definitions": []}


def test_discovery_role_client_repairs_invalid_structured_output_once(monkeypatch):
    from langchain_core.messages import AIMessage

    from core import discovery as discovery_module

    class RepairingStructuredLLM:
        def __init__(self):
            self.calls = []

        def invoke(self, messages):
            self.calls.append(messages)
            survey = {
                "id": "neural_breadth",
                "phase": "construct_breadth",
                "domain_ids": ["single_unit/development"],
                "construct_families": ["longitudinal neural development"],
                "prompt": "Survey longitudinal neuron-level development.",
            }
            if len(self.calls) == 1:
                return AIMessage(content=json.dumps({"surveys": [survey]}))
            survey["modalities"] = ["single-unit recordings"]
            return AIMessage(content=json.dumps({"surveys": [survey]}))

    fake_llm = RepairingStructuredLLM()
    monkeypatch.setattr(
        discovery_module,
        "create_runtime_llm",
        lambda *args, **kwargs: fake_llm,
    )
    client = discovery_module.DiscoveryRoleClient("gpt-5.6-sol")

    result = client.invoke("landscape_planner", {})

    assert result["surveys"][0]["modalities"] == ["single-unit recordings"]
    assert len(fake_llm.calls) == 2
    assert "validation_errors" in fake_llm.calls[1][-1].content


def test_all_discovery_role_schemas_are_openai_strict_compatible():
    from core.discovery import _DISCOVERY_ROLE_OUTPUT_MODELS

    def assert_every_object_requires_every_property(node, path="$"):
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                properties = set(node.get("properties") or {})
                required = set(node.get("required") or [])
                assert node.get("additionalProperties") is False, (
                    f"{path} must forbid additional properties for strict structured output"
                )
                assert required == properties, (
                    f"{path} must require every declared property for strict structured output"
                )
            for key, value in node.items():
                assert_every_object_requires_every_property(value, f"{path}.{key}")
        elif isinstance(node, list):
            for index, value in enumerate(node):
                assert_every_object_requires_every_property(value, f"{path}[{index}]")

    for role, output_model in _DISCOVERY_ROLE_OUTPUT_MODELS.items():
        assert_every_object_requires_every_property(
            output_model.model_json_schema(),
            role,
        )


def test_discovery_role_client_rejects_invalid_structured_output(monkeypatch):
    from langchain_core.messages import AIMessage

    from core import discovery as discovery_module

    class InvalidStructuredLLM:
        def invoke(self, messages):
            return AIMessage(content=[{"type": "text", "text": "not json"}])

    monkeypatch.setattr(
        discovery_module,
        "create_runtime_llm",
        lambda *args, **kwargs: InvalidStructuredLLM(),
    )
    client = discovery_module.DiscoveryRoleClient("gpt-5.6-sol")

    with pytest.raises(ValueError, match="invalid structured response"):
        client.invoke("hypothesis", {})


def test_operational_protocol_prompt_requires_autonomous_frozen_rules():
    from core.discovery import _role_system_prompt

    definitions = _role_system_prompt("operational_definitions")
    assert "existing accepted annotation or behavior-classification artifacts" in definitions
    assert "Autonomous Operational Protocol Compiler" in definitions
    assert "Return status=frozen" in definitions
    assert "never ask the user" in definitions
    assert "proposing a sweep" in definitions
    assert "representative clips" not in definitions

    director = _role_system_prompt("director")
    assert "protocol adherence" in director
    assert "never tuned, swept, validated, or replaced by a task" in director
    assert "versioned recompile" in director

    landscape = _role_system_prompt("landscape_planner")
    assert "ethogram" not in landscape.lower()
    assert "clip" not in landscape.lower()
    assert "modality_readiness" in landscape
    assert "construct_breadth" in landscape
    assert "domain_integration" in landscape
    assert "outcome contract" in landscape
    assert "Do not turn survey prompts into step-by-step recipes" in landscape
    assert "required reusable outputs and informative figures" in landscape


def test_planner_output_drops_invalid_tasks_instead_of_failing():
    from core.discovery import _AnalysisPlanOutput

    good = {
        "id": "h1-t1",
        "hypothesis_ids": ["h1"],
        "question": "q",
        "task_type": "qa",
        "prediction": "p",
        "method": "m",
        "inputs": [],
        "deliverables": ["d"],
        "success_criteria": ["s"],
        "estimated_minutes": 10,
        "computational_cost": "low",
        "priority": "high",
        "depends_on": [],
    }
    bad = dict(good, id="h3-t1", hypothesis_ids=["h1", "h2", "h3"])

    plan = _AnalysisPlanOutput.model_validate({"tasks": [good, bad]})

    assert [t.id for t in plan.tasks] == ["h1-t1"]


def test_merge_review_policy_counts_recurrence_dedupes_and_caps():
    from core.discovery import DISCOVERY_REVIEW_POLICY_CAP, _merge_review_policy

    first = _merge_review_policy(
        [],
        [
            {"id": "sc1", "constraint": "Adjust for recording side", "applies_to": "group contrasts"},
            {"id": "sc2", "constraint": "Validate bout thresholds first", "applies_to": "state analyses"},
        ],
        1,
    )
    assert len(first) == 2
    assert all(entry["times_raised"] == 1 for entry in first)

    second = _merge_review_policy(
        first,
        [
            # Same constraint text, differently cased id: must count, not duplicate.
            {"id": "scX", "constraint": "adjust for RECORDING side", "applies_to": ""},
            {"id": "", "constraint": "Report simultaneous intervals", "applies_to": "multiplicity"},
        ],
        2,
    )
    by_text = {entry["constraint"].lower(): entry for entry in second}
    assert by_text["adjust for recording side"]["times_raised"] == 2
    assert by_text["adjust for recording side"]["last_round"] == 2
    assert by_text["report simultaneous intervals"]["id"]  # assigned id
    assert len({entry["id"].lower() for entry in second}) == len(second)

    flood = [
        {"id": f"f{i}", "constraint": f"unique constraint {i}", "applies_to": ""}
        for i in range(DISCOVERY_REVIEW_POLICY_CAP + 6)
    ]
    capped = _merge_review_policy(second, flood, 3)
    assert len(capped) == DISCOVERY_REVIEW_POLICY_CAP
    # Recurring constraints out-rank one-off newcomers.
    assert any(entry["constraint"].lower() == "adjust for recording side" for entry in capped)


def test_normalize_triage_filters_unknown_ids_dedupes_and_caps():
    from core.discovery import DISCOVERY_TRIAGE_PER_ROUND_CAP, _normalize_triage

    hypotheses = [{"id": f"h{i}"} for i in range(1, 9)]
    entries = [
        {"hypothesis_id": "h1", "reason": "n too small for familywise gate"},
        {"hypothesis_id": "h1", "reason": "duplicate must be dropped"},
        {"hypothesis_id": "h99", "reason": "unknown id must be dropped"},
        {"hypothesis_id": "h2", "reason": ""},
        {"hypothesis_id": "h3", "reason": "r3"},
        {"hypothesis_id": "h4", "reason": "r4"},
        {"hypothesis_id": "h5", "reason": "r5"},
        {"hypothesis_id": "h6", "reason": "r6"},
    ]
    normalized = _normalize_triage(entries, hypotheses)
    assert len(normalized) == DISCOVERY_TRIAGE_PER_ROUND_CAP
    ids = [entry["hypothesis_id"] for entry in normalized]
    assert ids[0] == "h1" and "h99" not in ids and "h2" not in ids


def test_director_and_planner_outputs_filter_malformed_entries():
    from core.discovery import _AnalysisPlanOutput, _DirectorOutput

    adjudication = _DirectorOutput.model_validate(
        {
            "critiques": [{"target": "t", "issue": "i", "severity": "high"}],
            "standing_constraints": [
                {"id": "sc1", "constraint": "keep", "applies_to": "x"},
                {"id": "sc2"},
            ],
            "direction_graph": {"nodes": [], "edges": []},
            "next_directions": [],
            "evidence_updates": [],
            "coverage_updates": [],
        }
    )
    assert [c.id for c in adjudication.standing_constraints] == ["sc1"]
    assert adjudication.critiques[0].target == "t"

    legacy_adjudication = _DirectorOutput.model_validate(
        {
            "direction_graph": {"nodes": [], "edges": []},
            "next_directions": [],
            "evidence_updates": [],
            "coverage_updates": [],
        }
    )
    assert legacy_adjudication.critiques == []
    assert legacy_adjudication.standing_constraints == []

    plan = _AnalysisPlanOutput.model_validate(
        {"tasks": [], "triage": [{"hypothesis_id": "h1", "reason": "n-bound"}, {"bad": 1}]}
    )
    assert [t.hypothesis_id for t in plan.triage] == ["h1"]


# Role context
# Discovery context tests.


def test_discovery_role_payloads_include_compact_agent_context(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    payloads = {}

    class FakeRoleClient:
        def invoke(self, role, payload):
            payloads[role] = payload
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
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
            if role == "synthesis":
                return {"report": "# Discovery Report\n\nNo hypotheses."}
            raise AssertionError(f"unexpected role {role}")

    analysis_data = {
        "experiment_root": str(tmp_path),
        "experiment_id": "exp1",
        "active_video_path": "/data/Mouse_1.mp4",
        "analysis_context": {
            "accepted_tracking_datasets": {
                "tracking1": {
                    "id": "tracking1",
                    "video": "Mouse_1.mp4",
                    "coordinate_key": "filtered",
                    "filters_applied": ["median"],
                }
            },
            "derived_artifacts": {
                "kinematics1": {
                    "id": "kinematics1",
                    "artifact_type": "kinematics",
                    "scope": {"video": "Mouse_1.mp4"},
                    "depends_on": {"tracking": "tracking1"},
                    "qa_status": "usable",
                }
            },
        },
    }
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=1),
        role_client=FakeRoleClient(),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "Landscape context verified.",
            "artifact_ids": ["landscape-context"],
        },
    )

    runner.run()

    assert payloads
    for role, payload in payloads.items():
        compact_context = payload.get("compact_agent_context")
        assert isinstance(compact_context, str), role
        assert "1 accepted tracking dataset(s)" in compact_context
        assert "1 coordinate schema(s)" in compact_context
        assert "key=`filtered`" in compact_context
        assert "example dataset(s)=tracking1 (Mouse_1.mp4)" in compact_context
        assert "Derived artifact available: `kinematics1`" in compact_context


def test_discovery_compact_context_preserves_accepted_state_without_raw_truncation(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    payloads = {}

    class FakeRoleClient:
        def invoke(self, role, payload):
            payloads[role] = payload
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {"hypotheses": []}
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
            if role == "synthesis":
                return {"report": "# Discovery Report\n\nNo hypotheses."}
            raise AssertionError(f"unexpected role {role}")

    long_value = "x" * 5000
    analysis_data = {
        "experiment_root": str(tmp_path),
        "experiment_id": "exp1",
        "active_video_path": "/data/Mouse_1.mp4",
        "analysis_context": {
            "accepted_geometries": {
                "arena1": {
                    "id": "arena1",
                    "kind": "arena",
                    "video": "Mouse_1.mp4",
                    "bounds_px": {"left": 1, "top": 2, "right": 101, "bottom": 202},
                    "qa_status": "usable",
                }
            },
            "derived_artifacts": {
                f"derived{i}": {
                    "id": f"derived{i}-{long_value}",
                    "artifact_type": "large_feature_cache",
                    "scope": {"video": "Mouse_1.mp4"},
                    "depends_on": {"tracking": long_value},
                    "qa_status": "usable",
                }
                for i in range(5)
            },
        },
    }
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=1),
        role_client=FakeRoleClient(),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "Landscape context verified.",
            "artifact_ids": ["landscape-context"],
        },
    )

    runner.run()

    compact_context = payloads["operational_definitions"]["compact_agent_context"]
    assert "Accepted geometry available: `arena1`" in compact_context
    assert "omitted from discovery compact context" not in compact_context


def test_discovery_runner_reuses_context_until_analysis_completion(tmp_path, monkeypatch):
    from core import discovery as discovery_module
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    calls = []

    def fake_context(data):
        calls.append(data)
        return f"context snapshot {len(calls)}"

    monkeypatch.setattr(
        discovery_module,
        "build_discovery_context_prompt",
        fake_context,
    )
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1),
        role_client=object(),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "done",
            "artifact_ids": ["new-artifact"],
        },
    )
    state = start_discovery_run(analysis_data, runner.config)

    first = runner._role_payload("scope_mapper", state)
    second = runner._role_payload("hypothesis", state)
    assert first["compact_agent_context"] == second["compact_agent_context"]
    assert len(calls) == 1

    runner._execute_analysis("bounded task", task_id="t1", timeout_s=10)
    refreshed = runner._role_payload("director", state)
    assert refreshed["compact_agent_context"] == "context snapshot 2"
    assert len(calls) == 2


def test_director_evidence_context_resolves_origin_and_current_task_results():
    from core.discovery import _director_evidence_context

    analysis_data = {
        "analysis_context": {
            "python_repl_results": [
                {
                    "id": "landscape-fact",
                    "title": "Landscape fact",
                    "status": "completed",
                    "facts": {"object_moves": 8},
                    "metrics": {},
                    "data": {"motion_strata": {"moving": 4, "static": 26}},
                    "notes": [],
                },
                {
                    "id": "decisive-effect",
                    "title": "Animal-level effect",
                    "status": "completed",
                    "facts": {"estimate": 2.5},
                    "metrics": {"ci_low": 0.4, "ci_high": 4.6},
                    "notes": ["One row per animal."],
                },
            ]
        }
    }
    state = {
        "observations": [
            {
                "id": "obs-1",
                "observation": "Objects moved in several sessions.",
                "biological_relevance": "The interaction phenotype may be strong.",
                "interpretation_limits": "Object stability was not yet classified.",
                "artifact_ids": [],
                "published_result_ids": ["landscape-fact"],
            }
        ],
        "analysis_tasks": [
            {
                "id": "effect-task",
                "hypothesis_ids": ["h1"],
                "result": {
                    "status": "complete",
                    "published_result_ids": ["decisive-effect"],
                    "artifact_ids": ["effect-table"],
                },
            }
        ],
    }

    context = _director_evidence_context(
        state,
        analysis_data,
        [{"id": "h1", "origin_observation_ids": ["obs-1"]}],
    )

    assert context[0]["analysis_result_refs"][0]["task_id"] == "effect-task"
    assert {item["id"] for item in context[0]["published_results"]} == {"landscape-fact", "decisive-effect"}
    assert context[0]["published_results"][1]["metrics"]["ci_low"] == 0.4
    assert context[0]["published_results"][0]["data"]["motion_strata"]["moving"] == 4


def test_definition_payload_can_exclude_run_local_library_entries(tmp_path, monkeypatch):
    from core import discovery as discovery_module
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    monkeypatch.setattr(
        discovery_module,
        "list_definitions",
        lambda **kwargs: [
            {
                "id": "excluded-definition",
                "term": "Old object metric",
                "definition": "old",
                "scope": {},
                "status": "accepted",
            },
            {
                "id": "retained-definition",
                "term": "Unrelated metric",
                "definition": "keep",
                "scope": {},
                "status": "accepted",
            },
        ],
    )
    analysis_data = {
        "experiment_root": str(tmp_path),
        "analysis_context": {},
    }
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(),
        role_client=object(),
        analysis_runner=lambda *args, **kwargs: {},
    )
    state = start_discovery_run(analysis_data, runner.config)
    state["excluded_definition_ids"] = ["excluded-definition"]

    payload = runner._role_payload("operational_definitions", state)

    assert [item["id"] for item in payload["accepted_definition_library"]] == ["retained-definition"]


def test_base_payload_caps_hypotheses_branches_and_round_summaries(tmp_path):
    from core.discovery import (
        DISCOVERY_BRANCH_HYPOTHESIS_MAX,
        DISCOVERY_PAYLOAD_MAX_HYPOTHESES,
        DISCOVERY_PAYLOAD_RECENT_ROUNDS,
        DiscoveryConfig,
        DiscoveryRunner,
        start_discovery_run,
    )

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1),
        role_client=object(),
    )
    state = start_discovery_run(analysis_data, runner.config)

    hypotheses = []
    for index in range(1, 25):
        priority = "high" if index <= 12 else ("medium" if index <= 18 else "low")
        hypotheses.append({"id": f"h{index}", "claim": f"claim {index}", "priority": priority, "novelty": 2})
    for index in range(25, 31):
        hypotheses.append({"id": f"h{index}", "claim": f"claim {index}", "priority": "low", "novelty": 5})
    state["hypotheses"] = hypotheses
    state["branch_requests"] = [
        {
            "id": f"branch_{index}",
            "source_hypothesis_id": f"h{index}",
            "action": "child",
            "scientific_question": f"question {index}",
            "reason": "new evidence",
            "priority": "medium",
            "status": "pending" if index < 30 else "consumed",
        }
        for index in range(1, 31)
    ]
    state["rounds"] = [
        {
            "round": index,
            "analyses": [
                {
                    "hypothesis_id": f"h{index}",
                    "prompt": f"prompt {index}",
                    "result": {
                        "summary": f"finding {index} " + "x" * 200,
                        "artifact_ids": [f"artifact_{index}"],
                        "published_result_ids": [f"result_{index}"],
                    },
                },
                {
                    "hypothesis_id": f"h{index}b",
                    "prompt": f"prompt {index}b",
                    "result": {"summary": f"secondary finding {index}"},
                },
            ],
        }
        for index in range(1, 4)
    ]

    planner_payload = runner._role_payload("analysis_planner", state)
    hypothesis_payload = runner._role_payload("hypothesis", state)
    synthesis_payload = runner._role_payload("synthesis", state)

    hypothesis_ids = [item["id"] for item in planner_payload["hypotheses"]]
    assert len(hypothesis_ids) == DISCOVERY_PAYLOAD_MAX_HYPOTHESES
    assert all(f"h{index}" in hypothesis_ids for index in range(1, 19))
    assert "h19" in hypothesis_ids and "h20" in hypothesis_ids
    assert "h24" not in hypothesis_ids

    branch_ids = [item["id"] for item in hypothesis_payload["branch_requests"]]
    assert branch_ids == [f"branch_{index}" for index in range(1, DISCOVERY_BRANCH_HYPOTHESIS_MAX + 1)]

    assert [record["round"] for record in synthesis_payload["analysis_summaries"]] == [1, 2, 3]
    summaries = hypothesis_payload["analysis_summaries"]
    assert len(summaries) == DISCOVERY_PAYLOAD_RECENT_ROUNDS
    assert [record["round"] for record in summaries] == [2, 3]
    assert len(summaries[0]["analyses"]) == 2
    assert summaries[0]["analyses"][0]["summary"].startswith("finding 2")
    assert summaries[0]["analyses"][0]["artifact_ids"] == ["artifact_2"]
    assert summaries[0]["analyses"][0]["published_result_ids"] == ["result_2"]
    assert "prompt" not in summaries[0]["analyses"][0]
    assert all("prompt" not in analysis for record in summaries for analysis in record["analyses"])

    assert any("hypotheses.json" in note for note in planner_payload["payload_truncation"])
    assert any("rounds.jsonl" in note for note in hypothesis_payload["payload_truncation"])
    assert not any("rounds.jsonl" in note for note in synthesis_payload.get("payload_truncation") or [])


def test_base_payload_omits_truncation_note_when_under_caps(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1),
        role_client=object(),
    )
    state = start_discovery_run(analysis_data, runner.config)
    state["hypotheses"] = [{"id": "h1", "claim": "claim", "priority": "high", "novelty": 3}]

    base_payload = runner._base_payload(state)
    role_payload = runner._role_payload("analysis_planner", state)

    assert "payload_truncation" not in role_payload
    assert base_payload["discovery_state"] == {
        "run_id": state["run_id"],
        "round_count": 0,
    }
    assert "hypotheses" not in base_payload["discovery_state"]
    assert role_payload["hypotheses"][0]["id"] == "h1"


# Literature
# Discovery literature tests.


def test_literature_check_attaches_results_and_caps_at_three(tmp_path, monkeypatch):
    from core import discovery as discovery_module
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    queries = []

    def fake_search(query):
        queries.append(query)
        return [
            {
                "title": "Thigmotaxis in mice",
                "link": "https://example.org/a",
                "snippet": "Wall-following behavior in the open field. " * 12,
                "authors": ["A. Author"],
                "journal_info": "Behav Brain Res, 2019",
                "year": 2019,
                "cited_by_count": 12,
                "cited_by_link": "https://example.org/c",
                "pdf_link": None,
                "doi": "10.1234/mice",
                "doi_link": "https://doi.org/10.1234/mice",
                "abstract": "Animal-level methods and findings. " * 80,
                "abstract_source": "crossref",
                "publication_type": "journal-article",
                "metadata_source": "google_scholar+crossref",
            },
            {
                "title": "Second paper",
                "link": "https://example.org/b",
                "snippet": "Second snippet.",
                "authors": ["B. Author"],
                "journal_info": "J Neurosci, 2021",
                "year": 2021,
                "cited_by_count": 0,
                "cited_by_link": "",
                "pdf_link": None,
            },
            {
                "title": "Third paper",
                "link": "https://example.org/d",
                "snippet": "Third snippet.",
                "authors": [],
                "journal_info": "",
                "year": None,
                "cited_by_count": 0,
                "cited_by_link": "",
                "pdf_link": None,
            },
            {
                "title": "Fourth paper",
                "link": "https://example.org/e",
                "snippet": "Fourth snippet.",
                "authors": [],
                "journal_info": "",
                "year": None,
                "cited_by_count": 0,
                "cited_by_link": "",
                "pdf_link": None,
            },
        ]

    monkeypatch.setattr(discovery_module, "_scholar_search", fake_search)

    class FakeRoleClient:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {
                            "id": "h1",
                            "claim": (
                                "Animals alternate between wall following and center crossing in a "
                                "periodic pattern every two minutes"
                            ),
                            "priority": "medium",
                            "novelty": 5,
                        },
                        {
                            "id": "h2",
                            "claim": "Center avoidance persists after habituation.",
                            "priority": "low",
                            "novelty": 5,
                            "verdict": "supported",
                        },
                        {
                            "id": "h3",
                            "claim": "Rearing bouts precede locomotion onsets.",
                            "priority": "high",
                            "novelty": 4,
                        },
                        {
                            "id": "h4",
                            "claim": "Grooming clusters at session end.",
                            "priority": "low",
                            "novelty": 4,
                        },
                        {
                            "id": "h5",
                            "claim": "Thigmotaxis is present.",
                            "priority": "high",
                            "novelty": 2,
                        },
                        {
                            "id": "h6",
                            "claim": "Speed is bimodal across subjects.",
                            "priority": "high",
                            "novelty": 5,
                            "verdict": "contradicted",
                        },
                    ]
                }
            if role == "analysis_planner":
                return {"tasks": []}
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
            if role == "synthesis":
                return {"report": "# Discovery Report", "established_findings": []}
            raise AssertionError(f"unexpected role {role}")

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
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

    assert queries == [
        "Center avoidance persists after habituation.",
        "Rearing bouts precede locomotion onsets.",
        "Thigmotaxis is present.",
    ]
    merged = {item["id"]: item for item in result["hypotheses"]}
    check = merged["h2"]["literature_check"]
    assert check["checked"] is True
    assert check["query"] == "Center avoidance persists after habituation."
    assert len(check["results"]) == 3
    assert check["results"][0]["title"] == "Thigmotaxis in mice"
    assert check["results"][0]["year"] == 2019
    assert len(check["results"][0]["snippet"]) == 200
    assert check["results"][0]["authors"] == ["A. Author"]
    assert check["results"][0]["journal_info"] == "Behav Brain Res, 2019"
    assert check["results"][0]["link"] == "https://example.org/a"
    assert check["results"][0]["cited_by_count"] == 12
    assert check["results"][0]["doi"] == "10.1234/mice"
    assert check["results"][0]["abstract_source"] == "crossref"
    assert check["results"][0]["abstract_truncated"] is True
    assert len(check["results"][0]["abstract"]) == 1600
    assert check["results"][1]["title"] == "Second paper"
    assert check["results"][1]["year"] == 2021
    assert check["results"][1]["snippet"] == "Second snippet."
    assert check["results"][2]["title"] == "Third paper"
    assert check["results"][2]["year"] is None
    assert check["results"][2]["snippet"] == "Third snippet."
    assert check["results"][2]["abstract"] == ""
    assert check["results"][2]["abstract_truncated"] is False
    assert "literature_check" not in merged["h1"]
    assert "literature_check" not in merged["h4"]
    assert merged["h5"]["literature_check"]["checked"] is True
    assert "literature_check" not in merged["h6"]

    run_dir = tmp_path / "long_term_memory" / "discovery" / result["run_id"]
    saved = {item["id"]: item for item in json.loads((run_dir / "hypotheses.json").read_text())}
    assert saved["h2"]["literature_check"]["checked"] is True


def test_literature_check_degrades_without_serp_api_key(tmp_path, monkeypatch):
    import tools.interactive.research_context as research_context
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    monkeypatch.setattr(research_context.google_scholar, "serp_api_key", None)

    class FakeRoleClient:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {
                            "id": "h1",
                            "claim": "Pause bouts synchronize across cage mates.",
                            "priority": "high",
                            "novelty": 5,
                        }
                    ]
                }
            if role == "analysis_planner":
                return {
                    "tasks": [],
                    "triage": [
                        {
                            "hypothesis_id": "h1",
                            "reason": "No executable assay is supplied in this literature-only test.",
                            "blocker_type": "unavailable_modality",
                        }
                    ],
                }
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
            if role == "synthesis":
                return {"report": "# Discovery Report", "established_findings": []}
            raise AssertionError(f"unexpected role {role}")

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    result = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=1),
        role_client=FakeRoleClient(),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "Landscape complete.",
            "artifact_ids": ["landscape-result"],
        },
    ).run()

    assert result["status"] == "complete"
    merged = {item["id"]: item for item in result["hypotheses"]}
    assert merged["h1"]["literature_check"] == {
        "checked": False,
        "reason": "SERP_API_KEY is not configured",
    }


def test_generator_literature_query_preferred_and_hedge_fallback(tmp_path, monkeypatch):
    from core import discovery as discovery_module
    from core.discovery import DiscoveryConfig, DiscoveryRunner, _role_system_prompt

    queries = []

    def fake_search(query):
        queries.append(query)
        return []

    monkeypatch.setattr(discovery_module, "_scholar_search", fake_search)

    class FakeRoleClient:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {
                            "id": "h1",
                            "claim": "Provisionally, Grin2a mutants shorten wall-following bouts.",
                            "priority": "high",
                            "novelty": 5,
                            "literature_query": (
                                "Grin2a mouse open field wall following bout duration "
                                "genotype sex age cohort assay"
                            ),
                        },
                        {
                            "id": "h2",
                            "claim": "Provisionally, possibly center avoidance persists after habituation.",
                            "priority": "low",
                            "novelty": 5,
                        },
                    ]
                }
            if role == "analysis_planner":
                return {
                    "tasks": [],
                    "triage": [
                        {
                            "hypothesis_id": item["id"],
                            "reason": "No executable assay is supplied in this literature-query test.",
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
                return {"report": "# Discovery Report", "established_findings": []}
            raise AssertionError(f"unexpected role {role}")

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    result = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=1),
        role_client=FakeRoleClient(),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "Landscape complete.",
            "artifact_ids": ["landscape-result"],
        },
    ).run()

    expected_query = "Grin2a mouse open field wall following bout duration genotype sex age cohort"
    assert queries == [expected_query, "center avoidance persists after habituation."]
    merged = {item["id"]: item for item in result["hypotheses"]}
    assert merged["h1"]["literature_query"] == expected_query
    assert merged["h1"]["literature_check"]["query"] == expected_query
    assert merged["h2"]["literature_check"]["query"] == "center avoidance persists after habituation."

    prompt = _role_system_prompt("hypothesis")
    assert "literature_query" in prompt
    assert "5-10 contextual keywords" in prompt


def test_literature_checks_cap_scales_with_profile():
    from core.discovery import DiscoveryConfig

    assert DiscoveryConfig(profile="medium").normalized().literature_checks == 6
    assert DiscoveryConfig(profile="high").normalized().literature_checks == 12
    assert DiscoveryConfig(profile="max").normalized().literature_checks == 30
    assert DiscoveryConfig(profile="ultimate").normalized().literature_checks == 40
    assert DiscoveryConfig().normalized().literature_checks == 3
    assert DiscoveryConfig.from_dict({"profile": "high", "literature_checks": 2}).literature_checks == 12


def test_literature_checks_run_incrementally_and_never_recheck(tmp_path, monkeypatch):
    from core import discovery as discovery_module
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    queries = []

    def fake_search(query):
        queries.append(query)
        return []

    monkeypatch.setattr(discovery_module, "_scholar_search", fake_search)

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
                            "claim": "Wall following increases at night.",
                            "priority": "high",
                            "novelty": 5,
                        },
                        {
                            "id": "h2",
                            "claim": "Center crossings cluster mid-session.",
                            "priority": "high",
                            "novelty": 5,
                        },
                        {
                            "id": "h3",
                            "claim": "Rearing precedes locomotion onsets.",
                            "priority": "high",
                            "novelty": 5,
                        },
                        {
                            "id": "h4",
                            "claim": "Grooming clusters at session end.",
                            "priority": "high",
                            "novelty": 5,
                        },
                    ]
                }
            if role == "analysis_planner":
                return {"tasks": []}
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
            if role == "synthesis":
                return {"report": "# Discovery Report", "established_findings": []}
            raise AssertionError(f"unexpected role {role}")

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=2, max_react_analyses=2),
        role_client=FakeRoleClient(),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "Landscape complete.",
            "artifact_ids": ["landscape-result"],
        },
    )

    result = runner.run()

    assert queries == [
        "Wall following increases at night.",
        "Center crossings cluster mid-session.",
        "Rearing precedes locomotion onsets.",
    ]
    assert len(hypothesis_payloads) == 1

    merged = {item["id"]: item for item in result["hypotheses"]}
    assert merged["h1"]["literature_check"]["checked"] is True
    assert merged["h2"]["literature_check"]["checked"] is True
    assert merged["h3"]["literature_check"]["checked"] is True
    assert "literature_check" not in merged["h4"]
    assert runner._literature_checks_used == 3
