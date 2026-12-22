"""Shared task, decision contract and role fixtures for Discovery tests."""


def _resolvable_decision_contract(**overrides):
    contract = {
        "estimand": "prespecified animal-level contrast",
        "contrast_count": 1,
        "direction": "two_sided",
        "decision_structure": "single",
        "error_control": "single_test",
        "smallest_meaningful_effect": 1.0,
        "expected_ci_half_width": 0.5,
        "minimum_detectable_effect": 0.5,
        "precision_basis": "Landscape dispersion and realized group sizes",
        "resolution": "resolvable",
        "adaptive": False,
        "estimand_kind": "association",
        "adjustment_variables": [],
    }
    contract.update(overrides)
    return contract


def _analysis_task(task_id, hypothesis_id, question, method, **overrides):
    task = {
        "id": task_id,
        "hypothesis_ids": [hypothesis_id],
        "question": question,
        "task_type": "inferential",
        "prediction": question,
        "method": method,
        "inputs": ["accepted derived artifacts"],
        "deliverables": ["one durable result table"],
        "success_criteria": ["publish the prespecified result with uncertainty"],
        "estimated_minutes": 5,
        "computational_cost": "low",
        "priority": "high",
        "depends_on": [],
        "status": "pending",
        "attempts": 0,
        "decision_contract": _resolvable_decision_contract(),
        "decision_component_ids": [],
    }
    task.update(overrides)
    return task


def _parallel_task(tid, hyp, deps=()):
    return {
        "id": tid,
        "hypothesis_ids": [hyp],
        "question": f"q {tid}",
        "method": "m",
        "deliverables": ["d"],
        "success_criteria": ["s"],
        "depends_on": list(deps),
        "task_type": "inferential",
        "priority": "high",
        "computational_cost": "low",
        "decision_contract": _resolvable_decision_contract(),
    }


class _ParallelRoles:
    def __init__(self, tasks):
        self._tasks = tasks

    def invoke(self, role, payload):
        if role == "operational_definitions":
            return {"definitions": []}
        if role == "hypothesis":
            return {
                "hypotheses": [
                    {"id": "h1", "claim": "one"},
                    {"id": "h2", "claim": "two"},
                    {"id": "h3", "claim": "three"},
                ]
            }
        if role == "analysis_planner":
            return {"tasks": self._tasks}
        if role == "skeptic":
            return {"critiques": []}
        if role == "director":
            return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
        if role == "synthesis":
            return {"report": "# R", "established_findings": []}
        return {}


def _contract(**overrides):
    contract = {
        "estimand": "condition-adjusted group contrast",
        "contrast_count": 1,
        "direction": "two_sided",
        "decision_structure": "single",
        "error_control": "single_test",
        "smallest_meaningful_effect": 0.22,
        "expected_ci_half_width": 0.29,
        "minimum_detectable_effect": 0.42,
        "precision_basis": "landscape dispersion and realized group sizes",
        "resolution": "resolvable",
        "adaptive": False,
    }
    contract.update(overrides)
    return contract


def _task(task_id="t1", hypothesis_id="h1", **overrides):
    task = {
        "id": task_id,
        "hypothesis_ids": [hypothesis_id],
        "question": "Does the pooled contrast differ from zero?",
        "task_type": "inferential",
        "prediction": "The contrast is positive.",
        "method": "Fit the prespecified pooled model with the condition covariate.",
        "inputs": [],
        "deliverables": ["one result table"],
        "success_criteria": ["report the contrast with its interval"],
        "estimated_minutes": 5,
        "computational_cost": "low",
        "priority": "high",
        "depends_on": [],
        "definition_terms": [],
        "decision_role": "decisive",
        "status": "pending",
        "attempts": 0,
        "decision_contract": _contract(),
    }
    task.update(overrides)
    return task


class _RecompileRoleClient:
    def __init__(self):
        self.role_calls = []

    def invoke(self, role, payload):
        self.role_calls.append((role, payload))
        if role == "operational_definitions":
            requests = payload.get("definitions_requiring_recompile") or []
            return {
                "definitions": [
                    {
                        "term": f"{request['term']} v{request['revision']}",
                        "definition": (
                            "Translate the mask by 0.2 arena units in eight directions; "
                            "an animal is eligible when any translation stays inside the arena."
                        ),
                        "status": "frozen",
                        "rationale": "feasibility repair from the label-blind preflight",
                        "hypothesis_ids": list(request["hypothesis_ids"]),
                        "source_artifact_ids": [],
                        "exact_protocol_reuse": False,
                        "applicability_required": True,
                        "minimum_eligible_fraction": 0.8,
                        "recompile_of": request["term"],
                    }
                    for request in requests
                ]
            }
        if role == "theorist":
            return {"models": []}
        return {}


def _runner_with_state(tmp_path, analysis_runner, hypotheses):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=3, max_react_analyses=8, literature_checks=0),
        role_client=_RecompileRoleClient(),
        analysis_runner=analysis_runner,
    )
    state = start_discovery_run(analysis_data, runner.config)
    state["hypotheses"] = hypotheses
    state["observations"] = []
    return runner, state


def _adjusted_component(causal_role, estimand_kind):
    return {
        "id": "edge_phase_path_adjusted",
        "description": "Path-adjusted paired-phase effect on edge allocation.",
        "component_type": "primary",
        "required_for_closure": True,
        "estimand_kind": estimand_kind,
        "adjustment_variables": [
            {
                "name": "post-minus-pre path length",
                "timing": "concurrent",
                "causal_role": causal_role,
                "use": "primary_adjustment",
                "rationale": "removes the concurrent locomotor pathway",
            }
        ],
    }


def _edge_definition(component):
    return {
        "term": "distance-adjusted edge allocation",
        "definition": "Edge-band time share adjusted for path length.",
        "status": "frozen",
        "hypothesis_ids": ["h1"],
        "required_decision_components": [component],
    }
