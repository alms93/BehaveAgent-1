"""Prospective prediction provenance and decision value for Discovery.

The runner owns execution and adjudication. This module records what an account
predicted before execution, binds that record to an exact task protocol, and
keeps prospective assessments separate from retrospective explanation scores.
All ledgers belong to the existing run state and survive checkpoints/resume.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

from core.discovery_contracts import json_fingerprint


def _rows(value: Any) -> list[dict]:
    return [item for item in value or [] if isinstance(item, dict)]


def model_version(model: dict) -> str:
    return json_fingerprint(
        {
            key: model.get(key)
            for key in (
                "id",
                "account",
                "account_type",
                "manipulation_link",
                "assumptions",
                "depends_on_hypotheses",
            )
        }
    )


def task_protocol_fingerprint(task: dict) -> str:
    return json_fingerprint(
        {
            key: task.get(key)
            for key in (
                "hypothesis_ids",
                "question",
                "prediction",
                "method",
                "definition_terms",
                "definition_protocols",
                "decision_contract",
                "decision_component_ids",
                "input_contracts",
                "output_contracts",
            )
        }
    )


def register_predictions(state: dict, board: list[dict], round_index: int) -> int:
    """Append immutable versions; never backdate predictions from saved accounts."""
    registry = state.setdefault("prediction_registry", [])
    known = {row["id"] for row in registry}
    hypotheses = {h.get("id"): h for h in _rows(state.get("hypotheses"))}
    tasks = _rows(state.get("analysis_tasks"))
    added = 0
    for model in board:
        if model.get("status") == "retired":
            continue
        version = model_version(model)
        for prediction in _rows(model.get("discriminating_predictions")):
            hypothesis_id = prediction.get("hypothesis_id")
            if hypothesis_id not in hypotheses:
                continue
            content = {
                key: prediction.get(key)
                for key in (
                    "hypothesis_id",
                    "prediction",
                    "if_this_account",
                    "if_rival",
                    "predicted_verdict",
                    "testable_now",
                )
            }
            identity = json_fingerprint({"model_version": version, **content})
            prediction_id = "prediction_" + identity[:24]
            if prediction_id in known:
                continue
            hypothesis = hypotheses[hypothesis_id]
            exposed_tasks = [
                t
                for t in tasks
                if hypothesis_id in t.get("hypothesis_ids", [])
                and (t.get("attempts") or t.get("result") or t.get("started_at"))
            ]
            retrospective = bool(
                exposed_tasks
                or hypothesis.get("evidence")
                or hypothesis.get("verdict", "untested") != "untested"
                or state.get("prediction_history_legacy")
            )
            registry.append(
                {
                    "id": prediction_id,
                    "model_id": model["id"],
                    "model_version": version,
                    **deepcopy(content),
                    "registered_round": round_index,
                    "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "registration_kind": "retrospective" if retrospective else "before_analysis",
                    "exposed_task_ids": sorted(t["id"] for t in exposed_tasks),
                    "origin_observation_ids": list(hypothesis.get("origin_observation_ids") or []),
                    "evidence_tier": "exploratory_same_data",
                }
            )
            known.add(prediction_id)
            added += 1
    return added


def active_predictions(state: dict) -> list[dict]:
    """Only predictions still asserted by the current version of a live account."""
    active = {}
    for model in _rows(state.get("model_board")):
        if model.get("status") != "retired":
            active[model.get("id")] = (
                model_version(model),
                {
                    json_fingerprint(
                        {
                            key: p.get(key)
                            for key in (
                                "hypothesis_id",
                                "prediction",
                                "if_this_account",
                                "if_rival",
                                "predicted_verdict",
                                "testable_now",
                            )
                        }
                    )
                    for p in _rows(model.get("discriminating_predictions"))
                },
            )
    return [
        p
        for p in _rows(state.get("prediction_registry"))
        if p.get("model_id") in active
        and p.get("model_version") == active[p["model_id"]][0]
        and json_fingerprint(
            {
                key: p.get(key)
                for key in (
                    "hypothesis_id",
                    "prediction",
                    "if_this_account",
                    "if_rival",
                    "predicted_verdict",
                    "testable_now",
                )
            }
        )
        in active[p["model_id"]][1]
    ]


def bind_task_predictions(state: dict, task: dict) -> None:
    """Freeze bindings before first execution; a retry cannot gain hindsight credit."""
    if "prediction_bindings" in task:
        return
    task["prediction_bindings"] = []
    if task.get("attempts") or task.get("started_at") or task.get("result"):
        return
    if task.get("decision_role") != "decisive":
        return
    protocol = task_protocol_fingerprint(task)
    task["prediction_bindings"] = [
        {"prediction_id": p["id"], "protocol_fingerprint": protocol}
        for p in active_predictions(state)
        if p.get("registration_kind") == "before_analysis"
        and p.get("testable_now")
        and p.get("hypothesis_id") in task.get("hypothesis_ids", [])
    ]


def _prediction_category(verdict):
    """Compare the direction of support while keeping qualifications in the ledger."""
    return "supported" if verdict == "partially_supported" else verdict


def assess_predictions(state: dict, updates: list[dict], round_index: int) -> None:
    """Assess once at closure, using completed bound tasks and adjudicated evidence."""
    assessments = state.setdefault("prediction_assessments", [])
    assessed = {a["prediction_id"] for a in assessments}
    hypotheses = {h.get("id"): h for h in _rows(state.get("hypotheses"))}
    registry = {p["id"]: p for p in _rows(state.get("prediction_registry"))}
    updates_by_id = {u.get("hypothesis_id"): u for u in updates}
    bound_tasks: dict[str, list[str]] = {}
    for task in _rows(state.get("analysis_tasks")):
        result = task.get("result") or {}
        if (
            task.get("status") != "complete"
            or result.get("status") != "complete"
            or result.get("evidence_disposition", "eligible") != "eligible"
            or result.get("qa_impact") in {"science_critical", "tool_failure"}
        ):
            continue
        for binding in _rows(task.get("prediction_bindings")):
            if binding.get("protocol_fingerprint") == task_protocol_fingerprint(task):
                bound_tasks.setdefault(binding.get("prediction_id"), []).append(task["id"])
    for prediction_id, task_ids in bound_tasks.items():
        p = registry.get(prediction_id)
        if not p or prediction_id in assessed:
            continue
        hypothesis_id = p["hypothesis_id"]
        update = updates_by_id.get(hypothesis_id)
        h = hypotheses.get(hypothesis_id, {})
        if not update or not str(h.get("closure_status", "")).startswith("closed_"):
            continue
        observed = update.get("verdict")
        expected = p.get("predicted_verdict")
        directional = {"supported", "partially_supported", "not_supported", "contradicted"}
        outcome = (
            "consistent"
            if _prediction_category(observed) == _prediction_category(expected)
            else "inconsistent"
        )
        if observed not in directional or expected not in directional:
            outcome = "unresolved"
        assessments.append(
            {
                "prediction_id": prediction_id,
                "model_id": p["model_id"],
                "model_version": p["model_version"],
                "hypothesis_id": hypothesis_id,
                "task_ids": sorted(set(task_ids)),
                "round": round_index,
                "assessed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "expected_verdict": expected,
                "observed_verdict": observed,
                "outcome": outcome,
                "evidence_tier": "exploratory_same_data",
            }
        )


def apply_predictive_scores(state: dict) -> None:
    """Retrospective fit may describe accounts, but cannot confer predictive leadership."""
    board = _rows(state.get("model_board"))
    for model in board:
        version = model_version(model)
        rows = [
            a
            for a in _rows(state.get("prediction_assessments"))
            if a.get("model_id") == model.get("id") and a.get("model_version") == version
        ]
        # Correlated/rephrased predictions about one claim do not multiply credit.
        by_hypothesis: dict[str, set] = {}
        for a in rows:
            by_hypothesis.setdefault(a["hypothesis_id"], set()).add(a["outcome"])
        score = {
            key: sum(outcomes == {key} for outcomes in by_hypothesis.values())
            for key in ("consistent", "inconsistent", "unresolved")
        }
        score["unresolved"] += sum(len(outcomes) > 1 for outcomes in by_hypothesis.values())
        model["predictive_consistency"] = score
        model["consistency_basis"] = "retrospective_explanation"
        model["leadership_basis"] = "none"
        if model.get("status") == "provisionally_leading":
            model["status"] = "viable"
    candidates = sorted(
        (m for m in board if m.get("status") == "viable" and not m["predictive_consistency"]["inconsistent"]),
        key=lambda m: m["predictive_consistency"]["consistent"],
        reverse=True,
    )
    if candidates:
        lead = candidates[0]["predictive_consistency"]["consistent"]
        second = candidates[1]["predictive_consistency"]["consistent"] if len(candidates) > 1 else 0
        if lead > second:
            candidates[0]["status"] = "provisionally_leading"
            candidates[0]["leadership_basis"] = "predictions_recorded_before_analysis_same_data"


def scientific_opportunities(state: dict) -> list[dict]:
    """Derive executable rival comparisons, rather than trusting an LLM value score."""
    hypotheses = {h.get("id"): h for h in _rows(state.get("hypotheses"))}
    grouped: dict[str, list[dict]] = {}
    for p in active_predictions(state):
        h = hypotheses.get(p.get("hypothesis_id"), {})
        if (
            p.get("testable_now")
            and p.get("registration_kind") == "before_analysis"
            and not str(h.get("closure_status", "")).startswith("closed_")
            and p.get("if_this_account")
            and p.get("if_rival")
        ):
            grouped.setdefault(p["hypothesis_id"], []).append(p)
    opportunities = []
    for hypothesis_id, predictions in grouped.items():
        expected = {
            "supported" if p.get("predicted_verdict") == "partially_supported" else p.get("predicted_verdict")
            for p in predictions
        }
        expected -= {"untested", "inconclusive", "confounded", None, ""}
        if len({p["model_id"] for p in predictions}) < 2 or len(expected) < 2:
            continue
        opportunities.append(
            {
                "hypothesis_id": hypothesis_id,
                "prediction_ids": [p["id"] for p in predictions],
                "competing_accounts": [
                    {
                        "model_id": p["model_id"],
                        "expected_verdict": p["predicted_verdict"],
                        "expected_pattern": p["if_this_account"],
                    }
                    for p in predictions
                ],
                "decision_value": "A completed test can distinguish these recorded account predictions.",
            }
        )
    return opportunities


def remaining_chain_minutes(task: dict, tasks: list[dict]) -> int:
    """Price the cheapest complete decision chain enabled by a preparation task."""
    by_id = {t.get("id"): t for t in tasks}
    visited: set[str] = set()
    visiting: set[str] = set()

    def visit(item: dict) -> int:
        tid = item.get("id", "")
        if tid in visiting:
            return 10**6
        if tid in visited or item.get("status") == "complete":
            return 0
        visiting.add(tid)
        cost = max(1, int(item.get("estimated_minutes") or 10))
        for dep in item.get("depends_on") or []:
            cost += visit(by_id[dep]) if dep in by_id else 10**6
        visiting.remove(tid)
        visited.add(tid)
        return cost

    def depends_on(item: dict, target: str, seen: set[str]) -> bool:
        tid = item.get("id", "")
        if tid in seen:
            return False
        seen.add(tid)
        dependencies = item.get("depends_on") or []
        return target in dependencies or any(
            dep in by_id and depends_on(by_id[dep], target, seen) for dep in dependencies
        )

    targets = [task]
    if task.get("decision_role") == "prerequisite":
        targets = [
            t
            for t in tasks
            if t.get("decision_role") == "decisive"
            and t.get("status") not in {"complete", "deferred"}
            and t.get("retryable") is not False
            and depends_on(t, task.get("id", ""), set())
        ] or [task]
    costs = []
    for target in targets:
        visited.clear()
        visiting.clear()
        costs.append(visit(target))
    return min(costs)


def _canonical_claim(text) -> str:
    return " ".join(str(text or "").casefold().split())


def model_branch_candidates(state: dict) -> list[dict]:
    """Turn one feasible unmapped prediction into a request for the existing hypothesis role."""
    hypotheses = {h.get("id"): h for h in _rows(state.get("hypotheses"))}
    existing = {_canonical_claim(h.get("claim")) for h in hypotheses.values()}
    existing.update(
        _canonical_claim(b.get("scientific_question")) for b in _rows(state.get("branch_requests"))
    )
    for model in _rows(state.get("model_board")):
        if model.get("status") == "retired":
            continue
        if any(
            "Dropped unknown prediction hypothesis id" in str(warning)
            for warning in model.get("normalization_warnings") or []
        ):
            continue
        sources = [
            hid
            for hid in model.get("explains") or []
            if hypotheses.get(hid, {}).get("closure_status") == "closed_evidence"
            and hypotheses[hid].get("verdict")
            in {"supported", "partially_supported", "contradicted", "not_supported"}
        ]
        if not sources:
            continue
        for prediction in _rows(model.get("discriminating_predictions")):
            question = str(prediction.get("prediction") or "").strip()
            if (
                prediction.get("hypothesis_id")
                or not prediction.get("testable_now")
                or not question
                or _canonical_claim(question) in existing
                or not prediction.get("if_this_account")
                or not prediction.get("if_rival")
                or _canonical_claim(prediction["if_this_account"]) == _canonical_claim(prediction["if_rival"])
            ):
                continue
            return [
                {
                    "source_hypothesis_id": sources[0],
                    "action": "rival",
                    "priority": "medium",
                    "scientific_question": question,
                    "reason": (
                        f"Candidate discriminating test from account {model.get('id')}: "
                        f"if this account, {prediction['if_this_account']}; "
                        f"if its rival, {prediction['if_rival']}. "
                        "This is a proposed question, not additional experimental evidence."
                    ),
                }
            ]
    return []


def scientific_progress_metrics(state: dict) -> dict:
    tasks = _rows(state.get("analysis_tasks"))
    hypotheses = _rows(state.get("hypotheses"))
    return {
        "completed_decisive_tasks": sum(
            t.get("status") == "complete" and t.get("decision_role") == "decisive" for t in tasks
        ),
        "closed_with_evidence": sum(h.get("closure_status") == "closed_evidence" for h in hypotheses),
        "closed_inconclusive": sum(
            str(h.get("closure_status", "")).startswith("closed_") and h.get("verdict") == "inconclusive"
            for h in hypotheses
        ),
        "new_hypotheses_after_seeding": sum(h.get("origin") == "round_generated" for h in hypotheses),
        "predictions_before_analysis": sum(
            p.get("registration_kind") == "before_analysis" for p in _rows(state.get("prediction_registry"))
        ),
        "assessed_predictions": len(_rows(state.get("prediction_assessments"))),
        "executable_rival_comparisons": len(scientific_opportunities(state)),
        "analysis_attempts": sum(int(t.get("attempts") or 0) for t in tasks),
    }
