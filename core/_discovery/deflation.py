"""Plan and evaluate checks for simpler explanations of supported findings."""

from __future__ import annotations

import copy
from typing import Any

from core._discovery.closure import _hypothesis_closure_status, _hypothesis_is_closed
from core._discovery.config import (
    DISCOVERY_EVIDENCE_NOTE_MAX_CHARS,
    DISCOVERY_TASK_MAX_MINUTES,
)
from core._discovery.hypotheses import _factor_tokens
from core._discovery.tasks import (
    _annotate_decision_contract,
    _normalize_adjustment_variables,
    _task_decision_contract_issues,
    _task_decision_role,
)
from core._discovery.values import (
    _clamp_int,
    _clean_text,
    _list_of_dicts,
    _merge_by_key,
    _now_iso,
    _scope_id,
)

_DEFLATIONARY_HOLD_VERDICTS = {"supported", "partially_supported", "inconclusive"}


_DEFLATION_HOLD_REASONS = {
    "scheduled": "A deflationary check is scheduled before this verdict can close.",
    "not_declared": ("No deflationary check has been declared for this supporting verdict; closure is held."),
    "declared_unscheduled": (
        "The declared deflationary check could not be scheduled in this run; closure is held."
    ),
}


def _deflation_hold_reasons(state: dict[str, Any]) -> dict[str, str]:
    """Map each hypothesis whose verdict awaits a deflationary check to the hold reason."""

    if (state.get("config") or {}).get("validation_mode", "strict") == "exploratory":
        return {}
    reasons: dict[str, str] = {}
    for key in _deflation_pending_hypothesis_ids(state):
        reasons[key] = _DEFLATION_HOLD_REASONS["scheduled"]
    for item in state.get("hypotheses") or []:
        if not isinstance(item, dict):
            continue
        key = _clean_text(item.get("id")).casefold()
        status = _clean_text(item.get("deflationary_status")).lower()
        if (
            key
            and key not in reasons
            and status in {"not_declared", "declared_unscheduled"}
            and _clean_text(item.get("verdict")).lower() in {"supported", "partially_supported"}
            and _hypothesis_closure_status(item) not in {"closed_design", "closed_budget"}
        ):
            reasons[key] = _DEFLATION_HOLD_REASONS[status]
    return reasons


def _deflation_pending_hypothesis_ids(state: dict[str, Any]) -> set[str]:
    pending: set[str] = set()
    for task in state.get("analysis_tasks") or []:
        if not isinstance(task, dict) or not _clean_text(task.get("deflationary_of")):
            continue
        if _clean_text(task.get("status")).lower() in {
            "pending",
            "running",
            "partial",
            "failed",
            "timed_out",
        }:
            pending |= {
                _clean_text(value).casefold()
                for value in task.get("hypothesis_ids") or []
                if _clean_text(value)
            }
    return pending


def _synthesize_deflationary_tasks(
    state: dict[str, Any],
    checks: list[dict[str, Any]],
    analyses: list[dict[str, Any]],
    evidence_updates: list[dict[str, Any]],
    round_index: int,
) -> list[dict[str, Any]]:
    """Schedule the director's simplest artifactual account as a decisive check."""

    if (state.get("config") or {}).get("validation_mode", "strict") == "exploratory":
        state["robustness_recommendations"] = _merge_by_key(
            state.get("robustness_recommendations") or [], checks, "hypothesis_id"
        )
        return []

    tasks = [task for task in state.get("analysis_tasks") or [] if isinstance(task, dict)]
    by_id = {_clean_text(task.get("id")).casefold(): task for task in tasks if _clean_text(task.get("id"))}
    hypotheses_by_id = {
        _clean_text(item.get("id")).casefold(): item
        for item in state.get("hypotheses") or []
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    supported = {
        _clean_text(item.get("hypothesis_id")).casefold()
        for item in evidence_updates
        if _clean_text(item.get("direction")).lower() == "supports"
        or _clean_text(item.get("verdict")).lower() in {"supported", "partially_supported"}
    }
    existing_checks = {
        (
            _clean_text((task.get("hypothesis_ids") or [""])[0]).casefold(),
            _factor_tokens(task.get("deflationary_covariate")),
        )
        for task in tasks
        if _clean_text(task.get("deflationary_of"))
    } | {
        (
            _clean_text(item.get("hypothesis_id")).casefold(),
            _factor_tokens(item.get("covariate")),
        )
        for item in _list_of_dicts(state.get("deflationary_checks"))
    }
    synthesized: list[dict[str, Any]] = []
    for check in checks:
        if not isinstance(check, dict):
            continue
        if _clean_text(check.get("alternative_kind")).lower() == "none":
            continue
        hypothesis_id = _clean_text(check.get("hypothesis_id"))
        key = hypothesis_id.casefold()
        covariate = _clean_text(check.get("covariate"))
        if key not in supported or key not in hypotheses_by_id or not covariate:
            continue
        if (
            _hypothesis_is_closed(hypotheses_by_id[key])
            and _clean_text(hypotheses_by_id[key].get("verdict")).lower() not in _DEFLATIONARY_HOLD_VERDICTS
        ):
            continue
        source = by_id.get(_clean_text(check.get("source_task_id")).casefold())
        if source is None:
            source = next(
                (
                    by_id.get(_clean_text(analysis.get("task_id")).casefold())
                    for analysis in analyses
                    if key
                    in {_clean_text(value).casefold() for value in analysis.get("hypothesis_ids") or []}
                    and by_id.get(_clean_text(analysis.get("task_id")).casefold()) is not None
                ),
                None,
            )
        if source is None:
            source = max(
                (
                    task
                    for task in tasks
                    if key in {_clean_text(value).casefold() for value in task.get("hypothesis_ids") or []}
                    and _task_decision_role(task) == "decisive"
                    and _clean_text(task.get("status")).lower() == "complete"
                    and not _clean_text(task.get("deflationary_of"))
                ),
                key=lambda task: _clean_text(task.get("completed_at")),
                default=None,
            )
        if source is None or _clean_text(source.get("deflationary_of")):
            continue
        if (key, _factor_tokens(covariate)) in existing_checks:
            continue
        source_contract = (
            dict(source.get("decision_contract")) if isinstance(source.get("decision_contract"), dict) else {}
        )
        source_variables = _normalize_adjustment_variables(source_contract.get("adjustment_variables"))
        if any(
            _factor_tokens(variable["name"]) == _factor_tokens(covariate)
            and variable["use"] in {"primary_adjustment", "stratification"}
            for variable in source_variables
        ):
            continue
        source_id = _clean_text(source.get("id"))
        kind = _clean_text(check.get("alternative_kind")).lower() or "other"
        task_id = _scope_id(f"deflate-{source_id}-{covariate}", fallback=f"deflate-{len(synthesized) + 1}")[
            :120
        ]
        if task_id.casefold() in by_id:
            continue
        method = _clean_text(check.get("method")) or (
            f"Repeat the registered primary contrast of {source_id} with {covariate} "
            "as a sensitivity covariate."
        )
        contract = {
            "estimand": (
                (_clean_text(source_contract.get("estimand")) or _clean_text(source.get("question")))
                + f" conditioned on {covariate}"
            ),
            "contrast_count": max(1, int(source_contract.get("contrast_count") or 1)),
            "direction": _clean_text(source_contract.get("direction")) or "two_sided",
            "decision_structure": _clean_text(source_contract.get("decision_structure")) or "single",
            "error_control": _clean_text(source_contract.get("error_control")) or "single_test",
            "smallest_meaningful_effect": source_contract.get("smallest_meaningful_effect"),
            "expected_ci_half_width": source_contract.get("expected_ci_half_width"),
            "minimum_detectable_effect": source_contract.get("minimum_detectable_effect"),
            "precision_basis": _clean_text(source_contract.get("precision_basis"))
            or "Same realized sample and unit as the source task.",
            "resolution": _clean_text(source_contract.get("resolution")) or "estimation_only",
            "adaptive": False,
            "estimand_kind": _clean_text(source_contract.get("estimand_kind")).lower() or "association",
            "adjustment_variables": [
                *source_variables,
                {
                    "name": covariate,
                    "timing": _clean_text(check.get("covariate_timing")).lower() or "unknown",
                    "causal_role": _clean_text(check.get("covariate_role")).lower() or "unknown",
                    "use": "sensitivity_only",
                    "rationale": _clean_text(check.get("rationale")),
                },
            ],
        }
        task = {
            "id": task_id,
            "hypothesis_ids": [hypotheses_by_id[key].get("id") or hypothesis_id],
            "question": (
                f"Does the registered result of {source_id} retain its direction after "
                f"conditioning on {covariate}?"
            ),
            "task_type": "discriminating",
            "prediction": (
                "If the biological claim holds, the registered contrast keeps its direction with an "
                f"interval excluding zero after conditioning on {covariate}; if the {kind} account "
                "holds, it shrinks toward zero or reverses."
            ),
            "method": (
                method
                + " Reuse the source task's registered inputs and the same frozen protocol; report the "
                "unadjusted and adjusted contrasts with their intervals in one table."
            ),
            "inputs": [
                *[_clean_text(value) for value in source.get("inputs") or [] if _clean_text(value)],
                f"Registered result artifacts of {source_id}",
            ],
            "deliverables": [
                "One result table with the unadjusted and adjusted contrasts, intervals, and eligible counts",
                "One effect_ci_plot comparing the unadjusted and adjusted estimates",
            ],
            "success_criteria": [
                "Use the same biological unit, elapsed support, and frozen protocol as the source task",
                f"Condition on {covariate} exactly as the method states, without tuning any threshold",
                "Report both contrasts on the original scale with two-sided 95% intervals",
            ],
            "estimated_minutes": _clamp_int(
                source.get("estimated_minutes"), 15, minimum=1, maximum=DISCOVERY_TASK_MAX_MINUTES
            ),
            "computational_cost": _clean_text(source.get("computational_cost")) or "medium",
            "priority": _clean_text(source.get("priority")) or "high",
            "workstream": "scientific",
            "decision_role": "decisive",
            "depends_on": [source_id],
            "definition_terms": list(source.get("definition_terms") or []),
            "definition_protocols": copy.deepcopy(source.get("definition_protocols") or []),
            "input_contracts": [
                dict(value) for value in source.get("input_contracts") or [] if isinstance(value, dict)
            ],
            "output_contracts": [],
            "decision_contract": contract,
            "decision_component_ids": [],
            "deflationary_of": source_id,
            "deflationary_kind": kind,
            "deflationary_covariate": covariate,
            "status": "pending",
            "attempts": 0,
            "analysis_slots_used": 0,
            "runtime_interruptions": 0,
        }
        if _task_decision_contract_issues(task):
            continue
        _annotate_decision_contract(task)
        synthesized.append(task)
        by_id[task_id.casefold()] = task
        existing_checks.add((key, _factor_tokens(covariate)))
        state.setdefault("deflationary_checks", []).append(
            {
                "hypothesis_id": hypotheses_by_id[key].get("id") or hypothesis_id,
                "task_id": task_id,
                "source_task_id": source_id,
                "alternative_kind": kind,
                "covariate": covariate,
                "round": round_index,
                "recorded_at": _now_iso(),
            }
        )
    return synthesized


def _record_deflationary_status(
    state: dict[str, Any],
    evidence_updates: list[dict[str, Any]],
    checks: list[dict[str, Any]],
    analyses: list[dict[str, Any]],
    *,
    unscheduled_hypothesis_ids: set[str] | None = None,
) -> list[str]:
    """Stamp each supporting verdict with its deflationary check state.

    Returns the hypotheses whose supporting verdict still has no declared check.
    """

    by_id = {
        _clean_text(item.get("id")).casefold(): item
        for item in state.get("hypotheses") or []
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    twin_hypotheses: set[str] = set()
    for task in state.get("analysis_tasks") or []:
        if isinstance(task, dict) and _clean_text(task.get("deflationary_of")):
            twin_hypotheses |= {_clean_text(value).casefold() for value in task.get("hypothesis_ids") or []}
    twin_analyses: set[str] = set()
    for analysis in analyses:
        if _clean_text(analysis.get("deflationary_of")):
            twin_analyses |= {_clean_text(value).casefold() for value in analysis.get("hypothesis_ids") or []}
    none_declared = {
        _clean_text(check.get("hypothesis_id")).casefold(): _clean_text(check.get("rationale"))
        for check in checks
        if isinstance(check, dict)
        and _clean_text(check.get("alternative_kind")).lower() == "none"
        and _clean_text(check.get("rationale"))
    }
    missing: list[str] = []
    for update in evidence_updates:
        if not (
            _clean_text(update.get("direction")).lower() == "supports"
            or _clean_text(update.get("verdict")).lower() in {"supported", "partially_supported"}
        ):
            continue
        key = _clean_text(update.get("hypothesis_id")).casefold()
        target = by_id.get(key)
        if target is None:
            continue
        if key in twin_analyses:
            target["deflationary_status"] = "completed"
        elif key in twin_hypotheses:
            target["deflationary_status"] = "scheduled"
        elif key in {_clean_text(value).casefold() for value in unscheduled_hypothesis_ids or set()}:
            target["deflationary_status"] = "declared_unscheduled"
        elif key in none_declared:
            target["deflationary_status"] = "none_applicable"
            target["deflationary_note"] = none_declared[key][:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS]
        else:
            missing.append(_clean_text(target.get("id")))
    return missing


_MEDIATION_ROLES = {"mediator", "outcome", "feedback"}


def _guard_deflationary_verdicts(
    state: dict[str, Any],
    updates: list[dict[str, Any]],
    analyses: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reserve confounded for pre-exposure or technical covariates."""

    tasks_by_id = {
        _clean_text(task.get("id")).casefold(): task
        for task in state.get("analysis_tasks") or []
        if isinstance(task, dict) and _clean_text(task.get("id"))
    }
    twin_by_hypothesis: dict[str, dict[str, Any]] = {}
    for analysis in analyses:
        if not _clean_text(analysis.get("deflationary_of")):
            continue
        twin = tasks_by_id.get(_clean_text(analysis.get("task_id")).casefold()) or analysis
        for value in analysis.get("hypothesis_ids") or []:
            twin_by_hypothesis[_clean_text(value).casefold()] = twin
    guarded: list[dict[str, Any]] = []
    for raw in updates:
        update = dict(raw)
        twin = twin_by_hypothesis.get(_clean_text(update.get("hypothesis_id")).casefold())
        if twin is None or _clean_text(update.get("verdict")).lower() != "confounded":
            guarded.append(update)
            continue
        covariate = _clean_text(twin.get("deflationary_covariate"))
        contract = twin.get("decision_contract")
        variables = _normalize_adjustment_variables(
            (contract if isinstance(contract, dict) else {}).get("adjustment_variables")
        )
        match = next(
            (
                variable
                for variable in variables
                if _factor_tokens(variable["name"]) == _factor_tokens(covariate)
            ),
            None,
        )
        role = match["causal_role"] if match else "unknown"
        timing = match["timing"] if match else "unknown"
        if role in _MEDIATION_ROLES:
            update["verdict"] = "inconclusive"
            update["note"] = (
                _clean_text(update.get("note"))
                + f" Attenuation after conditioning on {covariate} ({role}, {timing}) "
                "does not establish mediation or confounding. The adjusted and unadjusted "
                "estimates answer different questions; causal interpretation remains unresolved."
            ).strip()
        elif role == "technical" or (role == "confounder" and timing in {"pre_exposure", "time_invariant"}):
            update["verdict"] = "inconclusive"
            update["note"] = (
                _clean_text(update.get("note"))
                + f" Adjustment for {covariate} is a sensitivity result. Attenuation alone "
                "does not establish that this variable explains the original association."
            ).strip()
        else:
            update["verdict"] = "inconclusive"
            update["note"] = (
                _clean_text(update.get("note"))
                + f" Conditioning on {covariate} ({role}, {timing}) attenuated the contrast, "
                "but a covariate of that role and timing cannot license confounding; the "
                "claim is inconclusive."
            ).strip()
        update["direction"] = "mixed"
        guarded.append(update)
    return guarded
