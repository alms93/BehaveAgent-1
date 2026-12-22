"""Normalize analysis tasks, workstreams and prospective decision contracts."""

from __future__ import annotations

import logging
from typing import Any

from core._discovery.config import (
    DISCOVERY_NULL_BLOCKING_WARNINGS,
    DISCOVERY_TASK_MAX_MINUTES,
)
from core._discovery.values import _clamp_int, _clean_text, _scope_id
from core.discovery_contracts import normalize_artifact_contract

logger = logging.getLogger(__name__)


def _bind_task_artifact_contract_definition_hashes(task: dict[str, Any]) -> None:
    """Replace an absent contract hash with its one frozen task protocol hash."""

    hashes = list(
        dict.fromkeys(
            _clean_text(item.get("definition_hash"))
            for item in task.get("definition_protocols") or []
            if isinstance(item, dict) and _clean_text(item.get("definition_hash"))
        )
    )
    if len(hashes) != 1:
        return
    for field in ("input_contracts", "output_contracts"):
        contracts: list[dict[str, Any]] = []
        for raw in task.get(field) or []:
            if not isinstance(raw, dict):
                continue
            contract = normalize_artifact_contract(raw)
            if not contract.get("definition_hash"):
                contract["definition_hash"] = hashes[0]
            contracts.append(contract)
        task[field] = contracts


_DISCOVERY_MAINTENANCE_TASK_MARKERS = (
    "artifact consumer",
    "registered consumer",
    "registry consumer",
    "consumer census",
    "registry census",
    "registry reconciliation",
    "registry overlay",
    "stale reference",
    "unqualified reference",
    "evidence disposition",
    "evidence-control overlay",
    "correction ledger",
    "compare-and-swap guard",
)


def _task_workstream(task: dict[str, Any], *, task_type: str) -> str:
    """Classify work by ownership, rejecting registry upkeep from science.

    Explicit planner labels are honored except when the task text unmistakably
    describes artifact-registry bookkeeping.  The latter safeguard also keeps
    resumed runs and weaker structured-output models from reopening the audit
    loop under a nominally scientific label.
    """
    searchable = " ".join(
        [
            _clean_text(task.get("question")),
            _clean_text(task.get("method")),
            *[_clean_text(value) for value in task.get("deliverables") or []],
            *[_clean_text(value) for value in task.get("success_criteria") or []],
        ]
    ).lower()
    if any(marker in searchable for marker in _DISCOVERY_MAINTENANCE_TASK_MARKERS):
        return "maintenance"
    explicit = _clean_text(task.get("workstream")).lower()
    if explicit in {"scientific", "construct_validation", "maintenance", "presentation"}:
        return explicit
    if task_type == "qa":
        return "construct_validation"
    return "scientific"


def _task_decision_role(task: dict[str, Any], *, task_type: str | None = None) -> str:
    explicit = _clean_text(task.get("decision_role")).lower()
    if explicit in {"decisive", "supporting", "prerequisite"}:
        return explicit
    resolved_type = _clean_text(task_type or task.get("task_type")).lower()
    if resolved_type == "data_preparation":
        return "prerequisite"
    if resolved_type in {"inferential", "discriminating"}:
        return "decisive"
    return "supporting"


def _task_budget_category(task: dict[str, Any]) -> str:
    task_type = _clean_text(task.get("task_type")).lower()
    if task_type == "data_preparation":
        return "preparation"
    if _task_workstream(task, task_type=task_type) == "construct_validation":
        return "construct_validation"
    role = _task_decision_role(task, task_type=task_type)
    return "decisive" if role == "decisive" else "supporting"


def _normalize_analysis_tasks(
    tasks: list[dict[str, Any]],
    hypotheses: list[dict[str, Any]],
    *,
    max_tasks: int,
    max_hypotheses: int | None = None,
    rejections: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    hypothesis_ids = {
        _clean_text(item.get("id")).lower()
        for item in hypotheses
        if isinstance(item, dict) and _clean_text(item.get("id")) and item.get("admission_status") != "queued"
    }
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()

    def reject(task_id: str, reason: str, **detail: Any) -> None:
        if rejections is not None:
            rejections.append({"task_id": task_id, "reason": reason, **detail})

    allowed_types = {
        "data_preparation",
        "descriptive",
        "inferential",
        "discriminating",
        "qa",
        "integration",
    }
    allowed_workstreams = {"scientific", "construct_validation", "maintenance", "presentation"}
    for index, raw in enumerate(tasks, start=1):
        task = dict(raw)
        task_id = _scope_id(task.get("id"), fallback=f"task_{index}")
        if task_id in seen:
            reject(task_id, "duplicate_task_id")
            continue
        linked = list(
            dict.fromkeys(
                _clean_text(value)
                for value in task.get("hypothesis_ids") or []
                if _clean_text(value).lower() in hypothesis_ids
            )
        )
        if not 1 <= len(linked) <= 2:
            reject(
                task_id,
                "invalid_hypothesis_links",
                supplied_hypothesis_ids=[
                    _clean_text(value) for value in task.get("hypothesis_ids") or [] if _clean_text(value)
                ],
            )
            continue
        question = _clean_text(task.get("question"))
        method = _clean_text(task.get("method"))
        deliverables = list(
            dict.fromkeys(
                _clean_text(value) for value in task.get("deliverables") or [] if _clean_text(value)
            )
        )
        criteria = list(
            dict.fromkeys(
                _clean_text(value) for value in task.get("success_criteria") or [] if _clean_text(value)
            )
        )
        if not question or not method or not deliverables or not criteria:
            reject(
                task_id,
                "missing_required_fields",
                missing_fields=[
                    name
                    for name, value in (
                        ("question", question),
                        ("method", method),
                        ("deliverables", deliverables),
                        ("success_criteria", criteria),
                    )
                    if not value
                ],
            )
            continue
        task_type = _clean_text(task.get("task_type")).lower()
        if task_type not in allowed_types:
            task_type = "inferential"
        workstream = _task_workstream(task, task_type=task_type)
        if workstream not in allowed_workstreams:
            workstream = "scientific"
        if workstream in {"maintenance", "presentation"}:
            logger.info(
                "Dropping Discovery task %s from the scientific loop: workstream=%s",
                task_id,
                workstream,
            )
            reject(task_id, "non_scientific_workstream", workstream=workstream)
            continue
        decision_role = _task_decision_role(task, task_type=task_type)
        priority = _clean_text(task.get("priority")).lower()
        if priority not in {"high", "medium", "low"}:
            priority = "medium"
        cost = _clean_text(task.get("computational_cost")).lower()
        if cost not in {"low", "medium", "high"}:
            cost = "medium"
        decision_contract = (
            dict(task.get("decision_contract")) if isinstance(task.get("decision_contract"), dict) else {}
        )
        if decision_contract:
            decision_contract["estimand_kind"] = (
                _clean_text(decision_contract.get("estimand_kind")).lower()
                if _clean_text(decision_contract.get("estimand_kind")).lower()
                in {
                    "association",
                    "total_effect",
                    "direct_effect",
                    "interaction",
                    "descriptive",
                }
                else "association"
            )
            decision_contract["adjustment_variables"] = _normalize_adjustment_variables(
                decision_contract.get("adjustment_variables")
            )
        input_contracts = [
            normalize_artifact_contract(value)
            for value in task.get("input_contracts") or []
            if isinstance(value, dict)
        ]
        output_contracts = [
            normalize_artifact_contract(value)
            for value in task.get("output_contracts") or []
            if isinstance(value, dict)
        ]
        normalized.append(
            {
                "id": task_id,
                "hypothesis_ids": linked,
                "question": question,
                "task_type": task_type,
                "prediction": _clean_text(task.get("prediction")),
                "method": method,
                "inputs": list(
                    dict.fromkeys(
                        _clean_text(value) for value in task.get("inputs") or [] if _clean_text(value)
                    )
                ),
                "deliverables": deliverables,
                "success_criteria": criteria,
                "estimated_minutes": _clamp_int(
                    task.get("estimated_minutes"),
                    10,
                    minimum=1,
                    maximum=DISCOVERY_TASK_MAX_MINUTES,
                ),
                "computational_cost": cost,
                "priority": priority,
                "workstream": workstream,
                "decision_role": decision_role,
                "depends_on": list(
                    dict.fromkeys(
                        _scope_id(value, fallback="")
                        for value in task.get("depends_on") or []
                        if _scope_id(value, fallback="")
                    )
                ),
                "definition_terms": list(
                    dict.fromkeys(
                        _clean_text(value)
                        for value in task.get("definition_terms") or []
                        if _clean_text(value)
                    )
                ),
                "input_contracts": input_contracts,
                "output_contracts": output_contracts,
                "decision_contract": decision_contract,
                "decision_component_ids": list(
                    dict.fromkeys(
                        _scope_id(value, fallback="")
                        for value in task.get("decision_component_ids") or []
                        if _scope_id(value, fallback="")
                    )
                ),
                "status": "pending",
                "attempts": 0,
                "analysis_slots_used": 0,
                "runtime_interruptions": 0,
            }
        )
        seen.add(task_id)
    by_id = {item["id"]: item for item in normalized}
    task_limit = max(1, int(max_tasks))
    hypothesis_limit = max(1, int(max_hypotheses)) if max_hypotheses is not None else None
    kept: set[str] = set()
    opened: set[str] = set()
    for item in normalized:
        if item["id"] in kept:
            continue
        lead = _clean_text((item["hypothesis_ids"] or [""])[0]).casefold()
        if len(kept) >= task_limit:
            reject(item["id"], "task_cap_exceeded", max_new_tasks=task_limit)
            continue
        if hypothesis_limit is not None and lead not in opened and len(opened) >= hypothesis_limit:
            reject(
                item["id"],
                "hypothesis_cap_exceeded",
                max_new_hypotheses=hypothesis_limit,
            )
            continue
        opened.add(lead)
        stack = [item]
        while stack:
            current = stack.pop()
            if current["id"] in kept:
                continue
            kept.add(current["id"])
            for dependency_id in current["depends_on"]:
                dependency = by_id.get(dependency_id)
                if dependency is not None and dependency["id"] not in kept:
                    stack.append(dependency)
    return [item for item in normalized if item["id"] in kept]


def _normalize_adjustment_variables(value: Any) -> list[dict[str, str]]:
    timings = {
        "pre_exposure",
        "time_invariant",
        "concurrent",
        "post_exposure",
        "unknown",
    }
    roles = {
        "confounder",
        "technical",
        "mediator",
        "outcome",
        "feedback",
        "effect_modifier",
        "unknown",
    }
    uses = {
        "primary_adjustment",
        "stratification",
        "sensitivity_only",
        "not_adjusted",
    }
    normalized: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw in value if isinstance(value, list) else []:
        if not isinstance(raw, dict):
            continue
        name = _clean_text(raw.get("name"))
        key = name.casefold()
        if not name or key in seen:
            continue
        timing = _clean_text(raw.get("timing")).lower()
        causal_role = _clean_text(raw.get("causal_role")).lower()
        use = _clean_text(raw.get("use")).lower()
        normalized.append(
            {
                "name": name,
                "timing": timing if timing in timings else "unknown",
                "causal_role": causal_role if causal_role in roles else "unknown",
                "use": use if use in uses else "not_adjusted",
                "rationale": _clean_text(raw.get("rationale")),
            }
        )
        seen.add(key)
    return normalized


def _contract_positive_float(contract: dict[str, Any], field: str) -> float | None:
    try:
        value = float(contract.get(field))
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _adjustment_contract_issues(estimand_kind: str, adjustment_variables: Any) -> list[str]:
    """Return primary-adjustment variables the causal contract cannot license."""

    kind = _clean_text(estimand_kind).lower()
    issues: list[str] = []
    for variable in _normalize_adjustment_variables(adjustment_variables):
        if variable["use"] != "primary_adjustment":
            continue
        role = variable["causal_role"]
        timing = variable["timing"]
        name = _scope_id(variable["name"], fallback="variable")
        if role == "confounder":
            if timing not in {"pre_exposure", "time_invariant"}:
                issues.append(f"non_preexposure_confounder:{name}")
        elif role == "mediator":
            if kind != "direct_effect":
                issues.append(f"mediator_in_non_direct_primary_adjustment:{name}")
        elif role == "outcome":
            issues.append(f"outcome_in_primary_adjustment:{name}")
        elif role == "feedback":
            issues.append(f"feedback_in_primary_adjustment:{name}")
        elif role == "unknown" or (
            timing in {"concurrent", "post_exposure", "unknown"}
            and role not in {"technical", "effect_modifier"}
        ):
            issues.append(f"causally_unresolved_primary_adjustment:{name}")
    return issues


def _task_decision_contract_issues(task: dict[str, Any]) -> list[str]:
    """Return defects that make a decisive task unsafe to execute at all."""

    if _task_decision_role(task) != "decisive":
        return []
    contract = task.get("decision_contract")
    contract = contract if isinstance(contract, dict) else {}
    method = " ".join(
        (
            _clean_text(task.get("method")),
            _clean_text(task.get("prediction")),
            " ".join(_clean_text(value) for value in task.get("success_criteria") or []),
        )
    ).casefold()
    issues: list[str] = []
    if contract:
        resolution = _clean_text(contract.get("resolution")).lower()
        if resolution == "requires_new_data":
            issues.append("decisive_task_requires_new_data")
        structure = _clean_text(contract.get("decision_structure")).lower()
        try:
            contrast_count = int(contract.get("contrast_count") or 0)
        except (TypeError, ValueError):
            contrast_count = 0
        if contrast_count > 1 and structure == "single":
            issues.append("compound_contrasts_declared_as_single_decision")
        issues.extend(
            _adjustment_contract_issues(
                _clean_text(contract.get("estimand_kind")).lower(),
                contract.get("adjustment_variables"),
            )
        )
    else:
        issues.append("missing_decision_contract")
        if "bonferroni" in method and any(
            token in method for token in ("requires all", "support requires all", "support requires every")
        ):
            issues.append("compound_bonferroni_rule_without_decision_contract")
    return list(dict.fromkeys(issues))


def _task_decision_contract_warnings(task: dict[str, Any]) -> list[str]:
    """Return precision and design cautions that shape interpretation only."""

    if _task_decision_role(task) != "decisive":
        return []
    contract = task.get("decision_contract")
    contract = contract if isinstance(contract, dict) else {}
    if not contract:
        return []
    warnings: list[str] = []
    resolution = _clean_text(contract.get("resolution")).lower()
    structure = _clean_text(contract.get("decision_structure")).lower()
    error_control = _clean_text(contract.get("error_control")).lower()
    if resolution == "estimation_only" or structure == "estimation":
        warnings.append("estimation_only_verdict_by_interval_position")
    if structure == "conjunction" and error_control == "familywise":
        warnings.append("directional_conjunction_prefer_intersection_union")
    if not _clean_text(contract.get("precision_basis")):
        warnings.append("missing_precision_basis")
    sesoi = _contract_positive_float(contract, "smallest_meaningful_effect")
    mde = _contract_positive_float(contract, "minimum_detectable_effect")
    ci_half_width = _contract_positive_float(contract, "expected_ci_half_width")
    if sesoi is None:
        warnings.append("missing_smallest_meaningful_effect")
    if mde is None and ci_half_width is None:
        warnings.append("missing_realized_precision_estimate")
    if sesoi is not None and mde is not None and mde > sesoi:
        warnings.append("minimum_detectable_effect_exceeds_meaningful_effect")
    if sesoi is not None and ci_half_width is not None and ci_half_width >= sesoi:
        warnings.append("expected_interval_too_wide_for_meaningful_effect")
    return list(dict.fromkeys(warnings))


def _annotate_decision_contract(task: dict[str, Any]) -> dict[str, Any]:
    """Attach interpretation guards to a decisive task's contract in place."""

    contract = task.get("decision_contract")
    if not isinstance(contract, dict) or not contract:
        return {}
    warnings = _task_decision_contract_warnings(task)
    contract["precision_warnings"] = warnings
    contract["null_interpretable"] = not any(
        warning in DISCOVERY_NULL_BLOCKING_WARNINGS for warning in warnings
    )
    if "estimation_only_verdict_by_interval_position" in warnings:
        contract["verdict_rule"] = (
            "interval_vs_meaningful_effect"
            if _contract_positive_float(contract, "smallest_meaningful_effect") is not None
            else "interval_vs_zero_direction_only"
        )
    else:
        contract["verdict_rule"] = "prespecified_decision_rule"
    task["decision_contract"] = contract
    return contract


def _compact_decision_contract(task: dict[str, Any]) -> dict[str, Any]:
    contract = task.get("decision_contract")
    if not isinstance(contract, dict) or not contract:
        return {}
    return {
        "estimand": _clean_text(contract.get("estimand")),
        "contrast_count": contract.get("contrast_count"),
        "decision_structure": _clean_text(contract.get("decision_structure")),
        "error_control": _clean_text(contract.get("error_control")),
        "resolution": _clean_text(contract.get("resolution")),
        "verdict_rule": _clean_text(contract.get("verdict_rule")),
        "null_interpretable": bool(contract.get("null_interpretable", True)),
        "precision_warnings": [
            _clean_text(value) for value in contract.get("precision_warnings") or [] if _clean_text(value)
        ],
        "smallest_meaningful_effect": contract.get("smallest_meaningful_effect"),
        "minimum_detectable_effect": contract.get("minimum_detectable_effect"),
        "expected_ci_half_width": contract.get("expected_ci_half_width"),
        "estimand_kind": _clean_text(contract.get("estimand_kind")) or "association",
        "adjustment_variables": _normalize_adjustment_variables(contract.get("adjustment_variables")),
        "decision_component_ids": list(task.get("decision_component_ids") or []),
    }
