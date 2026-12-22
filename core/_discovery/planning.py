"""Bind plans to frozen protocols and record admitted and rejected work."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from core._discovery.checkpoints import _append_jsonl
from core._discovery.closure import _hypothesis_is_closed
from core._discovery.config import (
    DISCOVERY_EVIDENCE_NOTE_MAX_CHARS,
    DISCOVERY_PLANNING_REJECTIONS_CAP,
    DISCOVERY_TRIAGE_PER_ROUND_CAP,
)
from core._discovery.definitions import (
    _decision_component_status,
    _definition_fingerprint,
    _normalize_decision_components,
)
from core._discovery.tasks import (
    _annotate_decision_contract,
    _bind_task_artifact_contract_definition_hashes,
    _normalize_adjustment_variables,
    _task_decision_contract_issues,
    _task_decision_role,
)
from core._discovery.values import _clean_text, _list_of_dicts, _now_iso

logger = logging.getLogger(__name__)


def _unresolved_untriaged_hypothesis_ids(state: dict[str, Any]) -> list[str]:
    triaged = {
        _clean_text(entry.get("hypothesis_id")).lower()
        for entry in state.get("design_triage") or []
        if isinstance(entry, dict)
    }
    deferred_decisions: dict[str, list[str]] = {}
    nondeferred_decisions: set[str] = set()
    for task in state.get("analysis_tasks") or []:
        if not isinstance(task, dict) or _task_decision_role(task) != "decisive":
            continue
        status = _clean_text(task.get("status")).casefold()
        for value in task.get("hypothesis_ids") or []:
            key = _clean_text(value).casefold()
            if not key:
                continue
            if status == "deferred":
                deferred_decisions.setdefault(key, []).append(_clean_text(task.get("id")))
            else:
                nondeferred_decisions.add(key)
    unresolved: list[str] = []
    for item in state.get("hypotheses") or []:
        if not isinstance(item, dict):
            continue
        hypothesis_id = _clean_text(item.get("id"))
        if (
            hypothesis_id
            and not _hypothesis_is_closed(item)
            and hypothesis_id.lower() not in triaged
            and not (
                hypothesis_id.lower() in deferred_decisions
                and hypothesis_id.lower() not in nondeferred_decisions
            )
        ):
            unresolved.append(hypothesis_id)
    return unresolved


def _newly_planned_hypothesis_ids(state: dict[str, Any], ledger_before: set[str]) -> set[str]:
    planned: set[str] = set()
    for task in state.get("analysis_tasks") or []:
        if not isinstance(task, dict):
            continue
        if _clean_text(task.get("id")).casefold() in ledger_before:
            continue
        if _task_decision_role(task) != "decisive":
            continue
        planned |= {_clean_text(value) for value in task.get("hypothesis_ids") or [] if _clean_text(value)}
    return planned


def _unplanned_closure_components(state: dict[str, Any], hypothesis_ids: set[str]) -> list[dict[str, Any]]:
    if not hypothesis_ids:
        return []
    return [
        {
            field: item.get(field)
            for field in (
                "hypothesis_id",
                "definition_term",
                "component_id",
                "component_type",
                "description",
            )
        }
        for item in _decision_component_status(state, set(hypothesis_ids))
        if item.get("status") == "unplanned"
    ]


def _record_planning_rejections(
    state: dict[str, Any],
    rejections: list[dict[str, Any]],
    round_index: int,
) -> None:
    state["planning_rejections"] = [
        *_list_of_dicts(state.get("planning_rejections")),
        *[{**item, "round": round_index, "recorded_at": _now_iso()} for item in rejections],
    ][-DISCOVERY_PLANNING_REJECTIONS_CAP:]


def _record_planner_output(
    state: dict[str, Any],
    round_index: int,
    stage: str,
    payload: dict[str, Any],
    admitted: list[dict[str, Any]],
    rejections: list[dict[str, Any]],
) -> None:
    """Persist what the planner emitted and what the runtime admitted."""

    run_dir = _clean_text(state.get("run_dir"))
    if not run_dir:
        return

    def contract_names(values: Any) -> list[str]:
        return [
            _clean_text(item.get("artifact_id")) or _clean_text(item.get("artifact_type"))
            for item in values or []
            if isinstance(item, dict)
        ]

    def compact(task: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": _clean_text(task.get("id")),
            "hypothesis_ids": list(task.get("hypothesis_ids") or []),
            "task_type": _clean_text(task.get("task_type")),
            "decision_role": _clean_text(task.get("decision_role")),
            "depends_on": list(task.get("depends_on") or []),
            "definition_terms": list(task.get("definition_terms") or []),
            "decision_component_ids": list(task.get("decision_component_ids") or []),
            "question": _clean_text(task.get("question"))[:300],
            "input_contracts": contract_names(task.get("input_contracts")),
            "output_contracts": contract_names(task.get("output_contracts")),
        }

    try:
        _append_jsonl(
            Path(run_dir) / "planner_outputs.jsonl",
            {
                "round": round_index,
                "stage": stage,
                "recorded_at": _now_iso(),
                "emitted_tasks": [compact(task) for task in _list_of_dicts(payload.get("tasks"))],
                "triage": _list_of_dicts(payload.get("triage")),
                "admitted_task_ids": [_clean_text(task.get("id")) for task in admitted],
                "rejections": list(rejections),
            },
        )
    except OSError:
        logger.warning("Could not persist the Discovery planner output.", exc_info=True)


def _bind_component_decision_contract(task: dict[str, Any], components: list[dict[str, Any]]) -> None:
    """Let the cited frozen components' causal declarations govern the contract."""

    if _task_decision_role(task) != "decisive":
        return
    contract = task.get("decision_contract")
    if not isinstance(contract, dict) or not contract:
        return
    declared = [
        component
        for component in components
        if component.get("estimand_kind") or component.get("adjustment_variables")
    ]
    if not declared:
        return
    kinds = {
        _clean_text(component.get("estimand_kind")).lower()
        for component in declared
        if _clean_text(component.get("estimand_kind"))
    }
    if len(kinds) == 1:
        contract["estimand_kind"] = next(iter(kinds))
    variables = {
        item["name"].casefold(): item
        for item in _normalize_adjustment_variables(contract.get("adjustment_variables"))
    }
    bound_names: list[str] = []
    for component in declared:
        for item in _normalize_adjustment_variables(component.get("adjustment_variables")):
            variables[item["name"].casefold()] = dict(item)
            bound_names.append(item["name"])
    contract["adjustment_variables"] = list(variables.values())
    task["decision_contract"] = contract
    if bound_names:
        task["definition_bound_adjustments"] = list(dict.fromkeys(bound_names))


def _bind_frozen_definition_protocols(
    new_tasks: list[dict[str, Any]],
    definitions: list[dict[str, Any]],
    planning_rejections: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Bind task foreign keys to immutable run-local protocol hashes."""

    definition_by_key = {
        _clean_text(item.get("term")).casefold(): item
        for item in definitions
        if isinstance(item, dict) and _clean_text(item.get("term"))
    }
    bound_tasks: list[dict[str, Any]] = []
    for task in new_tasks:
        supplied = [_clean_text(value) for value in task.get("definition_terms") or [] if _clean_text(value)]
        superseded = {
            value: _clean_text(definition_by_key[value.casefold()].get("superseded_by"))
            for value in supplied
            if value.casefold() in definition_by_key
            and _clean_text(definition_by_key[value.casefold()].get("superseded_by"))
        }
        if superseded:
            rejection = {
                "task_id": _clean_text(task.get("id")),
                "reason": "superseded_operational_definition_terms",
                "replacements": superseded,
            }
            if planning_rejections is not None:
                planning_rejections.append(rejection)
            logger.warning(
                "Dropping Discovery task %s: it cites superseded operational definition term(s): %s",
                task.get("id"),
                ", ".join(f"{old} -> {new}" for old, new in superseded.items()),
            )
            continue
        unknown = list(
            dict.fromkeys(value for value in supplied if value.casefold() not in definition_by_key)
        )
        if unknown:
            rejection = {
                "task_id": _clean_text(task.get("id")),
                "reason": "unknown_operational_definition_terms",
                "unknown_terms": sorted(unknown, key=str.casefold),
            }
            if planning_rejections is not None:
                planning_rejections.append(rejection)
            logger.warning(
                "Dropping Discovery task %s: planner referenced unknown operational definition term(s): %s",
                task.get("id"),
                ", ".join(rejection["unknown_terms"]),
            )
            continue
        task_type = _clean_text(task.get("task_type")).lower()
        declared = {value.casefold() for value in supplied if value.casefold() in definition_by_key}
        if task_type in {"inferential", "discriminating"} and definition_by_key:
            searchable = " ".join(
                [
                    _clean_text(task.get("question")),
                    _clean_text(task.get("prediction")),
                    _clean_text(task.get("method")),
                    *[_clean_text(value) for value in task.get("success_criteria") or []],
                ]
            ).casefold()
            for key in definition_by_key:
                if _clean_text(definition_by_key[key].get("superseded_by")):
                    continue
                if re.search(rf"\b{re.escape(key)}\b", searchable):
                    declared.add(key)
        ordered_keys = [key for key in definition_by_key if key in declared]
        task["definition_terms"] = [definition_by_key[key]["term"] for key in ordered_keys]
        valid_component_ids = {
            _clean_text(component.get("id")).casefold()
            for key in ordered_keys
            for component in _normalize_decision_components(
                definition_by_key[key].get("required_decision_components")
            )
            if _clean_text(component.get("id"))
        }
        supplied_component_ids = list(
            dict.fromkeys(
                _clean_text(value) for value in task.get("decision_component_ids") or [] if _clean_text(value)
            )
        )
        unknown_components = [
            value for value in supplied_component_ids if value.casefold() not in valid_component_ids
        ]
        if unknown_components:
            rejection = {
                "task_id": _clean_text(task.get("id")),
                "reason": "unknown_decision_component_ids",
                "unknown_component_ids": unknown_components,
            }
            if planning_rejections is not None:
                planning_rejections.append(rejection)
            logger.warning(
                "Dropping Discovery task %s: unknown decision component id(s): %s",
                task.get("id"),
                ", ".join(unknown_components),
            )
            continue
        task["decision_component_ids"] = supplied_component_ids
        cited_component_ids = {value.casefold() for value in supplied_component_ids}
        _bind_component_decision_contract(
            task,
            [
                component
                for key in ordered_keys
                for component in _normalize_decision_components(
                    definition_by_key[key].get("required_decision_components")
                )
                if component["id"].casefold() in cited_component_ids
            ],
        )
        contract_issues = _task_decision_contract_issues(task)
        if contract_issues:
            rejection = {
                "task_id": _clean_text(task.get("id")),
                "reason": "invalid_decision_contract",
                "issues": contract_issues,
            }
            if planning_rejections is not None:
                planning_rejections.append(rejection)
            logger.warning(
                "Dropping Discovery task %s: %s",
                task.get("id"),
                ", ".join(contract_issues),
            )
            continue
        _annotate_decision_contract(task)
        task["definition_protocols"] = [
            {
                "term": definition_by_key[key]["term"],
                "definition_hash": definition_by_key[key].get("definition_hash")
                or _definition_fingerprint(definition_by_key[key]),
            }
            for key in ordered_keys
        ]
        _bind_task_artifact_contract_definition_hashes(task)
        bound_tasks.append(task)
    return bound_tasks


def _normalize_triage(
    entries: list[dict[str, Any]], hypotheses: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    valid_ids = {
        _clean_text(item.get("id")).lower()
        for item in hypotheses
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    allowed_blockers = {
        "missing_data",
        "design",
        "sample_size",
        "construct",
        "unavailable_modality",
    }
    for entry in entries:
        hypothesis_id = _clean_text(entry.get("hypothesis_id"))
        reason = _clean_text(entry.get("reason"))
        key = hypothesis_id.lower()
        if not hypothesis_id or not reason or key not in valid_ids or key in seen:
            continue
        seen.add(key)
        blocker_type = _clean_text(entry.get("blocker_type")).lower()
        if blocker_type not in allowed_blockers:
            blocker_type = "design"
        normalized.append(
            {
                "hypothesis_id": hypothesis_id,
                "reason": reason[:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS],
                "blocker_type": blocker_type,
            }
        )
        if len(normalized) >= DISCOVERY_TRIAGE_PER_ROUND_CAP:
            break
    return normalized
