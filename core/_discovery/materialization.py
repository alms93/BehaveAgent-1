"""Resolve task inputs and share prerequisite artifact production."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from core._discovery.tasks import (
    _bind_task_artifact_contract_definition_hashes,
)
from core._discovery.values import _clean_text, _scope_id
from core.discovery_contracts import (
    missing_artifact_contracts,
    normalize_artifact_contract,
    resolve_artifact_contract,
)


def _artifact_contract_key(contract: dict[str, Any]) -> str:
    normalized = normalize_artifact_contract(contract)
    normalized.pop("description", None)
    normalized.pop("resolved_artifact_id", None)
    if not normalized.get("strict_artifact_id"):
        normalized.pop("artifact_id", None)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), default=str)


def _materialization_family_key(contract: dict[str, Any], owner: dict[str, Any]) -> str:
    """Identify one measured table regardless of what each consumer adds to it.

    Contracts with the same artifact type, protocol and QA requirement may
    describe one table. Without an explicit definition hash the owner's
    definition terms stand in for it, so tables bound to different protocols
    are never merged. Columns, scope and parameters are compared separately:
    a registered table satisfies a contract when it carries the required
    columns and contains every scope and parameter entry, so one table can
    serve consumers whose entries never conflict.
    """

    normalized = normalize_artifact_contract(contract)
    for field in ("description", "resolved_artifact_id", "required_columns", "scope", "parameters"):
        normalized.pop(field, None)
    if not normalized.get("strict_artifact_id"):
        normalized.pop("artifact_id", None)
    if not normalized.get("definition_hash"):
        normalized["definition_terms"] = sorted(
            {
                _clean_text(value).casefold()
                for value in owner.get("definition_terms") or []
                if _clean_text(value)
            }
        )
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), default=str)


def _contract_entries_contain(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Mirror registry matching: every expected scope and parameter entry is present."""

    return all(
        (actual.get(field) or {}).get(key) == value
        for field in ("scope", "parameters")
        for key, value in (expected.get(field) or {}).items()
    ) and all(
        key in (actual.get(field) or {})
        for field in ("scope", "parameters")
        for key in (expected.get(field) or {})
    )


def _contract_entries_conflict(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return any(
        key in (second.get(field) or {}) and (second.get(field) or {})[key] != value
        for field in ("scope", "parameters")
        for key, value in (first.get(field) or {}).items()
    )


def _depends_transitively(
    start_ids: Iterable[Any], target_id: str, tasks_by_id: dict[str, dict[str, Any]]
) -> bool:
    """Return whether any task in start_ids depends, directly or not, on target_id."""

    target = _clean_text(target_id).casefold()
    stack = [_clean_text(value).casefold() for value in start_ids]
    seen: set[str] = set()
    while stack:
        current = stack.pop()
        if not current or current in seen:
            continue
        if current == target:
            return True
        seen.add(current)
        node = tasks_by_id.get(current)
        if isinstance(node, dict):
            stack.extend(_clean_text(value).casefold() for value in node.get("depends_on") or [])
    return False


_FROZEN_ANALYSIS_TASK_FIELDS = (
    "hypothesis_ids",
    "question",
    "task_type",
    "prediction",
    "prediction_bindings",
    "method",
    "inputs",
    "deliverables",
    "success_criteria",
    "workstream",
    "decision_role",
    "depends_on",
    "definition_terms",
    "definition_protocols",
    "input_contracts",
    "output_contracts",
    "decision_contract",
    "decision_component_ids",
    "synthesized_for",
    "materialization_lineage",
)


def _freeze_existing_task_contracts(
    tasks: list[dict[str, Any]], existing_tasks: list[dict[str, Any]]
) -> None:
    """Keep an admitted task immutable unless the planner emits a new id.

    Replanning may change priority or timing metadata, but silently rewriting
    the scientific or artifact contract creates a new experiment under the old
    identity. Explicit repairs therefore use a versioned task id.
    """

    existing_by_id = {
        _clean_text(item.get("id")).casefold(): item
        for item in existing_tasks
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    for task in tasks:
        current = existing_by_id.get(_clean_text(task.get("id")).casefold())
        if not isinstance(current, dict):
            continue
        for field in _FROZEN_ANALYSIS_TASK_FIELDS:
            if field in current:
                task[field] = copy.deepcopy(current[field])


def _bind_resolved_input_contracts(
    task: dict[str, Any], analysis_data: dict[str, Any]
) -> list[dict[str, Any]]:
    """Bind logical inputs to physical artifacts and return unresolved inputs."""

    bound: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    for raw in task.get("input_contracts") or []:
        if not isinstance(raw, dict):
            continue
        contract = normalize_artifact_contract(raw)
        resolved = resolve_artifact_contract(analysis_data, contract)
        if isinstance(resolved, dict) and _clean_text(resolved.get("id")):
            contract["resolved_artifact_id"] = _clean_text(resolved.get("id"))
            manifests.append(
                {
                    key: resolved[key]
                    for key in ("id", "paths", "columns", "parameters", "depends_on", "extra", "record_path")
                    if key in resolved
                }
            )
        else:
            unresolved.append(contract)
        bound.append(contract)
    task["input_contracts"] = bound
    task["resolved_input_manifests"] = manifests
    from core.derived_artifact_registry import (
        derived_artifact_is_reusable,
        list_derived_artifacts,
    )

    inputs = {c.get("resolved_artifact_id") for c in bound} - {None, ""}
    hashes = {c.get("definition_hash") for c in bound} - {None, ""}
    methods = []
    if inputs:
        for record in list_derived_artifacts(analysis_data):
            if record.get("artifact_type") != "analysis_method" or not derived_artifact_is_reusable(record):
                continue
            if hashes and (record.get("parameters") or {}).get("definition_hash") not in hashes:
                continue
            dependencies = set((record.get("depends_on") or {}).get("input_artifacts") or [])
            path = (record.get("paths") or {}).get("method")
            if dependencies and dependencies.issubset(inputs) and path and Path(path).is_file():
                methods.append(
                    {key: record.get(key) for key in ("id", "paths", "parameters", "extra", "depends_on")}
                )
    task["reusable_analysis_methods"] = methods
    return unresolved


def _synthesize_materialization_tasks(
    tasks: list[dict[str, Any]],
    existing_tasks: list[dict[str, Any]],
    analysis_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Insert one prerequisite when an exact declared input is absent.

    A preparation is one measured table, not one consumer: a missing input is
    served by an existing provider whose declared output already covers its
    columns, or folded into a preparation created in this batch for the same
    table, before a new preparation is synthesized.
    """

    _freeze_existing_task_contracts(tasks, existing_tasks)
    combined = [item for item in [*existing_tasks, *tasks] if isinstance(item, dict)]
    tasks_by_id = {
        _clean_text(item.get("id")).casefold(): item for item in combined if _clean_text(item.get("id"))
    }
    providers: dict[str, str] = {}
    family_providers: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for provider in combined:
        provider_id = _clean_text(provider.get("id"))
        if not provider_id:
            continue
        for contract in provider.get("output_contracts") or []:
            if isinstance(contract, dict):
                providers[_artifact_contract_key(contract)] = provider_id
                family_providers.setdefault(_materialization_family_key(contract, provider), []).append(
                    (provider, normalize_artifact_contract(contract))
                )
    # Preparations created in this batch, by table family: (prep, output index).
    new_preparations: dict[str, list[tuple[dict[str, Any], int]]] = {}

    def covering_provider(contract: dict[str, Any], consumer: dict[str, Any]) -> str:
        """Return a provider that has not run yet and whose declared output covers this input."""
        consumer_id = _clean_text(consumer.get("id"))
        needed = normalize_artifact_contract(contract)
        for provider, output in family_providers.get(_materialization_family_key(contract, consumer), []):
            provider_id = _clean_text(provider.get("id"))
            # A provider that already finished without satisfying this input
            # cannot be relied on to cover it.
            if (
                not provider_id
                or provider_id.casefold() == consumer_id.casefold()
                or _clean_text(provider.get("status")).lower() not in {"", "pending", "running"}
                or provider.get("retryable") is False
                or not set(needed["required_columns"]).issubset(set(output["required_columns"]))
                or not _contract_entries_contain(output, needed)
                or _depends_transitively([provider_id], consumer_id, tasks_by_id)
            ):
                continue
            return provider_id
        return ""

    def fold_into_new_preparation(contract: dict[str, Any], consumer: dict[str, Any]) -> str:
        """Extend a preparation from this batch that makes the same table."""
        consumer_id = _clean_text(consumer.get("id"))
        needed = normalize_artifact_contract(contract)
        for prep, index in new_preparations.get(_materialization_family_key(contract, consumer), []):
            prep_id = _clean_text(prep.get("id"))
            outputs = prep.get("output_contracts") or []
            if index >= len(outputs) or not isinstance(outputs[index], dict):
                continue
            output = outputs[index]
            if _contract_entries_conflict(output, needed):
                continue
            prep_dependencies = {_clean_text(value).casefold() for value in prep.get("depends_on") or []}
            extra_dependencies = [
                _clean_text(value)
                for value in consumer.get("depends_on") or []
                if _clean_text(value)
                and _clean_text(value).casefold() not in prep_dependencies
                and _clean_text(value).casefold() != prep_id.casefold()
            ]
            # A consumer that the preparation itself waits for would close a
            # cycle. A consumer dependency that runs after the preparation only
            # gates the consumer and cannot feed the table; any other extra
            # dependency could, so that consumer keeps its own preparation.
            if _depends_transitively(prep.get("depends_on") or [], consumer_id, tasks_by_id) or not all(
                _depends_transitively([value], prep_id, tasks_by_id) for value in extra_dependencies
            ):
                continue
            output["required_columns"] = list(
                dict.fromkeys([*(output.get("required_columns") or []), *needed["required_columns"]])
            )
            for field in ("scope", "parameters"):
                output[field] = {**(output.get(field) or {}), **(needed.get(field) or {})}
            prep["hypothesis_ids"] = list(
                dict.fromkeys([*(prep.get("hypothesis_ids") or []), *(consumer.get("hypothesis_ids") or [])])
            )
            prep["materialization_targets"] = list(
                dict.fromkeys([*(prep.get("materialization_targets") or []), consumer_id])
            )
            prep["estimated_minutes"] = min(
                15,
                max(
                    int(prep.get("estimated_minutes") or 3),
                    int(consumer.get("estimated_minutes") or 10),
                ),
            )
            return prep_id
        return ""

    synthesized: list[dict[str, Any]] = []
    known_ids = {_clean_text(item.get("id")).casefold() for item in combined if _clean_text(item.get("id"))}
    existing_materializations = {
        _clean_text(item.get("synthesized_for")).casefold(): _clean_text(item.get("id"))
        for item in combined
        if _clean_text(item.get("task_type")).lower() == "data_preparation"
        and _clean_text(item.get("synthesized_for"))
        and _clean_text(item.get("id"))
    }
    for task in tasks:
        if _clean_text(task.get("task_type")).lower() == "data_preparation":
            synthesized.append(task)
            continue
        missing = missing_artifact_contracts(
            analysis_data,
            [value for value in task.get("input_contracts") or [] if isinstance(value, dict)],
        )
        if not missing:
            synthesized.append(task)
            continue
        dependencies = list(task.get("depends_on") or [])
        target_id = _clean_text(task.get("id"))
        existing_materialization = existing_materializations.get(target_id.casefold())
        if existing_materialization:
            dependencies.append(existing_materialization)
            task["depends_on"] = list(dict.fromkeys(dependencies))
            synthesized.append(task)
            continue
        uncovered: list[dict[str, Any]] = []
        for contract in missing:
            provider_id = (
                providers.get(_artifact_contract_key(contract))
                or covering_provider(contract, task)
                or fold_into_new_preparation(contract, task)
            )
            if provider_id:
                dependencies.append(provider_id)
                providers.setdefault(_artifact_contract_key(contract), provider_id)
            else:
                uncovered.append(contract)
        if uncovered:
            lineage = f"materialize:{target_id.casefold()}"
            digest = hashlib.sha256(lineage.encode("utf-8")).hexdigest()[:10]
            prep_id = _scope_id(f"prep-{target_id}-{digest}", fallback=f"prep-{digest}")
            if prep_id.casefold() not in known_ids:
                prep_outputs = []
                for contract_index, contract in enumerate(uncovered, start=1):
                    output_contract = dict(contract)
                    logical_name = (
                        _clean_text(contract.get("artifact_id"))
                        or _clean_text(contract.get("artifact_type"))
                        or f"artifact_{contract_index}"
                    )
                    output_contract["artifact_id"] = (
                        f"{prep_id}__{_scope_id(logical_name, fallback=f'artifact_{contract_index}')}"
                    )
                    output_contract["strict_artifact_id"] = False
                    output_contract.pop("resolved_artifact_id", None)
                    prep_outputs.append(output_contract)
                prep = {
                    "id": prep_id,
                    "hypothesis_ids": list(task.get("hypothesis_ids") or []),
                    "question": "Materialize the definition-bound input required by the dependent analysis.",
                    "task_type": "data_preparation",
                    "prediction": "No biological prediction is tested; this task preserves the prespecified input schema.",
                    "method": (
                        "Using only the frozen protocols and accepted upstream data, materialize each declared logical "
                        "contract under the supplied task-owned artifact id. Preserve row-level identifiers, "
                        "missingness/validity fields, definition hashes, and provenance; do not inspect effects or "
                        "alter the inferential rule. Never overwrite an existing immutable artifact."
                    ),
                    "inputs": list(task.get("inputs") or []),
                    "deliverables": ["Registered artifacts satisfying every declared output contract"],
                    "success_criteria": [
                        "Every artifact type, required column, scope, parameter, QA, and definition hash matches the logical contract"
                    ],
                    "estimated_minutes": min(15, max(3, int(task.get("estimated_minutes") or 10))),
                    "computational_cost": task.get("computational_cost") or "medium",
                    "priority": task.get("priority") or "medium",
                    "workstream": "scientific",
                    "decision_role": "prerequisite",
                    "depends_on": list(task.get("depends_on") or []),
                    "definition_terms": list(task.get("definition_terms") or []),
                    "definition_protocols": copy.deepcopy(task.get("definition_protocols") or []),
                    "input_contracts": [],
                    "output_contracts": prep_outputs,
                    "decision_contract": {},
                    "status": "pending",
                    "attempts": 0,
                    "analysis_slots_used": 0,
                    "runtime_interruptions": 0,
                    "synthesized_for": target_id,
                    "materialization_targets": [target_id],
                    "materialization_lineage": lineage,
                }
                _bind_task_artifact_contract_definition_hashes(prep)
                synthesized.append(prep)
                known_ids.add(prep_id.casefold())
                tasks_by_id[prep_id.casefold()] = prep
                existing_materializations[target_id.casefold()] = prep_id
                for contract_index, contract in enumerate(uncovered):
                    providers[_artifact_contract_key(contract)] = prep_id
                    new_preparations.setdefault(_materialization_family_key(contract, task), []).append(
                        (prep, contract_index)
                    )
            dependencies.append(prep_id)
        task["depends_on"] = list(dict.fromkeys(dependencies))
        synthesized.append(task)
    return synthesized


def _merge_analysis_tasks(
    existing: list[dict[str, Any]], incoming: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    merged = [dict(item) for item in existing if isinstance(item, dict)]
    positions = {
        _clean_text(item.get("id")).lower(): index
        for index, item in enumerate(merged)
        if _clean_text(item.get("id"))
    }
    for task in incoming:
        key = _clean_text(task.get("id")).lower()
        if not key:
            continue
        if key not in positions:
            positions[key] = len(merged)
            merged.append(dict(task))
            continue
        current = merged[positions[key]]
        status = _clean_text(current.get("status")).lower() or "pending"
        attempts = int(current.get("attempts") or 0)
        analysis_slots_used = int(current.get("analysis_slots_used") or attempts)
        runtime_interruptions = int(current.get("runtime_interruptions") or 0)
        result = current.get("result")
        frozen = {
            field: copy.deepcopy(current[field]) for field in _FROZEN_ANALYSIS_TASK_FIELDS if field in current
        }
        current.update(task)
        current.update(frozen)
        current["status"] = status
        current["attempts"] = attempts
        current["analysis_slots_used"] = analysis_slots_used
        current["runtime_interruptions"] = runtime_interruptions
        if result is not None:
            current["result"] = result
    return merged
