"""Freeze operational definitions and verify decision components before analysis."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from core._discovery.config import (
    DISCOVERY_DEFINITION_MANIFEST_MAX_BYTES,
    DISCOVERY_DEFINITION_MANIFEST_MAX_ITEMS,
)
from core._discovery.outcomes import (
    _analysis_result_status,
    _effective_result_qa_impact,
    _extract_evidence_disposition,
)
from core._discovery.tasks import (
    _adjustment_contract_issues,
    _normalize_adjustment_variables,
)
from core._discovery.values import (
    _clean_text,
    _list_of_dicts,
    _now_iso,
    _scope_id,
)
from core.discovery_contracts import artifact_record_reuse_issues
from core.state_utils import clear_pending_action


def _definition_fingerprint(definition: dict[str, Any]) -> str:
    """Return the stable identity of one exact operational definition."""

    payload = {
        "term": _clean_text(definition.get("term")).casefold(),
        "definition": _clean_text(definition.get("definition")),
        "required_decision_components": _fingerprint_decision_components(
            definition.get("required_decision_components")
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def _definition_by_term(
    definitions: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    return {
        _clean_text(item.get("term")).casefold(): item
        for item in definitions
        if isinstance(item, dict) and _clean_text(item.get("term"))
    }


_DEFINITION_UNRESOLVED_MARKERS = (
    "tbd",
    "to be determined",
    "needs user",
    "ask the user",
    "unspecified",
    "choose later",
    "appropriate threshold",
    "suitable threshold",
    "as needed",
)


_DECISION_COMPONENT_ESTIMAND_KINDS = {
    "association",
    "total_effect",
    "direct_effect",
    "interaction",
    "descriptive",
}


def _normalize_decision_components(value: Any) -> list[dict[str, Any]]:
    """Normalize the small closure contract attached to a frozen definition."""

    allowed_types = {"primary", "sensitivity", "influence", "construct_validation"}
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(value if isinstance(value, list) else [], start=1):
        if not isinstance(raw, dict):
            continue
        component_id = _scope_id(raw.get("id"), fallback=f"component_{index}")
        key = component_id.casefold()
        description = _clean_text(raw.get("description"))
        if not description or key in seen:
            continue
        component_type = _clean_text(raw.get("component_type")).lower()
        if component_type not in allowed_types:
            component_type = "primary"
        estimand_kind = _clean_text(raw.get("estimand_kind")).lower()
        normalized.append(
            {
                "id": component_id,
                "description": description,
                "component_type": component_type,
                "required_for_closure": bool(raw.get("required_for_closure", True)),
                "closure_basis": _clean_text(raw.get("closure_basis")) or "unspecified",
                "closure_rationale": _clean_text(raw.get("closure_rationale")),
                "hypothesis_ids": list(
                    dict.fromkeys(
                        _clean_text(item) for item in raw.get("hypothesis_ids") or [] if _clean_text(item)
                    )
                ),
                "estimand_kind": (
                    estimand_kind if estimand_kind in _DECISION_COMPONENT_ESTIMAND_KINDS else ""
                ),
                "adjustment_variables": _normalize_adjustment_variables(raw.get("adjustment_variables")),
            }
        )
        seen.add(key)
    return normalized


def _fingerprint_decision_components(value: Any) -> list[dict[str, Any]]:
    """Project components onto the fields that define the measurement rule."""

    projected: list[dict[str, Any]] = []
    for component in _normalize_decision_components(value):
        entry = {
            field: component[field]
            for field in ("id", "description", "component_type", "required_for_closure")
        }
        for field in ("estimand_kind", "adjustment_variables", "closure_rationale"):
            if component.get(field):
                entry[field] = component[field]
        projected.append(entry)
    return projected


def _definition_component_contract_issues(
    definition: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return components whose declared primary adjustment is causally unlicensed."""

    records: list[dict[str, Any]] = []
    for component in _normalize_decision_components(definition.get("required_decision_components")):
        issues = _adjustment_contract_issues(
            component["estimand_kind"] or "association",
            component["adjustment_variables"],
        )
        if issues:
            records.append({"component_id": component["id"], "issues": issues})
    return records


def _downgrade_unresolved_component_adjustments(
    definition: dict[str, Any],
) -> list[dict[str, Any]]:
    """Demote unlicensed primary adjustments to sensitivity use before freezing."""

    warnings: list[dict[str, Any]] = []
    components = definition.get("required_decision_components")
    if not isinstance(components, list):
        return warnings
    for component in components:
        if not isinstance(component, dict):
            continue
        estimand_kind = _clean_text(component.get("estimand_kind")).lower() or "association"
        variables = _normalize_adjustment_variables(component.get("adjustment_variables"))
        if not variables:
            continue
        changed = False
        for variable in variables:
            if variable["use"] != "primary_adjustment":
                continue
            issues = _adjustment_contract_issues(estimand_kind, [variable])
            if not issues:
                continue
            variable["use"] = "sensitivity_only"
            changed = True
            warnings.append(
                {
                    "type": "component_primary_adjustment_downgraded",
                    "term": _clean_text(definition.get("term")),
                    "component_id": _scope_id(component.get("id"), fallback="component"),
                    "variable": variable["name"],
                    "issues": issues,
                    "recorded_at": _now_iso(),
                }
            )
        if changed:
            component["adjustment_variables"] = variables
    return warnings


def _component_hypothesis_scopes(
    definition: dict[str, Any],
) -> dict[str, set[str] | None]:
    """Map each closure component to the hypotheses whose verdict it gates."""

    scopes: dict[str, set[str] | None] = {}
    for component in _normalize_decision_components(definition.get("required_decision_components")):
        explicit = {
            _clean_text(value).casefold() for value in component["hypothesis_ids"] if _clean_text(value)
        }
        scopes[component["id"].casefold()] = explicit or None
    return scopes


def _definition_component_scope_issues(
    definition: dict[str, Any],
) -> list[dict[str, Any]]:
    """Flag component scopes that name unknown hypotheses or leave shared primaries unattributed."""

    linked = {
        _clean_text(value).casefold()
        for value in definition.get("hypothesis_ids") or []
        if _clean_text(value)
    }
    records: list[dict[str, Any]] = []
    for component in _normalize_decision_components(definition.get("required_decision_components")):
        issues = [
            f"component_scope_unknown_hypothesis:{value}"
            for value in component["hypothesis_ids"]
            if _clean_text(value).casefold() not in linked
        ]
        if (
            len(linked) > 1
            and component["component_type"] == "primary"
            and component["required_for_closure"]
            and not component["hypothesis_ids"]
        ):
            issues.append("unscoped_primary_component_on_shared_definition")
        if issues:
            records.append({"component_id": component["id"], "issues": issues})
    return records


def _settle_component_scopes(definition: dict[str, Any]) -> list[dict[str, Any]]:
    """Drop unknown scope ids and default every unresolved scope to all linked hypotheses."""

    linked = {
        _clean_text(value).casefold()
        for value in definition.get("hypothesis_ids") or []
        if _clean_text(value)
    }
    components = definition.get("required_decision_components")
    if not isinstance(components, list):
        return []
    warnings: list[dict[str, Any]] = []
    term = _clean_text(definition.get("term"))
    for component in components:
        if not isinstance(component, dict):
            continue
        component_id = _scope_id(component.get("id"), fallback="component")
        declared = [
            _clean_text(value) for value in component.get("hypothesis_ids") or [] if _clean_text(value)
        ]
        unknown = [value for value in declared if value.casefold() not in linked]
        if unknown:
            component["hypothesis_ids"] = [value for value in declared if value.casefold() in linked]
            warnings.append(
                {
                    "type": "component_scope_unknown_hypothesis_dropped",
                    "term": term,
                    "component_id": component_id,
                    "dropped_hypothesis_ids": unknown,
                    "recorded_at": _now_iso(),
                }
            )
        if not component.get("hypothesis_ids") and (
            unknown
            or (
                len(linked) > 1
                and _clean_text(component.get("component_type")).lower() in {"", "primary"}
                and bool(component.get("required_for_closure", True))
            )
        ):
            warnings.append(
                {
                    "type": "component_scope_defaulted_to_all",
                    "term": term,
                    "component_id": component_id,
                    "recorded_at": _now_iso(),
                }
            )
    return warnings


def _definition_preflight_issues(definition: dict[str, Any]) -> list[str]:
    """Return mechanical protocol defects without judging scientific outcomes."""

    issues: list[str] = []
    term = _clean_text(definition.get("term"))
    specification = _clean_text(definition.get("definition"))
    if not term:
        issues.append("missing_term")
    if not specification:
        issues.append("missing_definition")
    lowered = specification.casefold()
    for marker in _DEFINITION_UNRESOLVED_MARKERS:
        if marker in lowered:
            issues.append(f"unresolved_parameter:{marker}")
    return list(dict.fromkeys(issues))


def _freeze_definition(definition: dict[str, Any], *, frozen_at: str | None = None) -> dict[str, Any]:
    """Compile one run-local operational protocol into an immutable record."""

    frozen = dict(definition)
    source_status = _clean_text(frozen.get("status")).lower()
    frozen["term"] = _clean_text(frozen.get("term"))
    frozen["definition"] = _clean_text(frozen.get("definition"))
    frozen["rationale"] = _clean_text(frozen.get("rationale"))
    frozen["required_decision_components"] = _normalize_decision_components(
        frozen.get("required_decision_components")
    )
    canonical_protocol_id = _clean_text(frozen.get("canonical_protocol_artifact_id"))
    canonical_payload = frozen.get("canonical_protocol_payload")
    protocol_binding = _clean_text(frozen.get("protocol_binding")).lower()
    if canonical_protocol_id and canonical_payload is not None:
        if protocol_binding not in {"exact", "primitives"}:
            protocol_binding = "exact" if frozen.get("exact_protocol_reuse") else "primitives"
        payload_text = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":"))
        fingerprint = _clean_text(frozen.get("canonical_protocol_fingerprint")) or (
            hashlib.sha256(payload_text.encode("utf-8")).hexdigest()
        )
        if not _clean_text(frozen.get("compiler_definition")):
            frozen["compiler_definition"] = frozen["definition"]
        compiler_text = _clean_text(frozen.get("compiler_definition"))
        if protocol_binding == "exact":
            frozen["definition"] = (
                f"Apply accepted protocol artifact `{canonical_protocol_id}` exactly. "
                "Canonical protocol payload: " + payload_text
            )
            frozen["applicability_required"] = False
        else:
            frozen["definition"] = (
                compiler_text
                + f" Shared primitives: reuse accepted protocol artifact `{canonical_protocol_id}` "
                f"(payload fingerprint {fingerprint}) exactly for every primitive it defines; "
                "the steps above add only the inference-specific rule and must not reinterpret "
                "or replace that protocol."
            )
        frozen["protocol_binding"] = protocol_binding
    else:
        frozen["protocol_binding"] = ""
    if source_status and source_status != "frozen":
        frozen.setdefault("source_status", source_status)
    frozen["status"] = "frozen"
    frozen["definition_hash"] = _definition_fingerprint(frozen)
    frozen["frozen_at"] = _clean_text(frozen.get("frozen_at")) or frozen_at or _now_iso()
    issues = _definition_preflight_issues(frozen)
    frozen["preflight"] = {
        "status": (
            "accepted_protocol_reuse"
            if protocol_binding == "exact" and not issues
            else "passed"
            if not issues
            else "assumptions_recorded"
        ),
        "issues": issues,
    }
    for field in (
        "previous_definition_hash",
        "revised_at",
        "revision_count",
        "revision_round",
        "validation_exhausted",
        "validation_verdict",
        "validators",
    ):
        frozen.pop(field, None)
    return frozen


def _freeze_definition_batch(
    existing: list[dict[str, Any]], incoming: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Freeze new protocols while preserving every already-frozen term."""

    frozen_at = _now_iso()
    merged: list[dict[str, Any]] = []
    positions: dict[str, int] = {}
    warnings: list[dict[str, Any]] = []
    for raw in existing:
        if not isinstance(raw, dict) or not _clean_text(raw.get("term")):
            continue
        item = _freeze_definition(raw, frozen_at=frozen_at)
        key = item["term"].casefold()
        if key not in positions:
            positions[key] = len(merged)
            merged.append(item)
    for raw in incoming:
        if not isinstance(raw, dict) or not _clean_text(raw.get("term")):
            warnings.append(
                {
                    "type": "invalid_definition_omitted",
                    "term": _clean_text(raw.get("term")) if isinstance(raw, dict) else "",
                    "recorded_at": frozen_at,
                }
            )
            continue
        item = _freeze_definition(raw, frozen_at=frozen_at)
        key = item["term"].casefold()
        if key in positions:
            current = merged[positions[key]]
            if item["definition_hash"] != current["definition_hash"]:
                warnings.append(
                    {
                        "type": "frozen_definition_redefinition_ignored",
                        "term": current["term"],
                        "kept_definition_hash": current["definition_hash"],
                        "ignored_definition_hash": item["definition_hash"],
                        "recorded_at": frozen_at,
                    }
                )
            continue
        positions[key] = len(merged)
        merged.append(item)
    return merged, warnings


def _applicability_artifact_manifest(
    definition: dict[str, Any],
    analysis_data: dict[str, Any],
    frozen_hash: str,
) -> list[dict[str, Any]]:
    """Describe the tables a passed preflight registered so planners can reuse them."""

    from core.derived_artifact_registry import get_derived_artifact

    preflight = definition.get("applicability_preflight")
    result = preflight.get("result") if isinstance(preflight, dict) else None
    result = result if isinstance(result, dict) else {}
    manifest: list[dict[str, Any]] = []
    for artifact_id in result.get("artifact_ids") or []:
        record = get_derived_artifact(analysis_data, _clean_text(artifact_id))
        if not isinstance(record, dict) or not _clean_text(record.get("id")):
            continue
        if artifact_record_reuse_issues(record, definition_hash=frozen_hash):
            continue
        parameters = record.get("parameters") if isinstance(record.get("parameters"), dict) else {}
        extra = record.get("extra") if isinstance(record.get("extra"), dict) else {}
        hashes = {
            _clean_text(record.get("definition_hash")),
            _clean_text(parameters.get("definition_hash")),
            _clean_text(extra.get("definition_hash")),
        } - {""}
        manifest.append(
            {
                "artifact_id": _clean_text(record.get("id")),
                "artifact_type": _clean_text(record.get("artifact_type")),
                "columns": [str(value) for value in record.get("columns") or []],
                "scope": record.get("scope") if isinstance(record.get("scope"), dict) else {},
                "definition_hash": sorted(hashes)[0] if hashes else "",
                "hash_matches_frozen": bool(frozen_hash) and frozen_hash in hashes,
            }
        )
    return manifest


def _reusable_input_table_id(
    analysis_data: dict[str, Any],
    artifact_ids: list[Any],
    frozen_hash: str,
) -> str:
    """Return the preflight-registered feature table dependent tasks can bind."""

    from core.derived_artifact_registry import get_derived_artifact

    for artifact_id in artifact_ids:
        record = get_derived_artifact(analysis_data, _clean_text(artifact_id))
        if not isinstance(record, dict):
            continue
        if not _clean_text(record.get("artifact_type")).endswith("_feature_table"):
            continue
        if artifact_record_reuse_issues(record, definition_hash=frozen_hash):
            continue
        return _clean_text(record.get("id"))
    return ""


def _definition_protocol_manifest(
    definitions: list[dict[str, Any]],
    *,
    analysis_data: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    used_bytes = 2
    for item in definitions:
        if not isinstance(item, dict) or not _clean_text(item.get("term")):
            continue
        entry = {
            "term": item.get("term"),
            "definition": item.get("definition"),
            "status": ("superseded" if _clean_text(item.get("superseded_by")) else "frozen"),
            "superseded_by": _clean_text(item.get("superseded_by")),
            "definition_hash": item.get("definition_hash") or _definition_fingerprint(item),
            "rationale": item.get("rationale"),
            "preflight": item.get("preflight") or {"status": "passed", "issues": []},
            "protocol_binding": _clean_text(item.get("protocol_binding")),
            "canonical_protocol_artifact_id": _clean_text(item.get("canonical_protocol_artifact_id")),
            "applicability_preflight_status": _clean_text(
                (item.get("applicability_preflight") or {}).get("status")
            ),
            "required_decision_components": _normalize_decision_components(
                item.get("required_decision_components")
            ),
        }
        if analysis_data is not None:
            entry["applicability_artifacts"] = _applicability_artifact_manifest(
                item, analysis_data, _clean_text(entry["definition_hash"])
            )
        entry_bytes = len(json.dumps(entry, default=str).encode("utf-8")) + 1
        if len(manifest) >= DISCOVERY_DEFINITION_MANIFEST_MAX_ITEMS:
            break
        if used_bytes + entry_bytes > DISCOVERY_DEFINITION_MANIFEST_MAX_BYTES:
            break
        manifest.append(entry)
        used_bytes += entry_bytes
    return manifest


def _decision_component_status(
    state: dict[str, Any],
    hypothesis_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Resolve frozen closure components against the durable task ledger."""

    wanted = {_clean_text(value).casefold() for value in hypothesis_ids or set() if _clean_text(value)}
    tasks = [item for item in state.get("analysis_tasks") or [] if isinstance(item, dict)]
    records: list[dict[str, Any]] = []
    for definition in state.get("definitions") or []:
        if not isinstance(definition, dict) or _clean_text(definition.get("superseded_by")):
            continue
        term = _clean_text(definition.get("term"))
        component_scopes = _component_hypothesis_scopes(definition)
        linked_hypotheses = [
            _clean_text(value) for value in definition.get("hypothesis_ids") or [] if _clean_text(value)
        ]
        for hypothesis_id in linked_hypotheses:
            if wanted and hypothesis_id.casefold() not in wanted:
                continue
            for component in _normalize_decision_components(definition.get("required_decision_components")):
                if not component["required_for_closure"]:
                    continue
                scope = component_scopes.get(component["id"].casefold())
                if scope is not None and hypothesis_id.casefold() not in scope:
                    continue
                matching = [
                    task
                    for task in tasks
                    if hypothesis_id.casefold()
                    in {_clean_text(value).casefold() for value in task.get("hypothesis_ids") or []}
                    and term.casefold()
                    in {_clean_text(value).casefold() for value in task.get("definition_terms") or []}
                    and component["id"].casefold()
                    in {_clean_text(value).casefold() for value in task.get("decision_component_ids") or []}
                ]
                completed = []
                for task in matching:
                    result = task.get("result") or {}
                    disposition = _extract_evidence_disposition(result, task)
                    disposition_ok = (
                        disposition in {"eligible", "technical_only"}
                        if component["component_type"] == "construct_validation"
                        else disposition == "eligible"
                    )
                    if (
                        _clean_text(task.get("status")).lower() == "complete"
                        and _analysis_result_status(result) == "complete"
                        and disposition_ok
                        and _effective_result_qa_impact(task, result)
                        not in {"science_critical", "tool_failure"}
                    ):
                        completed.append(task)
                records.append(
                    {
                        "hypothesis_id": hypothesis_id,
                        "definition_term": term,
                        "component_id": component["id"],
                        "component_type": component["component_type"],
                        "description": component["description"],
                        "status": ("complete" if completed else "incomplete" if matching else "unplanned"),
                        "task_ids": [_clean_text(task.get("id")) for task in matching],
                    }
                )
    return records


def _missing_required_decision_components(state: dict[str, Any], hypothesis_id: str) -> list[dict[str, Any]]:
    return [
        item
        for item in _decision_component_status(state, {_clean_text(hypothesis_id)})
        if item["status"] != "complete"
    ]


def _migrate_legacy_definition_workflow(state: dict[str, Any], analysis_data: dict[str, Any]) -> None:
    """Retire legacy validator gates while preserving their completed audit trail."""

    state["definitions"], warnings = _freeze_definition_batch([], _list_of_dicts(state.get("definitions")))
    state["definition_compile_warnings"] = [
        *_list_of_dicts(state.get("definition_compile_warnings")),
        *warnings,
    ]
    tasks = [item for item in state.get("analysis_tasks") or [] if isinstance(item, dict)]
    legacy_validator_ids = {
        _clean_text(task.get("id")).casefold()
        for task in tasks
        if task.get("validates_definition_terms") and _clean_text(task.get("id"))
    }
    for task in tasks:
        task["depends_on"] = [
            value
            for value in task.get("depends_on") or []
            if _clean_text(value).casefold() not in legacy_validator_ids
        ]
        was_validator = bool(task.pop("validates_definition_terms", None))
        task.pop("validation_definition_hashes", None)
        if was_validator and _clean_text(task.get("status")).casefold() in {
            "",
            "pending",
            "running",
            "partial",
            "failed",
            "timed_out",
        }:
            task["status"] = "deferred"
            task["completed_at"] = _now_iso()
            task["deferred_reason"] = "legacy_definition_validation_removed"
            task["deferred_detail"] = (
                "Automatic operational-definition validation was retired; the run-local "
                "protocol is frozen and the scientific task may proceed."
            )
            task["result"] = {
                "status": "deferred",
                "summary": task["deferred_detail"],
                "artifact_ids": [],
                "published_result_ids": [],
                "scientific_outcome": "workflow_retired",
            }
    state["analysis_tasks"] = tasks
    state.pop("definition_validations", None)
    state.pop("definition_validation_history", None)
    clear_pending_action(analysis_data, "discovery_operational_definition_review")
