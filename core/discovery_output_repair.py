"""Check a discovery task's declared outputs before its worker finishes.

A worker that finished its analysis but registered an output under another
name, or without the declared columns, scope, parameters or definition hash,
used to come back partial; the scheduler then spent a full analysis slot on a
retry that only repaired the registry entry. The worker now checks its
declared output contracts itself and, when one is unmet, gets one short turn
to register the existing files correctly. Results are never recomputed in that
turn, and the parent still verifies every contract against the registry.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from core.derived_artifact_registry import get_derived_artifact
from core.discovery_contracts import (
    artifact_contract_mismatch_reasons,
    normalize_artifact_contract,
    resolve_artifact_contract,
)
from core.discovery_result import worker_result_fields

OUTPUT_REPAIR_MAX_TOOL_CALLS = 12
OUTPUT_REPAIR_RECURSION_LIMIT = 30
_COLUMN_PREVIEW = 60
_RECORD_PREVIEW = 12
_TERMINAL_BLOCKERS = {"measurement", "estimability"}


def declared_output_contracts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)):
        return []
    return [normalize_artifact_contract(item) for item in value if isinstance(item, dict)]


def unmet_output_contracts(analysis_data: dict[str, Any], contracts: Any) -> list[dict[str, Any]]:
    return [
        contract
        for contract in declared_output_contracts(contracts)
        if resolve_artifact_contract(analysis_data, contract) is None
    ]


def output_repair_needed(analysis_data: dict[str, Any], contracts: Any, summary: str) -> list[dict[str, Any]]:
    """Return the declared contracts that a finished worker turn left unmet.

    An audited measurement or estimability blockage is a complete scientific
    disposition without the promised numbers, so it is never sent to repair.
    """

    fields = worker_result_fields(summary)
    if (
        fields.get("evidence_disposition") == "protocol_blocked"
        and fields.get("blocker_kind") in _TERMINAL_BLOCKERS
    ):
        return []
    return unmet_output_contracts(analysis_data, contracts)


def _contract_label(contract: dict[str, Any]) -> str:
    return (
        contract.get("resolved_artifact_id")
        or contract.get("artifact_id")
        or contract.get("artifact_type")
        or "output"
    )


def _record_hash(record: dict[str, Any]) -> str:
    parameters = record.get("parameters") if isinstance(record.get("parameters"), dict) else {}
    extra = record.get("extra") if isinstance(record.get("extra"), dict) else {}
    return str(
        record.get("definition_hash")
        or parameters.get("definition_hash")
        or extra.get("definition_hash")
        or ""
    )


def _record_line(record: dict[str, Any]) -> str:
    columns = [str(value) for value in record.get("columns") or []]
    shown = columns[:_COLUMN_PREVIEW]
    more = f" (+{len(columns) - len(shown)} more)" if len(columns) > len(shown) else ""
    return (
        f"- {record.get('id')}: artifact_type={record.get('artifact_type')!r}, "
        f"status={record.get('status')!r}, qa_status={record.get('qa_status')!r}, "
        f"paths={json.dumps(record.get('paths') or {}, default=str)}, "
        f"columns={json.dumps(shown)}{more}, "
        f"scope={json.dumps(record.get('scope') or {}, default=str)}, "
        f"parameters={json.dumps(record.get('parameters') or {}, default=str)}, "
        f"definition_hash={_record_hash(record)!r}"
    )


def output_repair_message(
    analysis_data: dict[str, Any],
    unmet: list[dict[str, Any]],
    *,
    artifact_ids: list[str],
    task_id: str,
) -> str:
    """One self-contained registration request; the worker needs no earlier context."""

    contract_lines: list[str] = []
    for index, contract in enumerate(unmet, start=1):
        exact_id = contract.get("resolved_artifact_id") or (
            contract.get("artifact_id") if contract.get("strict_artifact_id") else ""
        )
        id_rule = (
            f"must be registered under exactly this id: {exact_id!r}"
            if exact_id
            else f"register it as {contract.get('artifact_id')!r}"
            if contract.get("artifact_id")
            else "choose an id namespaced with the task id"
        )
        contract_lines.append(
            f"{index}. {_contract_label(contract)}: {id_rule}; "
            f"artifact_type={contract.get('artifact_type')!r}; "
            f"required_columns={json.dumps(contract.get('required_columns') or [])}; "
            f"scope={json.dumps(contract.get('scope') or {}, default=str)}; "
            f"parameters={json.dumps(contract.get('parameters') or {}, default=str)}; "
            f"definition_hash={contract.get('definition_hash')!r}; "
            f"requires QA PASS={bool(contract.get('require_qa'))}.\n"
            "   Why it is unmet now: "
            + "; ".join(artifact_contract_mismatch_reasons(analysis_data, contract))
        )
    records = []
    for artifact_id in artifact_ids[:_RECORD_PREVIEW]:
        record = get_derived_artifact(analysis_data, artifact_id)
        if isinstance(record, dict) and str(record.get("id") or "").casefold() == str(artifact_id).casefold():
            records.append(_record_line(record))
    registered = "\n".join(records) or "- none"
    return (
        f"Output registration check for discovery task {task_id}. The analysis is finished, but "
        f"{len(unmet)} declared output contract(s) are not satisfied by the artifact registry, so "
        "dependent analyses cannot use the results yet.\n\n"
        "Do not recompute, rerun or change any result, table or figure. Only make the registry describe "
        "the files that already exist: call register_derived_artifact(artifact_id, artifact_type=..., "
        "paths={...}, columns=[...], scope={...}, parameters={...}, definition_hash=..., qa_status=...) "
        "in python_repl_tool for each contract below. Set qa_status only to what the completed QA showed. "
        "If a required file or column does not exist, do not create or rename data to satisfy the "
        "contract; state which part is missing.\n\n"
        "Contracts to satisfy:\n"
        + "\n".join(contract_lines)
        + "\n\nArtifacts this task registered:\n"
        + registered
        + "\n\nFinish with one short sentence naming what you registered."
    )


def repair_declared_outputs(
    analysis_data: dict[str, Any],
    contracts: Any,
    *,
    summary: str,
    artifact_ids: list[str],
    task_id: str,
    run_turn: Callable[[str], None],
) -> dict[str, Any]:
    """Run at most one registration turn and report what it achieved.

    ``run_turn`` executes one bounded agent turn for the given message and must
    not raise for ordinary failures; a finished analysis is never discarded
    because its registration turn failed. Returns an empty dict when nothing
    needed repair.
    """

    try:
        unmet = output_repair_needed(analysis_data, contracts, summary)
        if not unmet:
            return {}
        message = output_repair_message(
            analysis_data, unmet, artifact_ids=list(artifact_ids), task_id=task_id
        )
    except Exception as exc:  # noqa: BLE001 - the parent still checks every contract
        return {"attempted": False, "error": f"output check failed: {exc}"[:300]}
    record: dict[str, Any] = {
        "attempted": True,
        "unmet_before": [_contract_label(contract) for contract in unmet],
    }
    try:
        run_turn(message)
    except Exception as exc:  # noqa: BLE001 - the analysis result must survive
        record["error"] = str(exc)[:300]
    try:
        still = unmet_output_contracts(analysis_data, contracts)
    except Exception as exc:  # noqa: BLE001
        record["error"] = (record.get("error", "") + f"; recheck failed: {exc}").strip("; ")[:300]
        return record
    record["unmet_after"] = [_contract_label(contract) for contract in still]
    record["repaired"] = not still
    return record
