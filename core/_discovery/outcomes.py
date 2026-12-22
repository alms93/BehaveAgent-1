"""Interpret worker results and reconcile completion against artifact contracts."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from typing import Any

from core._discovery.config import (
    DISCOVERY_APPLICABILITY_STATUS_MARKER,
    DISCOVERY_DISPOSITION_PROSE_MARKERS,
    DISCOVERY_EVIDENCE_DISPOSITION_MARKER,
    DISCOVERY_EVIDENCE_NOTE_MAX_CHARS,
    DISCOVERY_MECHANICAL_FAILURE_MARKERS,
    DISCOVERY_QA_IMPACT_MARKER,
    DISCOVERY_QA_SCOPE_MARKER,
    DISCOVERY_STRUCTURED_BLOCK_TOKENS,
)
from core._discovery.tasks import (
    _bind_task_artifact_contract_definition_hashes,
    _task_decision_role,
    _task_workstream,
)
from core._discovery.values import _clean_text
from core.discovery_contracts import (
    artifact_contract_mismatch_reasons,
    normalize_artifact_contract,
    resolve_artifact_contract,
)
from core.discovery_result import (
    BLOCKER_KINDS,
    RUNTIME_TRANSPORT_FAILURE_KIND,
    is_runtime_transport_failure,
    parse_primary_result,
    worker_result_fields,
)

logger = logging.getLogger(__name__)


def _extract_scientific_outcome(result: dict[str, Any]) -> str:
    explicit = _clean_text(result.get("scientific_outcome")).lower()
    if explicit:
        return explicit[:80]
    return worker_result_fields(result.get("summary")).get("scientific_outcome", "")[:80]


def _extract_result_marker(
    result: dict[str, Any], field: str, marker: str, allowed: set[str], default: str
) -> str:
    explicit = _clean_text(result.get(field)).lower()
    if explicit in allowed:
        return explicit
    parsed = worker_result_fields(result.get("summary")).get(field, "")
    return parsed if parsed in allowed else default


def _extract_evidence_disposition(result: dict[str, Any], task: dict[str, Any] | None = None) -> str:
    parsed = _extract_result_marker(
        result,
        "evidence_disposition",
        DISCOVERY_EVIDENCE_DISPOSITION_MARKER,
        {"eligible", "technical_only", "protocol_blocked"},
        "",
    )
    if parsed:
        return parsed
    outcome = _extract_scientific_outcome(result)
    if outcome and any(token in outcome for token in DISCOVERY_STRUCTURED_BLOCK_TOKENS):
        return "protocol_blocked"
    return "eligible" if task is None or _task_decision_role(task) == "decisive" else "technical_only"


def _evidence_disposition_note(result: dict[str, Any]) -> str:
    """Flag prose that hints at a block when no structured marker settled it."""
    explicit = _extract_result_marker(
        result,
        "evidence_disposition",
        DISCOVERY_EVIDENCE_DISPOSITION_MARKER,
        {"eligible", "technical_only", "protocol_blocked"},
        "",
    )
    if explicit:
        return ""
    lowered = _clean_text(result.get("summary")).lower()
    hits = [marker for marker in DISCOVERY_DISPOSITION_PROSE_MARKERS if marker in lowered]
    if not hits:
        return ""
    return (
        "No evidence_disposition was reported and the summary mentions "
        + ", ".join(hits)
        + "; judge whether this result is protocol-blocked before treating it as evidence."
    )


def _extract_applicability_status(result: dict[str, Any]) -> str:
    parsed = _extract_result_marker(
        result,
        "applicability_status",
        DISCOVERY_APPLICABILITY_STATUS_MARKER,
        {"passed", "failed", "not_applicable"},
        "",
    )
    if parsed:
        return parsed
    return "failed" if _extract_evidence_disposition(result) == "protocol_blocked" else "not_applicable"


def _extract_qa_impact(result: dict[str, Any]) -> str:
    return _extract_result_marker(
        result,
        "qa_impact",
        DISCOVERY_QA_IMPACT_MARKER,
        {"pass", "cosmetic", "science_critical", "tool_failure", "unknown"},
        "unknown",
    )


def _extract_qa_scope(result: dict[str, Any]) -> str:
    return _extract_result_marker(
        result,
        "qa_scope",
        DISCOVERY_QA_SCOPE_MARKER,
        {"none", "measurement", "inference", "presentation", "multiple", "unknown"},
        "unknown",
    )


def _extract_blocker_kind(result: dict[str, Any]) -> str:
    return _extract_result_marker(result, "blocker_kind", "BLOCKER_KIND", BLOCKER_KINDS, "none")


def _effective_result_qa_impact(task: dict[str, Any] | None, result: dict[str, Any]) -> str:
    """Keep presentation defects from invalidating independent numerical evidence."""

    impact = _extract_qa_impact(result)
    if impact not in {"science_critical", "tool_failure"} or _extract_qa_scope(result) != "presentation":
        return impact
    task = task if isinstance(task, dict) else {}
    task_type = _clean_text(task.get("task_type")).lower()
    if _task_workstream(task, task_type=task_type) == "construct_validation" or task_type == "qa":
        return impact
    return "cosmetic"


def _reconcile_result_qa(task: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(result)
    reported = _extract_qa_impact(normalized)
    normalized["reported_qa_impact"] = reported
    normalized["qa_scope"] = _extract_qa_scope(normalized)
    normalized["qa_impact"] = _effective_result_qa_impact(task, normalized)
    if reported != normalized["qa_impact"]:
        normalized["qa_reconciliation"] = (
            "Presentation-only QA did not invalidate the independently materialized numerical result."
        )
    return normalized


def _deterministic_contract_failure(result: dict[str, Any]) -> bool:
    if _extract_blocker_kind(result) == "input":
        return True
    searchable = " ".join(
        (
            _extract_scientific_outcome(result),
            _clean_text(result.get("error")),
            _clean_text(result.get("summary")),
        )
    ).casefold()
    return any(
        marker in searchable
        for marker in (
            "exact_artifact_id_collision",
            "exact-id collision",
            "exact id collision",
            "immutable exact-id",
            "internally unsatisfiable",
            "artifact ownership conflict",
            "artifact_id_conflict",
            "exact_id_conflict",
        )
    )


def _decision_result_route(result: dict[str, Any], task: dict[str, Any] | None = None) -> str:
    """Classify a decisive result without confusing QA with protocol validity."""

    if _deterministic_contract_failure(result):
        return "contract_repair"
    if _extract_blocker_kind(result) == "resource":
        return "mechanical_retry"
    if (
        _analysis_result_status(result) == "complete"
        and _extract_evidence_disposition(result) == "protocol_blocked"
        and _extract_blocker_kind(result) in {"measurement", "estimability"}
    ):
        return "protocol_blocked"
    if _analysis_result_status(result) != "complete" or _effective_result_qa_impact(task, result) in {
        "science_critical",
        "tool_failure",
    }:
        return "mechanical_retry"
    disposition = _extract_evidence_disposition(result)
    applicability = _extract_applicability_status(result)
    if disposition == "eligible" and applicability != "failed":
        return "evidence_eligible"
    if disposition == "protocol_blocked" or applicability == "failed":
        return "protocol_blocked"
    if disposition == "technical_only":
        # A successful applicability check answers a technical question. It
        # must unlock dependencies without becoming biological evidence or
        # being rerun merely because it cannot update a hypothesis.
        return "technical_complete"
    return "mechanical_retry"


def _mechanical_failure_summary(result: Any) -> str:
    if not isinstance(result, dict):
        return ""
    error = _clean_text(result.get("error"))
    if error:
        return error[:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS]
    summary = _clean_text(result.get("summary"))
    status = _clean_text(result.get("status")).lower()
    if status in {"error", "failed"}:
        return (summary or f"analysis status {status}")[:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS]
    lowered = summary.lower()
    if any(marker in lowered for marker in DISCOVERY_MECHANICAL_FAILURE_MARKERS):
        return summary[:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS]
    return ""


def _retry_result_context(result: dict[str, Any]) -> str:
    """Keep repair instructions independent of scientific narrative length."""
    packet = {
        "summary": _clean_text(result.get("summary"))[:500],
        **{
            key: result.get(key)
            for key in (
                "error",
                "completion_contract_issues",
                "unresolved_output_contracts",
                "artifact_ids",
                "published_result_ids",
                "failure_fingerprint",
            )
        },
    }
    return (
        json.dumps(packet, default=str) + "\nResolve the listed contracts using saved outputs and methods. "
        "Do not rerun completed computations or relabel provenance merely to match an expected hash."
    )


def _failure_fingerprint(result: Any) -> str:
    """Return a stable identity for retry routing, not for scientific results."""

    if not isinstance(result, dict):
        return ""
    if result.get("unresolved_output_contracts") or result.get("completion_contract_issues"):
        identity = {
            "contracts": sorted(
                [
                    normalize_artifact_contract(c)
                    for c in result.get("unresolved_output_contracts") or []
                    if isinstance(c, dict)
                ],
                key=lambda c: json.dumps(c, sort_keys=True, default=str),
            ),
            "issues": sorted(str(v) for v in result.get("completion_contract_issues") or [])
            if not result.get("unresolved_output_contracts")
            else [],
        }
        return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:16]
    if _deterministic_contract_failure(result):
        category = "deterministic_artifact_contract"
    elif is_runtime_transport_failure(result):
        category = "runtime_transport"
    elif _extract_qa_impact(result) in {"science_critical", "tool_failure"}:
        category = "qa:" + _extract_qa_impact(result)
    else:
        failure = _mechanical_failure_summary(result)
        if not failure and _analysis_result_status(result) not in {
            "partial",
            "failed",
            "timed_out",
        }:
            return ""
        category = "mechanical:" + (_extract_scientific_outcome(result) or _analysis_result_status(result))
    normalized = re.sub(
        r"(?:0x)?[0-9a-f]{8,}|\b\d+(?:\.\d+)?\b",
        "#",
        " ".join(
            (
                category,
                _clean_text(result.get("error")),
                _clean_text(result.get("summary"))[:600],
            )
        ).casefold(),
    )
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _analysis_result_status(result: Any) -> str:
    if not isinstance(result, dict):
        return "failed"
    explicit = _clean_text(result.get("status")).lower()
    aliases = {
        "success": "complete",
        "ok": "complete",
        "completed": "complete",
        "complete": "complete",
        "deferred": "deferred",
        "partial": "partial",
        "incomplete": "partial",
        "timeout": "timed_out",
        "timed_out": "timed_out",
        "failed": "failed",
        "error": "failed",
        "blocked": "partial",
    }
    if explicit in aliases and aliases[explicit] != "complete":
        return aliases[explicit]
    if result.get("error"):
        return "failed"
    if _mechanical_failure_summary(result):
        return "failed"
    if explicit in aliases:
        return aliases[explicit]
    summary = str(result.get("summary") or "").strip().lower()
    if summary.startswith(("partial", "## partial", "incomplete", "## incomplete")):
        return "partial"
    if "[analysis stopped at tool-call budget" in summary:
        return "partial"
    if summary.startswith(("timed out", "analysis timed out")):
        return "timed_out"
    return "complete"


def _apply_task_completion_contract(
    task: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    """Downgrade nominal success when a task produced no durable result.

    Arbitrary natural-language success criteria require scientific review, but
    the orchestrator can and should enforce the universal task contract: every
    completed discovery analysis leaves a registered table, result, or figure.
    """
    normalized = dict(result)
    normalized["scientific_outcome"] = _extract_scientific_outcome(normalized)
    normalized["evidence_disposition"] = _extract_evidence_disposition(normalized, task)
    normalized["applicability_status"] = _extract_applicability_status(normalized)
    normalized["blocker_kind"] = _extract_blocker_kind(normalized)
    normalized["qa_impact"] = _extract_qa_impact(normalized)
    if _analysis_result_status(normalized) != "complete":
        return normalized
    durable = [
        value
        for field in ("artifact_ids", "published_result_ids", "artifacts")
        for value in normalized.get(field) or []
        if str(value).strip()
    ]
    if durable:
        return normalized
    issue = "No durable artifact or published result was produced."
    normalized["status"] = "partial"
    normalized["completion_contract_issues"] = [issue]
    summary = str(normalized.get("summary") or "").strip()
    normalized["summary"] = (summary + "\n\nCompletion limitation: " + issue).strip()
    logger.warning("Task %s is partial: %s", task.get("id"), issue)
    return normalized


def _apply_materialization_completion_contract(
    task: dict[str, Any],
    result: dict[str, Any],
    analysis_data: dict[str, Any],
) -> dict[str, Any]:
    """Require a task to publish every artifact its output contracts promised.

    A worker's prose status cannot unlock a dependent analysis. The runtime
    resolves declared outputs against the durable registry and records their
    exact physical ids before treating preparation as complete.
    """

    normalized = dict(result)
    if _analysis_result_status(normalized) != "complete":
        return normalized
    if (
        _extract_evidence_disposition(normalized) == "protocol_blocked"
        and _extract_blocker_kind(normalized) in {"measurement", "estimability"}
        and (normalized.get("artifact_ids") or normalized.get("published_result_ids"))
    ):
        # An audited inability to estimate is a durable scientific disposition;
        # requiring impossible numerical outputs would force endless retries.
        normalized["terminal_disposition"] = True
        return normalized
    outputs = [
        normalize_artifact_contract(value)
        for value in task.get("output_contracts") or []
        if isinstance(value, dict)
    ]
    if not outputs:
        return normalized
    resolved_ids: list[str] = []
    unresolved: list[dict[str, Any]] = []
    for contract in outputs:
        record = resolve_artifact_contract(analysis_data, contract)
        if isinstance(record, dict) and _clean_text(record.get("id")):
            resolved_ids.append(_clean_text(record.get("id")))
        else:
            unresolved.append(contract)
    if not unresolved:
        normalized["artifact_ids"] = list(
            dict.fromkeys(
                [
                    *[
                        _clean_text(value)
                        for value in normalized.get("artifact_ids") or []
                        if _clean_text(value)
                    ],
                    *resolved_ids,
                ]
            )
        )
        return normalized
    details: list[str] = []
    for contract in unresolved:
        label = (
            _clean_text(contract.get("artifact_id")) or _clean_text(contract.get("artifact_type")) or "output"
        )
        details.append(label + ": " + "; ".join(artifact_contract_mismatch_reasons(analysis_data, contract)))
    issue = (
        f"{len(unresolved)} declared output contract(s) were "
        "not satisfied by the durable artifact registry: " + " | ".join(details)
    )
    normalized["status"] = "partial"
    normalized["completion_contract_issues"] = list(
        dict.fromkeys(
            [
                *[
                    _clean_text(value)
                    for value in normalized.get("completion_contract_issues") or []
                    if _clean_text(value)
                ],
                issue,
            ]
        )
    )
    normalized["unresolved_output_contracts"] = unresolved
    summary = _clean_text(normalized.get("summary"))
    normalized["summary"] = (summary + "\n\nCompletion limitation: " + issue).strip()
    logger.warning("Task %s is partial: %s", task.get("id"), issue)
    return normalized


def _recover_contract_completed_tasks_on_resume(
    state: dict[str, Any], analysis_data: dict[str, Any], *, phase: str = "resume"
) -> list[dict[str, Any]]:
    """Recover tasks downgraded only because durable contracts were unresolved.

    This does not reinterpret scientific evidence.  It verifies every frozen
    output contract against the current immutable registry and only restores a
    complete execution when QA has no scientific or tool-level failure.
    """

    recovered: list[dict[str, Any]] = []
    for task in state.get("analysis_tasks") or []:
        if not isinstance(task, dict):
            continue
        _bind_task_artifact_contract_definition_hashes(task)
        result = task.get("result")
        is_materialization = _clean_text(task.get("task_type")).lower() == "data_preparation"
        completed_technical_retry = (
            (
                result.get("routing") == "mechanical_retry"
                and _decision_result_route(result, task) == "technical_complete"
            )
            if isinstance(result, dict)
            else False
        )
        if (
            _clean_text(task.get("status")).lower() != "partial"
            or not isinstance(result, dict)
            or result.get("error")
            or _effective_result_qa_impact(task, result) in {"science_critical", "tool_failure"}
            or (
                not is_materialization
                and (
                    (not result.get("completion_contract_issues") and not completed_technical_retry)
                    or _effective_result_qa_impact(task, result) in {"science_critical", "tool_failure"}
                )
            )
        ):
            continue
        outputs = [
            normalize_artifact_contract(value)
            for value in task.get("output_contracts") or []
            if isinstance(value, dict)
        ]
        if not outputs:
            continue
        records = [resolve_artifact_contract(analysis_data, value) for value in outputs]
        if any(not isinstance(record, dict) for record in records):
            continue
        resolved_ids = [
            _clean_text(record.get("id"))
            for record in records
            if isinstance(record, dict) and _clean_text(record.get("id"))
        ]
        task["status"] = "complete"
        result["status"] = "complete"
        result["artifact_ids"] = list(
            dict.fromkeys(
                [
                    *[_clean_text(value) for value in result.get("artifact_ids") or [] if _clean_text(value)],
                    *resolved_ids,
                ]
            )
        )
        result["completion_contract_issues"] = []
        result.pop("unresolved_output_contracts", None)
        result["contract_recovered_on_resume" if phase == "resume" else "contract_reconciled"] = True
        result.pop("failure_fingerprint", None)
        task.pop("failure_fingerprint", None)
        task["failure_repeat_count"] = 0
        if completed_technical_retry:
            result["routing"] = "technical_complete"
            result["retryable"] = False
            task["retryable"] = False
            task.pop("mechanical_retry_reason", None)
        summary = str(result.get("summary") or "")
        summary = summary.split("\n\nCompletion limitation:", 1)[0].strip()
        result["summary"] = (
            summary + f"\n\n{phase.capitalize()} reconciliation: every frozen output contract is now "
            "satisfied by the immutable artifact registry."
        ).strip()
        task["result"] = result
        recovered.append(
            {
                "task_id": _clean_text(task.get("id")),
                "artifact_ids": resolved_ids,
            }
        )
    return recovered


def _compact_analysis_result(result: dict[str, Any], *, summary_chars: int = 2000) -> dict[str, Any]:
    compact = {
        "status": _analysis_result_status(result),
        "summary": str(result.get("summary") or "")[: max(0, int(summary_chars))],
        "artifact_ids": [str(value) for value in result.get("artifact_ids") or [] if str(value)],
        "published_result_ids": [
            str(value) for value in result.get("published_result_ids") or [] if str(value)
        ],
        "artifacts": [str(value) for value in result.get("artifacts") or [] if str(value)],
        "error": str(result.get("error") or "")[:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS],
        "completion_contract_issues": [
            _clean_text(value)
            for value in result.get("completion_contract_issues") or []
            if _clean_text(value)
        ],
        "elapsed_s": result.get("elapsed_s"),
        "scientific_outcome": _extract_scientific_outcome(result),
        "evidence_disposition": _extract_evidence_disposition(result),
        "applicability_status": _extract_applicability_status(result),
        "qa_impact": _extract_qa_impact(result),
        "reported_qa_impact": _clean_text(result.get("reported_qa_impact")),
        "qa_scope": _extract_qa_scope(result),
        "blocker_kind": _extract_blocker_kind(result),
    }
    primary = parse_primary_result(
        result.get("primary_result")
        if isinstance(result.get("primary_result"), dict)
        else result.get("summary")
    )
    if primary:
        compact["primary_result"] = primary
    for field in (
        "unresolved_output_contracts",
        "routing",
        "terminal_disposition",
        "repair_kind",
        "output_repair",
    ):
        if result.get(field):
            compact[field] = copy.deepcopy(result[field])
    if _clean_text(result.get("qa_reconciliation")):
        compact["qa_reconciliation"] = _clean_text(result.get("qa_reconciliation"))
    if _clean_text(result.get("failure_fingerprint")):
        compact["failure_fingerprint"] = _clean_text(result.get("failure_fingerprint"))
    if result.get("retryable") is not None:
        compact["retryable"] = bool(result.get("retryable"))
    if is_runtime_transport_failure(result):
        compact.update(
            {
                "failure_kind": RUNTIME_TRANSPORT_FAILURE_KIND,
                "retryable": result.get("retryable") is not False,
                "durable_work": bool(
                    result.get("durable_work")
                    or result.get("artifact_ids")
                    or result.get("published_result_ids")
                ),
            }
        )
    return compact
