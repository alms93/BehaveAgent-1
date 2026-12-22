"""The structured result block that ends every Discovery worker reply."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping

DISCOVERY_RESULT_MARKER = "DISCOVERY_RESULT:"
ANALYSIS_STATUSES = {"complete", "partial", "failed", "timed_out"}
EVIDENCE_DISPOSITIONS = {"eligible", "technical_only", "protocol_blocked"}
APPLICABILITY_STATUSES = {"passed", "failed", "not_applicable"}
QA_IMPACTS = {"pass", "cosmetic", "science_critical", "tool_failure", "unknown"}
QA_SCOPES = {"none", "measurement", "inference", "presentation", "multiple", "unknown"}
BLOCKER_KINDS = {"none", "input", "measurement", "estimability", "resource"}
RUNTIME_TRANSPORT_FAILURE_KIND = "runtime_transport"
_RUNTIME_TRANSPORT_MARKERS = (
    "codex app-server connection was lost",
    "codex app-server connection closed",
    "codex app-server disconnected",
    "codex app-server transport interrupted",
    "codex app-server stopped producing output",
    "codex app-server exited unexpectedly",
    "codex app-server stopped before completing",
    "codex app-server timed out",
)
_NON_RETRYABLE_CODEX_ERRORS = {
    "CodexAuthenticationError",
    "CodexCompatibilityError",
    "CodexExecutableNotFound",
    "CodexProtocolError",
}
RESULT_FIELDS = (
    "analysis_status",
    "scientific_outcome",
    "evidence_disposition",
    "applicability_status",
    "qa_impact",
    "qa_scope",
    "blocker_kind",
)
_LEGACY_MARKERS = {
    "analysis_status": ("ANALYSIS_STATUS", ANALYSIS_STATUSES),
    "scientific_outcome": ("SCIENTIFIC_OUTCOME", None),
    "evidence_disposition": ("EVIDENCE_DISPOSITION", EVIDENCE_DISPOSITIONS),
    "applicability_status": ("APPLICABILITY_STATUS", APPLICABILITY_STATUSES),
    "qa_impact": ("QA_IMPACT", QA_IMPACTS),
    "qa_scope": ("QA_SCOPE", QA_SCOPES),
    "blocker_kind": ("BLOCKER_KIND", BLOCKER_KINDS),
}
_OUTCOME_TOKEN = re.compile(r"[a-z][a-z0-9_-]*")


def result_block_instruction() -> str:
    return (
        f"End your final reply with one line `{DISCOVERY_RESULT_MARKER}` followed by one JSON object with "
        "these keys. analysis_status: complete, partial, or failed; this is execution health only, so a "
        "valid negative result, failed construct validation, blocked inference, or inconclusive answer is still "
        "complete when it produced the required durable result, and failed means a mechanical failure prevented "
        "answering the question. scientific_outcome: one short snake_case token naming the scientific result. "
        "evidence_disposition: eligible only when the result can update the biological hypothesis, otherwise "
        "technical_only or protocol_blocked; a complete execution with failed eligibility or incompatible inputs "
        "is protocol_blocked, not biological evidence. applicability_status: passed, failed, or not_applicable. "
        "qa_impact: pass, cosmetic, science_critical, tool_failure, or unknown. qa_scope: none, measurement, "
        "inference, presentation, multiple, or unknown; presentation means only the rendered figure or layout is "
        "affected, while measurement or inference means the numerical evidence is affected. "
        "blocker_kind: none, input (missing or incompatible prerequisite), measurement (the frozen "
        "measurement cannot be applied), estimability (the prespecified model or sample requirement cannot "
        "be satisfied), or resource (execution budget or tool unavailable). A negative, inconclusive, or "
        "nonreplicating result is complete, eligible evidence with blocker_kind none; do not label it "
        "protocol_blocked merely because the prediction failed. For a completed measurement or estimability "
        "blockage, publish a durable disposition explaining the failed requirement and report complete, "
        "protocol_blocked. Do not retune a frozen rule after inspecting its outcome. When the task estimated an "
        "effect or a test statistic, add primary_result: an object with estimand (short text), estimate, "
        "interval_low, interval_high, interval_level, p_value, n_units, unit_of_analysis, units and test, numbers "
        "as JSON numbers, leaving out what was not computed; the run keeps these numbers exactly, while prose may "
        "be shortened. Nothing may follow the object."
    )


def _normalize_token(value: Any, allowed: set[str] | None, *, max_len: int = 80) -> str:
    text = " ".join(str(value or "").strip().split()).lower()
    if allowed is not None:
        return text if text in allowed else ""
    match = _OUTCOME_TOKEN.match(text)
    return match.group(0)[:max_len] if match else ""


def _normalize_fields(raw: dict[str, Any]) -> dict[str, str]:
    fields: dict[str, str] = {}
    for name in RESULT_FIELDS:
        if name not in raw:
            continue
        _marker, allowed = _LEGACY_MARKERS[name]
        token = _normalize_token(raw.get(name), allowed)
        if token:
            fields[name] = token
    return fields


def _last_block_payload(summary: Any) -> dict[str, Any]:
    text = str(summary or "")
    position = text.lower().rfind(DISCOVERY_RESULT_MARKER.lower())
    if position < 0:
        return {}
    tail = text[position + len(DISCOVERY_RESULT_MARKER) :]
    start = tail.find("{")
    if start < 0:
        return {}
    try:
        payload, _end = json.JSONDecoder().raw_decode(tail[start:])
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}


def parse_result_block(summary: Any) -> dict[str, str]:
    """Return the fields of the last DISCOVERY_RESULT block in a reply, if any."""
    payload = _last_block_payload(summary)
    return _normalize_fields(payload) if payload else {}


PRIMARY_RESULT_NUMBERS = (
    "estimate",
    "interval_low",
    "interval_high",
    "interval_level",
    "p_value",
    "n_units",
)
PRIMARY_RESULT_TEXT = ("estimand", "unit_of_analysis", "units", "test")


def _finite_number(value: Any) -> float | int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return (
        int(number)
        if number.is_integer() and "." not in str(value) and "e" not in str(value).lower()
        else number
    )


def parse_primary_result(value: Any) -> dict[str, Any]:
    """Extract the numeric estimate from a worker reply or a stored result.

    Keep these fields separate so shortening the prose cannot change the estimate.
    """

    if isinstance(value, Mapping):
        raw = value
    else:
        raw = _last_block_payload(value).get("primary_result")
    if not isinstance(raw, Mapping):
        return {}
    result: dict[str, Any] = {}
    for key in PRIMARY_RESULT_NUMBERS:
        number = _finite_number(raw.get(key))
        if number is not None:
            result[key] = number
    for key in PRIMARY_RESULT_TEXT:
        text = " ".join(str(raw.get(key) or "").split())
        if text:
            result[key] = text[:200]
    return result if any(key in result for key in PRIMARY_RESULT_NUMBERS) else {}


def parse_legacy_markers(summary: Any) -> dict[str, str]:
    """Read the retired one-line markers still present in older stored results."""
    text = str(summary or "")
    fields: dict[str, str] = {}
    for name, (marker, allowed) in _LEGACY_MARKERS.items():
        match = re.search(rf"{marker}\s*:\s*([A-Za-z][A-Za-z0-9_-]*)", text)
        if not match:
            continue
        token = _normalize_token(match.group(1), allowed)
        if token:
            fields[name] = token
    return fields


def worker_result_fields(summary: Any) -> dict[str, str]:
    """Merge the result block with legacy markers; the block wins on conflict."""
    return {**parse_legacy_markers(summary), **parse_result_block(summary)}


def format_result_block(**fields: Any) -> str:
    payload = {name: fields[name] for name in RESULT_FIELDS if fields.get(name)}
    return DISCOVERY_RESULT_MARKER + "\n" + json.dumps(payload, sort_keys=True)


def is_runtime_transport_failure(value: Any) -> bool:
    """Identify retryable model-transport loss without conflating policy errors.

    New workers publish an explicit failure kind.  The text fallback exists for
    checkpoints written before that contract was introduced and for coordinator
    exceptions, whose type cannot cross the subprocess boundary.
    """

    if isinstance(value, Mapping):
        if str(value.get("failure_kind") or "").strip().lower() == RUNTIME_TRANSPORT_FAILURE_KIND:
            return value.get("retryable") is not False
        text = " ".join(
            str(value.get(field) or "") for field in ("error", "summary", "blocked_reason")
        ).casefold()
        return any(marker in text for marker in _RUNTIME_TRANSPORT_MARKERS)

    class_name = value.__class__.__name__ if isinstance(value, BaseException) else ""
    if class_name in _NON_RETRYABLE_CODEX_ERRORS:
        return False
    if class_name == "CodexAppServerError":
        return True
    text = str(value or "").casefold()
    return any(marker in text for marker in _RUNTIME_TRANSPORT_MARKERS)
