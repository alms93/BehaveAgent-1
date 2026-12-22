"""Evidence-only review packets and deterministic handling of grounded defects.

Review is an advisory, bounded second assessment. The coordinator remains the
only ledger writer; a review cannot manufacture evidence or launch new work.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from core.discovery_contracts import json_fingerprint


def _rows(value: Any) -> list[dict]:
    return [row for row in value or [] if isinstance(row, dict)]


def _evidence_only(value: Any) -> Any:
    excluded = {
        "verdict",
        "final_verdict",
        "summary",
        "notes",
        "conclusion",
        "interpretation",
        "biological_relevance",
        "scientific_outcome",
        "confidence",
        "directional_status",
        "model_board",
        "next_directions",
    }
    if isinstance(value, dict):
        return {k: _evidence_only(v) for k, v in value.items() if k.casefold() not in excluded}
    if isinstance(value, list):
        return [_evidence_only(v) for v in value]
    return deepcopy(value)


def _has_numbers(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_has_numbers(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_numbers(v) for v in value)
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def review_packets(payload: dict, proposal: dict) -> list[dict]:
    """Select consequential verdicts, but never show those verdicts to the reviewer."""
    targets = {
        u.get("hypothesis_id")
        for u in _rows(proposal.get("evidence_updates"))
        if u.get("verdict")
        in {"supported", "partially_supported", "contradicted", "not_supported", "confounded"}
    }
    packets = []
    for analysis in _rows(payload.get("analyses")):
        linked = set(analysis.get("hypothesis_ids") or [analysis.get("hypothesis_id")])
        if analysis.get("status") != "complete" or not linked.intersection(targets):
            continue
        task_id = analysis.get("task_id")
        published_ids = set(analysis.get("published_result_ids") or [])
        evidence = []
        for bundle in _rows(payload.get("evidence_context")):
            if bundle.get("hypothesis_id") not in linked:
                continue
            evidence.extend(
                record
                for record in _rows(bundle.get("published_results"))
                if record.get("id") in published_ids
            )
        # Missing numerical evidence is a visible review limitation, not grounds
        # to spend another model call reviewing only another agent's narrative.
        if not any(
            _has_numbers({k: r.get(k) for k in ("facts", "metrics", "data", "table")}) for r in evidence
        ):
            continue
        packet = {
            "task_id": task_id,
            "hypothesis_ids": sorted(h for h in linked if h),
            "hypotheses": [
                {
                    k: h.get(k)
                    for k in (
                        "id",
                        "claim",
                        "predictions",
                        "falsifying_result",
                        "estimand_type",
                        "alternative_explanations",
                        "interpretation_limits",
                    )
                }
                for h in _rows(payload.get("hypotheses"))
                if h.get("id") in linked
            ],
            "decision_contract": analysis.get("decision_contract") or {},
            "published_results": _evidence_only(evidence),
            "artifact_ids": analysis.get("artifact_ids") or [],
            "evidence_limitations": "This is a bounded evidence packet. Unseen data and diagnostics are unverified, not presumed defective.",
        }
        packet["id"] = "review_" + json_fingerprint(packet)[:24]
        packets.append(packet)
    return packets


def validated_assessments(output: dict, packets: list[dict]) -> list[dict]:
    """Reject invented targets/references; an ungrounded critique cannot veto evidence."""
    by_task = {p["task_id"]: p for p in packets}
    kept = []
    for item in _rows(output.get("assessments")):
        packet = by_task.get(item.get("task_id"))
        if not packet or item.get("hypothesis_id") not in packet["hypothesis_ids"]:
            continue
        valid_refs = {r.get("id") for r in packet["published_results"]} | set(packet["artifact_ids"])
        refs = item.get("evidence_refs") or []
        if not refs or not set(refs).issubset(valid_refs):
            continue
        if item.get("severity") not in {"none", "low", "medium", "high"}:
            continue
        if item.get("severity") == "high" and not str(item.get("issue") or "").strip():
            continue
        item = deepcopy(item)
        kind = item.get("defect_kind")
        critical_kinds = {
            "replication_unit",
            "computation_error",
            "protocol_violation",
            "measurement_invalid",
            "uncertainty_error",
            "causal_scope",
        }
        if item["severity"] == "high" and kind not in critical_kinds:
            item["severity"] = "medium"
        if item["severity"] == "high" and kind == "protocol_violation":
            required = {
                component.get("id")
                for definition in packet.get("frozen_definition_protocols") or []
                for component in definition.get("required_decision_components") or []
                if component.get("required_for_closure")
                and (
                    not component.get("hypothesis_ids")
                    or item["hypothesis_id"] in component["hypothesis_ids"]
                )
            } & set(packet.get("decision_component_ids") or [])
            cited = set(item.get("decision_component_ids") or [])
            if not cited or not cited.issubset(required):
                item["severity"] = "medium"
                item["issue"] += " [No demonstrated violation of a bound required decision component.]"
        kept.append(item)
    return kept


def guard_reviewed_proposal(proposal: dict, assessments: list[dict]) -> dict:
    """Preserve useful work while preventing a grounded critical defect being endorsed."""
    result = deepcopy(proposal)
    critical: dict[str, list[str]] = {}
    critiques = result.setdefault("critiques", [])
    for assessment in assessments:
        if assessment.get("severity") == "none":
            continue
        issue = str(assessment.get("issue") or "")
        critique = {
            "target": assessment["task_id"],
            "severity": assessment["severity"],
            "issue": "Independent review: " + issue,
        }
        if critique not in critiques:
            critiques.append(critique)
        if assessment.get("severity") == "high":
            critical.setdefault(assessment["hypothesis_id"], []).append(issue)
    for update in _rows(result.get("evidence_updates")):
        issues = critical.get(update.get("hypothesis_id"))
        if not issues:
            continue
        update.update(
            verdict="inconclusive",
            direction="mixed",
            confidence="low",
            directional_status="unresolved",
            meaningfulness_status="unresolved",
        )
        update["note"] = "Scientific review found an unresolved validity limitation: " + "; ".join(issues)
        update["scientific_review_issues"] = list(issues)
    if critical:
        result["closure_updates"] = [
            c for c in _rows(result.get("closure_updates")) if c.get("hypothesis_id") not in critical
        ] + [
            {
                "hypothesis_id": hid,
                "closure_status": "closed_design",
                "followup_kind": "none",
                "reason": "Unresolved scientific validity limitation: " + "; ".join(issues),
            }
            for hid, issues in critical.items()
        ]
        result["branch_requests"] = [
            b for b in _rows(result.get("branch_requests")) if b.get("source_hypothesis_id") not in critical
        ]
    return result
