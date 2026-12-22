"""Build bounded role inputs from task histories and the hypothesis ledger."""

from __future__ import annotations

from typing import Any

from core._discovery.config import (
    DISCOVERY_EVIDENCE_NOTE_MAX_CHARS,
    DISCOVERY_PAYLOAD_MAX_HYPOTHESES,
    DISCOVERY_PAYLOAD_RECENT_ROUNDS,
)
from core._discovery.outcomes import (
    _analysis_result_status,
    _compact_analysis_result,
    _evidence_disposition_note,
    _extract_applicability_status,
    _extract_evidence_disposition,
    _extract_qa_impact,
    _extract_qa_scope,
    _extract_scientific_outcome,
)
from core._discovery.values import _clamp_int, _clean_text, _list_of_dicts
from core.discovery_contracts import normalize_artifact_contract
from core.discovery_result import parse_primary_result
from core.experiment_design import get_experiment_design


def _compact_role_output(result: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for key, value in result.items():
        if isinstance(value, list):
            ids = [
                _clean_text(
                    item.get("id")
                    or item.get("hypothesis_id")
                    or item.get("task_id")
                    or item.get("term")
                    or item.get("source_hypothesis_id")
                )
                for item in value
                if isinstance(item, dict)
            ]
            compact[str(key)] = {
                "count": len(value),
                "ids": [item for item in ids if item][:40],
            }
        elif isinstance(value, dict):
            compact[str(key)] = {"keys": sorted(str(item) for item in value)[:40]}
        elif isinstance(value, str):
            compact[str(key)] = value[:300]
        else:
            compact[str(key)] = value
    return compact


def _normalize_next_directions(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, dict):
            action = _clean_text(item.get("action"))
            reason = _clean_text(item.get("reason"))
            hypothesis_id = _clean_text(item.get("hypothesis_id"))
            priority = _clean_text(item.get("priority")).lower()
            if priority not in {"high", "medium", "low"}:
                priority = "medium"
            if not action and not reason:
                continue
            normalized.append(
                {
                    "hypothesis_id": hypothesis_id,
                    "action": action or "follow_up",
                    "priority": priority,
                    "reason": reason,
                }
            )
            continue
        reason = _clean_text(item)
        if reason:
            # Backward compatibility for completed runs created before
            # next-directions became structured scheduler input.
            normalized.append(
                {
                    "hypothesis_id": "",
                    "action": "follow_up",
                    "priority": "medium",
                    "reason": reason,
                }
            )
    return normalized


def _compact_hypothesis_cards(hypotheses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the frontier index used for cross-role orientation.

    Full hypothesis records remain in ``hypotheses.json`` and are supplied only
    to roles that plan or judge evidence.  Other roles need stable identity,
    scientific scope, and current disposition—not every rationale paragraph.
    """

    fields = (
        "id",
        "claim",
        "biological_process",
        "assay",
        "domain",
        "level",
        "parent_id",
        "competes_with",
        "depends_on_hypotheses",
        "dependency_status",
        "waiting_on",
        "priority",
        "estimand_type",
        "contrasted_factors",
        "goal_alignment",
        "verdict",
        "closure_status",
        "closure_reason",
        "confidence",
        "analysis_count",
        "decisive_evidence_count",
    )
    return [{field: item.get(field) for field in fields} for item in hypotheses if isinstance(item, dict)]


def _planning_hypothesis_cards(
    hypotheses: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Project hypotheses onto fields required to design decision tasks."""

    fields = (
        "id",
        "claim",
        "biological_process",
        "alternative_explanations",
        "predictions",
        "falsifying_result",
        "required_modalities",
        "interpretation_limits",
        "priority",
        "scientific_importance",
        "explanatory_scope",
        "discriminating_power",
        "feasibility",
        "assay",
        "domain",
        "level",
        "parent_id",
        "competes_with",
        "depends_on_hypotheses",
        "upstream_task_ids",
        "discriminating_prediction",
        "estimand_type",
        "contrasted_factors",
        "goal_alignment",
        "verdict",
        "closure_status",
        "closure_reason",
        "confidence",
        "analysis_count",
        "decisive_evidence_count",
    )
    return [{field: item.get(field) for field in fields} for item in hypotheses if isinstance(item, dict)]


def _definition_hypothesis_cards(
    hypotheses: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Project scientific intent without exposing accumulated outcomes to compilers."""

    outcome_blind_fields = (
        "id",
        "claim",
        "biological_process",
        "alternative_explanations",
        "predictions",
        "falsifying_result",
        "required_modalities",
        "interpretation_limits",
        "priority",
        "assay",
        "domain",
        "level",
        "parent_id",
        "competes_with",
        "depends_on_hypotheses",
        "upstream_task_ids",
        "discriminating_prediction",
        "estimand_type",
    )
    return [
        {field: item.get(field) for field in outcome_blind_fields}
        for item in hypotheses
        if isinstance(item, dict)
    ]


def _adjudication_hypothesis_cards(
    hypotheses: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Project hypotheses onto claims, falsifiers, and accumulated evidence."""

    fields = (
        "id",
        "claim",
        "biological_process",
        "alternative_explanations",
        "predictions",
        "falsifying_result",
        "interpretation_limits",
        "priority",
        "assay",
        "domain",
        "level",
        "parent_id",
        "competes_with",
        "depends_on_hypotheses",
        "discriminating_prediction",
        "estimand_type",
        "contrasted_factors",
        "goal_alignment",
        "verdict",
        "closure_status",
        "closure_reason",
        "confidence",
        "directional_status",
        "meaningfulness_status",
        "deflationary_status",
        "evidence",
        "analysis_count",
        "decisive_evidence_count",
    )
    return [{field: item.get(field) for field in fields} for item in hypotheses if isinstance(item, dict)]


def _compact_landscape_findings(value: Any) -> dict[str, Any]:
    """Remove verbose survey transcripts while retaining scientific coverage."""

    source = dict(value) if isinstance(value, dict) else {}
    kept = {
        key: source.get(key)
        for key in (
            "breadth_gate",
            "survey_count",
            "initial_survey_budget",
            "adaptive_survey_budget",
            "initial_survey_count",
            "adaptive_survey_count",
            "used_fallback_plan",
            "phase_counts",
            "status",
            "artifact_ids",
            "published_result_ids",
            "provisional_observation_ids",
            "provisional_observation_count",
        )
        if key in source
    }
    kept["summary"] = str(source.get("canonical_summary") or "")[:4000]
    surveys = source.get("survey_manifest") or source.get("surveys") or []
    kept["surveys"] = [
        {
            key: survey.get(key)
            for key in (
                "id",
                "phase",
                "plan_stage",
                "domain_ids",
                "construct_families",
                "modalities",
                "status",
                "artifact_ids",
                "published_result_ids",
            )
            if key in survey
        }
        for survey in surveys
        if isinstance(survey, dict)
    ]
    # The complete concatenated worker transcript is intentionally omitted;
    # curated observations and the coverage ledger are the canonical handoff.
    return kept


_FINISHED_TASK_STATUSES = {"complete", "deferred"}


def _finished_task_summary(task: dict[str, Any], *, summary_chars: int = 600) -> dict[str, Any]:
    """What later planning and synthesis need from a task that will not run again.

    Its contracts were satisfied or retired, so the result, the produced
    artifacts and the lineage fields are kept; full contracts and protocol
    references stay in the durable task ledger.
    """

    result = _compact_analysis_result(task.get("result") or {}, summary_chars=summary_chars)
    summary = {
        "id": task.get("id"),
        "hypothesis_ids": task.get("hypothesis_ids") or [],
        "question": task.get("question"),
        "task_type": task.get("task_type"),
        "workstream": task.get("workstream"),
        "decision_role": task.get("decision_role"),
        "status": task.get("status"),
        "depends_on": task.get("depends_on") or [],
        "definition_terms": task.get("definition_terms") or [],
        "decision_component_ids": task.get("decision_component_ids") or [],
        "outputs": [
            {
                "artifact_id": contract.get("artifact_id"),
                "artifact_type": contract.get("artifact_type"),
            }
            for contract in (
                normalize_artifact_contract(value)
                for value in task.get("output_contracts") or []
                if isinstance(value, dict)
            )
        ],
        "synthesized_for": task.get("synthesized_for"),
        "deflationary_of": task.get("deflationary_of"),
        "deferred_reason": task.get("deferred_reason"),
        "deferred_detail": task.get("deferred_detail"),
        "superseded_by": task.get("superseded_by"),
        "result": {
            key: value
            for key, value in result.items()
            if value not in (None, "", [], {}) and not (key == "blocker_kind" and value == "none")
        },
    }
    before = task.get("result_before_deferral")
    if isinstance(before, dict) and before:
        earlier = _compact_analysis_result(before, summary_chars=1200)
        summary["result_before_deferral"] = {
            key: earlier[key]
            for key in (
                "status",
                "summary",
                "scientific_outcome",
                "evidence_disposition",
                "primary_result",
                "published_result_ids",
            )
            if earlier.get(key) not in (None, "", [], {})
        }
    return {
        key: value
        for key, value in summary.items()
        if key in {"id", "status", "hypothesis_ids", "result"} or value not in (None, "", [], {})
    }


def _analysis_task_summaries(
    tasks: list[dict[str, Any]], *, finished_summary_chars: int = 600
) -> list[dict[str, Any]]:
    """Task inventory for role payloads: full contracts only where work remains."""

    return [
        _finished_task_summary(task, summary_chars=finished_summary_chars)
        if _clean_text(task.get("status")).lower() in _FINISHED_TASK_STATUSES
        or _clean_text(task.get("superseded_by"))
        else {
            "id": task.get("id"),
            "hypothesis_ids": task.get("hypothesis_ids") or [],
            "question": task.get("question"),
            "task_type": task.get("task_type"),
            "workstream": task.get("workstream"),
            "decision_role": task.get("decision_role"),
            "status": task.get("status"),
            "priority": task.get("priority"),
            "depends_on": task.get("depends_on") or [],
            "definition_terms": task.get("definition_terms") or [],
            "definition_protocols": task.get("definition_protocols") or [],
            "decision_component_ids": task.get("decision_component_ids") or [],
            "input_contracts": [
                normalize_artifact_contract(value)
                for value in task.get("input_contracts") or []
                if isinstance(value, dict)
            ],
            "output_contracts": [
                normalize_artifact_contract(value)
                for value in task.get("output_contracts") or []
                if isinstance(value, dict)
            ],
            "synthesized_for": task.get("synthesized_for"),
            "deflationary_of": task.get("deflationary_of"),
            "materialization_lineage": task.get("materialization_lineage"),
            "retryable": task.get("retryable"),
            "failure_fingerprint": task.get("failure_fingerprint"),
            "deferred_reason": task.get("deferred_reason"),
            "deferred_detail": task.get("deferred_detail"),
            "superseded_by": task.get("superseded_by"),
            "input_contract_issues": list(task.get("input_contract_issues") or []),
            "result": _compact_analysis_result(task.get("result") or {}, summary_chars=600),
        }
        for task in tasks
        if isinstance(task, dict)
    ]


def _cap_payload_hypotheses(hypotheses: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    items = [item for item in hypotheses if isinstance(item, dict)]
    if len(items) <= DISCOVERY_PAYLOAD_MAX_HYPOTHESES:
        return items, 0
    priority_rank = {"high": 0, "medium": 1, "low": 2}

    level_rank = {
        "primary": 0,
        "integrative": 1,
        "mechanistic": 2,
        "creative": 3,
        "technical": 4,
    }

    def rank(item: dict[str, Any]) -> tuple[int, int, int, int, int, int]:
        priority = priority_rank.get(_clean_text(item.get("priority")).lower(), 1)
        verdict = _clean_text(item.get("verdict")).lower()
        verdict_rank = (
            0 if verdict in {"supported", "partially_supported"} else (1 if verdict == "untested" else 2)
        )
        return (
            level_rank.get(_clean_text(item.get("level")).lower(), 1),
            priority,
            verdict_rank,
            -_clamp_int(item.get("scientific_importance"), 3, minimum=1, maximum=5),
            int(item.get("analysis_count") or 0),
            -_clamp_int(item.get("discriminating_power"), 3, minimum=1, maximum=5),
        )

    ordered = sorted(items, key=rank)
    selected: list[dict[str, Any]] = []
    selected_ids: set[int] = set()
    represented: set[tuple[str, str]] = set()
    for item in ordered:
        branch = (
            _clean_text(item.get("assay")).lower(),
            _clean_text(item.get("biological_process") or item.get("domain")).lower(),
        )
        if branch in represented:
            continue
        selected.append(item)
        selected_ids.add(id(item))
        represented.add(branch)
        if len(selected) >= DISCOVERY_PAYLOAD_MAX_HYPOTHESES:
            break
    for item in ordered:
        if len(selected) >= DISCOVERY_PAYLOAD_MAX_HYPOTHESES:
            break
        if id(item) not in selected_ids:
            selected.append(item)
    order = {id(item): index for index, item in enumerate(items)}
    selected.sort(key=lambda item: order[id(item)])
    return selected, len(items) - len(selected)


def _compact_round_analysis_summaries(
    rounds: list[dict[str, Any]],
    *,
    recent: int | None = DISCOVERY_PAYLOAD_RECENT_ROUNDS,
) -> tuple[list[dict[str, Any]], int]:
    """Keep a bounded decision history without replaying executable prompts."""

    records = [record for record in rounds if isinstance(record, dict)]
    retained = records if recent is None else records[-max(1, int(recent)) :]
    summaries = [
        {
            "round": record.get("round"),
            "scientific_progress": bool(record.get("scientific_progress")),
            "analyses": _analysis_summaries(
                _list_of_dicts(record.get("analyses")),
                summary_chars=600,
                include_prompt=False,
            ),
            "evidence_updates": _list_of_dicts(record.get("evidence_updates")),
        }
        for record in retained
    ]
    return summaries, max(0, len(records) - len(retained))


def _analysis_summaries(
    analyses: list[dict[str, Any]],
    *,
    summary_chars: int = 2000,
    include_prompt: bool = True,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for item in analyses:
        result = item.get("result") if isinstance(item.get("result"), dict) else {}
        summary = {
            "task_id": item.get("task_id"),
            "hypothesis_id": item.get("hypothesis_id"),
            "hypothesis_ids": item.get("hypothesis_ids") or [],
            "status": _analysis_result_status(result),
            "scientific_outcome": _extract_scientific_outcome(result),
            "evidence_disposition": _extract_evidence_disposition(result),
            "applicability_status": _extract_applicability_status(result),
            "qa_impact": _extract_qa_impact(result),
            "reported_qa_impact": _clean_text(result.get("reported_qa_impact")),
            "qa_scope": _extract_qa_scope(result),
            "summary": str(result.get("summary") or "")[:summary_chars],
            "artifact_ids": [str(value) for value in result.get("artifact_ids") or [] if str(value)],
            "published_result_ids": [
                str(value) for value in result.get("published_result_ids") or [] if str(value)
            ],
        }
        primary = parse_primary_result(
            result.get("primary_result")
            if isinstance(result.get("primary_result"), dict)
            else result.get("summary")
        )
        if primary:
            summary["primary_result"] = primary
        disposition_note = _evidence_disposition_note(result)
        if disposition_note:
            summary["disposition_note"] = disposition_note
        summary["evidence_tier"] = _clean_text(item.get("evidence_tier")) or "exploratory_same_data"
        if isinstance(item.get("decision_contract"), dict) and item.get("decision_contract"):
            summary["decision_contract"] = item["decision_contract"]
        if include_prompt:
            summary["prompt"] = item.get("prompt")
        if item.get("joint_with"):
            summary["joint_with"] = item.get("joint_with")
        if _clean_text(item.get("deflationary_of")):
            summary["deflationary_of"] = _clean_text(item.get("deflationary_of"))
            summary["deflationary_covariate"] = _clean_text(item.get("deflationary_covariate"))
        if result.get("error"):
            summary["error"] = str(result.get("error"))[:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS]
        summaries.append(summary)
    return summaries


def _analysis_data_summary(analysis_data: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    design = get_experiment_design(analysis_data)
    if design:
        summary["experiment_design"] = _summarize_value(design, max_items=24)
    for key in (
        "experiment_id",
        "experiment_root",
        "video_path",
        "active_video_path",
        "data_files",
        "plots",
        "artifacts",
        "tracking_results",
        "tracking_state",
        "video_metadata",
        "zone_definitions",
        "object_metadata",
    ):
        value = analysis_data.get(key)
        if not value:
            continue
        summary[key] = _summarize_value(value)
    return summary


def _summarize_value(value: Any, *, max_items: int = 8) -> Any:
    if isinstance(value, dict):
        items = list(value.items())
        return {str(key): _summarize_value(item, max_items=max_items) for key, item in items[:max_items]}
    if isinstance(value, list):
        return [_summarize_value(item, max_items=max_items) for item in value[:max_items]]
    text = str(value)
    if len(text) > 500:
        return text[:497] + "..."
    return value
