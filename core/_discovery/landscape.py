"""Normalize scope, plan surveys and validate their coverage and observations."""

from __future__ import annotations

import json
import logging
from typing import Any

from core._discovery.config import DISCOVERY_LITERATURE_QUERY_WORDS
from core._discovery.outcomes import _analysis_result_status
from core._discovery.values import _clean_text, _list_of_dicts, _scope_id
from core.experiment_design import get_experiment_design

logger = logging.getLogger(__name__)


def _normalize_scope_map(value: Any) -> dict[str, Any]:
    payload = dict(value) if isinstance(value, dict) else {}
    assays: list[dict[str, Any]] = []
    seen_domains: set[str] = set()
    for assay_index, raw_assay in enumerate(_list_of_dicts(payload.get("assays")), start=1):
        assay_name = _clean_text(raw_assay.get("assay")) or f"assay_{assay_index}"
        assay_slug = _scope_id(assay_name, fallback=f"assay_{assay_index}")
        domains: list[dict[str, Any]] = []
        for domain_index, raw_domain in enumerate(_list_of_dicts(raw_assay.get("domains")), start=1):
            domain_name = _clean_text(raw_domain.get("domain")) or f"domain_{domain_index}"
            domain_id = _scope_id(
                raw_domain.get("id"),
                fallback=f"{assay_slug}/{_scope_id(domain_name, fallback=f'domain_{domain_index}')}",
            )
            if "/" not in domain_id:
                domain_id = f"{assay_slug}/{domain_id}"
            if domain_id in seen_domains:
                continue
            seen_domains.add(domain_id)
            domains.append(
                {
                    "id": domain_id,
                    "domain": domain_name,
                    "primary_question": _clean_text(raw_domain.get("primary_question")),
                    "biological_question": _clean_text(
                        raw_domain.get("biological_question") or raw_domain.get("primary_question")
                    ),
                    "biological_processes": [
                        _clean_text(item)
                        for item in raw_domain.get("biological_processes") or []
                        if _clean_text(item)
                    ],
                    "competing_explanations": [
                        _clean_text(item)
                        for item in raw_domain.get("competing_explanations") or []
                        if _clean_text(item)
                    ],
                    "rationale": _clean_text(raw_domain.get("rationale")),
                    "data_ready": bool(raw_domain.get("data_ready")),
                    "blocked_reason": _clean_text(raw_domain.get("blocked_reason")),
                    "entities": [
                        _clean_text(item) for item in raw_domain.get("entities") or [] if _clean_text(item)
                    ],
                    "evidence_sources": [
                        _clean_text(item)
                        for item in raw_domain.get("evidence_sources") or []
                        if _clean_text(item)
                    ],
                    "relevant_modalities": [
                        _clean_text(item)
                        for item in raw_domain.get("relevant_modalities") or []
                        if _clean_text(item)
                    ],
                    "literature_query": " ".join(
                        _clean_text(raw_domain.get("literature_query")).split()[
                            :DISCOVERY_LITERATURE_QUERY_WORDS
                        ]
                    ),
                }
            )
        assays.append(
            {
                "assay": assay_name,
                "assay_purpose": _clean_text(raw_assay.get("assay_purpose")),
                "experimental_unit": _clean_text(raw_assay.get("experimental_unit")),
                "entities": [
                    _clean_text(item) for item in raw_assay.get("entities") or [] if _clean_text(item)
                ],
                "available_modalities": [
                    _clean_text(item)
                    for item in raw_assay.get("available_modalities") or []
                    if _clean_text(item)
                ],
                "biological_processes": [
                    _clean_text(item)
                    for item in raw_assay.get("biological_processes") or []
                    if _clean_text(item)
                ],
                "theoretical_frameworks": [
                    _clean_text(item)
                    for item in raw_assay.get("theoretical_frameworks") or []
                    if _clean_text(item)
                ],
                "domains": domains,
            }
        )
    return {
        "experiment_summary": _clean_text(payload.get("experiment_summary")),
        "biological_system": _clean_text(payload.get("biological_system")),
        "assays": assays,
        "cross_assay_questions": [
            _clean_text(item) for item in payload.get("cross_assay_questions") or [] if _clean_text(item)
        ],
        "literature_queries": list(
            dict.fromkeys(
                " ".join(_clean_text(item).split()[:DISCOVERY_LITERATURE_QUERY_WORDS])
                for item in payload.get("literature_queries") or []
                if _clean_text(item)
            )
        ),
        "unknowns": [_clean_text(item) for item in payload.get("unknowns") or [] if _clean_text(item)],
    }


def _fallback_scope_map(analysis_data: dict[str, Any]) -> dict[str, Any]:
    design = get_experiment_design(analysis_data)
    assay_names: list[str] = []
    raw_assays = design.get("assays") if isinstance(design, dict) else None
    if isinstance(raw_assays, list):
        for item in raw_assays:
            if isinstance(item, dict):
                name = _clean_text(item.get("name") or item.get("assay"))
            else:
                name = _clean_text(item)
            if name:
                assay_names.append(name)
    if not assay_names:
        assay_names = ["experiment"]
    return {
        "experiment_summary": "Canonical experiment scope; role-generated mapping unavailable.",
        "biological_system": "",
        "assays": [
            {
                "assay": assay,
                "assay_purpose": "Characterize biologically meaningful behavior supported by the assay.",
                "experimental_unit": _clean_text(
                    design.get("experimental_unit") if isinstance(design, dict) else ""
                ),
                "entities": [],
                "available_modalities": [],
                "biological_processes": ["assay-relevant behavior"],
                "theoretical_frameworks": [],
                "domains": [
                    {
                        "id": f"{_scope_id(assay, fallback='experiment')}/general_behavior",
                        "domain": "general_behavior",
                        "primary_question": "What are the major supported behavioral patterns?",
                        "biological_question": (
                            "Which biological or behavioral processes best explain the major supported patterns?"
                        ),
                        "biological_processes": ["assay-relevant behavior"],
                        "competing_explanations": [],
                        "rationale": "Fallback broad coverage domain.",
                        "data_ready": True,
                        "blocked_reason": "",
                        "entities": [],
                        "evidence_sources": [],
                        "relevant_modalities": [],
                        "literature_query": "",
                    }
                ],
            }
            for assay in assay_names
        ],
        "cross_assay_questions": [],
        "literature_queries": [],
        "unknowns": ["The structured scope-mapping role was unavailable."],
    }


_LANDSCAPE_PHASE_ORDER = (
    "modality_readiness",
    "construct_breadth",
    "domain_integration",
)


def _landscape_scope_inventory(scope_map: dict[str, Any]) -> dict[str, Any]:
    """Return nonbinding candidate domains and the available input modalities."""
    domains: list[dict[str, Any]] = []
    modalities: list[str] = []
    for assay in _list_of_dicts(scope_map.get("assays")):
        assay_name = _clean_text(assay.get("assay"))
        modalities.extend(
            _clean_text(value) for value in assay.get("available_modalities") or [] if _clean_text(value)
        )
        for domain in _list_of_dicts(assay.get("domains")):
            domain_id = _clean_text(domain.get("id"))
            if not domain_id:
                continue
            domains.append(
                {
                    "id": domain_id,
                    "assay": assay_name,
                    "domain": _clean_text(domain.get("domain")),
                    "data_ready": bool(domain.get("data_ready")),
                    "blocked_reason": _clean_text(domain.get("blocked_reason")),
                    "primary_question": _clean_text(domain.get("primary_question")),
                    "biological_question": _clean_text(domain.get("biological_question")),
                    "biological_processes": [
                        _clean_text(value)
                        for value in domain.get("biological_processes") or []
                        if _clean_text(value)
                    ],
                    "relevant_modalities": [
                        _clean_text(value)
                        for value in domain.get("relevant_modalities") or []
                        if _clean_text(value)
                    ],
                }
            )
    return {
        "candidate_domains": domains,
        "available_modalities": list(dict.fromkeys(modalities)),
    }


def _normalize_landscape_surveys(
    surveys: list[dict[str, Any]],
    scope_map: dict[str, Any],
    *,
    max_surveys: int,
) -> list[dict[str, Any]]:
    inventory = _landscape_scope_inventory(scope_map)
    modality_names = {
        _clean_text(value).casefold(): _clean_text(value) for value in inventory["available_modalities"]
    }
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(surveys, 1):
        survey_id = _scope_id(raw.get("id"), fallback=f"survey_{index}")
        if survey_id in seen_ids:
            continue
        phase = _clean_text(raw.get("phase")).lower()
        if phase not in _LANDSCAPE_PHASE_ORDER:
            continue
        prompt = _clean_text(raw.get("prompt"))
        if not prompt:
            continue
        domain_ids = list(
            dict.fromkeys(_clean_text(value) for value in raw.get("domain_ids") or [] if _clean_text(value))
        )
        construct_families = list(
            dict.fromkeys(
                _clean_text(value) for value in raw.get("construct_families") or [] if _clean_text(value)
            )
        )
        modalities = list(
            dict.fromkeys(
                modality_names.get(_clean_text(value).casefold(), _clean_text(value))
                for value in raw.get("modalities") or []
                if _clean_text(value)
            )
        )
        if phase != "modality_readiness" and not domain_ids:
            continue
        if phase == "construct_breadth" and not construct_families:
            continue
        if not modalities:
            continue
        normalized.append(
            {
                "id": survey_id,
                "phase": phase,
                "domain_ids": domain_ids,
                "construct_families": construct_families,
                "modalities": modalities,
                "prompt": prompt,
            }
        )
        seen_ids.add(survey_id)
        if len(normalized) >= max(1, int(max_surveys)):
            break
    return normalized


def _landscape_plan_gaps(
    surveys: list[dict[str, Any]],
    scope_map: dict[str, Any],
    *,
    max_surveys: int,
) -> dict[str, list[str]]:
    inventory = _landscape_scope_inventory(scope_map)
    readiness_modalities = {
        _clean_text(value).casefold()
        for survey in surveys
        if survey.get("phase") == "modality_readiness"
        for value in survey.get("modalities") or []
        if _clean_text(value)
    }
    available_modalities = {
        _clean_text(value).casefold(): _clean_text(value) for value in inventory["available_modalities"]
    }
    phases = {str(survey.get("phase") or "") for survey in surveys}
    missing_phases: list[str] = []
    if max_surveys > 1 and "modality_readiness" not in phases:
        missing_phases.append("modality_readiness")
    if "construct_breadth" not in phases:
        missing_phases.append("construct_breadth")
    if (
        max_surveys >= 3
        and (len(_list_of_dicts(scope_map.get("assays"))) > 1 or len(available_modalities) > 1)
        and "domain_integration" not in phases
    ):
        missing_phases.append("domain_integration")
    return {
        "missing_readiness_modalities": [
            exact
            for key, exact in available_modalities.items()
            if key not in readiness_modalities and max_surveys > 1
        ],
        "missing_phases": missing_phases,
    }


def _distinct_landscape_expansion_surveys(
    proposed: list[dict[str, Any]],
    initial: list[dict[str, Any]],
    *,
    max_surveys: int,
) -> list[dict[str, Any]]:
    """Keep only genuinely additional post-landscape scientific surveys."""

    existing_ids = {_clean_text(item.get("id")).casefold() for item in initial if _clean_text(item.get("id"))}
    existing_signatures = {
        (
            _clean_text(item.get("phase")).casefold(),
            tuple(
                sorted(
                    _clean_text(value).casefold()
                    for value in item.get("domain_ids") or []
                    if _clean_text(value)
                )
            ),
            tuple(
                sorted(
                    _clean_text(value).casefold()
                    for value in item.get("construct_families") or []
                    if _clean_text(value)
                )
            ),
        )
        for item in initial
    }
    accepted: list[dict[str, Any]] = []
    for survey in proposed:
        if survey.get("phase") == "modality_readiness":
            continue
        survey_id = _clean_text(survey.get("id")).casefold()
        signature = (
            _clean_text(survey.get("phase")).casefold(),
            tuple(
                sorted(
                    _clean_text(value).casefold()
                    for value in survey.get("domain_ids") or []
                    if _clean_text(value)
                )
            ),
            tuple(
                sorted(
                    _clean_text(value).casefold()
                    for value in survey.get("construct_families") or []
                    if _clean_text(value)
                )
            ),
        )
        if not survey_id or survey_id in existing_ids or signature in existing_signatures:
            continue
        accepted.append(survey)
        existing_ids.add(survey_id)
        existing_signatures.add(signature)
        if len(accepted) >= max(0, int(max_surveys)):
            break
    return accepted


def _landscape_plan_is_complete(gaps: dict[str, list[str]]) -> bool:
    return not any(gaps.values())


def _fallback_landscape_surveys(
    scope_map: dict[str, Any],
) -> list[dict[str, Any]]:
    inventory = _landscape_scope_inventory(scope_map)
    domain_ids = [
        f"{_scope_id(assay.get('assay'), fallback='experiment')}/landscape"
        for assay in _list_of_dicts(scope_map.get("assays"))
        if _clean_text(assay.get("assay"))
    ] or ["experiment/landscape"]
    modalities = inventory["available_modalities"] or ["experiment data"]
    constructs = ["scientifically distinct patterns supported by the experiment"]
    broad_prompt = _landscape_exploration_prompt(scope_map)
    # A planner failure degrades to one explicit broad survey instead of
    # restoring the Scope Mapper's candidate taxonomy as a hidden obligation.
    return [
        {
            "id": "landscape_breadth",
            "phase": "construct_breadth",
            "domain_ids": domain_ids,
            "construct_families": constructs,
            "modalities": modalities,
            "prompt": broad_prompt,
        },
    ]


def _apply_coverage_updates(ledger: dict[str, dict[str, Any]], updates: list[dict[str, Any]]) -> None:
    allowed = {
        "unexamined",
        "surveyed",
        "signal",
        "surveyed_no_clear_signal",
        "blocked",
        "deferred",
    }
    for update in updates:
        domain_id = _clean_text(update.get("domain_id"))
        if not domain_id:
            continue
        target = ledger.get(domain_id)
        if target is None:
            assay = domain_id.split("/", 1)[0] if "/" in domain_id else ""
            target = {
                "domain_id": domain_id,
                "assay": assay,
                "domain": domain_id,
                "data_ready": True,
                "status": "unexamined",
                "summary": "",
                "analysis_id": "",
                "artifact_ids": [],
            }
            ledger[domain_id] = target
        status = _clean_text(update.get("status")).lower()
        if status in allowed:
            target["status"] = status
        summary = _clean_text(update.get("summary"))
        if summary:
            target["summary"] = summary[:1000]
        analysis_id = _clean_text(update.get("analysis_id"))
        if analysis_id:
            target["analysis_id"] = analysis_id
        artifact_ids = [_clean_text(item) for item in update.get("artifact_ids") or [] if _clean_text(item)]
        if artifact_ids:
            target["artifact_ids"] = list(dict.fromkeys([*(target.get("artifact_ids") or []), *artifact_ids]))


def _validated_landscape_coverage_updates(
    planned_surveys: list[dict[str, Any]],
    results: list[dict[str, Any]],
    proposed: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Bind curator claims to domains independently declared by the plan."""
    proposed_by_id = {
        _clean_text(item.get("domain_id")).casefold(): item
        for item in proposed
        if _clean_text(item.get("domain_id"))
    }
    results_by_domain: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        if result.get("phase") == "modality_readiness":
            continue
        for domain_id in result.get("domain_ids") or []:
            results_by_domain.setdefault(_clean_text(domain_id).casefold(), []).append(result)

    planned_domain_ids = list(
        dict.fromkeys(
            _clean_text(domain_id)
            for survey in planned_surveys
            if survey.get("phase") != "modality_readiness"
            for domain_id in survey.get("domain_ids") or []
            if _clean_text(domain_id)
        )
    )
    updates: list[dict[str, Any]] = []
    settled = {"surveyed", "signal", "surveyed_no_clear_signal", "blocked"}
    for domain_id in planned_domain_ids:
        key = domain_id.casefold()
        domain_results = results_by_domain.get(key, [])
        usable = [item for item in domain_results if _analysis_result_status(item) in {"complete", "partial"}]
        if not usable:
            updates.append(
                {
                    "domain_id": domain_id,
                    "status": "unexamined",
                    "summary": (
                        "No construct-breadth or domain-integration survey completed "
                        "for this planner-declared domain."
                    ),
                    "analysis_id": "",
                    "artifact_ids": [],
                }
            )
            continue

        allowed_artifacts = list(
            dict.fromkeys(
                _clean_text(value)
                for item in usable
                for value in item.get("artifact_ids") or []
                if _clean_text(value)
            )
        )
        proposal = proposed_by_id.get(key) or {}
        status = _clean_text(proposal.get("status")).lower()
        if status not in {
            "surveyed",
            "signal",
            "surveyed_no_clear_signal",
            "blocked",
            "deferred",
        }:
            status = "surveyed"
        if status in {"signal", "surveyed_no_clear_signal"} and not any(
            _analysis_result_status(item) == "complete" for item in usable
        ):
            status = "surveyed"
        summary = _clean_text(proposal.get("summary"))
        if not summary:
            summary = (
                "The domain received a landscape survey, but the curator did not "
                "identify a narrower evidence-backed pattern."
            )
        requested_artifacts = [
            _clean_text(value)
            for value in proposal.get("artifact_ids") or []
            if _clean_text(value) in allowed_artifacts
        ]
        updates.append(
            {
                "domain_id": domain_id,
                "status": status,
                "summary": summary[:1000],
                "analysis_id": ",".join(
                    f"landscape:{_clean_text(item.get('survey_id'))}"
                    for item in usable
                    if _clean_text(item.get("survey_id"))
                ),
                "artifact_ids": requested_artifacts or allowed_artifacts,
            }
        )

    # The explicit settled set is intentionally local to this contract: a
    # deferred or unexamined planner-declared domain remains visible as a breadth
    # gap rather than being mistaken for completed landscape coverage.
    for update in updates:
        update["breadth_settled"] = update["status"] in settled
    return updates


def _validated_landscape_observations(
    planned_surveys: list[dict[str, Any]],
    results: list[dict[str, Any]],
    proposed: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Bind curated observations to one real worker and its durable evidence.

    Only observations from completed construct/integration workers enter the
    canonical hypothesis context. Evidence-backed observations from partial
    workers remain visible as provisional notes, while unbound, readiness,
    failed, or evidence-free claims are rejected outright.
    """
    declared_domains = {
        _clean_text(domain_id).casefold(): _clean_text(domain_id)
        for survey in planned_surveys
        if survey.get("phase") != "modality_readiness"
        for domain_id in survey.get("domain_ids") or []
        if _clean_text(domain_id)
    }
    results_by_id: dict[str, dict[str, Any]] = {}
    for result in results:
        task_id = _clean_text(result.get("task_id"))
        if not task_id:
            survey_id = _clean_text(result.get("survey_id"))
            task_id = f"landscape:{survey_id}" if survey_id else ""
        if task_id:
            results_by_id[task_id] = result

    canonical: list[dict[str, Any]] = []
    provisional: list[dict[str, Any]] = []
    for observation in _normalize_observations(proposed):
        source_id = _clean_text(observation.get("source_analysis_id"))
        source = results_by_id.get(source_id)
        if not source:
            logger.warning(
                "Dropping landscape observation %s with unknown source %s.",
                observation.get("id"),
                source_id or "<missing>",
            )
            continue
        if source.get("phase") == "modality_readiness":
            logger.warning(
                "Dropping landscape observation %s sourced only from readiness task %s.",
                observation.get("id"),
                source_id,
            )
            continue
        status = _analysis_result_status(source)
        if status not in {"complete", "partial"}:
            continue

        source_domains = {
            _clean_text(domain_id).casefold()
            for domain_id in source.get("domain_ids") or []
            if _clean_text(domain_id)
        }
        domain_key = _clean_text(observation.get("domain")).casefold()
        if domain_key not in declared_domains or domain_key not in source_domains:
            logger.warning(
                "Dropping landscape observation %s whose domain %s is not bound to source %s.",
                observation.get("id"),
                observation.get("domain"),
                source_id,
            )
            continue

        allowed_artifacts = {
            _clean_text(value) for value in source.get("artifact_ids") or [] if _clean_text(value)
        }
        allowed_results = {
            _clean_text(value) for value in source.get("published_result_ids") or [] if _clean_text(value)
        }
        verified_artifacts = list(
            dict.fromkeys(
                value for value in observation.get("artifact_ids") or [] if value in allowed_artifacts
            )
        )
        verified_results = list(
            dict.fromkeys(
                value for value in observation.get("published_result_ids") or [] if value in allowed_results
            )
        )
        if not (verified_artifacts or verified_results):
            logger.warning(
                "Dropping landscape observation %s without evidence returned by source %s.",
                observation.get("id"),
                source_id,
            )
            continue

        bound = dict(observation)
        bound["domain"] = declared_domains[domain_key]
        bound["artifact_ids"] = verified_artifacts
        bound["published_result_ids"] = verified_results
        bound["source_analysis_id"] = source_id
        bound["source_survey_id"] = _clean_text(source.get("survey_id"))
        bound["evidence_status"] = status
        if status == "complete":
            canonical.append(bound)
        else:
            bound["provisional"] = True
            bound["provisional_reason"] = (
                "The source landscape worker completed only partially; this note is "
                "excluded from hypothesis generation."
            )
            provisional.append(bound)
    return canonical, provisional


def _landscape_breadth_gate(
    coverage_updates: list[dict[str, Any]],
    *,
    planned_surveys: list[dict[str, Any]] | None = None,
    results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Expose evidence-ready domains without making every planned survey a gate.

    A broad plan is deliberately ambitious.  Failed or unfinished branches stay
    visible as limitations, but they must not suppress hypotheses grounded in a
    different domain whose worker completed and published durable evidence.
    """
    declared = {
        _clean_text(item.get("domain_id")) for item in coverage_updates if _clean_text(item.get("domain_id"))
    }
    declared.update(
        _clean_text(value)
        for survey in planned_surveys or []
        if _clean_text(survey.get("phase")).lower() != "modality_readiness"
        for value in survey.get("domain_ids") or []
        if _clean_text(value)
    )
    settled = {_clean_text(item.get("domain_id")) for item in coverage_updates if item.get("breadth_settled")}
    coverage_eligible = {
        _clean_text(item.get("domain_id"))
        for item in coverage_updates
        if _clean_text(item.get("domain_id"))
        and _clean_text(item.get("status")).lower() in {"surveyed", "signal", "surveyed_no_clear_signal"}
    }
    eligible = set(coverage_eligible)
    completed_survey_ids: set[str] = set()
    if results is not None:
        eligible = set()
        for result in results:
            if _clean_text(result.get("phase")).lower() == "modality_readiness":
                continue
            if _analysis_result_status(result) != "complete":
                continue
            if not (
                result.get("artifact_ids") or result.get("published_result_ids") or result.get("artifacts")
            ):
                continue
            survey_id = _clean_text(result.get("survey_id"))
            if survey_id:
                completed_survey_ids.add(survey_id)
            eligible.update(
                _clean_text(value) for value in result.get("domain_ids") or [] if _clean_text(value)
            )
        eligible &= coverage_eligible & declared
    unresolved = sorted(declared - eligible)
    return {
        "passed": bool(eligible),
        "declared_domain_ids": sorted(declared),
        "settled_domain_ids": sorted(declared & settled),
        "hypothesis_eligible_domain_ids": sorted(eligible),
        "completed_survey_ids": sorted(completed_survey_ids),
        "missing_domain_ids": unresolved,
        "unresolved_domain_ids": unresolved,
    }


def _landscape_exploration_prompt(scope_map: dict[str, Any]) -> str:
    scope_json = json.dumps(scope_map, indent=2, sort_keys=True, default=str)
    return (
        "Phenotype landscape pass (Discovery round 0). Establish a broad experiment-appropriate landscape "
        "coverage before proposing narrow hypotheses or mechanisms. First read the canonical experimental design "
        "with get_experiment_design() and treat it as authoritative. Reuse accepted tracking, geometry, segmentation, "
        "and compatible derived artifacts. Do not start new tracking, segmentation, or GPU work during this pass. "
        "Independently determine the scientifically distinct questions supported by the experimental design and "
        "available data; treat candidate domains in the scope map as optional orientation rather than a checklist. "
        "Run compact animal-level observational surveys appropriate to the experiment. Measure broad patterns needed "
        "to evaluate the selected questions, including primary group "
        "patterns, effect magnitude and uncertainty, individual variation, relationships among available modalities, "
        "data coverage, and major negative or blocked results. Report measured patterns as observations, not biological "
        "hypotheses or latent-state conclusions. Use exact accepted geometry rather than bounding-box proxies. "
        "Do not chase isolated outliers, metric decorrelations, changepoints, or mechanisms until the broad landscape has "
        "been surveyed. Prefer continuous observables during landscape mapping; leave any necessary group-blind "
        "thresholded rule to the later operational-protocol compiler rather than blocking the domain or tuning it here. "
        "Publish compact per-assay results and reusable tables with publish_result() and "
        "register_derived_artifact(), using stable ids and explicit QA status. End with a concise survey-by-survey "
        "summary of what was examined and what broad signals were observed.\n\nSCOPE MAP:\n" + scope_json
    )


def _normalize_observations(value: Any) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(_list_of_dicts(value), start=1):
        observation = _clean_text(item.get("observation"))
        if not observation:
            continue
        observation_id = _clean_text(item.get("id")) or f"o{index}"
        key = observation_id.lower()
        if key in seen:
            continue
        seen.add(key)
        observations.append(
            {
                "id": observation_id,
                "assay": _clean_text(item.get("assay")),
                "domain": _clean_text(item.get("domain")),
                "observation": observation,
                "biological_relevance": _clean_text(item.get("biological_relevance")),
                "modalities": [
                    _clean_text(modality)
                    for modality in item.get("modalities") or []
                    if _clean_text(modality)
                ],
                "source_analysis_id": _clean_text(item.get("source_analysis_id")),
                "artifact_ids": [
                    _clean_text(artifact_id)
                    for artifact_id in item.get("artifact_ids") or []
                    if _clean_text(artifact_id)
                ],
                "published_result_ids": [
                    _clean_text(result_id)
                    for result_id in item.get("published_result_ids") or []
                    if _clean_text(result_id)
                ],
                "interpretation_limits": _clean_text(item.get("interpretation_limits")),
            }
        )
    return observations
