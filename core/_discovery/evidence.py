"""Bind evidence and reviewed verdicts to their scientific decisions."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from core._discovery.closure import _close_hypothesis, _hypothesis_closure_status
from core._discovery.config import (
    DISCOVERY_CONFIDENCE_LEVELS,
    DISCOVERY_EVIDENCE_DIRECTIONS,
    DISCOVERY_EVIDENCE_NOTE_MAX_CHARS,
    DISCOVERY_HYPOTHESIS_VERDICTS,
    DISCOVERY_REVIEW_POLICY_CAP,
    DISCOVERY_TERMINAL_HYPOTHESIS_VERDICTS,
)
from core._discovery.definitions import _missing_required_decision_components
from core._discovery.outcomes import _analysis_result_status
from core._discovery.tasks import _contract_positive_float
from core._discovery.values import _clamp_int, _clean_text, _list_of_dicts

logger = logging.getLogger(__name__)


def _director_evidence_context(
    state: dict[str, Any],
    analysis_data: dict[str, Any],
    hypotheses: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build a bounded, provenance-resolved evidence bundle for adjudication."""

    from core import state_store

    observations_by_id = {
        _clean_text(item.get("id")).casefold(): item
        for item in state.get("observations") or []
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    published_by_id = {
        _clean_text(item.get("id")).casefold(): item
        for item in state_store.read_memory(analysis_data).get("python_repl_results") or []
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    run_dir = _clean_text(state.get("run_dir"))
    imported_results_path = Path(run_dir) / "imported_landscape_results.json" if run_dir else None
    if imported_results_path is not None and imported_results_path.is_file():
        try:
            imported_results = _list_of_dicts(json.loads(imported_results_path.read_text(encoding="utf-8")))
        except (OSError, TypeError, ValueError):
            imported_results = []
        for item in imported_results:
            item_id = _clean_text(item.get("id")).casefold()
            if item_id:
                published_by_id.setdefault(item_id, item)
    tasks = [
        item
        for item in state.get("analysis_tasks") or []
        if isinstance(item, dict) and _clean_text(item.get("id"))
    ]
    bundles: list[dict[str, Any]] = []
    for hypothesis in hypotheses:
        hypothesis_id = _clean_text(hypothesis.get("id"))
        if not hypothesis_id:
            continue
        origin_observations = [
            observations_by_id[key]
            for key in (
                _clean_text(value).casefold() for value in hypothesis.get("origin_observation_ids") or []
            )
            if key in observations_by_id
        ]
        hypothesis_tasks = [
            task
            for task in tasks
            if hypothesis_id.casefold()
            in {_clean_text(value).casefold() for value in task.get("hypothesis_ids") or []}
            and isinstance(task.get("result"), dict)
        ]
        published_ids = list(
            dict.fromkeys(
                [
                    _clean_text(value)
                    for observation in origin_observations
                    for value in observation.get("published_result_ids") or []
                    if _clean_text(value)
                ]
                + [
                    _clean_text(value)
                    for task in hypothesis_tasks
                    for value in (task.get("result") or {}).get("published_result_ids") or []
                    if _clean_text(value)
                ]
            )
        )
        bundles.append(
            {
                "hypothesis_id": hypothesis_id,
                "origin_observations": [
                    {
                        "id": item.get("id"),
                        "observation": _clean_text(item.get("observation"))[:1200],
                        "biological_relevance": _clean_text(item.get("biological_relevance"))[:600],
                        "interpretation_limits": _clean_text(item.get("interpretation_limits"))[:600],
                        "artifact_ids": list(item.get("artifact_ids") or []),
                        "published_result_ids": list(item.get("published_result_ids") or []),
                    }
                    for item in origin_observations[:4]
                ],
                "analysis_result_refs": [
                    {
                        "task_id": _clean_text(task.get("id")),
                        "status": _analysis_result_status(task.get("result") or {}),
                        "published_result_ids": list(
                            (task.get("result") or {}).get("published_result_ids") or []
                        ),
                        "artifact_ids": list((task.get("result") or {}).get("artifact_ids") or []),
                    }
                    for task in hypothesis_tasks[:8]
                ],
                "published_results": [
                    {
                        "id": record.get("id"),
                        "title": record.get("title"),
                        "status": record.get("status"),
                        "facts": _bounded_evidence_value(record.get("facts") or {}),
                        "metrics": _bounded_evidence_value(record.get("metrics") or {}),
                        "data": _bounded_evidence_value(record.get("data") or {}),
                        "table": _bounded_evidence_value(record.get("table") or {}),
                        "notes": _bounded_evidence_value(list(record.get("notes") or [])[:5]),
                    }
                    for published_id in published_ids[:8]
                    if isinstance(record := published_by_id.get(published_id.casefold()), dict)
                ],
            }
        )
    return bundles


def _bounded_evidence_value(value: Any, *, depth: int = 0) -> Any:
    """Keep targeted evidence structured without recreating an unbounded payload."""

    if depth >= 3:
        return _clean_text(value)[:400]
    if isinstance(value, dict):
        return {
            _clean_text(key)[:80]: _bounded_evidence_value(item, depth=depth + 1)
            for key, item in list(value.items())[:16]
            if _clean_text(key)
        }
    if isinstance(value, (list, tuple)):
        return [_bounded_evidence_value(item, depth=depth + 1) for item in list(value)[:12]]
    if isinstance(value, str):
        return value[:600]
    return value


def _normalize_evidence_entries(value: Any) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for item in _list_of_dicts(value):
        direction = _clean_text(item.get("direction")).lower()
        if direction not in DISCOVERY_EVIDENCE_DIRECTIONS:
            direction = "mixed"
        entries.append(
            {
                "round": _clamp_int(item.get("round"), 0, minimum=0),
                "direction": direction,
                "note": _clean_text(item.get("note"))[:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS],
                "evidence_tier": (
                    _clean_text(item.get("evidence_tier")).lower()
                    if _clean_text(item.get("evidence_tier")).lower()
                    in {"exploratory_same_data", "held_out", "independent_replication"}
                    else "exploratory_same_data"
                ),
                "directional_status": (
                    _clean_text(item.get("directional_status")).lower()
                    if _clean_text(item.get("directional_status")).lower()
                    in {
                        "supports_prediction",
                        "contradicts_prediction",
                        "unresolved",
                    }
                    else "supports_prediction"
                    if direction == "supports"
                    else "contradicts_prediction"
                    if direction == "contradicts"
                    else "unresolved"
                ),
                "meaningfulness_status": (
                    _clean_text(item.get("meaningfulness_status")).lower()
                    if _clean_text(item.get("meaningfulness_status")).lower()
                    in {
                        "above_threshold",
                        "inside_null_region",
                        "unresolved",
                        "not_prespecified",
                    }
                    else "unresolved"
                ),
            }
        )
    return entries


def _guard_evidence_updates_for_decision_components(
    state: dict[str, Any],
    updates: list[dict[str, Any]],
    analyses: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Prevent terminal adjudication while the frozen closure contract is incomplete."""

    contracts_by_hypothesis: dict[str, dict[str, Any]] = {}
    for analysis in analyses:
        contract = analysis.get("decision_contract")
        if not isinstance(contract, dict):
            continue
        for hypothesis_id in analysis.get("hypothesis_ids") or [analysis.get("hypothesis_id")]:
            key = _clean_text(hypothesis_id).casefold()
            if key:
                contracts_by_hypothesis[key] = contract
    # A coordinator verdict cannot promote same-data analysis into replication.
    source_tiers: dict[str, set[str]] = {}
    for analysis in analyses:
        for hypothesis_id in analysis.get("hypothesis_ids") or [analysis.get("hypothesis_id")]:
            source_tiers.setdefault(_clean_text(hypothesis_id).casefold(), set()).add(
                _clean_text(analysis.get("evidence_tier")) or "exploratory_same_data"
            )
    guarded: list[dict[str, Any]] = []
    component_blocked: set[str] = set()
    terminal_verdicts = DISCOVERY_HYPOTHESIS_VERDICTS - {"untested"}
    for raw in updates:
        update = dict(raw)
        key = _clean_text(update.get("hypothesis_id")).casefold()
        requested_tier = _clean_text(update.get("evidence_tier"))
        if requested_tier in {
            "held_out",
            "independent_replication",
        } and requested_tier not in source_tiers.get(key, set()):
            update["evidence_tier"] = "exploratory_same_data"
            update["note"] = (
                _clean_text(update.get("note"))
                + " This analysis reuses discovery data; no independently documented validation supports a stronger evidence tier."
            ).strip()
        contract = contracts_by_hypothesis.get(key) or {}
        if (
            _clean_text(update.get("meaningfulness_status")).lower() in {"", "unresolved"}
            and contract
            and _contract_positive_float(contract, "smallest_meaningful_effect") is None
        ):
            update["meaningfulness_status"] = "not_prespecified"
        if not _clean_text(update.get("directional_status")):
            direction = _clean_text(update.get("direction")).lower()
            update["directional_status"] = (
                "supports_prediction"
                if direction == "supports"
                else "contradicts_prediction"
                if direction == "contradicts"
                else "unresolved"
            )
        missing = _missing_required_decision_components(state, key)
        if missing and _clean_text(update.get("verdict")).lower() in terminal_verdicts:
            component_blocked.add(key)
            update["verdict"] = "inconclusive"
            missing_ids = ", ".join(
                f"{item['definition_term']}::{item['component_id']}" for item in missing[:6]
            )
            update["note"] = (
                _clean_text(update.get("note"))
                + " Terminal adjudication was deferred because frozen decision "
                + f"component(s) remain incomplete: {missing_ids}."
            ).strip()
        guarded.append(update)
    return guarded, component_blocked


def _apply_evidence_updates(
    hypotheses: list[dict[str, Any]],
    updates: list[dict[str, Any]],
    round_index: int,
) -> None:
    by_id = {
        _clean_text(item.get("id")).lower(): item
        for item in hypotheses
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    for update in updates:
        target = by_id.get(_clean_text(update.get("hypothesis_id")).lower())
        if target is None:
            continue
        if isinstance(update.get("scientific_review_issues"), list):
            target["scientific_review_issues"] = list(update["scientific_review_issues"])
        direction = _clean_text(update.get("direction")).lower()
        if direction in DISCOVERY_EVIDENCE_DIRECTIONS:
            evidence = target.get("evidence")
            if not isinstance(evidence, list):
                evidence = []
                target["evidence"] = evidence
            evidence.append(
                {
                    "round": round_index,
                    "direction": direction,
                    "note": _clean_text(update.get("note"))[:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS],
                    "evidence_tier": (
                        _clean_text(update.get("evidence_tier")).lower()
                        if _clean_text(update.get("evidence_tier")).lower()
                        in {"exploratory_same_data", "held_out", "independent_replication"}
                        else "exploratory_same_data"
                    ),
                    "directional_status": (
                        _clean_text(update.get("directional_status")).lower()
                        if _clean_text(update.get("directional_status")).lower()
                        in {
                            "supports_prediction",
                            "contradicts_prediction",
                            "unresolved",
                        }
                        else "unresolved"
                    ),
                    "meaningfulness_status": (
                        _clean_text(update.get("meaningfulness_status")).lower()
                        if _clean_text(update.get("meaningfulness_status")).lower()
                        in {
                            "above_threshold",
                            "inside_null_region",
                            "unresolved",
                            "not_prespecified",
                        }
                        else "unresolved"
                    ),
                }
            )
            target["directional_status"] = evidence[-1]["directional_status"]
            target["meaningfulness_status"] = evidence[-1]["meaningfulness_status"]
        verdict = _clean_text(update.get("verdict")).lower()
        if verdict in DISCOVERY_HYPOTHESIS_VERDICTS:
            target["verdict"] = verdict
            if verdict != "untested":
                decisive_rounds = [
                    int(value)
                    for value in target.get("decisive_evidence_rounds") or []
                    if isinstance(value, int) or str(value).isdigit()
                ]
                if round_index not in decisive_rounds:
                    decisive_rounds.append(round_index)
                    target["decisive_evidence_count"] = int(target.get("decisive_evidence_count") or 0) + 1
                target["decisive_evidence_rounds"] = sorted(set(decisive_rounds))
            if verdict == "inconclusive":
                target["closure_status"] = "awaiting_triage"
                target["closure_reason"] = ""
            elif verdict == "untested":
                target["closure_status"] = "open"
            else:
                _close_hypothesis(
                    target,
                    "closed_evidence",
                    f"Director adjudicated the hypothesis as {verdict}.",
                    round_index=round_index,
                )
        confidence = _clean_text(update.get("confidence")).lower()
        if confidence in DISCOVERY_CONFIDENCE_LEVELS:
            target["confidence"] = confidence


def _evidence_ledger(hypotheses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ledger: list[dict[str, Any]] = []
    for item in hypotheses:
        if not isinstance(item, dict):
            continue
        hypothesis_id = _clean_text(item.get("id"))
        if not hypothesis_id:
            continue
        ledger.append(
            {
                "id": hypothesis_id,
                "theme_id": _clean_text(item.get("theme_id")),
                "parent_id": _clean_text(item.get("parent_id")),
                "origin": _clean_text(item.get("origin")) or "landscape_generated",
                "estimand_type": _clean_text(item.get("estimand_type")),
                "goal_alignment": _clean_text(item.get("goal_alignment")),
                "deflationary_status": _clean_text(item.get("deflationary_status")),
                "verdict": _clean_text(item.get("verdict")).lower() or "untested",
                "closure_status": _hypothesis_closure_status(item),
                "closure_reason": _clean_text(item.get("closure_reason")),
                "confidence": _clean_text(item.get("confidence")).lower() or "low",
                "directional_status": _clean_text(item.get("directional_status")).lower() or "unresolved",
                "meaningfulness_status": _clean_text(item.get("meaningfulness_status")).lower()
                or "unresolved",
                "decisive_evidence_count": int(item.get("decisive_evidence_count") or 0),
                "evidence_tiers": list(
                    dict.fromkeys(
                        _clean_text(evidence.get("evidence_tier"))
                        for evidence in item.get("evidence") or []
                        if isinstance(evidence, dict) and _clean_text(evidence.get("evidence_tier"))
                    )
                ),
            }
        )
    return ledger


_VERDICT_WEAKENING_TRANSITIONS = {
    "supported": {"partially_supported", "inconclusive", "confounded"},
    "partially_supported": {"inconclusive", "confounded"},
    "contradicted": {"not_supported", "inconclusive", "confounded"},
    "not_supported": {"inconclusive", "confounded"},
    "confounded": {"inconclusive"},
}


def _published_result_ids(analysis_data: dict[str, Any]) -> set[str]:
    from core import state_store

    return {
        _clean_text(item.get("id")).casefold()
        for item in state_store.read_memory(analysis_data).get("python_repl_results") or []
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }


def _apply_verdict_reconciliation(
    hypotheses: list[dict[str, Any]],
    entries: list[dict[str, Any]],
    *,
    published_result_ids: set[str],
) -> None:
    by_id = {
        _clean_text(item.get("id")).lower(): item
        for item in hypotheses
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    for entry in entries:
        target = by_id.get(_clean_text(entry.get("id")).lower())
        if target is None:
            continue
        verdict = _clean_text(entry.get("final_verdict")).lower()
        if verdict not in DISCOVERY_HYPOTHESIS_VERDICTS:
            continue
        if target.get("scientific_review_issues") and verdict not in {"inconclusive", "untested"}:
            logger.warning(
                "Synthesis cannot override unresolved scientific review defects for %s", target.get("id")
            )
            continue
        current = _clean_text(target.get("verdict")).lower() or "untested"
        if verdict == current:
            continue
        reason = _clean_text(entry.get("reason"))[:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS]
        if not reason:
            logger.warning(
                "Ignoring synthesis verdict change for %s without a reason.",
                target.get("id"),
            )
            continue
        weakening = verdict in _VERDICT_WEAKENING_TRANSITIONS.get(current, set())
        cited_ids = {
            _clean_text(value).casefold()
            for value in entry.get("published_result_ids") or []
            if _clean_text(value)
        }
        resolved_ids = sorted(cited_ids & published_result_ids)
        if not weakening and not resolved_ids:
            logger.warning(
                "Ignoring synthesis verdict strengthening/reversal for %s without "
                "a resolvable published result id.",
                target.get("id"),
            )
            continue
        target["verdict"] = verdict
        target["verdict_overturn_reason"] = reason
        if resolved_ids:
            target["verdict_overturn_published_result_ids"] = resolved_ids
        if verdict in DISCOVERY_TERMINAL_HYPOTHESIS_VERDICTS:
            _close_hypothesis(
                target,
                "closed_evidence",
                reason,
            )
        elif _hypothesis_closure_status(target) == "closed_evidence":
            target["closure_status"] = "awaiting_triage"
            target["closure_reason"] = reason


def _merge_review_policy(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
    round_index: int,
) -> list[dict[str, Any]]:
    """Fold durable adjudication constraints into a bounded planning-policy ledger."""

    def norm(text: Any) -> str:
        return " ".join(_clean_text(text).lower().split())

    merged: dict[str, dict[str, Any]] = {}
    for item in existing:
        if not isinstance(item, dict):
            continue
        key = norm(item.get("constraint"))
        if key:
            merged[key] = dict(item)
    for item in incoming:
        if not isinstance(item, dict):
            continue
        constraint = _clean_text(item.get("constraint"))
        key = norm(constraint)
        if not key:
            continue
        if key in merged:
            entry = merged[key]
            entry["times_raised"] = int(entry.get("times_raised") or 1) + 1
            entry["last_round"] = round_index
            if not _clean_text(entry.get("applies_to")):
                entry["applies_to"] = _clean_text(item.get("applies_to"))
        else:
            merged[key] = {
                "id": _clean_text(item.get("id")),
                "constraint": constraint[:400],
                "applies_to": _clean_text(item.get("applies_to")),
                "first_round": round_index,
                "last_round": round_index,
                "times_raised": 1,
            }
    entries = sorted(
        merged.values(),
        key=lambda e: (
            -int(e.get("times_raised") or 1),
            -int(e.get("last_round") or 0),
        ),
    )[:DISCOVERY_REVIEW_POLICY_CAP]
    seen_ids: set[str] = set()
    for index, entry in enumerate(entries, 1):
        entry_id = _clean_text(entry.get("id"))
        if not entry_id or entry_id.lower() in seen_ids:
            entry_id = f"sc{index}"
        entry["id"] = entry_id
        seen_ids.add(entry_id.lower())
    return entries
