"""Reconcile competing explanations with the evidence for their predictions."""

from __future__ import annotations

import logging
from typing import Any

from core._discovery.closure import _hypothesis_closure_status
from core._discovery.config import (
    DISCOVERY_DIRECTIONAL_MODEL_VERDICTS,
    DISCOVERY_HYPOTHESIS_VERDICTS,
    DISCOVERY_MODEL_BOARD_LIVE_CAP,
    DISCOVERY_MODEL_BOARD_TOTAL_CAP,
    DISCOVERY_MODEL_PREDICTIONS_CAP,
)
from core._discovery.values import _clean_text, _list_of_dicts

logger = logging.getLogger(__name__)


def _normalize_model_board(
    models: list[dict[str, Any]],
    hypotheses: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Enforce the model-board contract: bounded, humble, manipulation-anchored."""
    known_hypotheses = (
        {
            _clean_text(item.get("id")).lower()
            for item in hypotheses
            if isinstance(item, dict) and _clean_text(item.get("id"))
        }
        if hypotheses is not None
        else None
    )
    normalized: dict[str, dict[str, Any]] = {}
    for item in models:
        if not isinstance(item, dict):
            continue
        entry = dict(item)
        entry_id = _clean_text(entry.get("id")) or f"m{len(normalized) + 1}"
        entry["id"] = entry_id
        status = _clean_text(entry.get("status")).lower()
        if status == "active":
            status = "viable"
        entry["status"] = (
            status if status in {"viable", "provisionally_leading", "weakened", "retired"} else "viable"
        )
        account_type = _clean_text(entry.get("account_type")).lower()
        entry["account_type"] = (
            account_type if account_type in {"biological", "deflationary"} else "biological"
        )
        normalization_warnings = [
            _clean_text(value) for value in entry.get("normalization_warnings") or [] if _clean_text(value)
        ]
        for field in ("explains", "depends_on_hypotheses"):
            values = [_clean_text(value) for value in entry.get(field) or [] if _clean_text(value)]
            if known_hypotheses is not None:
                invalid = [value for value in values if value.lower() not in known_hypotheses]
                values = [value for value in values if value.lower() in known_hypotheses]
                if invalid:
                    normalization_warnings.append(f"Dropped unknown {field} ids: {', '.join(invalid[:8])}")
            entry[field] = list(dict.fromkeys(values))
        predictions: list[dict[str, Any]] = []
        for prediction in _list_of_dicts(entry.get("discriminating_predictions")):
            hypothesis_id = _clean_text(prediction.get("hypothesis_id"))
            if (
                hypothesis_id
                and known_hypotheses is not None
                and hypothesis_id.lower() not in known_hypotheses
            ):
                normalization_warnings.append(f"Dropped unknown prediction hypothesis id: {hypothesis_id}")
                hypothesis_id = ""
            predicted_verdict = _clean_text(prediction.get("predicted_verdict")).lower()
            if predicted_verdict == "refuted":
                predicted_verdict = "contradicted"
            elif predicted_verdict == "undecided":
                predicted_verdict = "untested"
            if predicted_verdict not in DISCOVERY_HYPOTHESIS_VERDICTS:
                predicted_verdict = "untested"
            predictions.append(
                {
                    **prediction,
                    "hypothesis_id": hypothesis_id,
                    "predicted_verdict": predicted_verdict,
                }
            )
        entry["discriminating_predictions"] = predictions[:DISCOVERY_MODEL_PREDICTIONS_CAP]
        entry["normalization_warnings"] = list(dict.fromkeys(normalization_warnings))[:12]
        if entry["status"] != "retired":
            has_gap = any(_clean_text(value) for value in entry.get("unexplained") or [])
            if (
                not _clean_text(entry.get("account"))
                or not _clean_text(entry.get("manipulation_link"))
                or not has_gap
            ):
                logger.warning(
                    "Dropping model account %s: live accounts require an account "
                    "statement, a manipulation link, and at least one unexplained item",
                    entry_id,
                )
                continue
        normalized[entry_id.lower()] = entry
    entries = list(normalized.values())
    live = [entry for entry in entries if entry["status"] != "retired"]
    retired = [entry for entry in entries if entry["status"] == "retired"]
    if len(live) > DISCOVERY_MODEL_BOARD_LIVE_CAP:
        logger.warning(
            "Model board capped to %d live accounts (%d proposed)",
            DISCOVERY_MODEL_BOARD_LIVE_CAP,
            len(live),
        )
        live = live[:DISCOVERY_MODEL_BOARD_LIVE_CAP]
    entries = (live + retired)[:DISCOVERY_MODEL_BOARD_TOTAL_CAP]
    live_by_id = {
        _clean_text(entry.get("id")).lower(): entry for entry in entries if entry.get("status") != "retired"
    }
    for entry in live_by_id.values():
        entry_id = _clean_text(entry.get("id")).lower()
        rival_id = _clean_text(entry.get("rival_of")).lower()
        if rival_id == entry_id or rival_id not in live_by_id:
            entry["rival_of"] = ""
            continue
        rival = live_by_id[rival_id]
        rival_target = _clean_text(rival.get("rival_of")).lower()
        if rival_target in {"", entry_id}:
            rival["rival_of"] = entry["id"]
        else:
            # The rival is already paired with a different account. Preserve
            # that reciprocal pair and clear this conflicting one-way edge.
            entry["rival_of"] = ""
    return entries


def _retire_models_with_contradicted_dependencies(
    board: list[dict[str, Any]], hypotheses: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    contradicted = {
        _clean_text(item.get("id")).lower()
        for item in hypotheses
        if isinstance(item, dict) and _clean_text(item.get("verdict")).lower() == "contradicted"
    }
    for entry in board:
        if entry.get("status") == "retired":
            continue
        broken = sorted(
            _clean_text(value)
            for value in entry.get("depends_on_hypotheses") or []
            if _clean_text(value).lower() in contradicted
        )
        if broken:
            entry["status"] = "retired"
            entry["retirement_reason"] = "depends on contradicted hypothesis " + ", ".join(broken)
    return board


def _hypothesis_directional_verdict(hypothesis: dict[str, Any]) -> str:
    """Map a hypothesis onto the direction its evidence currently favors."""

    verdict = _clean_text(hypothesis.get("verdict")).lower()
    if verdict in {"supported", "partially_supported"}:
        return "supported"
    if verdict == "contradicted":
        return "contradicted"
    if verdict in {"not_supported", "confounded"}:
        return ""
    directional = _clean_text(hypothesis.get("directional_status")).lower()
    if directional == "supports_prediction":
        return "supported"
    if directional == "contradicts_prediction":
        return "contradicted"
    return ""


def _score_model_consistency(
    board: list[dict[str, Any]],
    hypotheses: list[dict[str, Any]],
    round_index: int,
) -> list[dict[str, Any]]:
    """Score only directional outcomes and derive live status from those counts."""
    decided: dict[str, str] = {}
    provisional: set[str] = set()
    for item in hypotheses:
        if not isinstance(item, dict):
            continue
        key = _clean_text(item.get("id")).lower()
        direction = _hypothesis_directional_verdict(item)
        if not key or not direction:
            continue
        decided[key] = direction
        if not (
            _hypothesis_closure_status(item) == "closed_evidence"
            and _clean_text(item.get("verdict")).lower() in DISCOVERY_DIRECTIONAL_MODEL_VERDICTS
        ):
            provisional.add(key)
    for entry in board:
        covered = {_clean_text(value).lower() for value in entry.get("explains") or [] if _clean_text(value)}
        directional: dict[str, str] = {}
        contradictory: set[str] = set()
        for item in _list_of_dicts(entry.get("discriminating_predictions")):
            hypothesis_id = _clean_text(item.get("hypothesis_id")).lower()
            predicted = _clean_text(item.get("predicted_verdict")).lower()
            if hypothesis_id not in decided or predicted not in DISCOVERY_DIRECTIONAL_MODEL_VERDICTS:
                continue
            prior = directional.get(hypothesis_id)
            if prior is not None and prior != predicted:
                contradictory.add(hypothesis_id)
            else:
                directional[hypothesis_id] = predicted
        for hypothesis_id in contradictory:
            directional.pop(hypothesis_id, None)
        consistent = sum(
            1 for hypothesis_id, verdict in directional.items() if decided[hypothesis_id] == verdict
        )
        entry["consistency"] = {
            "directional_covered": len(covered & set(decided)),
            "directionally_tested": len(directional),
            "directionally_consistent": consistent,
            "directionally_inconsistent": len(directional) - consistent,
            "provisional_tested": len(set(directional) & provisional),
            "directional_total": len(decided),
            "round": round_index,
        }
        if entry.get("status") != "retired":
            entry["status"] = (
                "weakened" if entry["consistency"]["directionally_inconsistent"] > 0 else "viable"
            )

    viable = [entry for entry in board if entry.get("status") == "viable"]
    ranked = sorted(
        viable,
        key=lambda item: (
            int((item.get("consistency") or {}).get("directionally_consistent") or 0),
            int((item.get("consistency") or {}).get("directionally_tested") or 0),
        ),
        reverse=True,
    )
    if ranked:
        leader_score = int((ranked[0].get("consistency") or {}).get("directionally_consistent") or 0)
        runner_up_score = (
            int((ranked[1].get("consistency") or {}).get("directionally_consistent") or 0)
            if len(ranked) > 1
            else 0
        )
        if leader_score > 0 and leader_score > runner_up_score:
            ranked[0]["status"] = "provisionally_leading"
    return board
