"""Read and apply closure decisions, including verdicts from older saved runs."""

from __future__ import annotations

from typing import Any

from core._discovery.config import (
    DISCOVERY_CLOSURE_NOTE_MAX_CHARS,
    DISCOVERY_HYPOTHESIS_CLOSURE_STATUSES,
    DISCOVERY_TERMINAL_HYPOTHESIS_VERDICTS,
)
from core._discovery.values import _clean_text


def _hypothesis_closure_status(hypothesis: dict[str, Any]) -> str:
    explicit = _clean_text(hypothesis.get("closure_status")).lower()
    if explicit in DISCOVERY_HYPOTHESIS_CLOSURE_STATUSES:
        return explicit
    verdict = _clean_text(hypothesis.get("verdict")).lower()
    if verdict in DISCOVERY_TERMINAL_HYPOTHESIS_VERDICTS:
        return "closed_evidence"
    return "open"


def _hypothesis_is_closed(hypothesis: dict[str, Any]) -> bool:
    return _hypothesis_closure_status(hypothesis).startswith("closed_")


def _close_hypothesis(hypothesis: dict[str, Any], status: str, reason: str, *, round_index: int = 0) -> None:
    if status not in {"closed_evidence", "closed_design", "closed_budget"}:
        raise ValueError(f"Invalid closed hypothesis status: {status}")
    hypothesis["closure_status"] = status
    hypothesis["closure_reason"] = _clean_text(reason)[:DISCOVERY_CLOSURE_NOTE_MAX_CHARS]
    if round_index:
        hypothesis["closure_round"] = int(round_index)
