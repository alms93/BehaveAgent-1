"""Open, close and revisit hypotheses as prerequisites and evidence change."""

from __future__ import annotations

import logging
import re
from typing import Any

from core._discovery.closure import (
    _close_hypothesis,
    _hypothesis_closure_status,
    _hypothesis_is_closed,
)
from core._discovery.config import (
    DISCOVERY_MAX_DECISIVE_EVIDENCE_UPDATES,
)
from core._discovery.deflation import (
    _DEFLATION_HOLD_REASONS,
    _DEFLATIONARY_HOLD_VERDICTS,
)
from core._discovery.outcomes import _compact_analysis_result
from core._discovery.tasks import (
    _compact_decision_contract,
    _task_decision_role,
)
from core._discovery.values import _clean_text

logger = logging.getLogger(__name__)


def _apply_closure_updates(
    hypotheses: list[dict[str, Any]],
    updates: list[dict[str, Any]],
    round_index: int,
    *,
    adjudicated_hypothesis_ids: set[str],
    triaged_hypothesis_ids: set[str],
    component_blocked_hypothesis_ids: set[str] | None = None,
    deflation_pending_hypothesis_ids: set[str] | dict[str, str] | None = None,
    validation: str = "strict",
) -> None:
    by_id = {
        _clean_text(item.get("id")).casefold(): item
        for item in hypotheses
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    adjudicated = {
        _clean_text(value).casefold() for value in adjudicated_hypothesis_ids if _clean_text(value)
    }
    triaged = {_clean_text(value).casefold() for value in triaged_hypothesis_ids if _clean_text(value)}
    component_blocked = {
        _clean_text(value).casefold()
        for value in component_blocked_hypothesis_ids or set()
        if _clean_text(value)
    }
    touched: set[str] = set()
    for key in component_blocked:
        target = by_id.get(key)
        if target is None:
            continue
        target["closure_status"] = "open"
        target["closure_reason"] = "A frozen required decision component remains incomplete."
        target["followup_kind"] = "same_estimand"
        touched.add(key)
    deflation_held: set[str] = set()
    if isinstance(deflation_pending_hypothesis_ids, dict):
        hold_reasons = {
            _clean_text(key).casefold(): _clean_text(reason)
            for key, reason in deflation_pending_hypothesis_ids.items()
            if _clean_text(key)
        }
    else:
        hold_reasons = {
            _clean_text(value).casefold(): ""
            for value in deflation_pending_hypothesis_ids or set()
            if _clean_text(value)
        }
    for key, reason in hold_reasons.items():
        if key in component_blocked:
            continue
        target = by_id.get(key)
        if target is None:
            continue
        if _clean_text(target.get("verdict")).lower() not in _DEFLATIONARY_HOLD_VERDICTS:
            continue
        target["closure_status"] = "open"
        target["closure_reason"] = reason or _DEFLATION_HOLD_REASONS["scheduled"]
        target["followup_kind"] = "same_estimand"
        deflation_held.add(key)
        touched.add(key)
    for update in updates:
        key = _clean_text(update.get("hypothesis_id")).casefold()
        target = by_id.get(key)
        if target is None or key in component_blocked or key in deflation_held:
            continue
        status = _clean_text(update.get("closure_status")).lower()
        reason = _clean_text(update.get("reason"))
        followup_kind = _clean_text(update.get("followup_kind")).lower()
        if status == "open":
            if key not in adjudicated or _clean_text(target.get("verdict")).lower() != "inconclusive":
                continue
            if validation == "exploratory" and (not reason or followup_kind != "same_estimand"):
                _close_hypothesis(
                    target,
                    "closed_evidence",
                    "The primary exploratory estimate is complete but inconclusive.",
                    round_index=round_index,
                )
                touched.add(key)
                continue
            if int(target.get("decisive_evidence_count") or 0) >= (DISCOVERY_MAX_DECISIVE_EVIDENCE_UPDATES):
                _close_hypothesis(
                    target,
                    "closed_evidence",
                    "The bounded same-data decisive follow-up was exhausted.",
                    round_index=round_index,
                )
            else:
                target["closure_status"] = "open"
                target["closure_reason"] = reason
                target["followup_kind"] = (
                    followup_kind
                    if followup_kind in {"same_estimand", "child_hypothesis"}
                    else "same_estimand"
                )
            touched.add(key)
            continue
        if status == "closed_budget":
            logger.warning(
                "Ignoring director-owned closed_budget transition for hypothesis %s.",
                target.get("id"),
            )
            continue
        if status == "closed_evidence":
            if key not in adjudicated or _clean_text(target.get("verdict")).lower() == "untested":
                continue
            _close_hypothesis(
                target,
                status,
                reason or "This round produced an adjudicated evidentiary verdict.",
                round_index=round_index,
            )
            touched.add(key)
            continue
        if status == "closed_design" and key in triaged:
            _close_hypothesis(
                target,
                status,
                reason or "A recorded design-triage decision closed this hypothesis.",
                round_index=round_index,
            )
            touched.add(key)

    # A malformed/omitted closure response must not recreate the old one-shot
    # behavior. Allow one follow-up by default, then close deterministically.
    for key, target in by_id.items():
        if (
            key not in adjudicated
            or key in touched
            or _hypothesis_closure_status(target) != "awaiting_triage"
        ):
            continue
        if validation == "exploratory":
            _close_hypothesis(
                target,
                "closed_evidence",
                "The primary exploratory estimate is complete but inconclusive.",
                round_index=round_index,
            )
            continue
        if int(target.get("decisive_evidence_count") or 0) >= (DISCOVERY_MAX_DECISIVE_EVIDENCE_UPDATES):
            _close_hypothesis(
                target,
                "closed_evidence",
                "The bounded same-data decisive follow-up was exhausted.",
                round_index=round_index,
            )
        else:
            target["closure_status"] = "open"
            target["closure_reason"] = "One bounded same-estimand follow-up may still change the verdict."
            target["followup_kind"] = "same_estimand"


def _task_holds_unadjudicated_result(task: dict[str, Any]) -> bool:
    """Keep a decisive result eligible for review even if artifact registration failed."""

    if not isinstance(task, dict) or _task_decision_role(task) != "decisive":
        return False
    result = task.get("result") if isinstance(task.get("result"), dict) else {}
    status = _clean_text(task.get("status")).lower()
    if status == "partial":
        return bool(
            (result.get("published_result_ids") or result.get("artifact_ids"))
            and result.get("completion_contract_issues")
            and not result.get("error")
            and _clean_text(result.get("evidence_disposition")).lower() != "protocol_blocked"
        )
    if status == "complete":
        return bool(
            _clean_text(result.get("evidence_disposition")).lower() == "eligible"
            and not result.get("adjudicated_round")
            and (result.get("contract_reconciled") or result.get("contract_recovered_on_resume"))
        )
    return False


def _apply_design_triage_closure(
    hypotheses: list[dict[str, Any]],
    triage: list[dict[str, Any]],
    round_index: int,
    *,
    tasks: list[dict[str, Any]] | None = None,
) -> None:
    by_id = {
        _clean_text(item.get("id")).casefold(): item
        for item in hypotheses
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    holding: dict[str, str] = {}
    for task in tasks or []:
        if _task_holds_unadjudicated_result(task):
            for value in task.get("hypothesis_ids") or []:
                holding.setdefault(_clean_text(value).casefold(), _clean_text(task.get("id")))
    for entry in triage:
        key = _clean_text(entry.get("hypothesis_id")).casefold()
        target = by_id.get(key)
        if target is None:
            continue
        if key in holding:
            target["closure_held_for_result"] = holding[key]
            continue
        _close_hypothesis(
            target,
            "closed_design",
            _clean_text(entry.get("reason")) or "The realized design cannot resolve this hypothesis.",
            round_index=round_index,
        )


def _reconciled_decisive_analyses(
    state: dict[str, Any], round_index: int, current: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return decisive results that became complete only after reconciliation.

    Reconciliation repairs registration after the worker's round has ended,
    so the director never saw those results. They join this round's analyses
    once, marked with the round that adjudicates them.
    """

    seen = {_clean_text(item.get("task_id")).casefold() for item in current if isinstance(item, dict)}
    entries: list[dict[str, Any]] = []
    for task in state.get("analysis_tasks") or []:
        if not isinstance(task, dict) or _task_decision_role(task) != "decisive":
            continue
        result = task.get("result") if isinstance(task.get("result"), dict) else {}
        task_id = _clean_text(task.get("id"))
        if (
            _clean_text(task.get("status")).lower() != "complete"
            or not (result.get("contract_reconciled") or result.get("contract_recovered_on_resume"))
            or result.get("adjudicated_round")
            or task_id.casefold() in seen
        ):
            continue
        result["adjudicated_round"] = round_index
        hypothesis_ids = list(task.get("hypothesis_ids") or [])
        entries.append(
            {
                "task_id": task_id,
                "hypothesis_ids": hypothesis_ids,
                "hypothesis_id": hypothesis_ids[0] if hypothesis_ids else "",
                "prompt": "",
                "result": dict(result),
                "decision_contract": _compact_decision_contract(task),
                "evidence_tier": "exploratory_same_data",
                "contract_reconciled": True,
            }
        )
    return entries


def _failed_applicability_blockers(state: dict[str, Any], *, limit: int = 20) -> list[dict[str, Any]]:
    """Return the full reasons for failed preflights so the compiler can recognize recurring blockers."""

    records = [
        item
        for item in state.get("definition_preflights") or []
        if isinstance(item, dict) and _clean_text(item.get("status")).lower() == "failed"
    ]
    return [
        {
            "term": _clean_text(item.get("term")),
            "hypothesis_ids": list(item.get("hypothesis_ids") or []),
            "round": int(item.get("round") or 0),
            "blocker": _clean_text((item.get("result") or {}).get("summary"))[:1200],
        }
        for item in records[-limit:]
    ]


def _decisive_result_digest(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Every decisive task's own result for the report writer, whatever its status.

    A deferred or partial decisive task can still hold the only estimate for
    its hypothesis; the report must see it with its numbers and its status.
    """

    digest: list[dict[str, Any]] = []
    for task in state.get("analysis_tasks") or []:
        if not isinstance(task, dict) or _task_decision_role(task) != "decisive":
            continue
        result = task.get("result") if isinstance(task.get("result"), dict) else {}
        before = task.get("result_before_deferral")
        source = before if isinstance(before, dict) and before else result
        compact = _compact_analysis_result(source, summary_chars=1500)
        if not (compact.get("summary") or compact.get("primary_result")):
            continue
        entry = {
            "task_id": task.get("id"),
            "hypothesis_ids": list(task.get("hypothesis_ids") or []),
            "task_status": task.get("status"),
            "deferred_reason": task.get("deferred_reason"),
            "result_status": compact.get("status"),
            "scientific_outcome": compact.get("scientific_outcome"),
            "evidence_disposition": compact.get("evidence_disposition"),
            "primary_result": compact.get("primary_result"),
            "summary": compact.get("summary"),
            "published_result_ids": compact.get("published_result_ids"),
            "completion_contract_issues": compact.get("completion_contract_issues"),
        }
        digest.append({key: value for key, value in entry.items() if value not in (None, "", [], {})})
    return digest


def _definition_family(term: Any) -> str:
    return re.sub(r"_v\d+$", "", _clean_text(term).casefold())


def _reopen_hypotheses_with_passing_definitions(state: dict[str, Any], round_index: int) -> list[str]:
    """Reopen a hypothesis closed for definition feasibility at most once.

    The latest preflight for every required family must pass. At least one
    must have passed after closure. Evidence-based decisions remain closed.
    """

    latest: dict[tuple[str, str], tuple[str, int]] = {}
    for record in state.get("definition_preflights") or []:
        if not isinstance(record, dict):
            continue
        status = _clean_text(record.get("status")).lower()
        if status not in {"passed", "failed"}:
            continue
        family = _definition_family(record.get("term"))
        for value in record.get("hypothesis_ids") or []:
            latest[(_clean_text(value).casefold(), family)] = (
                status,
                int(record.get("round") or 0),
            )
    triage = {
        _clean_text(item.get("hypothesis_id")).casefold(): item
        for item in state.get("design_triage") or []
        if isinstance(item, dict)
    }
    reopened: list[str] = []
    for hypothesis in state.get("hypotheses") or []:
        if not isinstance(hypothesis, dict):
            continue
        key = _clean_text(hypothesis.get("id")).casefold()
        entry = triage.get(key)
        if (
            _hypothesis_closure_status(hypothesis) != "closed_design"
            or hypothesis.get("reopened_round")
            or not isinstance(entry, dict)
            or _clean_text(entry.get("source_task_id"))
            or _clean_text(entry.get("blocker_type")).lower() not in {"construct", "missing_data"}
        ):
            continue
        families = [value for (hid, _family), value in latest.items() if hid == key]
        if not families or any(status != "passed" for status, _round in families):
            continue
        if max(round_ for _status, round_ in families) < int(entry.get("round") or 0):
            continue
        hypothesis["closure_status"] = "open"
        hypothesis["closure_reason"] = ""
        hypothesis.pop("closure_round", None)
        hypothesis["reopened_round"] = round_index
        hypothesis["reopened_reason"] = (
            "Every operational definition this hypothesis needs now passes applicability."
        )
        reopened.append(key)
    if reopened:
        state["design_triage"] = [
            item
            for item in state.get("design_triage") or []
            if not (isinstance(item, dict) and _clean_text(item.get("hypothesis_id")).casefold() in reopened)
        ]
    return reopened


def _settle_hypothesis_dependency_links(
    hypotheses: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Resolve dependency IDs against the ledger, ignoring case.

    Drop unknown IDs, self-links and cycles, preserving earlier links
    when a conflict arises. Return a note for each rejected dependency.
    """

    canonical: dict[str, str] = {}
    for item in hypotheses:
        if isinstance(item, dict) and _clean_text(item.get("id")):
            canonical.setdefault(_clean_text(item.get("id")).casefold(), _clean_text(item.get("id")))
    graph: dict[str, set[str]] = {}
    notes: list[dict[str, Any]] = []

    def reaches(start: str, target: str) -> bool:
        stack, seen = [start], set()
        while stack:
            current = stack.pop()
            if current == target:
                return True
            if current in seen:
                continue
            seen.add(current)
            stack.extend(graph.get(current, ()))
        return False

    for item in hypotheses:
        if not isinstance(item, dict):
            continue
        own = _clean_text(item.get("id")).casefold()
        raw = item.get("depends_on_hypotheses")
        if isinstance(raw, str):
            raw = [raw]
        kept: list[str] = []
        for value in raw or []:
            key = _clean_text(value).casefold()
            if not key:
                continue
            reason = ""
            if key == own:
                reason = "self"
            elif key not in canonical:
                reason = "unknown_hypothesis"
            elif reaches(key, own):
                reason = "cycle"
            if reason:
                notes.append(
                    {
                        "hypothesis_id": _clean_text(item.get("id")),
                        "dropped_dependency": _clean_text(value),
                        "reason": reason,
                    }
                )
                continue
            if canonical[key] not in kept:
                kept.append(canonical[key])
                graph.setdefault(own, set()).add(key)
        item["depends_on_hypotheses"] = kept
    return notes


def _hypothesis_result_task_ids(state: dict[str, Any]) -> dict[str, list[str]]:
    """Completed decisive analysis tasks of each hypothesis (keys are casefolded ids)."""

    results: dict[str, list[str]] = {}
    for task in state.get("analysis_tasks") or []:
        if (
            not isinstance(task, dict)
            or _clean_text(task.get("status")).lower() != "complete"
            or _task_decision_role(task) != "decisive"
        ):
            continue
        for value in task.get("hypothesis_ids") or []:
            key = _clean_text(value).casefold()
            task_id = _clean_text(task.get("id"))
            if key and task_id and task_id not in results.setdefault(key, []):
                results[key].append(task_id)
    return results


def _hypothesis_dependency_state(
    hypothesis: dict[str, Any],
    by_key: dict[str, dict[str, Any]],
    results: dict[str, list[str]],
) -> tuple[str, list[str], list[tuple[str, str]]]:
    """Return ("ready" | "waiting" | "blocked", open upstream ids, closed upstreams without a result).

    An upstream hypothesis provides its result once it has a completed decisive
    task or an evidence verdict. One that is still open keeps the dependent
    waiting; one closed for design or budget reasons without a result blocks it.
    """

    waiting: list[str] = []
    blocked: list[tuple[str, str]] = []
    for upstream_id in hypothesis.get("depends_on_hypotheses") or []:
        key = _clean_text(upstream_id).casefold()
        upstream = by_key.get(key)
        if upstream is None or results.get(key):
            continue
        status = _hypothesis_closure_status(upstream)
        if status == "closed_evidence":
            continue
        if status.startswith("closed_"):
            blocked.append((_clean_text(upstream_id), status))
        else:
            waiting.append(_clean_text(upstream_id))
    if blocked:
        return "blocked", waiting, blocked
    return ("waiting" if waiting else "ready"), waiting, blocked


def _apply_hypothesis_dependencies(
    state: dict[str, Any], round_index: int, started: set[str]
) -> dict[str, list[str]]:
    """Hold, close or reopen hypotheses by the results they depend on.

    A hypothesis waits (it stays queued: no definitions, preflights or tasks)
    until every hypothesis it depends on has a completed decisive task or an
    evidence verdict. When one of them closes without a result, the dependent
    closes the same way (budget closure stays budget closure, anything else is
    a design closure) with that hypothesis named, and it reopens as soon as the
    hypothesis it waits for is open again. Work that has already started is
    never held back. Changes are logged in ``hypothesis_dependency_events``.
    """

    hypotheses = [item for item in state.get("hypotheses") or [] if isinstance(item, dict)]
    notes = _settle_hypothesis_dependency_links(hypotheses)
    if notes:
        state.setdefault("hypothesis_dependency_notes", []).extend(
            {**note, "round": int(round_index)} for note in notes
        )
    by_key = {
        _clean_text(item.get("id")).casefold(): item for item in hypotheses if _clean_text(item.get("id"))
    }
    results = _hypothesis_result_task_ids(state)
    events: list[dict[str, Any]] = []
    summary: dict[str, list[str]] = {"waiting": [], "closed": [], "reopened": []}

    def log(hypothesis: dict[str, Any], event: str, upstream: list[str]) -> None:
        events.append(
            {
                "round": int(round_index),
                "hypothesis_id": _clean_text(hypothesis.get("id")),
                "event": event,
                "upstream_ids": list(upstream),
            }
        )

    changed, passes = True, 0
    while changed and passes <= len(hypotheses):
        changed, passes = False, passes + 1
        for hypothesis in hypotheses:
            if not hypothesis.get("depends_on_hypotheses"):
                hypothesis.pop("dependency_status", None)
                hypothesis.pop("waiting_on", None)
                continue
            key = _clean_text(hypothesis.get("id")).casefold()
            status, waiting, blocked = _hypothesis_dependency_state(hypothesis, by_key, results)
            closure = _hypothesis_closure_status(hypothesis)
            if hypothesis.get("closed_by_dependency"):
                if closure in {"closed_design", "closed_budget"}:
                    if status != "blocked":
                        hypothesis["closure_status"] = "open"
                        hypothesis["closure_reason"] = ""
                        hypothesis.pop("closure_round", None)
                        hypothesis["reopened_round"] = int(round_index)
                        hypothesis["reopened_reason"] = (
                            "The hypotheses it depends on are open again or have results."
                        )
                        log(hypothesis, "reopened", hypothesis.pop("closed_by_dependency"))
                        summary["reopened"].append(_clean_text(hypothesis.get("id")))
                        changed = True
                    continue
                if not closure.startswith("closed_"):
                    # Reopened elsewhere (for example after a budget extension):
                    # the marker no longer describes the closure.
                    hypothesis.pop("closed_by_dependency", None)
            if _hypothesis_is_closed(hypothesis) or key in started:
                continue
            if status == "blocked":
                kinds = {kind for _upstream, kind in blocked}
                closure_kind = "closed_budget" if kinds == {"closed_budget"} else "closed_design"
                named = "; ".join(
                    f"{upstream} ({_clean_text(by_key[upstream.casefold()].get('closure_reason')) or kind})"
                    for upstream, kind in blocked
                )
                _close_hypothesis(
                    hypothesis,
                    closure_kind,
                    f"Needs the result of {named}, which closed without one.",
                    round_index=int(round_index),
                )
                hypothesis["closed_by_dependency"] = [upstream for upstream, _kind in blocked]
                hypothesis["dependency_status"] = "blocked"
                hypothesis.pop("waiting_on", None)
                log(hypothesis, "closed", hypothesis["closed_by_dependency"])
                summary["closed"].append(_clean_text(hypothesis.get("id")))
                changed = True
            elif status == "waiting":
                if (
                    hypothesis.get("dependency_status") != "waiting"
                    or hypothesis.get("waiting_on") != waiting
                ):
                    log(hypothesis, "waiting", waiting)
                hypothesis["dependency_status"] = "waiting"
                hypothesis["waiting_on"] = waiting
            else:
                if hypothesis.get("dependency_status") != "ready":
                    log(hypothesis, "ready", list(hypothesis.get("depends_on_hypotheses") or []))
                hypothesis["dependency_status"] = "ready"
                hypothesis.pop("waiting_on", None)
                hypothesis["upstream_task_ids"] = sorted(
                    {
                        task_id
                        for upstream in hypothesis.get("depends_on_hypotheses") or []
                        for task_id in results.get(_clean_text(upstream).casefold(), [])
                    }
                )
    summary["waiting"] = [
        _clean_text(item.get("id"))
        for item in hypotheses
        if item.get("dependency_status") == "waiting"
        and not _hypothesis_is_closed(item)
        and _clean_text(item.get("id")).casefold() not in started
    ]
    if events:
        state.setdefault("hypothesis_dependency_events", []).extend(events)
    return summary


def _reopen_budget_closed_work(state: dict[str, Any]) -> dict[str, Any]:
    """Reopen only work closed mechanically by an earlier execution ceiling."""

    reopened: set[str] = set()
    for hypothesis in state.get("hypotheses") or []:
        if not isinstance(hypothesis, dict):
            continue
        if _hypothesis_closure_status(hypothesis) != "closed_budget":
            continue
        hypothesis_id = _clean_text(hypothesis.get("id")).casefold()
        if not hypothesis_id:
            continue
        hypothesis["closure_status"] = "open"
        hypothesis["closure_reason"] = ""
        hypothesis.pop("closure_round", None)
        reopened.add(hypothesis_id)

    reactivated: list[str] = []
    hypotheses_by_id = {
        _clean_text(item.get("id")).casefold(): item
        for item in state.get("hypotheses") or []
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    for task in state.get("analysis_tasks") or []:
        if (
            not isinstance(task, dict)
            or _clean_text(task.get("status")).lower() != "deferred"
            or _clean_text(task.get("deferred_reason")).lower() != "hypotheses_closed"
        ):
            continue
        linked = {
            _clean_text(value).casefold() for value in task.get("hypothesis_ids") or [] if _clean_text(value)
        }
        if not linked.intersection(reopened):
            continue
        if any(
            _hypothesis_is_closed(hypotheses_by_id[hypothesis_id])
            for hypothesis_id in linked
            if hypothesis_id in hypotheses_by_id
        ):
            continue
        task["status"] = "pending"
        task.pop("completed_at", None)
        task.pop("deferred_reason", None)
        task.pop("deferred_detail", None)
        task.pop("result", None)
        task["reactivated_after_budget_extension"] = True
        reactivated.append(_clean_text(task.get("id")))

    state["final_report_path"] = ""
    return {
        "reopened_hypothesis_ids": sorted(reopened),
        "reactivated_task_ids": reactivated,
    }


def _close_open_hypotheses_at_budget_boundary(hypotheses: list[dict[str, Any]], *, reason: str) -> None:
    """Close only genuinely open hypotheses when no execution budget remains.

    Budget closure is not an evidentiary verdict. It makes the terminal run
    state honest and resumable without pretending that an inconclusive result
    was scientifically resolved.
    """
    for hypothesis in hypotheses:
        if not isinstance(hypothesis, dict) or _hypothesis_is_closed(hypothesis):
            continue
        status = _clean_text(hypothesis.get("deflationary_status")).lower()
        if status in _DEFLATION_HOLD_REASONS and _clean_text(hypothesis.get("verdict")).lower() in {
            "supported",
            "partially_supported",
        }:
            _close_hypothesis(
                hypothesis,
                "closed_budget",
                f"{reason} {_DEFLATION_HOLD_REASONS[status]}",
            )
            continue
        _close_hypothesis(hypothesis, "closed_budget", reason)
