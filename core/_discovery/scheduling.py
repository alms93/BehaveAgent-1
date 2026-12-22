"""Select executable tasks and check whether the research question is resolved."""

from __future__ import annotations

import logging
import re
from typing import Any

from core._discovery.closure import _hypothesis_closure_status, _hypothesis_is_closed
from core._discovery.config import (
    DISCOVERY_CHAIN_LINKS_PER_ROUND,
    DISCOVERY_PARTIAL_REATTEMPT_MAX,
    DISCOVERY_STATUS_COMPLETE,
    DISCOVERY_STATUS_PARTIAL,
    DISCOVERY_TASK_MAX_MINUTES,
    DISCOVERY_TASK_STATUSES,
)
from core._discovery.definitions import _definition_by_term
from core._discovery.lifecycle import _task_holds_unadjudicated_result
from core._discovery.tasks import _task_decision_role, _task_workstream
from core._discovery.values import _clamp_int, _clean_text, _now_iso
from core.discovery_contracts import missing_artifact_contracts
from core.discovery_reasoning import remaining_chain_minutes

logger = logging.getLogger(__name__)


def _drop_unschedulable_tasks(
    new_tasks: list[dict[str, Any]],
    existing_tasks: list[dict[str, Any]],
    remaining_rounds: int,
    rejections: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Reject chains too deep to finish in the rounds that remain.

    Each round can advance a chain by up to DISCOVERY_CHAIN_LINKS_PER_ROUND
    links (one selected link plus within-round chain continuation)."""
    horizon = max(1, int(remaining_rounds)) * DISCOVERY_CHAIN_LINKS_PER_ROUND
    complete_ids = {
        _clean_text(item.get("id")).lower()
        for item in existing_tasks
        if _clean_text(item.get("status")).lower() == "complete"
    }
    incomplete_by_id = {
        _clean_text(item.get("id")).lower(): item
        for item in existing_tasks
        if isinstance(item, dict)
        and _clean_text(item.get("id"))
        and _clean_text(item.get("status")).lower() != "complete"
    }
    new_by_id = {
        _clean_text(item.get("id")).lower(): item for item in new_tasks if _clean_text(item.get("id"))
    }

    def depth(task_id: str, seen: frozenset[str]) -> int | None:
        if task_id in complete_ids:
            return 0
        task = new_by_id.get(task_id) or incomplete_by_id.get(task_id)
        if task is None:
            return None
        if task_id in seen:
            return horizon + 1
        seen = seen | {task_id}
        dependencies = [_clean_text(value).lower() for value in task.get("depends_on") or []]
        dependency_depths: list[int] = []
        for dependency in dependencies:
            dependency_depth = depth(dependency, seen)
            if dependency_depth is None:
                return None
            dependency_depths.append(dependency_depth)
        return 1 + max(dependency_depths, default=0)

    known_ids = complete_ids | set(incomplete_by_id) | set(new_by_id)
    kept: list[dict[str, Any]] = []
    for task in new_tasks:
        task_id = _clean_text(task.get("id"))
        chain_depth = depth(task_id.lower(), frozenset())
        if chain_depth is None:
            missing = [
                _clean_text(value)
                for value in task.get("depends_on") or []
                if _clean_text(value).lower() not in known_ids
            ]
            logger.warning(
                "Dropping task %s: one or more dependency ids do not exist in the task ledger",
                task.get("id"),
            )
            if rejections is not None:
                rejections.append(
                    {
                        "task_id": task_id,
                        "reason": "missing_dependency",
                        "missing_dependency_ids": missing or ["transitive"],
                    }
                )
        elif chain_depth <= horizon:
            kept.append(task)
        else:
            logger.warning(
                "Dropping task %s: dependency depth %d exceeds the schedulable "
                "horizon of %d for the remaining rounds",
                task.get("id"),
                chain_depth,
                horizon,
            )
            if rejections is not None:
                rejections.append(
                    {
                        "task_id": task_id,
                        "reason": "chain_too_deep",
                        "chain_depth": chain_depth,
                        "horizon": horizon,
                    }
                )
    return kept


def _task_revision_identity(task_id: Any) -> tuple[str, int]:
    """Return a stable task-family id and its explicit revision number."""

    normalized = _clean_text(task_id).casefold()
    match = re.fullmatch(r"(.+?)(?:[_-](?:v|r)(\d+))?", normalized)
    if not match:
        return normalized, 1
    return match.group(1), int(match.group(2) or 1)


def _defer_unexecutable_analysis_tasks(state: dict[str, Any], *, round_index: int) -> list[dict[str, Any]]:
    """Terminalize scientifically obsolete tasks without deleting their audit trail.

    A task can become permanently unexecutable after it was planned: its
    required protocol may be absent, its hypothesis may receive formal design
    triage, or a corrected task revision may replace it. Leaving such entries
    pending makes the completion scheduler report a mechanical partial run even
    though no valid analysis remains.  Deferred tasks remain fully inspectable
    but are no longer schedulable or completion-critical.
    """

    tasks = [task for task in state.get("analysis_tasks") or [] if isinstance(task, dict)]
    if not tasks:
        return []

    definitions = _definition_by_term(state.get("definitions") or [])
    hypotheses_by_id = {
        _clean_text(item.get("id")).casefold(): item
        for item in state.get("hypotheses") or []
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    triage_by_hypothesis = {
        _clean_text(item.get("hypothesis_id")).casefold(): item
        for item in state.get("design_triage") or []
        if isinstance(item, dict) and _clean_text(item.get("hypothesis_id"))
    }
    by_id = {_clean_text(task.get("id")).casefold(): task for task in tasks if _clean_text(task.get("id"))}
    active_statuses = {"pending", "partial", "failed", "timed_out"}
    changed: list[dict[str, Any]] = []

    revisions: dict[tuple[str, str, tuple[str, ...]], list[tuple[int, dict[str, Any]]]] = {}
    for task in tasks:
        task_id = _clean_text(task.get("id"))
        family, revision = _task_revision_identity(task_id)
        hypothesis_ids = tuple(
            sorted(
                _clean_text(value).casefold()
                for value in task.get("hypothesis_ids") or []
                if _clean_text(value)
            )
        )
        key = (family, _clean_text(task.get("task_type")).casefold(), hypothesis_ids)
        revisions.setdefault(key, []).append((revision, task))

    superseded_by: dict[int, str] = {}
    for family_tasks in revisions.values():
        viable = [
            (revision, task)
            for revision, task in family_tasks
            if _clean_text(task.get("status")).casefold() != "deferred"
        ]
        if not viable:
            continue
        newest_revision = max(revision for revision, _ in viable)
        newest = next(task for revision, task in reversed(viable) if revision == newest_revision)
        newest_id = _clean_text(newest.get("id"))
        for revision, task in viable:
            if revision < newest_revision:
                superseded_by[id(task)] = newest_id

    def defer(task: dict[str, Any], reason: str, detail: str, *, replacement: str = "") -> None:
        if _clean_text(task.get("status")).casefold() not in active_statuses:
            return
        deferred_at = _now_iso()
        task["status"] = "deferred"
        task["completed_at"] = deferred_at
        task["last_round"] = round_index
        task["deferred_at"] = deferred_at
        task["deferred_reason"] = reason
        task["deferred_detail"] = detail[:1000]
        if replacement:
            task["superseded_by"] = replacement
        prior = task.get("result") if isinstance(task.get("result"), dict) else {}
        prior_summary = _clean_text(prior.get("summary"))
        if prior and _clean_text(prior.get("status")).lower() != "deferred":
            # A deferral is a scheduling decision; the science a worker already
            # produced stays readable by planning, synthesis and the report.
            task["result_before_deferral"] = dict(prior)
        task["result"] = {
            "status": "deferred",
            "summary": (
                detail[:2000]
                + (
                    "\n\nResult before deferral: " + prior_summary[:3000]
                    if prior_summary and "result_before_deferral" in task
                    else ""
                )
            ),
            "artifact_ids": list(prior.get("artifact_ids") or []) if prior else [],
            "published_result_ids": list(prior.get("published_result_ids") or []) if prior else [],
            "scientific_outcome": reason,
        }
        if isinstance(prior.get("primary_result"), dict):
            task["result"]["primary_result"] = dict(prior["primary_result"])
        changed.append(task)

    for task in tasks:
        if _clean_text(task.get("status")).casefold() not in active_statuses:
            continue
        replacement = superseded_by.get(id(task), "")
        if replacement:
            defer(
                task,
                "superseded",
                f"Replaced by the newer analysis task {replacement}.",
                replacement=replacement,
            )
            continue

        linked = {
            _clean_text(value).casefold() for value in task.get("hypothesis_ids") or [] if _clean_text(value)
        }
        linked_hypotheses = [hypotheses_by_id[value] for value in linked if value in hypotheses_by_id]
        task_is_pending = _clean_text(task.get("status")).casefold() == "pending"
        if (
            task_is_pending
            and linked
            and len(linked_hypotheses) == len(linked)
            and all(_hypothesis_is_closed(item) for item in linked_hypotheses)
        ):
            defer(
                task,
                "hypotheses_closed",
                "Every hypothesis linked to this task is already closed: " + ", ".join(sorted(linked)),
            )
            continue
        if linked and linked.issubset(triage_by_hypothesis):
            if _task_holds_unadjudicated_result(task):
                continue
            reasons = [
                _clean_text(triage_by_hypothesis[value].get("reason"))
                for value in sorted(linked)
                if _clean_text(triage_by_hypothesis[value].get("reason"))
            ]
            defer(
                task,
                "hypothesis_triaged",
                "Formal design triage made this analysis non-executable."
                + (" " + " ".join(reasons) if reasons else ""),
            )
            continue

        required_terms = {
            _clean_text(value).casefold()
            for value in task.get("definition_terms") or []
            if _clean_text(value)
        }
        superseded_terms = {
            term: _clean_text(definitions[term].get("superseded_by"))
            for term in required_terms
            if term in definitions and _clean_text(definitions[term].get("superseded_by"))
        }
        if task_is_pending and superseded_terms:
            defer(
                task,
                "definition_superseded",
                "Required operational definition(s) were superseded: "
                + ", ".join(
                    f"{term} -> {replacement}" for term, replacement in sorted(superseded_terms.items())
                ),
            )
            continue
        missing = sorted(term for term in required_terms if term not in definitions)
        if missing:
            defer(
                task,
                "definition_missing",
                "Required operational definition(s) are absent from the canonical ledger: "
                + ", ".join(missing),
            )
            continue

    # Follow replacement chains before deciding that a prerequisite failed.
    for task in tasks:
        if _clean_text(task.get("status")).casefold() not in active_statuses:
            continue
        rebound: list[str] = []
        for value in task.get("depends_on") or []:
            target = _clean_text(value)
            seen: set[str] = set()
            while (
                target.casefold() in by_id
                and target.casefold() not in seen
                and _clean_text(by_id[target.casefold()].get("status")).casefold() == "deferred"
                and _clean_text(by_id[target.casefold()].get("superseded_by"))
            ):
                seen.add(target.casefold())
                target = _clean_text(by_id[target.casefold()].get("superseded_by"))
            if target and target.casefold() not in {item.casefold() for item in rebound}:
                rebound.append(target)
        if [value.casefold() for value in rebound] != [
            _clean_text(value).casefold() for value in task.get("depends_on") or []
        ]:
            task["depends_on"] = rebound

    # Propagate terminal dependency failure so downstream tasks cannot remain
    # pending behind a prerequisite that will never execute.
    while True:
        newly_deferred = False
        for task in tasks:
            if _clean_text(task.get("status")).casefold() not in active_statuses:
                continue
            deferred_dependencies = [
                _clean_text(value)
                for value in task.get("depends_on") or []
                if _clean_text(value).casefold() in by_id
                and _clean_text(by_id[_clean_text(value).casefold()].get("status")).casefold() == "deferred"
            ]
            if not deferred_dependencies:
                continue
            defer(
                task,
                "dependency_deferred",
                "Required prerequisite task(s) were formally deferred: " + ", ".join(deferred_dependencies),
            )
            newly_deferred = True
        if not newly_deferred:
            break
    return changed


def _task_definitions_ready(
    task: dict[str, Any],
    definitions: list[dict[str, Any]] | None,
) -> bool:
    terms = {
        _clean_text(value).casefold() for value in task.get("definition_terms") or [] if _clean_text(value)
    }
    if not terms or definitions is None:
        return True
    definitions_by_term = _definition_by_term(definitions)
    return all(
        key in definitions_by_term
        and _clean_text(definitions_by_term[key].get("status")).casefold() == "frozen"
        and not _clean_text(definitions_by_term[key].get("superseded_by"))
        for key in terms
    )


def _select_analysis_tasks(
    tasks: list[dict[str, Any]],
    hypotheses: list[dict[str, Any]],
    slots: int,
    *,
    coverage_ledger: dict[str, dict[str, Any]] | None = None,
    next_directions: list[dict[str, Any]] | None = None,
    include_partial: bool = False,
    definitions: list[dict[str, Any]] | None = None,
    analysis_data: dict[str, Any] | None = None,
    scientific_comparisons: list[dict[str, Any]] | None = None,
    priority_hypothesis_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    priority_ids = {
        _clean_text(value).casefold() for value in priority_hypothesis_ids or () if _clean_text(value)
    }
    hypotheses_by_id = {
        _clean_text(item.get("id")).lower(): item
        for item in hypotheses
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    completed_ids = {
        _clean_text(item.get("id")).lower()
        for item in tasks
        if _clean_text(item.get("status")).lower() == "complete"
    }
    partial_ids = (
        {
            _clean_text(item.get("id")).lower()
            for item in tasks
            if _clean_text(item.get("status")).lower() == "partial"
        }
        if include_partial
        else set()
    )
    satisfiable_ids = completed_ids | partial_ids
    candidates = []
    for task in tasks:
        task_type = _clean_text(task.get("task_type")).lower() or "inferential"
        workstream = _task_workstream(task, task_type=task_type)
        if workstream in {"maintenance", "presentation"}:
            continue
        task.setdefault("workstream", workstream)
        task.setdefault("decision_role", _task_decision_role(task, task_type=task_type))
        status = _clean_text(task.get("status")).lower()
        if task.get("retryable") is False:
            continue
        if status != "pending":
            # On the execution/completion round an unfinished task may be
            # re-attempted a bounded number of times instead of stranding
            # its dependents. Failed/timed-out work is never treated as a
            # satisfiable prerequisite unless the retry itself completes.
            if not (
                include_partial
                and status in {"partial", "failed", "timed_out"}
                and (task.get("result") or {}).get("retryable") is not False
                and int(
                    task.get("analysis_slots_used")
                    if task.get("analysis_slots_used") is not None
                    else task.get("attempts") or 0
                )
                < DISCOVERY_PARTIAL_REATTEMPT_MAX
            ):
                continue
        dependencies = {_clean_text(value).lower() for value in task.get("depends_on") or []}
        if not dependencies.issubset(satisfiable_ids):
            continue
        if not _task_definitions_ready(task, definitions):
            continue
        if analysis_data is not None and missing_artifact_contracts(
            analysis_data,
            [value for value in task.get("input_contracts") or [] if isinstance(value, dict)],
        ):
            continue
        partial_used = sorted(dependencies & partial_ids)
        if partial_used:
            task["partial_prerequisites"] = partial_used
        else:
            task.pop("partial_prerequisites", None)
        linked = [
            hypotheses_by_id.get(_clean_text(value).lower()) for value in task.get("hypothesis_ids") or []
        ]
        linked = [item for item in linked if item is not None]
        if not linked or all(_hypothesis_is_closed(item) for item in linked):
            continue
        candidates.append(task)
    if slots <= 0 or not candidates:
        return []
    slots = min(slots, len(candidates))
    coverage = coverage_ledger or {}
    direction_priority = {
        _clean_text(item.get("hypothesis_id")).lower(): (
            {"high": 0, "medium": 1, "low": 2}.get(_clean_text(item.get("priority")).lower(), 1)
        )
        for item in next_directions or []
        if isinstance(item, dict) and _clean_text(item.get("hypothesis_id"))
    }
    priority_rank = {"high": 0, "medium": 1, "low": 2}
    level_rank = {
        "primary": 0,
        "integrative": 1,
        "mechanistic": 2,
        "creative": 3,
        "technical": 4,
    }
    coverage_rank = {
        "unexamined": 0,
        "signal": 1,
        "surveyed": 2,
        "surveyed_no_clear_signal": 3,
        "deferred": 4,
        "blocked": 5,
    }
    cost_rank = {"low": 0, "medium": 1, "high": 2}
    decision_rank = {"decisive": 0, "prerequisite": 1, "supporting": 2}
    original_order = {id(item): index for index, item in enumerate(candidates)}
    comparison_ids = {
        str(item.get("hypothesis_id") or "").casefold() for item in scientific_comparisons or []
    }
    chain_minutes = {id(item): remaining_chain_minutes(item, tasks) for item in candidates}

    def rank(item: dict[str, Any]) -> tuple[int, ...]:
        linked = [
            hypotheses_by_id.get(_clean_text(value).lower()) for value in item.get("hypothesis_ids") or []
        ]
        linked = [value for value in linked if value is not None]
        lead = sorted(
            linked,
            key=lambda value: priority_rank.get(_clean_text(value.get("priority")).lower(), 1),
        )[0]
        direction = min(
            (direction_priority.get(_clean_text(value.get("id")).lower(), 3) for value in linked),
            default=3,
        )
        domain_id = _clean_text(lead.get("domain"))
        domain_status = _clean_text((coverage.get(domain_id) or {}).get("status")).lower()
        decision_coverage_rank = min(
            0
            if _clean_text(value.get("verdict")).lower() == "untested"
            else 1
            if _clean_text(value.get("verdict")).lower() == "inconclusive"
            else 2
            for value in linked
        )
        if _clean_text(item.get("deflationary_of")):
            decision_coverage_rank = 0
        return (
            0
            if priority_ids
            and any(_clean_text(value.get("id")).casefold() in priority_ids for value in linked)
            else 1,
            decision_coverage_rank,
            direction,
            decision_rank.get(_task_decision_role(item), 2),
            priority_rank.get(_clean_text(item.get("priority")).lower(), 1),
            min(priority_rank.get(_clean_text(value.get("priority")).lower(), 1) for value in linked),
            min(level_rank.get(_clean_text(value.get("level")).lower(), 1) for value in linked),
            -max(_clamp_int(value.get("scientific_importance"), 3, minimum=1, maximum=5) for value in linked),
            0 if any(_clean_text(value.get("id")).casefold() in comparison_ids for value in linked) else 1,
            -max(_clamp_int(value.get("discriminating_power"), 3, minimum=1, maximum=5) for value in linked),
            cost_rank.get(_clean_text(item.get("computational_cost")).lower(), 1),
            chain_minutes[id(item)],
            _clamp_int(item.get("estimated_minutes"), 10, minimum=1, maximum=DISCOVERY_TASK_MAX_MINUTES),
            coverage_rank.get(domain_status, 2),
            int(item.get("failure_repeat_count") or 0),
            sum(int(value.get("analysis_count") or 0) for value in linked),
            original_order[id(item)],
        )

    ordered = sorted(candidates, key=rank)
    selected: list[dict[str, Any]] = []
    selected_ids: set[int] = set()
    represented_processes: set[tuple[str, str]] = set()

    # Breadth pass: cover distinct biological processes before taking a second
    # hypothesis from one explanatory branch.
    for item in ordered:
        lead_id = _clean_text((item.get("hypothesis_ids") or [""])[0]).lower()
        lead = hypotheses_by_id.get(lead_id) or {}
        process = (
            _clean_text(lead.get("biological_process")).lower() or _clean_text(lead.get("domain")).lower()
        )
        branch = (_clean_text(lead.get("assay")).lower(), process)
        if branch in represented_processes:
            continue
        selected.append(item)
        selected_ids.add(id(item))
        represented_processes.add(branch)
        if len(selected) >= slots:
            return selected

    for item in ordered:
        if id(item) in selected_ids:
            continue
        selected.append(item)
        if len(selected) >= slots:
            break
    return selected


def _hypothesis_decision_coverage(state: dict[str, Any]) -> dict[str, list[str]]:
    """Summarize scientific closure independently of task-list completion."""
    hypotheses = [item for item in state.get("hypotheses") or [] if isinstance(item, dict)]
    tasks = [item for item in state.get("analysis_tasks") or [] if isinstance(item, dict)]
    triaged = {
        _clean_text(item.get("hypothesis_id")).lower()
        for item in state.get("design_triage") or []
        if isinstance(item, dict) and _clean_text(item.get("hypothesis_id"))
    }
    result: dict[str, list[str]] = {
        "required": [],
        "resolved": [],
        "tested_inconclusive": [],
        "closed_inconclusive": [],
        "budget_closed": [],
        "blocked": [],
        "incomplete": [],
        "missing": [],
    }
    for hypothesis in hypotheses:
        hypothesis_id = _clean_text(hypothesis.get("id"))
        key = hypothesis_id.lower()
        if not hypothesis_id:
            continue
        priority = _clean_text(hypothesis.get("priority")).lower() or "medium"
        level = _clean_text(hypothesis.get("level")).lower() or "primary"
        if priority not in {"high", "medium"} or level == "technical":
            continue
        result["required"].append(hypothesis_id)
        verdict = _clean_text(hypothesis.get("verdict")).lower() or "untested"
        closure_status = _hypothesis_closure_status(hypothesis)
        if closure_status == "closed_budget":
            result["budget_closed"].append(hypothesis_id)
            continue
        if closure_status == "closed_design":
            result["blocked"].append(hypothesis_id)
            continue
        if closure_status == "closed_evidence":
            if verdict == "inconclusive":
                result["closed_inconclusive"].append(hypothesis_id)
            else:
                result["resolved"].append(hypothesis_id)
            continue
        if key in triaged:
            result["blocked"].append(hypothesis_id)
            continue
        decision_tasks = [
            task
            for task in tasks
            if key in {_clean_text(value).lower() for value in task.get("hypothesis_ids") or []}
            and _task_decision_role(task) == "decisive"
            and _task_workstream(
                task,
                task_type=_clean_text(task.get("task_type")).lower() or "inferential",
            )
            not in {"maintenance", "presentation"}
        ]
        if any(_clean_text(task.get("status")).lower() == "complete" for task in decision_tasks):
            result["tested_inconclusive"].append(hypothesis_id)
        elif decision_tasks and all(
            _clean_text(task.get("status")).lower() == "deferred" for task in decision_tasks
        ):
            result["blocked"].append(hypothesis_id)
        elif decision_tasks:
            result["incomplete"].append(hypothesis_id)
        else:
            result["missing"].append(hypothesis_id)
    return result


def _critical_incomplete_task_ids(tasks: list[dict[str, Any]]) -> list[str]:
    """Return unfinished decision tasks and the prerequisites that unblock them."""
    by_id = {
        _clean_text(task.get("id")).lower(): task
        for task in tasks
        if isinstance(task, dict) and _clean_text(task.get("id"))
    }
    incomplete = {"pending", "running", "partial", "failed", "timed_out"}
    needed = {
        task_id
        for task_id, task in by_id.items()
        if _clean_text(task.get("status")).lower() in incomplete
        and _clean_text(task.get("priority")).lower() in {"high", "medium"}
        and _task_decision_role(task) == "decisive"
        and _task_workstream(
            task,
            task_type=_clean_text(task.get("task_type")).lower() or "inferential",
        )
        not in {"maintenance", "presentation"}
    }
    frontier = list(needed)
    while frontier:
        task = by_id.get(frontier.pop())
        if task is None:
            continue
        for dependency in task.get("depends_on") or []:
            dependency_id = _clean_text(dependency).lower()
            dependency_task = by_id.get(dependency_id)
            if (
                dependency_task is not None
                and dependency_id not in needed
                and _clean_text(dependency_task.get("status")).lower() in incomplete
            ):
                needed.add(dependency_id)
                frontier.append(dependency_id)
    return [task_id for task_id in by_id if task_id in needed]


def _discovery_completion(
    state: dict[str, Any],
    *,
    deadline_reached: bool,
    analysis_budget_exhausted: bool,
) -> dict[str, Any]:
    tasks = [item for item in state.get("analysis_tasks") or [] if isinstance(item, dict)]
    counts = {
        status: sum(1 for task in tasks if _clean_text(task.get("status")).lower() == status)
        for status in DISCOVERY_TASK_STATUSES
    }
    critical_incomplete = _critical_incomplete_task_ids(tasks)
    decision_coverage = _hypothesis_decision_coverage(state)
    landscape_status = _clean_text((state.get("landscape_findings") or {}).get("status")).lower()
    reasons: list[str] = []
    limitations: list[str] = []
    goal_coverage_warnings = [
        _clean_text(value) for value in state.get("hypothesis_coverage_warnings") or [] if _clean_text(value)
    ]
    if goal_coverage_warnings:
        reasons.append(
            "the hypothesis frontier did not satisfy required goal estimands: "
            + ", ".join(goal_coverage_warnings)
        )
    if landscape_status != "complete":
        reasons.append(
            f"landscape analysis ended with status {landscape_status}"
            if landscape_status
            else "landscape analysis did not complete"
        )
    if critical_incomplete:
        reasons.append(f"{len(critical_incomplete)} decisive task(s) or prerequisite(s) remain incomplete")
    if decision_coverage["missing"]:
        reasons.append(
            f"{len(decision_coverage['missing'])} high/medium biological hypothesis/hypotheses "
            "lack a decisive analysis or genuine design blocker"
        )
    if decision_coverage["tested_inconclusive"]:
        reasons.append(
            f"{len(decision_coverage['tested_inconclusive'])} tested hypothesis/hypotheses "
            "remain open for a bounded verdict-changing follow-up"
        )
    if decision_coverage["budget_closed"]:
        limitations.append(
            f"{len(decision_coverage['budget_closed'])} hypothesis/hypotheses "
            "were closed by the execution budget rather than scientific evidence or design triage"
        )
    hypotheses = [item for item in state.get("hypotheses") or [] if isinstance(item, dict)]
    hypothesis_ids = {
        _clean_text(item.get("id")).lower() for item in hypotheses if _clean_text(item.get("id"))
    }
    triaged_ids = {
        _clean_text(item.get("hypothesis_id")).lower()
        for item in state.get("design_triage") or []
        if isinstance(item, dict) and _clean_text(item.get("hypothesis_id"))
    }
    if not hypothesis_ids:
        reasons.append("no scientific hypothesis frontier was produced")
    elif counts.get("complete", 0) == 0:
        formally_blocked_ids = {
            _clean_text(value).casefold() for value in decision_coverage["blocked"] if _clean_text(value)
        }
        untriaged = sorted(hypothesis_ids - triaged_ids - formally_blocked_ids)
        if untriaged:
            reasons.append("no hypothesis-directed task completed")
        else:
            limitations.append("all hypotheses were formally deferred by design or construct feasibility")
    if triaged_ids:
        limitations.append(
            f"{len(triaged_ids)} hypothesis/hypotheses remain unresolved because the realized design was insufficient"
        )
    if decision_coverage["closed_inconclusive"]:
        limitations.append(
            f"{len(decision_coverage['closed_inconclusive'])} hypothesis/hypotheses closed inconclusive after exhausting the defensible analysis path"
        )
    deferred_blocked = {
        _clean_text(value).casefold() for value in decision_coverage["blocked"] if _clean_text(value)
    } - triaged_ids
    if deferred_blocked:
        limitations.append(
            f"{len(deferred_blocked)} hypothesis/hypotheses remain unresolved because their decisive analyses were formally deferred"
        )
    if deadline_reached:
        reasons.append("run wall-clock budget was reached")
    if analysis_budget_exhausted and (
        critical_incomplete or decision_coverage["missing"] or decision_coverage["tested_inconclusive"]
    ):
        reasons.append("analysis-call budget was exhausted before critical work finished")
    status = DISCOVERY_STATUS_PARTIAL if reasons else DISCOVERY_STATUS_COMPLETE
    limitations = list(dict.fromkeys(limitations))
    return {
        "status": status,
        "outcome": (
            "partial"
            if status == DISCOVERY_STATUS_PARTIAL
            else ("complete_with_limitations" if limitations else "complete")
        ),
        "has_limitations": bool(limitations),
        "limitations": limitations,
        "task_counts": counts,
        "critical_incomplete_task_ids": critical_incomplete,
        "hypothesis_decision_coverage": decision_coverage,
        "missing_decision_hypothesis_ids": decision_coverage["missing"],
        "deadline_reached": bool(deadline_reached),
        "analysis_budget_exhausted": bool(analysis_budget_exhausted),
        "reasons": list(dict.fromkeys(reasons)),
    }
