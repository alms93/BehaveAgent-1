"""Analysis rounds and completion checks for DiscoveryRunner."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core._discovery.checkpoints import (
    _checkpoint_discovery_state,
    _completed_hypothesis_ids_from_analyses,
    _write_json,
)
from core._discovery.config import (
    DISCOVERY_CLOSURE_TASKS_PER_HYPOTHESIS,
    DISCOVERY_EVIDENCE_NOTE_MAX_CHARS,
    DISCOVERY_STATUS_COMPLETE,
    DISCOVERY_STATUS_PARTIAL,
)
from core._discovery.definitions import (
    _decision_component_status,
    _definition_by_term,
    _definition_component_contract_issues,
    _definition_component_scope_issues,
    _definition_preflight_issues,
    _downgrade_unresolved_component_adjustments,
    _freeze_definition_batch,
    _settle_component_scopes,
)
from core._discovery.deflation import (
    _deflation_hold_reasons,
    _guard_deflationary_verdicts,
)
from core._discovery.evidence import (
    _apply_evidence_updates,
    _evidence_ledger,
    _guard_evidence_updates_for_decision_components,
    _merge_review_policy,
)
from core._discovery.hypotheses import (
    _derive_scientific_direction_graph,
    _merge_branch_requests,
)
from core._discovery.landscape import _apply_coverage_updates
from core._discovery.lifecycle import (
    _apply_closure_updates,
    _apply_design_triage_closure,
    _reconciled_decisive_analyses,
    _reopen_hypotheses_with_passing_definitions,
)
from core._discovery.materialization import (
    _merge_analysis_tasks,
    _synthesize_materialization_tasks,
)
from core._discovery.outcomes import (
    _analysis_result_status,
    _decision_result_route,
    _extract_qa_impact,
    _failure_fingerprint,
)
from core._discovery.payloads import (
    _analysis_summaries,
    _normalize_next_directions,
)
from core._discovery.planning import (
    _bind_frozen_definition_protocols,
    _newly_planned_hypothesis_ids,
    _normalize_triage,
    _record_planner_output,
    _record_planning_rejections,
    _unplanned_closure_components,
    _unresolved_untriaged_hypothesis_ids,
)
from core._discovery.scheduling import (
    _critical_incomplete_task_ids,
    _drop_unschedulable_tasks,
    _hypothesis_decision_coverage,
    _select_analysis_tasks,
)
from core._discovery.schemas import _take_dropped_planner_tasks
from core._discovery.tasks import (
    _normalize_analysis_tasks,
    _task_decision_role,
)
from core._discovery.values import (
    _clean_text,
    _list_of_dicts,
    _merge_by_key,
    _now_iso,
)
from core.cancellation import ExecutionCancelled
from core.discovery_contracts import bind_definition_provenance
from core.discovery_reasoning import scientific_opportunities

logger = logging.getLogger(__name__)


@dataclass
class _RoundDecisions:
    """Decision-ready results and the task and triage records used to assess them."""

    eligible: list[dict[str, Any]]
    triage: list[dict[str, Any]]
    task_by_id: dict[str, dict[str, Any]]


def _record_design_triage(state: dict, entries: list[dict], round_index: int) -> None:
    """Keep infeasible designs separate from scientific evidence."""
    if not entries:
        return
    state["design_triage"] = _merge_by_key(state.get("design_triage") or [], entries, "hypothesis_id")
    _apply_design_triage_closure(state["hypotheses"], entries, round_index, tasks=state.get("analysis_tasks"))


def _record_deflationary_directions(state: dict, deflationary_tasks: list[dict]) -> None:
    state["next_directions"] = _normalize_next_directions(
        [
            *(state.get("next_directions") or []),
            *[
                {
                    "hypothesis_id": (task.get("hypothesis_ids") or [""])[0],
                    "action": (f"Run the deflationary check {task['id']} before closing this verdict."),
                    "priority": "high",
                    "reason": (
                        f"The {task.get('deflationary_kind')} account via "
                        f"{task.get('deflationary_covariate')} is untested."
                    ),
                }
                for task in deflationary_tasks
            ],
        ]
    )
    _write_json(
        Path(state["run_dir"]) / "analysis_tasks.json",
        state["analysis_tasks"],
    )
    _write_json(
        Path(state["run_dir"]) / "deflationary_checks.json",
        state.get("deflationary_checks") or [],
    )


def _completion_ledger(state: dict) -> tuple[set[str], list[dict]]:
    """Keep completed prerequisites visible when selecting unfinished critical tasks."""
    incomplete = {"pending", "partial", "failed", "timed_out"}
    tasks = state.get("analysis_tasks") or []
    by_id = {_clean_text(task.get("id")).lower(): task for task in tasks if _clean_text(task.get("id"))}
    needed = set(_critical_incomplete_task_ids(tasks))
    frontier = list(needed)
    while frontier:
        task = by_id.get(frontier.pop())
        if task is None:
            continue
        for value in task.get("depends_on") or []:
            dep_id = _clean_text(value).lower()
            dep = by_id.get(dep_id)
            if (
                dep is not None
                and dep_id not in needed
                and _clean_text(dep.get("status")).lower() in incomplete
            ):
                needed.add(dep_id)
                frontier.append(dep_id)
    # Dependency eligibility must be evaluated against completed tasks in
    # the full ledger, not only the incomplete closure. Otherwise a pending
    # task whose prerequisite already completed can never be selected.
    ledger = [
        task
        for task in tasks
        if _clean_text(task.get("status")).lower() == "complete"
        or _clean_text(task.get("id")).lower() in needed
    ]
    return needed, ledger


def _completion_tasks(
    planned_tasks: list[dict], missing_decisions: set[str], rejections: list[dict]
) -> list[dict]:
    in_scope: list[dict[str, Any]] = []
    for task in planned_tasks:
        linked = {_clean_text(value).lower() for value in task.get("hypothesis_ids") or []}
        if missing_decisions & linked:
            in_scope.append(task)
            continue
        rejections.append(
            {
                "task_id": _clean_text(task.get("id")),
                "reason": "outside_completion_scope",
                "hypothesis_ids": sorted(linked),
            }
        )
    return in_scope


class DiscoveryRoundsMixin:
    """Plan, run and adjudicate scientific rounds and the final completion pass."""

    def _requeue_mechanical_decision_analyses(
        self,
        analyses: list[dict[str, Any]],
        task_by_id: dict[str, dict[str, Any]],
    ) -> None:
        """Return QA/tool failures to bounded task retry without scientific closure."""

        for item in analyses:
            task = task_by_id.get(_clean_text(item.get("task_id")).casefold(), {})
            if not task:
                continue
            result = item.get("result") or {}
            task["status"] = "partial"
            task["mechanical_retry_count"] = int(task.get("mechanical_retry_count") or 0) + 1
            task["mechanical_retry_reason"] = (
                f"qa_impact={_extract_qa_impact(result)}; the biological verdict and "
                "frozen protocol were not updated."
            )
            if isinstance(task.get("result"), dict):
                task["result"]["routing"] = "mechanical_retry"
                retryable = int(task.get("failure_repeat_count") or 0) < 2
                task["result"]["retryable"] = retryable
                task["retryable"] = retryable
                if not retryable:
                    task["mechanical_retry_reason"] += (
                        " The same failure fingerprint recurred; another identical "
                        "worker attempt is disabled."
                    )

    def _route_contract_repair_analyses(
        self,
        state: dict[str, Any],
        analyses: list[dict[str, Any]],
        task_by_id: dict[str, dict[str, Any]],
    ) -> None:
        """Stop deterministic retries and ask planning for a corrected task revision."""

        directions = list(state.get("next_directions") or [])
        for item in analyses:
            task = task_by_id.get(_clean_text(item.get("task_id")).casefold(), {})
            if not task:
                continue
            result = item.get("result") or {}
            task["status"] = "partial"
            task["retryable"] = False
            task["failure_fingerprint"] = _failure_fingerprint(result)
            task["mechanical_retry_reason"] = (
                "A deterministic artifact-contract conflict requires a new task "
                "revision or logical-contract binding; repeating this worker cannot repair it."
            )
            if isinstance(task.get("result"), dict):
                task["result"]["routing"] = "contract_repair"
                task["result"]["retryable"] = False
            for hypothesis_id in task.get("hypothesis_ids") or []:
                directions.append(
                    {
                        "hypothesis_id": _clean_text(hypothesis_id),
                        "action": (
                            "Plan a corrected task revision that binds a compatible immutable "
                            "artifact by logical contract; do not retry the conflicting physical id."
                        ),
                        "priority": "high",
                        "reason": "Deterministic artifact-contract conflict.",
                    }
                )
        state["next_directions"] = _normalize_next_directions(directions)

    def _route_ineligible_decision_analyses(
        self,
        state: dict[str, Any],
        analyses: list[dict[str, Any]],
        task_by_id: dict[str, dict[str, Any]],
        round_index: int,
    ) -> list[dict[str, Any]]:
        """Settle a completed protocol limitation without repeating its science.

        Novel measurements still pass the group-blind preflight before being
        frozen. Once inference has run, a failed prediction, small cell, or
        nonestimable model cannot be repaired by repeating that preflight.
        Missing inputs use the separate contract-repair path instead.
        """
        triage: list[dict[str, Any]] = []
        for item in analyses:
            task = task_by_id.get(_clean_text(item.get("task_id")).casefold(), {})
            result = item.get("result") or {}
            if _decision_result_route(result, task) != "protocol_blocked":
                continue
            if task:
                task["status"] = "complete"
                task["retryable"] = False
                task.setdefault("result", {}).update(
                    routing="terminal_disposition", retryable=False, terminal_disposition=True
                )
            reason = (
                "The frozen analysis completed with an unresolved scientific limitation: "
                + _clean_text(result.get("summary"))[:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS]
            )
            component_ids = set(task.get("decision_component_ids") or [])
            for hypothesis_id in item.get("hypothesis_ids") or task.get("hypothesis_ids") or []:
                # An optional sensitivity cannot close an otherwise executable
                # hypothesis. A required failed component prevents establishment.
                components = _decision_component_status(state, {_clean_text(hypothesis_id)})
                if (
                    component_ids
                    and components
                    and not any(c.get("component_id") in component_ids for c in components)
                ):
                    continue
                triage.append(
                    {
                        "hypothesis_id": _clean_text(hypothesis_id),
                        "reason": reason,
                        "blocker_type": "construct",
                        "source_task_id": _clean_text(task.get("id") or item.get("task_id")),
                        "round": round_index,
                    }
                )
                for hypothesis in state.get("hypotheses") or []:
                    if _clean_text(hypothesis.get("id")).casefold() == _clean_text(hypothesis_id).casefold():
                        hypothesis["verdict"] = "inconclusive"
        return triage

    def _route_round_decisions(
        self,
        state: dict,
        round_index: int,
        analyses: list[dict],
        triage_entries: list[dict],
    ) -> _RoundDecisions:
        """Classify each completed decisive analysis once, before changing task status."""
        task_by_id = {
            _clean_text(task.get("id")).casefold(): task
            for task in state.get("analysis_tasks") or []
            if isinstance(task, dict) and _clean_text(task.get("id"))
        }
        routes: dict[str, list[dict]] = {}
        for item in analyses:
            result = item.get("result") or {}
            if _analysis_result_status(result) != "complete":
                continue
            task = task_by_id.get(_clean_text(item.get("task_id")).casefold())
            if _task_decision_role(task or {}) == "decisive":
                routes.setdefault(_decision_result_route(result, task), []).append(item)

        self._requeue_mechanical_decision_analyses(routes.get("mechanical_retry", []), task_by_id)
        self._route_contract_repair_analyses(state, routes.get("contract_repair", []), task_by_id)
        if blocked := routes.get("protocol_blocked"):
            triage = self._route_ineligible_decision_analyses(state, blocked, task_by_id, round_index)
            if triage:
                triage_entries = _merge_by_key(triage_entries, triage, "hypothesis_id")
                _record_design_triage(state, triage, round_index)
        return _RoundDecisions(routes.get("evidence_eligible", []), triage_entries, task_by_id)

    def _director_response(
        self,
        state: dict,
        round_index: int,
        decisions: _RoundDecisions,
        *,
        execution_round: bool,
        completion: bool,
    ) -> dict:
        if completion:
            try:
                return self._invoke_role(
                    "director",
                    {
                        **self._role_payload("director", state),
                        "round_index": round_index,
                        "completion_round": True,
                        "analyses": _analysis_summaries(decisions.eligible, include_prompt=False),
                    },
                )
            except ExecutionCancelled:
                raise
            except Exception as exc:
                logger.warning("Discovery completion-round director unavailable (%s).", exc)
                return {}
        return self._invoke_role(
            "director",
            {
                **self._role_payload("director", state),
                "round_index": round_index,
                "execution_round": execution_round,
                "analyses": _analysis_summaries(decisions.eligible, include_prompt=False),
                "triage": decisions.triage,
            },
        )

    def _review_round_decisions(
        self,
        state: dict,
        round_index: int,
        decisions: _RoundDecisions,
        *,
        execution_round: bool,
        completion: bool = False,
    ) -> dict[str, Any]:
        """Use the same evidence and closure rules in ordinary and completion rounds."""
        eligible = decisions.eligible
        review = {
            "critiques": [],
            "triage": decisions.triage,
            "branch_requests": [],
            "unexplained_results": [],
            "evidence_updates": [],
            "coverage_updates": [],
        }
        if not eligible:
            return review

        director_payload = self._director_response(
            state,
            round_index,
            decisions,
            execution_round=execution_round,
            completion=completion,
        )
        review["critiques"] = _list_of_dicts(director_payload.get("critiques"))
        state["review_policy"] = _merge_review_policy(
            state.get("review_policy") or [],
            _list_of_dicts(director_payload.get("standing_constraints")),
            round_index,
        )
        completed_hypothesis_ids = _completed_hypothesis_ids_from_analyses(eligible)
        if not completion:
            next_directions = director_payload.get("next_directions")
            if isinstance(next_directions, list):
                state["next_directions"] = _normalize_next_directions(next_directions)
            branch_requests = _list_of_dicts(director_payload.get("branch_requests"))
            branch_requests = [
                item
                for item in branch_requests
                if _clean_text(item.get("source_hypothesis_id")).casefold() in completed_hypothesis_ids
            ]
            state["branch_requests"] = _merge_branch_requests(
                state.get("branch_requests") or [],
                branch_requests,
                round_index,
            )
            _write_json(
                Path(state["run_dir"]) / "branch_requests.json",
                state["branch_requests"],
            )
            review["branch_requests"] = branch_requests
        unexplained_results = [
            _clean_text(value)
            for value in director_payload.get("unexplained_results") or []
            if _clean_text(value)
        ]
        if not completion:
            unexplained_results = unexplained_results[:8]
            review["unexplained_results"] = unexplained_results

        evidence_updates = [
            item
            for item in _list_of_dicts(director_payload.get("evidence_updates"))
            if _clean_text(item.get("hypothesis_id")).lower() in completed_hypothesis_ids
        ]
        evidence_updates, component_blocked = _guard_evidence_updates_for_decision_components(
            state, evidence_updates, eligible
        )
        evidence_updates = _guard_deflationary_verdicts(state, evidence_updates, eligible)
        _apply_evidence_updates(state["hypotheses"], evidence_updates, round_index)
        deflationary_tasks = self._ensure_deflationary_checks(
            state,
            director_payload,
            evidence_updates,
            eligible,
            round_index,
            schedule=not completion,
        )
        if deflationary_tasks and not completion:
            _record_deflationary_directions(state, deflationary_tasks)
        _apply_closure_updates(
            state["hypotheses"],
            _list_of_dicts(director_payload.get("closure_updates")),
            round_index,
            adjudicated_hypothesis_ids={
                _clean_text(item.get("hypothesis_id"))
                for item in evidence_updates
                if _clean_text(item.get("verdict")).lower() != "untested"
            },
            triaged_hypothesis_ids={
                _clean_text(item.get("hypothesis_id"))
                for item in decisions.triage
                if _clean_text(item.get("hypothesis_id"))
            },
            component_blocked_hypothesis_ids=component_blocked,
            deflation_pending_hypothesis_ids=_deflation_hold_reasons(state),
            validation=self.config.validation_mode,
        )
        _write_json(
            Path(state["run_dir"]) / "evidence_ledger.json",
            _evidence_ledger(state["hypotheses"]),
        )
        review["evidence_updates"] = evidence_updates
        if not completion:
            coverage_updates = _list_of_dicts(director_payload.get("coverage_updates"))
            _apply_coverage_updates(state["coverage_ledger"], coverage_updates)
            review["coverage_updates"] = coverage_updates
        self._update_live_model_board(
            state,
            round_index,
            evidence_updates=evidence_updates,
            unexplained_results=unexplained_results,
        )
        return review

    def _landscape_stop(self, state: dict, round_index: int, started_at: str) -> dict | None:
        """Withhold hypothesis generation until survey curation and breadth are ready."""
        if not state.get("landscape_findings") and not self._run_landscape_exploration(state):
            state["stop_reason"] = (
                state.get("stop_reason")
                or "Landscape surveys are durable, but curation produced no "
                "evidence-bound observations; resume this run to re-curate them."
            )
            status = DISCOVERY_STATUS_PARTIAL
            reason = {"landscape_curation_pending": True}
        else:
            gate = (state.get("landscape_findings") or {}).get("breadth_gate") or {}
            if not gate or gate.get("passed"):
                return None
            missing = [
                _clean_text(value) for value in gate.get("missing_domain_ids") or [] if _clean_text(value)
            ]
            state["stop_reason"] = (
                "Hypothesis formation was withheld because the landscape breadth "
                f"gate did not settle: {', '.join(missing) or 'unknown domains'}."
            )
            status = DISCOVERY_STATUS_COMPLETE
            reason = {"landscape_breadth_incomplete": True, "missing_landscape_domain_ids": missing}
        return {
            "round": round_index,
            "started_at": started_at,
            "status": status,
            "definitions": [],
            "hypotheses": [],
            "analyses": [],
            "critiques": [],
            "triage": [],
            "branch_requests": [],
            "unexplained_results": [],
            "evidence_updates": [],
            "coverage_updates": [],
            "next_directions": [],
            "model_board": state.get("model_board") or [],
            "scientific_progress": False,
            **reason,
        }

    def _request_round_definitions(
        self,
        state: dict,
        new_hypothesis_ids: list[str],
    ) -> tuple[dict, list[dict], set[str]]:
        """Request definitions for admitted hypotheses and retry incomplete protocols once."""
        definitions_base_payload = self._role_payload("operational_definitions", state)
        if new_hypothesis_ids:
            new_id_keys = {_clean_text(value).casefold() for value in new_hypothesis_ids}
            definitions_base_payload["hypotheses"] = [
                item
                for item in definitions_base_payload.get("hypotheses") or []
                if _clean_text(item.get("id")).casefold() in new_id_keys
            ]
        definitions_request = {
            **definitions_base_payload,
            "instruction": (
                "Define only terms required to test the supplied predictions; preserve the biological "
                "claims and do not substitute a measurement for a hypothesis."
            ),
        }
        if state.get("definitions") and new_hypothesis_ids:
            definitions_request["new_hypothesis_ids"] = new_hypothesis_ids
        definitions_payload = self._invoke_role("operational_definitions", definitions_request)
        definitions = _list_of_dicts(definitions_payload.get("definitions"))
        returned_definition_terms = {
            _clean_text(item.get("term")).casefold() for item in definitions if _clean_text(item.get("term"))
        }
        incomplete = [
            item
            for item in definitions
            if _definition_preflight_issues(item)
            or _definition_component_contract_issues(item)
            or _definition_component_scope_issues(item)
        ]
        if incomplete:
            correction_payload = {
                **definitions_request,
                "definitions_requiring_completion": [
                    {
                        "term": item.get("term"),
                        "definition": item.get("definition"),
                        "issues": _definition_preflight_issues(item),
                        "component_contract_issues": (_definition_component_contract_issues(item)),
                        "component_scope_issues": (_definition_component_scope_issues(item)),
                    }
                    for item in incomplete
                ],
                "instruction": (
                    "Complete only the listed mechanically incomplete protocols. Choose every missing "
                    "routine parameter autonomously and group-blindly; return one exact executable frozen "
                    "protocol per listed term without placeholders or user questions. For every listed "
                    "component_contract_issue, restate that component so its primary adjustment is causally "
                    "licensed: declare estimand_kind=direct_effect with the covariate as a mediator when the "
                    "rule removes a concurrent pathway, mark a purely measurement-driven covariate technical, "
                    "or move the covariate to sensitivity_only; never drop the component. For every listed "
                    "component_scope_issue, set that component's hypothesis_ids to hypotheses listed on the "
                    "definition whose verdict it gates; an id the definition does not list is invalid, and an "
                    "empty list means every listed hypothesis needs that exact contrast."
                ),
            }
            corrected_payload = self._invoke_role("operational_definitions", correction_payload)
            corrections = _definition_by_term(_list_of_dicts(corrected_payload.get("definitions")))
            definitions = [
                corrections.get(_clean_text(item.get("term")).casefold(), item) for item in definitions
            ]
        return definitions_request, definitions, returned_definition_terms

    def _prepare_round_definitions(
        self,
        state: dict,
        round_index: int,
        new_hypothesis_ids: list[str],
    ) -> tuple[list[dict], list[dict]]:
        """Freeze the measurements only after the biological questions are known."""
        definitions_initialized = bool(
            not state.get("definitions_need_retry")
            and (state.get("operational_definitions_initialized") or state.get("definitions"))
        )
        if definitions_initialized and not new_hypothesis_ids:
            return [], []
        definitions_request, definitions, returned_definition_terms = self._request_round_definitions(
            state,
            new_hypothesis_ids,
        )
        definition_triage = []
        component_warnings: list[dict[str, Any]] = []
        for item in definitions:
            component_warnings.extend(_downgrade_unresolved_component_adjustments(item))
            component_warnings.extend(_settle_component_scopes(item))
        definitions, provenance_warnings = bind_definition_provenance(
            definitions,
            analysis_data=self.analysis_data,
            hypotheses=state["hypotheses"],
            observations=state.get("observations") or [],
        )
        definitions, preflight_failures = self._preflight_candidate_definitions(
            state, definitions, round_index
        )
        if preflight_failures:
            recompiled, definition_triage = self._recompile_definitions(
                state, preflight_failures, round_index, definitions_request
            )
            definitions = [*definitions, *recompiled]
            returned_definition_terms |= {
                _clean_text(item.get("term")).casefold()
                for item in recompiled
                if _clean_text(item.get("term"))
            }
        _record_design_triage(state, definition_triage, round_index)
        state["definitions"], compile_warnings = _freeze_definition_batch(
            state.get("definitions") or [], definitions
        )
        reopened_ids = _reopen_hypotheses_with_passing_definitions(state, round_index)
        if reopened_ids:
            logger.info(
                "Reopened design-closed hypotheses whose definitions now pass: %s",
                ", ".join(reopened_ids),
            )
        state["definition_compile_warnings"] = [
            *_list_of_dicts(state.get("definition_compile_warnings")),
            *provenance_warnings,
            *component_warnings,
            *compile_warnings,
            *[
                {
                    "type": "protocol_preflight_assumption_recorded",
                    "term": item.get("term"),
                    "issues": (item.get("preflight") or {}).get("issues") or [],
                    "recorded_at": _now_iso(),
                }
                for item in state["definitions"]
                if (item.get("preflight") or {}).get("issues")
            ],
        ][-50:]
        definitions = [
            item
            for item in state["definitions"]
            if _clean_text(item.get("term")).casefold() in returned_definition_terms
        ]
        state["operational_definitions_initialized"] = True
        state["definitions_need_retry"] = False
        state["updated_at"] = _now_iso()
        _checkpoint_discovery_state(state)
        return definitions, definition_triage

    def _choose_round_tasks(
        self,
        state: dict,
        slots: int,
        *,
        include_partial: bool,
        completion_ledger: list[dict] | None = None,
    ) -> list[dict]:
        tasks = (state.get("analysis_tasks") or []) if completion_ledger is None else completion_ledger
        return _select_analysis_tasks(
            tasks,
            state["hypotheses"],
            slots,
            coverage_ledger=state.get("coverage_ledger") or {},
            next_directions=state.get("next_directions") or [],
            include_partial=include_partial,
            definitions=state.get("definitions") or [],
            analysis_data=self.analysis_data,
            scientific_comparisons=scientific_opportunities(state),
            priority_hypothesis_ids=self._exploration_priority_ids(state)
            if completion_ledger is None
            else None,
        )

    def _ingest_round_plan(
        self,
        state: dict,
        round_index: int,
        planned_payload: dict,
        planning_capacity: int,
        *,
        completion_scope: set[str] | None = None,
    ) -> tuple[list[dict], list[dict]]:
        """Validate and record the planner response before admitting any of its tasks."""
        completion = completion_scope is not None
        hypotheses = state.get("hypotheses") or []
        triage = _normalize_triage(_list_of_dicts(planned_payload.get("triage")), hypotheses)
        triage = [{**entry, "round": round_index} for entry in triage]
        _record_design_triage(state, triage, round_index)

        current_rejections = _take_dropped_planner_tasks()
        if not completion:
            current_rejections = [{**item, "round": round_index} for item in current_rejections]
        planned_tasks = _normalize_analysis_tasks(
            _list_of_dicts(planned_payload.get("tasks")),
            hypotheses,
            max_tasks=planning_capacity * DISCOVERY_CLOSURE_TASKS_PER_HYPOTHESIS,
            max_hypotheses=planning_capacity,
            rejections=current_rejections,
        )
        planned_tasks = _synthesize_materialization_tasks(
            planned_tasks,
            state.get("analysis_tasks") or [],
            self.analysis_data,
        )
        if completion_scope is not None:
            planned_tasks = _completion_tasks(planned_tasks, completion_scope, current_rejections)
        planned_tasks = _bind_frozen_definition_protocols(
            planned_tasks,
            state.get("definitions") or [],
            current_rejections,
        )
        planned_tasks = _drop_unschedulable_tasks(
            planned_tasks,
            state.get("analysis_tasks") or [],
            1 if completion else self._max_rounds - round_index + 1,
            rejections=current_rejections,
        )
        if current_rejections:
            _record_planning_rejections(state, current_rejections, round_index)
        _record_planner_output(
            state,
            round_index,
            "completion" if completion else "round",
            planned_payload,
            planned_tasks,
            current_rejections,
        )
        state["analysis_tasks"] = _merge_analysis_tasks(state.get("analysis_tasks") or [], planned_tasks)
        self._reconcile_analysis_task_lifecycle(state, round_index)
        _write_json(
            Path(state["run_dir"]) / "analysis_tasks.json",
            state["analysis_tasks"],
        )
        if not completion:
            state["updated_at"] = _now_iso()
        _checkpoint_discovery_state(state)
        return triage, current_rejections

    def _plan_round_tasks(
        self,
        state: dict,
        round_index: int,
        triage_entries: list[dict],
        *,
        replaying_completed_burst: bool,
        execution_round: bool,
    ) -> tuple[list[dict], list[dict], bool]:
        remaining_budget = max(0, self._max_react_analyses - self._analyses_used)
        parallel_capacity = max(1, int(self.config.parallel_analyses))
        # Execute a useful parallel burst now while retaining a small closure
        # reserve. Scientific rounds are evidence cycles, not an obligation to
        # spread calls uniformly across the configured round count.
        future_reserve = self._closure_reserve(round_index, remaining_budget)
        available_now = max(0, remaining_budget - future_reserve)
        if remaining_budget and available_now == 0:
            available_now = 1
        round_slots = 0 if replaying_completed_burst else min(parallel_capacity, available_now)

        def select_tasks() -> list[dict]:
            return self._choose_round_tasks(state, round_slots, include_partial=round_index > 1)

        selected = select_tasks()
        unresolved_before_planning = _unresolved_untriaged_hypothesis_ids(state)
        # Fill idle worker capacity whenever open hypotheses remain. This keeps
        # an existing queued task from suppressing planning for unrelated open
        # hypotheses.
        if len(selected) < round_slots and unresolved_before_planning and remaining_budget > 0:
            planning_capacity = max(1, round_slots - len(selected))
            planning_payload = {
                **self._role_payload("analysis_planner", state),
                "remaining_analysis_budget": remaining_budget,
                "remaining_rounds": self._max_rounds - round_index + 1,
                "max_new_hypotheses": planning_capacity,
                "max_new_tasks": (planning_capacity * DISCOVERY_CLOSURE_TASKS_PER_HYPOTHESIS),
                "max_task_minutes": state["execution_policy"]["max_task_minutes"],
                "missing_decision_hypothesis_ids": [
                    value
                    for value in _hypothesis_decision_coverage(state)["missing"]
                    if value not in (state.get("hypothesis_admission") or {}).get("queued_ids", [])
                ],
            }
            if execution_round:
                planning_payload["execution_round"] = True
            planning_rejections: list[dict[str, Any]] = []

            def ingest_plan(planned_payload: dict) -> None:
                nonlocal triage_entries
                triage, rejected = self._ingest_round_plan(
                    state,
                    round_index,
                    planned_payload,
                    planning_capacity,
                )
                if triage:
                    triage_entries = _merge_by_key(triage_entries, triage, "hypothesis_id")
                planning_rejections.extend(rejected)

            ledger_before = {
                _clean_text(task.get("id")).casefold()
                for task in state.get("analysis_tasks") or []
                if isinstance(task, dict) and _clean_text(task.get("id"))
            }
            ingest_plan(self._invoke_role("analysis_planner", planning_payload))
            unplanned_components = _unplanned_closure_components(
                state, _newly_planned_hypothesis_ids(state, ledger_before)
            )
            if unplanned_components and remaining_budget > 0:
                ingest_plan(
                    self._invoke_role(
                        "analysis_planner",
                        {
                            **planning_payload,
                            "closure_set_completion": unplanned_components,
                            "instruction": (
                                "The listed frozen closure components of the hypotheses you just planned "
                                "have no task. Emit the decisive task for each component now, with "
                                "sensitivity and influence components depends_on the primary component "
                                "task, so the closure set completes within one chain; add nothing else."
                            ),
                        },
                    )
                )
            selected = select_tasks()
            if not selected:
                unresolved = [
                    value
                    for value in _unresolved_untriaged_hypothesis_ids(state)
                    if value not in (state.get("hypothesis_admission") or {}).get("queued_ids", [])
                ]
                if unresolved:
                    logger.warning(
                        "Planner produced no schedulable tasks with %d unresolved "
                        "untriaged hypotheses; re-invoking with correction",
                        len(unresolved),
                    )
                    ingest_plan(
                        self._invoke_role(
                            "analysis_planner",
                            {
                                **planning_payload,
                                "empty_plan_correction": {
                                    "message": (
                                        "The previous plan yielded zero schedulable "
                                        "tasks while unresolved hypotheses and "
                                        "analysis budget remain. That is invalid. "
                                        "Emit at least one executable scientific task now using the "
                                        "relevant frozen operational protocol. Reserve "
                                        "triage for uncertainty bound by realized "
                                        "sample size or by data this dataset cannot "
                                        "provide."
                                    ),
                                    "unresolved_untriaged_hypothesis_ids": unresolved,
                                    "planning_contract_rejections": planning_rejections,
                                    "allowed_definition_terms": [
                                        _clean_text(item.get("term"))
                                        for item in state.get("definitions") or []
                                        if _clean_text(item.get("term"))
                                    ],
                                },
                            },
                        )
                    )
                    selected = select_tasks()
        no_schedulable_work = bool(
            not replaying_completed_burst
            and _unresolved_untriaged_hypothesis_ids(state)
            and remaining_budget > 0
            and not selected
        )
        return selected, triage_entries, no_schedulable_work

    def _plan_completion_tasks(
        self,
        state: dict,
        round_index: int,
        remaining_budget: int,
        completion_slots: int,
    ) -> list[dict]:
        decision_coverage = _hypothesis_decision_coverage(state)
        missing_decisions = (
            {
                _clean_text(value).lower()
                for value in [
                    *(decision_coverage.get("missing") or []),
                    *(decision_coverage.get("tested_inconclusive") or []),
                ]
                if _clean_text(value)
            }
            - set(_deflation_hold_reasons(state))
            - {
                _clean_text(value).lower()
                for value in (state.get("hypothesis_admission") or {}).get("queued_ids", [])
            }
        )
        if not missing_decisions or remaining_budget <= 0:
            return []
        planning_payload = {
            **self._role_payload("analysis_planner", state),
            "hypotheses": [
                item
                for item in state.get("hypotheses") or []
                if _clean_text(item.get("id")).lower() in missing_decisions
            ],
            "remaining_analysis_budget": remaining_budget,
            "remaining_rounds": 1,
            "max_new_hypotheses": completion_slots,
            "max_new_tasks": completion_slots * DISCOVERY_CLOSURE_TASKS_PER_HYPOTHESIS,
            "max_task_minutes": state["execution_policy"]["max_task_minutes"],
            "execution_round": True,
            "completion_round": True,
            "missing_decision_hypothesis_ids": sorted(missing_decisions),
            "instruction": (
                "Plan only the smallest feasible decisive task and indispensable prerequisites "
                "for each supplied hypothesis. If genuinely impossible, triage it with an exact "
                "data/design blocker. Do not emit maintenance, presentation, or new directions."
            ),
        }
        planned_payload = self._invoke_role("analysis_planner", planning_payload)
        triage, _ = self._ingest_round_plan(
            state,
            round_index,
            planned_payload,
            completion_slots,
            completion_scope=missing_decisions,
        )
        return triage

    def _run_round(self, state: dict[str, Any], round_index: int) -> dict[str, Any]:
        replay_record = (
            dict(state.get("in_progress_round"))
            if isinstance(state.get("in_progress_round"), dict)
            and int((state.get("in_progress_round") or {}).get("round") or 0) == round_index
            else {}
        )
        replay_analyses = _list_of_dicts(replay_record.get("analyses"))
        replaying_completed_burst = bool(replay_analyses)
        started_at = _clean_text(replay_record.get("started_at")) or _now_iso()
        execution_round = round_index > 1 and round_index >= self._max_rounds
        if not state.get("scope_map"):
            self._run_scope_mapping(state)
        if not state.get("theory_literature_complete"):
            self._run_theory_literature_checks(state)
        stopped = self._landscape_stop(state, round_index, started_at)
        if stopped is not None:
            return stopped

        hypotheses, _ = self._prepare_hypothesis_frontier(state, round_index)
        self._update_exploration_reserve(state, round_index)
        admitted = self._admit_hypothesis_frontier(state, round_index)
        definitions, definition_triage = self._prepare_round_definitions(state, round_index, admitted)
        self._reconcile_analysis_task_lifecycle(state, round_index)

        if not state.get("model_board_initialized"):
            # One initial account comparison makes prospective predictions
            # available before workers execute. Failure is advisory and bounded.
            state["model_board_initialized"] = True
            self._update_live_model_board(state, round_index, force=True, bootstrap=True)

        analyses: list[dict[str, Any]] = list(replay_analyses)
        selected, triage_entries, no_schedulable_work = self._plan_round_tasks(
            state,
            round_index,
            list(definition_triage),
            replaying_completed_burst=replaying_completed_burst,
            execution_round=execution_round,
        )
        hypotheses_by_id = {
            _clean_text(item.get("id")).lower(): item
            for item in state["hypotheses"]
            if _clean_text(item.get("id"))
        }
        state["in_progress_round"] = {
            "round": round_index,
            "started_at": started_at,
            "analyses": list(replay_analyses),
            "replay_pending": replaying_completed_burst,
        }
        _checkpoint_discovery_state(state)
        self._execute_selected_tasks(
            state,
            selected,
            analyses,
            hypotheses_by_id,
            round_index,
            include_partial=round_index > 1,
        )
        reconciled_analyses = _reconciled_decisive_analyses(state, round_index, analyses)
        if reconciled_analyses:
            analyses.extend(reconciled_analyses)
            state["in_progress_round"]["analyses"].extend(reconciled_analyses)
            _checkpoint_discovery_state(state)

        decisions = self._route_round_decisions(state, round_index, analyses, triage_entries)
        review = self._review_round_decisions(state, round_index, decisions, execution_round=execution_round)

        _write_json(
            Path(state["run_dir"]) / "evidence_ledger.json",
            _evidence_ledger(state["hypotheses"]),
        )

        state["direction_graph"] = _derive_scientific_direction_graph(state)

        self._reconcile_analysis_task_lifecycle(state, round_index)
        state["in_progress_round"] = {}
        state["updated_at"] = _now_iso()
        _checkpoint_discovery_state(state)
        completed_decision_task_ids = [_clean_text(item.get("task_id")) for item in decisions.eligible]
        workflow_progress = any(
            _analysis_result_status(item.get("result") or {}) == "complete" for item in analyses
        )
        return {
            "round": round_index,
            "started_at": started_at,
            "status": DISCOVERY_STATUS_COMPLETE,
            "definitions": definitions,
            "hypotheses": hypotheses,
            "analyses": analyses,
            **review,
            "next_directions": state.get("next_directions", []),
            "model_board": state.get("model_board") or [],
            "scientific_progress": bool(review["evidence_updates"] or completed_decision_task_ids),
            "workflow_progress": workflow_progress,
            "completed_decision_task_ids": completed_decision_task_ids,
            "no_schedulable_work": no_schedulable_work,
        }

    def _run_completion_round(self, state: dict[str, Any]) -> dict[str, Any] | None:
        """One bounded extra round that closes missing scientific decisions.

        The round may add the smallest missing decisive task for an existing
        high-value hypothesis, but never opens a new hypothesis or direction.
        It also re-attempts stranded decisive tasks and their prerequisites.
        """
        round_index = self._max_rounds + 1
        self._release_exploration_reserve(
            state,
            "the completion round closes existing decisions and opens no new hypothesis",
            round_index,
        )
        remaining_budget = max(0, self._max_react_analyses - self._analyses_used)
        completion_slots = min(remaining_budget, self.config.parallel_analyses)
        completion_triage = self._plan_completion_tasks(
            state, round_index, remaining_budget, completion_slots
        )
        needed, selection_ledger = _completion_ledger(state)
        if not needed:
            return None
        selected = self._choose_round_tasks(
            state,
            completion_slots,
            include_partial=True,
            completion_ledger=selection_ledger,
        )
        if not selected:
            return None
        started_at = _now_iso()
        logger.info(
            "Discovery completion round: finishing %d stranded critical task(s).",
            len(selected),
        )
        state["in_progress_round"] = {
            "round": round_index,
            "started_at": started_at,
            "analyses": [],
            "kind": "completion",
        }
        _checkpoint_discovery_state(state)
        hypotheses_by_id = {
            _clean_text(item.get("id")).lower(): item
            for item in state["hypotheses"]
            if _clean_text(item.get("id"))
        }
        analyses: list[dict[str, Any]] = []
        self._execute_selected_tasks(
            state,
            selected,
            analyses,
            hypotheses_by_id,
            round_index,
            include_partial=True,
            allowed_task_ids=needed,
        )
        needed, selection_ledger = _completion_ledger(state)
        if needed and self._analyses_used < self._max_react_analyses:
            repair_ledger = [
                task
                for task in selection_ledger
                if _clean_text(task.get("status")).lower() == "complete"
                or (
                    _clean_text(task.get("id")).lower() in needed
                    and _clean_text(task.get("status")).lower() in {"partial", "failed", "timed_out"}
                )
            ]
            repair = self._choose_round_tasks(
                state,
                completion_slots,
                include_partial=True,
                completion_ledger=repair_ledger,
            )
            if repair:
                logger.info(
                    "Discovery completion round: repairing %d unfinished task(s).",
                    len(repair),
                )
                self._execute_selected_tasks(
                    state,
                    repair,
                    analyses,
                    hypotheses_by_id,
                    round_index,
                    include_partial=True,
                    allowed_task_ids=needed,
                )
        decisions = self._route_round_decisions(state, round_index, analyses, completion_triage)
        review = self._review_round_decisions(
            state, round_index, decisions, execution_round=True, completion=True
        )
        state["direction_graph"] = _derive_scientific_direction_graph(state)
        state["in_progress_round"] = {}
        state["updated_at"] = _now_iso()
        self._reconcile_analysis_task_lifecycle(state, round_index)
        _checkpoint_discovery_state(state)
        return {
            "round": round_index,
            "kind": "completion",
            "started_at": started_at,
            "status": (
                DISCOVERY_STATUS_COMPLETE
                if analyses
                and all(
                    _clean_text(
                        decisions.task_by_id.get(_clean_text(item.get("task_id")).casefold(), {}).get(
                            "status"
                        )
                    ).lower()
                    == "complete"
                    for item in analyses
                )
                else DISCOVERY_STATUS_PARTIAL
            ),
            "definitions": [],
            "hypotheses": [],
            "analyses": analyses,
            **review,
            "next_directions": state.get("next_directions", []),
            "model_board": state.get("model_board") or [],
        }
