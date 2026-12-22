"""Budget accounting and exploration policy for DiscoveryRunner."""

from __future__ import annotations

import logging
import time
from typing import Any, Iterable

from core._discovery.checkpoints import _checkpoint_discovery_state
from core._discovery.closure import _hypothesis_closure_status, _hypothesis_is_closed
from core._discovery.config import (
    DISCOVERY_CLOSURE_RESERVE_MIN,
    DISCOVERY_EXPLORATION_MIN_DOWNSTREAM,
    DISCOVERY_EXPLORATION_MIN_ROUNDS,
    DISCOVERY_EXPLORATION_RESERVE_FRACTION,
    DISCOVERY_EXPLORATION_STALL_ROUNDS,
    DISCOVERY_TASK_MAX_MINUTES,
    DISCOVERY_TASK_MIN_TIMEOUT_SECONDS,
    _analysis_timeout_seconds,
)
from core._discovery.deflation import (
    _record_deflationary_status,
    _synthesize_deflationary_tasks,
)
from core._discovery.materialization import _merge_analysis_tasks
from core._discovery.payloads import _analysis_summaries
from core._discovery.tasks import _task_decision_role
from core._discovery.values import (
    _clamp_int,
    _clean_text,
    _list_of_dicts,
    _merge_by_key,
    _now_iso,
    _scope_id,
)

logger = logging.getLogger(__name__)


class DiscoveryBudgetMixin:
    """Enforce task limits and reserve capacity for exploration and decisive analyses."""

    def _task_timeout_seconds(self, task: dict[str, Any]) -> int:
        policy_limit = _analysis_timeout_seconds(self.config)
        estimated = _clamp_int(
            task.get("estimated_minutes"),
            max(1, policy_limit // 60),
            minimum=1,
            maximum=DISCOVERY_TASK_MAX_MINUTES,
        )
        estimate_limit = max(
            DISCOVERY_TASK_MIN_TIMEOUT_SECONDS,
            int(estimated * 90),
        )
        remaining = (
            max(1, int(self._deadline - time.monotonic())) if self._deadline is not None else policy_limit
        )
        return max(1, min(policy_limit, estimate_limit, remaining))

    def _apply_run_execution_limits(self, state: dict[str, Any]) -> None:
        """Apply an explicit run-local continuation ceiling without changing profiles."""

        from core.discovery_resources import discovery_execution_limits

        limits = discovery_execution_limits(
            self.analysis_data,
            configured_downstream=self.config.max_react_analyses,
            configured_rounds=self.config.max_rounds,
        )
        self._max_react_analyses = int(limits["max_react_analyses"])
        self._max_rounds = int(limits["max_rounds"])
        state["execution_limits"] = {
            "max_react_analyses": self._max_react_analyses,
            "max_rounds": self._max_rounds,
            "run_scoped_override": bool(
                self._max_react_analyses > self.config.max_react_analyses
                or self._max_rounds > self.config.max_rounds
            ),
        }

    def _sync_analysis_budget_usage(self) -> None:
        """Publish one snapshot. Concurrent claim and refund callers hold the budget lock."""
        state = self._active_state
        protected_reserve = self._protected_decisive_reserve()
        landscape_remaining = max(
            0,
            self.config.max_landscape_analyses - self._landscape_analyses_used,
        )
        downstream_remaining = max(0, self._max_react_analyses - self._analyses_used)
        if isinstance(state, dict):
            state["analysis_budget_usage"] = {
                "total": self._analyses_used + self._landscape_analyses_used,
                "maximum": (self._max_react_analyses + self.config.max_landscape_analyses),
                "remaining": downstream_remaining + landscape_remaining,
                "landscape": {
                    "used": self._landscape_analyses_used,
                    "maximum": self.config.max_landscape_analyses,
                    "remaining": landscape_remaining,
                },
                "downstream": {
                    "used": self._analyses_used,
                    "maximum": self._max_react_analyses,
                    "remaining": downstream_remaining,
                },
                "protected_decisive_reserve": protected_reserve,
                "reserved_decisive_task_ids": sorted(self._reserved_decisive_task_ids),
                "by_category": dict(sorted(self._analysis_usage_by_category.items())),
            }
            reserve = state.get("exploration_reserve")
            if isinstance(reserve, dict):
                state["analysis_budget_usage"]["exploration_reserve"] = {
                    "status": reserve.get("status"),
                    "size": int(reserve.get("size") or 0),
                    "held": self._held_exploration_slots(),
                    "exploration_slots_used": int(reserve.get("exploration_slots_used") or 0),
                }
        try:
            from core.discovery_resources import record_discovery_analysis_budget_usage

            record_discovery_analysis_budget_usage(
                self.analysis_data,
                total=self._analyses_used + self._landscape_analyses_used,
                by_category=dict(self._analysis_usage_by_category),
                maximum=(self._max_react_analyses + self.config.max_landscape_analyses),
                protected_reserve=protected_reserve,
                downstream_total=self._analyses_used,
                downstream_maximum=self._max_react_analyses,
                landscape_total=self._landscape_analyses_used,
                landscape_maximum=self.config.max_landscape_analyses,
            )
        except Exception:
            logger.warning("Could not persist Discovery analysis budget usage.", exc_info=True)

    def _init_exploration_reserve(self, state: dict[str, Any]) -> None:
        """Hold part of the downstream budget for hypotheses from this run's results.

        Without a reserve the initial frontier spends the whole budget and no
        result of the run can open a new question. The reserve is released to
        ordinary testing as soon as no exploratory hypothesis can use it.
        """

        reserve = state.get("exploration_reserve")
        if not isinstance(reserve, dict):
            size = 0
            reason = ""
            if (
                self._max_react_analyses >= DISCOVERY_EXPLORATION_MIN_DOWNSTREAM
                and self._max_rounds >= DISCOVERY_EXPLORATION_MIN_ROUNDS
            ):
                size = max(
                    1,
                    int(round(DISCOVERY_EXPLORATION_RESERVE_FRACTION * self._max_react_analyses)),
                )
            else:
                reason = "the budget is too small for a second hypothesis cycle"
            if size and any(
                isinstance(item, dict) and not item.get("kind") for item in state.get("rounds") or []
            ):
                # A run checkpointed before this policy keeps its own schedule.
                size, reason = 0, "the run started before adaptive exploration was available"
            reserve = {
                "size": size,
                "used": 0,
                "exploration_slots_used": 0,
                "status": "held" if size else "released",
                "released_round": 0,
                "released_reason": reason,
                "checkpoint_round": 0,
                "checkpoint_branch_ids": [],
                "checkpoint_hypothesis_ids": [],
                "generated_since_round": 0,
                "progress_marks": [],
            }
            state["exploration_reserve"] = reserve
        self._exploration_reserve = reserve

    def _round_generated_hypothesis_ids(
        self, state: dict[str, Any] | None = None, *, open_only: bool = False
    ) -> set[str]:
        active = state if isinstance(state, dict) else self._active_state or {}
        return {
            _clean_text(item.get("id")).casefold()
            for item in active.get("hypotheses") or []
            if isinstance(item, dict)
            and _clean_text(item.get("id"))
            and _clean_text(item.get("origin")).lower() == "round_generated"
            and not (open_only and _hypothesis_is_closed(item))
        }

    def _claim_is_exploration(
        self,
        task: dict[str, Any] | None,
        hypothesis_ids: Iterable[Any] | None,
    ) -> bool:
        source = (
            task.get("hypothesis_ids")
            if isinstance(task, dict) and task.get("hypothesis_ids")
            else hypothesis_ids
        )
        linked = {_clean_text(value).casefold() for value in source or [] if _clean_text(value)}
        return bool(linked & self._round_generated_hypothesis_ids())

    def _held_exploration_slots(self) -> int:
        reserve = self._exploration_reserve
        if not isinstance(reserve, dict) or reserve.get("status") != "held":
            return 0
        return max(0, int(reserve.get("size") or 0) - int(reserve.get("used") or 0))

    def _exploration_priority_ids(self, state: dict[str, Any]) -> set[str]:
        """Open run-generated hypotheses go first while the reserve holds slots."""

        if self._held_exploration_slots() <= 0:
            return set()
        return self._round_generated_hypothesis_ids(state, open_only=True)

    def _release_exploration_reserve(self, state: dict[str, Any], reason: str, round_index: int) -> None:
        reserve = state.get("exploration_reserve") if isinstance(state, dict) else None
        with self._budget_lock:
            if not isinstance(reserve, dict) or reserve.get("status") != "held":
                return
            unused = max(0, int(reserve.get("size") or 0) - int(reserve.get("used") or 0))
            reserve.update(
                status="released",
                released_round=int(round_index),
                released_reason=reason,
                released_unused=unused,
            )
            self._sync_analysis_budget_usage()
        logger.info("Discovery exploration reserve released (%d unused): %s", unused, reason)

    def _update_exploration_reserve(self, state: dict[str, Any], round_index: int) -> None:
        """Release the reserve once no exploratory hypothesis can use it."""

        reserve = state.get("exploration_reserve")
        if not isinstance(reserve, dict) or reserve.get("status") != "held":
            return
        generated = self._round_generated_hypothesis_ids(state)
        open_generated = self._round_generated_hypothesis_ids(state, open_only=True)
        if generated and not int(reserve.get("generated_since_round") or 0):
            reserve["generated_since_round"] = int(round_index)
        marks = reserve.setdefault("progress_marks", [])
        marks.append([int(round_index), int(reserve.get("exploration_slots_used") or 0)])
        del marks[: -(DISCOVERY_EXPLORATION_STALL_ROUNDS + 1)]
        remaining = max(0, self._max_react_analyses - self._analyses_used)
        stalled = (
            bool(open_generated)
            and len(marks) > DISCOVERY_EXPLORATION_STALL_ROUNDS
            and marks[0][0] >= int(reserve.get("generated_since_round") or round_index)
            and marks[-1][1] == marks[0][1]
        )
        reason = ""
        if int(reserve.get("checkpoint_round") or 0) and not generated:
            reason = "the exploration checkpoint proposed no new hypothesis"
        elif generated and not open_generated:
            reason = "every hypothesis generated during the run is settled"
        elif not generated and round_index * 3 > 2 * self._max_rounds:
            reason = "no new hypothesis was proposed by the last third of the run"
        elif not open_generated and remaining <= self._held_exploration_slots():
            reason = "the remaining budget is down to the reserve and no new hypothesis is open"
        elif stalled:
            reason = f"new hypotheses had no executable work for {DISCOVERY_EXPLORATION_STALL_ROUNDS} rounds"
        if reason:
            self._release_exploration_reserve(state, reason, round_index)

    def _exploration_before_stop(self, state: dict[str, Any], round_index: int) -> bool:
        """Defer one stop while the reserve can fund a final exploration round."""

        reserve = state.get("exploration_reserve")
        if (
            not isinstance(reserve, dict)
            or reserve.get("status") != "held"
            or int(reserve.get("checkpoint_round") or 0)
            or reserve.get("forced_round")
            or round_index >= self._max_rounds
            or self._analyses_used >= self._max_react_analyses
            or (self._deadline is not None and time.monotonic() >= self._deadline)
        ):
            return False
        reserve["force_checkpoint"] = True
        reserve["forced_round"] = int(round_index)
        state["consecutive_no_progress_rounds"] = 0
        state["consecutive_no_schedulable_rounds"] = 0
        state["updated_at"] = _now_iso()
        _checkpoint_discovery_state(state)
        logger.info(
            "Discovery postponed a diminishing-returns stop after round %d to run the "
            "exploration checkpoint once.",
            round_index,
        )
        return True

    def _exploration_checkpoint_due(self, state: dict[str, Any], round_index: int) -> bool:
        """Ask for new hypotheses once the initial frontier has produced evidence."""

        reserve = state.get("exploration_reserve")
        if (
            not isinstance(reserve, dict)
            or reserve.get("status") != "held"
            or int(reserve.get("checkpoint_round") or 0)
            or round_index >= self._max_rounds
        ):
            return False
        if reserve.get("force_checkpoint"):
            return True
        hypotheses = [item for item in state.get("hypotheses") or [] if isinstance(item, dict)]
        if not hypotheses or self._round_generated_hypothesis_ids(state):
            return False
        tested = [
            item for item in hypotheses if _clean_text(item.get("verdict")).lower() not in {"", "untested"}
        ]
        return bool(tested) and (
            len(tested) * 2 >= len(hypotheses)
            or self._analyses_used * 2 >= self._max_react_analyses
            or round_index * 2 >= self._max_rounds
        )

    def _claim_analysis_slot(
        self,
        category: str = "task",
        *,
        hypothesis_ids: Iterable[Any] | None = None,
        task: dict[str, Any] | None = None,
    ) -> bool:
        normalized_category = _scope_id(category, fallback="task")
        with self._budget_lock:
            if self._deadline is not None and time.monotonic() >= self._deadline:
                return False
            if normalized_category == "landscape":
                if self._landscape_analyses_used >= self.config.max_landscape_analyses:
                    return False
                self._landscape_analyses_used += 1
                self._analysis_usage_by_category[normalized_category] = (
                    self._analysis_usage_by_category.get(normalized_category, 0) + 1
                )
            else:
                if self._analyses_used >= self._max_react_analyses:
                    return False
                exploration = self._claim_is_exploration(task, hypothesis_ids)
                # Work for the initial frontier must leave the exploration
                # reserve untouched; work for run-generated hypotheses spends it.
                held = 0 if exploration else self._held_exploration_slots()
                remaining = self._max_react_analyses - self._analyses_used - held
                self._prune_materialization_reservations()
                reservations_after = set(self._reserved_decisive_task_ids)
                task_id = _clean_text((task or {}).get("id")).casefold()
                if task_id:
                    reservations_after.discard(task_id)
                if normalized_category == "preparation" and task is not None:
                    paired_id = self._paired_decisive_task_id(task)
                    if paired_id:
                        chain = self._decision_chain_task_ids(paired_id)
                        if chain is None:
                            return False
                        reservations_after.update(chain - {task_id})
                # Every admitted prerequisite must leave enough physical
                # downstream slots for already-unlocked decisive work and for
                # its own paired decision. Other work cannot spend those slots.
                if remaining <= len(reservations_after):
                    return False
                closure_enabling = {
                    "decisive",
                    "preparation",
                    "definition_preflight",
                    "construct_validation",
                }
                if normalized_category not in closure_enabling and remaining <= max(
                    len(reservations_after),
                    self._protected_decisive_reserve(
                        excluding_hypothesis_ids=hypothesis_ids if normalized_category == "retry" else None
                    ),
                ):
                    return False
                self._analyses_used += 1
                self._reserved_decisive_task_ids = reservations_after
                self._analysis_usage_by_category[normalized_category] = (
                    self._analysis_usage_by_category.get(normalized_category, 0) + 1
                )
                reserve = self._exploration_reserve
                if exploration and isinstance(reserve, dict):
                    reserve["exploration_slots_used"] = int(reserve.get("exploration_slots_used") or 0) + 1
                    if reserve.get("status") == "held":
                        reserve["used"] = int(reserve.get("used") or 0) + 1
            self._sync_analysis_budget_usage()
        return True

    def _refund_analysis_slot(
        self,
        category: str = "task",
        *,
        task: dict[str, Any] | None = None,
        hypothesis_ids: Iterable[Any] | None = None,
    ) -> None:
        """Return a reserved scientific slot that produced no durable work."""
        with self._budget_lock:
            normalized_category = _scope_id(category, fallback="task")
            if normalized_category == "landscape":
                self._landscape_analyses_used = max(0, self._landscape_analyses_used - 1)
            else:
                self._analyses_used = max(0, self._analyses_used - 1)
                if normalized_category == "preparation" and task is not None:
                    paired_id = self._paired_decisive_task_id(task)
                    if paired_id:
                        self._reserved_decisive_task_ids.discard(paired_id)
                reserve = self._exploration_reserve
                if isinstance(reserve, dict) and self._claim_is_exploration(task, hypothesis_ids):
                    reserve["exploration_slots_used"] = max(
                        0, int(reserve.get("exploration_slots_used") or 0) - 1
                    )
                    if reserve.get("status") == "held":
                        reserve["used"] = max(0, int(reserve.get("used") or 0) - 1)
            used = self._analysis_usage_by_category.get(normalized_category, 0)
            if used <= 1:
                self._analysis_usage_by_category.pop(normalized_category, None)
            else:
                self._analysis_usage_by_category[normalized_category] = used - 1
            self._sync_analysis_budget_usage()

    def _paired_decisive_task_id(
        self,
        preparation: dict[str, Any],
        *,
        state: dict[str, Any] | None = None,
    ) -> str:
        """Return the decision task whose slot this preparation must protect."""

        active_state = state if isinstance(state, dict) else self._active_state
        if not isinstance(active_state, dict):
            return ""
        tasks = [item for item in active_state.get("analysis_tasks") or [] if isinstance(item, dict)]
        by_id = {
            _clean_text(item.get("id")).casefold(): item for item in tasks if _clean_text(item.get("id"))
        }
        candidates: list[dict[str, Any]] = []
        target = _clean_text(preparation.get("synthesized_for")).casefold()
        if target and target in by_id:
            candidates.append(by_id[target])
        preparation_id = _clean_text(preparation.get("id")).casefold()
        candidates.extend(
            item
            for item in tasks
            if preparation_id
            and preparation_id in {_clean_text(value).casefold() for value in item.get("depends_on") or []}
        )
        hypotheses_by_id = {
            _clean_text(item.get("id")).casefold(): item
            for item in active_state.get("hypotheses") or []
            if isinstance(item, dict) and _clean_text(item.get("id"))
        }
        for candidate in candidates:
            candidate_id = _clean_text(candidate.get("id")).casefold()
            if not candidate_id or _task_decision_role(candidate) != "decisive":
                continue
            if _clean_text(candidate.get("status")).lower() in {
                "complete",
                "deferred",
            }:
                continue
            linked = [
                hypotheses_by_id.get(_clean_text(value).casefold())
                for value in candidate.get("hypothesis_ids") or []
            ]
            linked = [item for item in linked if isinstance(item, dict)]
            if linked and all(_hypothesis_is_closed(item) for item in linked):
                continue
            return candidate_id
        return ""

    def _decision_chain_task_ids(
        self, decision_id: str, *, state: dict[str, Any] | None = None
    ) -> set[str] | None:
        """Reserve all unfinished prerequisites of a decision; reject broken DAGs."""
        active_state = state if state is not None else self._active_state or {}
        tasks = {_clean_text(t.get("id")).casefold(): t for t in active_state.get("analysis_tasks") or []}
        required: set[str] = set()
        visiting: set[str] = set()

        def visit(task_id: str) -> bool:
            task = tasks.get(task_id)
            if task is None or task_id in visiting:
                return False
            if _clean_text(task.get("status")).lower() in {"complete", "running"}:
                return True
            if task.get("retryable") is False or _clean_text(task.get("status")).lower() == "deferred":
                return False
            if task_id in required:
                return True
            visiting.add(task_id)
            if not all(visit(_clean_text(dep).casefold()) for dep in task.get("depends_on") or []):
                return False
            visiting.remove(task_id)
            required.add(task_id)
            return True

        return required if visit(decision_id) else None

    def _prune_materialization_reservations(self) -> None:
        state = self._active_state
        if not isinstance(state, dict):
            self._reserved_decisive_task_ids.clear()
            return
        tasks = {
            _clean_text(item.get("id")).casefold(): item
            for item in state.get("analysis_tasks") or []
            if isinstance(item, dict) and _clean_text(item.get("id"))
        }
        hypotheses = {
            _clean_text(item.get("id")).casefold(): item
            for item in state.get("hypotheses") or []
            if isinstance(item, dict) and _clean_text(item.get("id"))
        }

        def still_open(task_id: str) -> bool:
            task = tasks.get(task_id)
            if not isinstance(task, dict):
                return False
            linked = [
                hypotheses.get(_clean_text(value).casefold()) for value in task.get("hypothesis_ids") or []
            ]
            linked = [item for item in linked if isinstance(item, dict)]
            return not linked or not all(_hypothesis_is_closed(item) for item in linked)

        self._reserved_decisive_task_ids = {
            task_id
            for task_id in self._reserved_decisive_task_ids
            if task_id in tasks
            and _clean_text(tasks[task_id].get("status")).lower() not in {"complete", "deferred"}
            and still_open(task_id)
        }

    def _rebuild_materialization_reservations(self, state: dict[str, Any]) -> None:
        self._reserved_decisive_task_ids = set()
        for task in state.get("analysis_tasks") or []:
            if (
                isinstance(task, dict)
                and _clean_text(task.get("task_type")).lower() == "data_preparation"
                and (
                    _clean_text(task.get("status")).lower() == "complete"
                    or int(task.get("analysis_slots_used") or 0) > 0
                )
            ):
                paired_id = self._paired_decisive_task_id(task, state=state)
                if paired_id:
                    self._reserved_decisive_task_ids.update(
                        self._decision_chain_task_ids(paired_id, state=state) or {paired_id}
                    )

    def _protected_decisive_reserve(
        self,
        *,
        excluding_hypothesis_ids: Iterable[Any] | None = None,
    ) -> int:
        """Protect closure slots while allowing the prerequisites that unlock them."""

        state = self._active_state
        if not isinstance(state, dict):
            return 0
        excluded = {
            _clean_text(value).casefold() for value in excluding_hypothesis_ids or [] if _clean_text(value)
        }
        open_high_value = {
            _clean_text(item.get("id")).casefold()
            for item in state.get("hypotheses") or []
            if isinstance(item, dict)
            and _clean_text(item.get("id"))
            and _hypothesis_closure_status(item) == "open"
            and _clean_text(item.get("priority")).lower() in {"high", "medium"}
            and _clean_text(item.get("id")).casefold() not in excluded
        }
        if not open_high_value:
            return 0
        remaining = max(0, self._max_react_analyses - self._analyses_used)
        return min(
            remaining,
            max(
                DISCOVERY_CLOSURE_RESERVE_MIN,
                min(len(open_high_value), int(self.config.parallel_analyses)),
            ),
        )

    def _closure_reserve(self, round_index: int, remaining_budget: int) -> int:
        """Slots held back so later rounds can still close open hypotheses."""
        remaining_rounds = self._max_rounds - round_index + 1
        if remaining_rounds <= 1:
            return 0
        parallel_capacity = max(1, int(self.config.parallel_analyses))
        return min(
            max(0, int(remaining_budget)),
            max(DISCOVERY_CLOSURE_RESERVE_MIN, parallel_capacity),
        )

    def _ensure_deflationary_checks(
        self,
        state: dict[str, Any],
        director_payload: dict[str, Any],
        evidence_updates: list[dict[str, Any]],
        analyses: list[dict[str, Any]],
        round_index: int,
        *,
        schedule: bool = True,
    ) -> list[dict[str, Any]]:
        """Obtain a deflationary check for every supporting verdict, asking once more if needed.

        With ``schedule`` false the declared checks are recorded but no twin task
        is created; closure stays held until a later round can run it.
        """

        if self.config.validation_mode == "exploratory":
            checks = _list_of_dicts(director_payload.get("deflationary_checks"))
            state["robustness_recommendations"] = _merge_by_key(
                state.get("robustness_recommendations") or [], checks, "hypothesis_id"
            )
            checked = {_clean_text(c.get("hypothesis_id")).casefold(): c for c in checks}
            for hypothesis in state.get("hypotheses") or []:
                if _clean_text(hypothesis.get("verdict")) not in {"supported", "partially_supported"}:
                    continue
                check = checked.get(_clean_text(hypothesis.get("id")).casefold())
                hypothesis["deflationary_status"] = (
                    "none_applicable"
                    if check and check.get("alternative_kind") == "none"
                    else "recommended"
                    if check
                    else "not_assessed"
                )
                hypothesis["deflationary_note"] = (
                    _clean_text((check or {}).get("rationale"))
                    or "Additional alternative explanations have not been tested; this is an exploratory finding."
                )
            return []

        updated_ids = {_clean_text(item.get("hypothesis_id")).casefold() for item in evidence_updates}
        considered = list(evidence_updates)
        for item in state.get("hypotheses") or []:
            if not isinstance(item, dict):
                continue
            key = _clean_text(item.get("id")).casefold()
            if (
                key
                and key not in updated_ids
                and _clean_text(item.get("deflationary_status")).lower()
                in {"not_declared", "declared_unscheduled"}
                and _clean_text(item.get("verdict")).lower() in {"supported", "partially_supported"}
                and not _hypothesis_is_closed(item)
            ):
                considered.append(
                    {
                        "hypothesis_id": _clean_text(item.get("id")),
                        "direction": "supports",
                        "verdict": _clean_text(item.get("verdict")).lower(),
                    }
                )
        unscheduled: set[str] = set()

        def absorb(checks: list[dict[str, Any]]) -> list[dict[str, Any]]:
            if schedule:
                created = _synthesize_deflationary_tasks(state, checks, analyses, considered, round_index)
                if created:
                    state["analysis_tasks"] = _merge_analysis_tasks(
                        state.get("analysis_tasks") or [], created
                    )
                return created
            considered_ids = {_clean_text(item.get("hypothesis_id")).casefold() for item in considered}
            for check in checks:
                key = _clean_text(check.get("hypothesis_id")).casefold()
                if (
                    key in considered_ids
                    and _clean_text(check.get("alternative_kind")).lower() != "none"
                    and _clean_text(check.get("covariate"))
                ):
                    unscheduled.add(key)
                    state.setdefault("deflationary_checks", []).append(
                        {
                            "hypothesis_id": _clean_text(check.get("hypothesis_id")),
                            "task_id": "",
                            "source_task_id": _clean_text(check.get("source_task_id")),
                            "alternative_kind": _clean_text(check.get("alternative_kind")).lower(),
                            "covariate": _clean_text(check.get("covariate")),
                            "status": "unscheduled",
                            "round": round_index,
                            "recorded_at": _now_iso(),
                        }
                    )
            return []

        checks = _list_of_dicts(director_payload.get("deflationary_checks"))
        tasks = absorb(checks)
        missing = _record_deflationary_status(
            state, considered, checks, analyses, unscheduled_hypothesis_ids=unscheduled
        )
        if missing:
            retry_payload = self._invoke_role(
                "director",
                {
                    **self._role_payload("director", state),
                    "round_index": round_index,
                    "analyses": _analysis_summaries(analyses, include_prompt=False),
                    "deflationary_checks_required": {
                        "hypothesis_ids": missing,
                        "message": (
                            "Each listed hypothesis received a supporting verdict without a "
                            "deflationary check. Return one deflationary_checks entry per listed "
                            "hypothesis naming the simplest artifactual account and its covariate, "
                            "or alternative_kind=none with the reason no simpler account is "
                            "plausible. Every other field may be an empty list."
                        ),
                    },
                },
            )
            more = _list_of_dicts(retry_payload.get("deflationary_checks"))
            tasks = [*tasks, *absorb(more)]
            checks = [*checks, *more]
            missing = _record_deflationary_status(
                state,
                considered,
                checks,
                analyses,
                unscheduled_hypothesis_ids=unscheduled,
            )
            by_id = {
                _clean_text(item.get("id")).casefold(): item
                for item in state.get("hypotheses") or []
                if isinstance(item, dict)
            }
            for hypothesis_id in missing:
                target = by_id.get(hypothesis_id.casefold())
                if target is not None:
                    target["deflationary_status"] = "not_declared"
        return tasks
