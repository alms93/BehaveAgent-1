"""Scope mapping and landscape surveys for DiscoveryRunner."""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from core._discovery.checkpoints import (
    _append_jsonl,
    _checkpoint_discovery_state,
    _recover_worker_checkpoint,
    _write_json,
)
from core._discovery.config import (
    DISCOVERY_EVIDENCE_NOTE_MAX_CHARS,
    DISCOVERY_LANDSCAPE_ATTEMPT_MAX,
    DiscoveryRuntimeInterrupted,
    _analysis_timeout_seconds,
)
from core._discovery.landscape import (
    _LANDSCAPE_PHASE_ORDER,
    _apply_coverage_updates,
    _distinct_landscape_expansion_surveys,
    _fallback_landscape_surveys,
    _fallback_scope_map,
    _landscape_breadth_gate,
    _landscape_plan_gaps,
    _landscape_plan_is_complete,
    _landscape_scope_inventory,
    _normalize_landscape_surveys,
    _normalize_scope_map,
    _validated_landscape_coverage_updates,
    _validated_landscape_observations,
)
from core._discovery.outcomes import (
    _analysis_result_status,
    _apply_task_completion_contract,
    _compact_analysis_result,
    _reconcile_result_qa,
    _retry_result_context,
)
from core._discovery.values import (
    _clean_text,
    _list_of_dicts,
    _merge_by_key,
    _now_iso,
)
from core.cancellation import ExecutionCancelled, raise_if_cancelled
from core.discovery_result import is_runtime_transport_failure

logger = logging.getLogger(__name__)


class LandscapeSurveyMixin:
    """Coordinate scope mapping and budgeted landscape surveys."""

    def _run_scope_mapping(self, state: dict[str, Any]) -> None:
        raise_if_cancelled()
        payload = self._role_payload("scope_mapper", state)
        try:
            scope_payload = self.role_client.invoke("scope_mapper", payload)
        except ExecutionCancelled:
            raise
        except Exception as exc:
            logger.warning("Discovery scope mapper failed; using canonical fallback (%s).", exc)
            scope_payload = _fallback_scope_map(self.analysis_data)
        scope_map = _normalize_scope_map(scope_payload)
        if not scope_map.get("assays"):
            scope_map = _normalize_scope_map(_fallback_scope_map(self.analysis_data))
        state["scope_map"] = scope_map
        # Scope Mapper domains are candidate scientific orientation, not a
        # checklist that later planning must execute. Coverage begins with the
        # domains the Landscape Survey Planner independently declares.
        state["coverage_ledger"] = {}
        state["updated_at"] = _now_iso()
        _write_json(Path(state["run_dir"]) / "scope_map.json", scope_map)
        _write_json(
            Path(state["run_dir"]) / "coverage_ledger.json",
            state["coverage_ledger"],
        )
        _checkpoint_discovery_state(state)

    def _landscape_budgets(self) -> tuple[int, int]:
        """Return initial and adaptive landscape allocations.

        The landscape cap is independent of downstream scientific work. Max
        uses 16 initial surveys plus up to eight curator-directed expansions;
        Ultimate uses 20 plus up to eight. Smaller/custom profiles use their
        explicit landscape cap in one wave.
        """
        depth = str(self.config.discovery_depth or "balanced")
        total = int(self.config.max_landscape_analyses)
        profile = str(self.config.profile or "custom").strip().lower()
        if depth == "deep" and profile == "max":
            initial = min(16, total)
            adaptive = min(8, max(0, total - initial))
            return initial, adaptive
        if depth == "deep" and profile == "ultimate":
            initial = min(20, total)
            adaptive = min(8, max(0, total - initial))
            return initial, adaptive
        return max(1, total), 0

    def _run_landscape_exploration(self, state: dict[str, Any]) -> bool:
        if self._deadline is not None and time.monotonic() >= self._deadline:
            return False
        raise_if_cancelled()
        return _LandscapeRun(self, state).run()


def _initialize_surveys(surveys: list[dict], *, stage: str, source: str) -> None:
    for survey in surveys:
        survey.update(
            plan_stage=stage,
            plan_source=source,
            status="pending",
            attempts=0,
            analysis_slots_used=0,
            runtime_interruptions=0,
        )


def _attach_survey_metadata(
    outcome: dict, survey: dict, survey_id: str, *, include_task_id: bool = False
) -> None:
    outcome["survey_id"] = survey_id
    if include_task_id:
        outcome["task_id"] = f"landscape:{survey_id}"
    outcome["phase"] = _clean_text(survey.get("phase"))
    outcome["domain_ids"] = list(survey.get("domain_ids") or [])
    outcome["construct_families"] = list(survey.get("construct_families") or [])
    outcome["modalities"] = list(survey.get("modalities") or [])
    outcome["plan_stage"] = _clean_text(survey.get("plan_stage")) or "initial"


def _survey_prompt(survey: dict, prior_status: str, prior_result: dict) -> str:
    execution_prompt = (
        f"Landscape phase: {_clean_text(survey.get('phase'))}\n"
        f"Declared biological domains: "
        f"{json.dumps(survey.get('domain_ids') or [])}\n"
        f"Declared construct families: "
        f"{json.dumps(survey.get('construct_families') or [])}\n"
        f"Declared modalities: {json.dumps(survey.get('modalities') or [])}\n\n"
        f"{survey['prompt']}\n\n"
        "Use at most one representative visual-inspection call for this survey. A second is justified "
        "only when the first inspection returned FAIL and you materially revised the inspected artifact; "
        "reuse unchanged fingerprinted QA. Register each measured construct as a row-level table with "
        "stable subject, session, and time-window identifiers, not only as summaries, and save the code "
        "that measured it with save_analysis_method(), so later rules can reapply it exactly."
    )
    if prior_status in {"partial", "failed", "timed_out", "running"}:
        durable_ids = list(
            dict.fromkeys(
                [
                    _clean_text(value)
                    for field in ("artifact_ids", "published_result_ids")
                    for value in prior_result.get(field) or []
                    if _clean_text(value)
                ]
            )
        )
        execution_prompt += (
            "\n\nThis is a continuation of the same interrupted landscape "
            f"survey, not a new survey. Previous status: {prior_status}. "
            "Reuse completed durable work and finish only the unmet outcome "
            "contract; do not recompute completed stages."
        )
        if durable_ids:
            execution_prompt += " Existing durable outputs: " + ", ".join(durable_ids)
        if _clean_text(prior_result.get("summary")):
            execution_prompt += " Previous result: " + _retry_result_context(prior_result)
    return execution_prompt


def _aggregate_results(analyzed: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "summary": "\n\n".join(
            (
                f"[{item.get('phase')}/{item.get('survey_id')}; "
                f"domains={','.join(item.get('domain_ids') or [])}] "
                f"{str(item.get('summary') or '')}"
            )
            for item in analyzed
        ),
        "artifact_ids": sorted({value for item in analyzed for value in item.get("artifact_ids") or []}),
        "published_result_ids": sorted(
            {value for item in analyzed for value in item.get("published_result_ids") or []}
        ),
        "surveys": analyzed,
    }


class _LandscapeRun:
    """Manage one survey plan, sharing its budget and checkpoints across worker threads."""

    def __init__(self, runner, state: dict[str, Any]):
        self.runner = runner
        self.state = state
        self.started_at = _now_iso()
        self.initial_budget, self.adaptive_budget = self.runner._landscape_budgets()
        self.surveys: list[dict[str, Any]] = []
        self.scope_map = self.state.get("scope_map") or {}
        inventory = _landscape_scope_inventory(self.scope_map)
        self.plan_path = Path(self.state["run_dir"]) / "landscape_plan.json"
        self.slot_lock = threading.Lock()
        self.curation_handoffs: dict[str, dict[str, Any]] = {}
        self.planner_payload = {
            **self.runner._role_payload("landscape_planner", self.state),
            "scope_map": self.scope_map,
            "max_surveys": self.initial_budget,
            "candidate_domains": inventory["candidate_domains"],
            "available_modalities": inventory["available_modalities"],
        }

    def run(self) -> bool:
        gaps, used_fallback = self._prepare_plan()
        self._recover_interrupted_surveys()
        initial = [s for s in self.surveys if s.get("plan_stage") == "initial"]
        self._run_stage(initial)
        results = self._outcomes(initial)
        if not results:
            return False
        initial_count = len(results)
        result, curated, coverage = self._curate_results(results)
        expansion = self._adaptive_surveys(results, result, coverage)
        if expansion:
            self._run_stage(expansion)
            results = self._outcomes(self.surveys)
            result, curated, coverage = self._curate_results(results)

        self._publish(
            results,
            result,
            curated,
            coverage,
            initial_count=initial_count,
            gaps=gaps,
            used_fallback_plan=used_fallback,
        )
        return True

    def _normalized_ledger(self, raw: Any) -> list[dict[str, Any]]:
        raw_surveys = _list_of_dicts(raw)
        normalized = _normalize_landscape_surveys(
            raw_surveys,
            self.scope_map,
            max_surveys=max(
                1,
                len(raw_surveys),
                self.initial_budget + self.adaptive_budget,
            ),
        )
        raw_by_id = {
            _clean_text(item.get("id")).casefold(): item
            for item in raw_surveys
            if _clean_text(item.get("id"))
        }
        for survey in normalized:
            previous = raw_by_id.get(_clean_text(survey.get("id")).casefold()) or {}
            status = _clean_text(previous.get("status")).lower()
            survey["status"] = (
                status
                if status in {"pending", "running", "complete", "partial", "failed", "timed_out"}
                else "pending"
            )
            survey["attempts"] = max(0, int(previous.get("attempts") or 0))
            survey["analysis_slots_used"] = max(
                0,
                int(
                    previous.get("analysis_slots_used")
                    if previous.get("analysis_slots_used") is not None
                    else previous.get("attempts") or 0
                ),
            )
            survey["runtime_interruptions"] = max(0, int(previous.get("runtime_interruptions") or 0))
            survey["plan_stage"] = _clean_text(previous.get("plan_stage")) or "initial"
            survey["plan_source"] = _clean_text(previous.get("plan_source")) or "planner"
            if isinstance(previous.get("result"), dict):
                survey["result"] = _compact_analysis_result(previous["result"])
            for field in ("started_at", "completed_at"):
                if _clean_text(previous.get(field)):
                    survey[field] = _clean_text(previous.get(field))
        return normalized

    def _prepare_plan(self) -> tuple[dict, bool]:
        """Resume an existing ledger or repair a new plan before falling back."""
        initial_plan_path = Path(self.state["run_dir"]) / "landscape_initial_plan.json"
        resumed_plan = False
        if self.plan_path.is_file():
            try:
                self.surveys = self._normalized_ledger(json.loads(self.plan_path.read_text(encoding="utf-8")))
                resumed_plan = bool(self.surveys)
            except (OSError, TypeError, ValueError):
                self.surveys = []
        if not resumed_plan and self.initial_budget > 1:
            try:
                planned = self.runner.role_client.invoke("landscape_planner", self.planner_payload)
                self.surveys = _normalize_landscape_surveys(
                    _list_of_dicts(planned.get("surveys")),
                    self.scope_map,
                    max_surveys=self.initial_budget,
                )
            except ExecutionCancelled:
                raise
            except Exception as exc:
                logger.warning("Discovery landscape planner failed (%s).", exc)
                self.surveys = []
        gaps = _landscape_plan_gaps(self.surveys, self.scope_map, max_surveys=self.initial_budget)
        if not resumed_plan and self.surveys and not _landscape_plan_is_complete(gaps):
            try:
                repaired = self.runner.role_client.invoke(
                    "landscape_planner",
                    {
                        **self.planner_payload,
                        "proposed_surveys": self.surveys,
                        "plan_gaps": gaps,
                        "instruction": (
                            "Return a complete replacement plan that closes every semantic "
                            "coverage gap; do not merely append prose."
                        ),
                    },
                )
                repaired_surveys = _normalize_landscape_surveys(
                    _list_of_dicts(repaired.get("surveys")),
                    self.scope_map,
                    max_surveys=self.initial_budget,
                )
                repaired_gaps = _landscape_plan_gaps(
                    repaired_surveys,
                    self.scope_map,
                    max_surveys=self.initial_budget,
                )
                if _landscape_plan_is_complete(repaired_gaps):
                    self.surveys = repaired_surveys
                    gaps = repaired_gaps
            except ExecutionCancelled:
                raise
            except Exception as exc:
                logger.warning("Discovery landscape plan repair failed (%s).", exc)
        used_fallback_plan = any(survey.get("plan_source") == "fallback" for survey in self.surveys)
        if not resumed_plan and (not self.surveys or not _landscape_plan_is_complete(gaps)):
            used_fallback_plan = True
            self.surveys = _fallback_landscape_surveys(self.scope_map)
            gaps = _landscape_plan_gaps(
                self.surveys,
                self.scope_map,
                max_surveys=self.initial_budget,
            )
        if not resumed_plan:
            _initialize_surveys(
                self.surveys, stage="initial", source="fallback" if used_fallback_plan else "planner"
            )
            _write_json(initial_plan_path, self.surveys)
            _write_json(self.plan_path, self.surveys)
        return gaps, used_fallback_plan

    def _adaptive_surveys(
        self, results: list[dict], result: dict, coverage_updates: list[dict]
    ) -> list[dict]:
        adaptive_surveys = [
            survey for survey in self.surveys if survey.get("plan_stage") == "adaptive_expansion"
        ]
        if adaptive_surveys:
            return adaptive_surveys
        if not (
            self.adaptive_budget > 0
            and self.runner._landscape_analyses_used < self.runner.config.max_landscape_analyses
            and (self.runner._deadline is None or time.monotonic() < self.runner._deadline)
        ):
            _write_json(Path(self.state["run_dir"]) / "landscape_expansion_plan.json", [])
            return []

        expansion_payload = {
            **self.planner_payload,
            "planning_stage": "adaptive_expansion",
            "max_surveys": self.adaptive_budget,
            "initial_landscape_plan": [
                {
                    "id": survey.get("id"),
                    "phase": survey.get("phase"),
                    "domain_ids": survey.get("domain_ids") or [],
                    "construct_families": survey.get("construct_families") or [],
                    "modalities": survey.get("modalities") or [],
                }
                for survey in self.surveys
            ],
            "initial_landscape_analysis": {
                "artifact_ids": result.get("artifact_ids") or [],
                "published_result_ids": result.get("published_result_ids") or [],
                "surveys": [
                    {
                        "id": item.get("survey_id"),
                        "phase": item.get("phase"),
                        "domain_ids": item.get("domain_ids") or [],
                        "construct_families": item.get("construct_families") or [],
                        "status": _analysis_result_status(item),
                        "summary": str(item.get("summary") or "")[:3000],
                        "artifact_ids": item.get("artifact_ids") or [],
                        "published_result_ids": item.get("published_result_ids") or [],
                    }
                    for item in results
                ],
            },
            "initial_coverage_updates": coverage_updates,
            "instruction": (
                "Return only additional scientifically distinct surveys. Use the "
                "first-pass results to target meaningful unexamined constructs, "
                "contradictions, heterogeneity, unexplained structure, or relationships "
                "that could materially broaden later hypothesis formation. Do not "
                "repeat readiness, prior computations, or the initial plan."
            ),
        }
        try:
            expanded = self.runner.role_client.invoke("landscape_planner", expansion_payload)
            normalized_expansion = _normalize_landscape_surveys(
                _list_of_dicts(expanded.get("surveys")),
                self.scope_map,
                max_surveys=self.adaptive_budget,
            )
            adaptive_surveys = _distinct_landscape_expansion_surveys(
                normalized_expansion,
                self.surveys,
                max_surveys=self.adaptive_budget,
            )
        except ExecutionCancelled:
            raise
        except Exception as exc:
            logger.warning("Discovery landscape expansion planning failed (%s).", exc)
            adaptive_surveys = []
        _initialize_surveys(adaptive_surveys, stage="adaptive_expansion", source="planner")
        _write_json(
            Path(self.state["run_dir"]) / "landscape_expansion_plan.json",
            adaptive_surveys,
        )
        if adaptive_surveys:
            self.surveys.extend(adaptive_surveys)
            _write_json(self.plan_path, self.surveys)
        return adaptive_surveys

    def _claim_survey_slot(self, survey: dict) -> bool:
        stage = _clean_text(survey.get("plan_stage")) or "initial"
        stage_budget = self.adaptive_budget if stage == "adaptive_expansion" else self.initial_budget
        with self.slot_lock:
            stage_slots_used = sum(
                int(item.get("analysis_slots_used") or 0)
                for item in self.surveys
                if (_clean_text(item.get("plan_stage")) or "initial") == stage
            )
            if stage_slots_used >= stage_budget or not self.runner._claim_analysis_slot("landscape"):
                return False
            survey["analysis_slots_used"] = int(survey.get("analysis_slots_used") or 0) + 1
        return True

    def _run_survey(self, survey: dict[str, Any], *, parallel_execution: bool) -> dict[str, Any] | None:
        if not self._claim_survey_slot(survey):
            return None
        survey_id = _clean_text(survey.get("id")) or "landscape"
        prior_status = _clean_text(survey.get("status")).lower()
        prior_result = dict(survey.get("result") or {})
        with self.runner._ledger_lock:
            survey["status"] = "running"
            survey["attempts"] = int(survey.get("attempts") or 0) + 1
            survey["started_at"] = _now_iso()
            _write_json(self.plan_path, self.surveys)
            _checkpoint_discovery_state(self.state)
        execution_prompt = _survey_prompt(survey, prior_status, prior_result)
        outcome = self.runner._execute_analysis(
            execution_prompt,
            task_id=f"landscape:{survey_id}",
            timeout_s=_analysis_timeout_seconds(self.runner.config),
            parallel=parallel_execution,
            attempt=int(survey.get("attempts") or 1),
        )
        if not isinstance(outcome, dict):
            outcome = {"summary": str(outcome), "artifact_ids": [], "published_result_ids": []}
        if is_runtime_transport_failure(outcome):
            self._record_interruption(survey, outcome, survey_id)
            raise DiscoveryRuntimeInterrupted(
                f"Codex app-server transport interrupted landscape survey {survey_id}."
            )
        outcome = _apply_task_completion_contract(survey, dict(outcome))
        outcome = _reconcile_result_qa(survey, outcome)
        self.runner._record_worker_qa_impact(survey, outcome)
        _attach_survey_metadata(outcome, survey, survey_id)
        self.curation_handoffs[survey_id.casefold()] = dict(outcome)
        with self.runner._ledger_lock:
            survey["status"] = _analysis_result_status(outcome)
            survey["result"] = _compact_analysis_result(outcome)
            survey["completed_at"] = _now_iso()
            _write_json(self.plan_path, self.surveys)
            _checkpoint_discovery_state(self.state)
        return outcome

    def _record_interruption(self, survey: dict, outcome: dict, survey_id: str) -> None:
        durable = bool(
            outcome.get("durable_work") or outcome.get("artifact_ids") or outcome.get("published_result_ids")
        )
        if not durable:
            self.runner._refund_analysis_slot("landscape")
        with self.runner._ledger_lock:
            if not durable:
                survey["analysis_slots_used"] = max(0, int(survey.get("analysis_slots_used") or 0) - 1)
            survey["runtime_interruptions"] = int(survey.get("runtime_interruptions") or 0) + 1
            survey["status"] = "pending"
            survey["result"] = _compact_analysis_result(outcome)
            survey["completed_at"] = _now_iso()
            self.state.setdefault("runtime_interruptions", []).append(
                {
                    "at": _now_iso(),
                    "stage": "landscape",
                    "task_id": f"landscape:{survey_id}",
                    "durable_work": durable,
                    "error": _clean_text(outcome.get("error"))[:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS],
                }
            )
            _write_json(self.plan_path, self.surveys)
            _checkpoint_discovery_state(self.state)

    def _outcomes(self, surveys: list[dict]) -> list[dict]:
        return [outcome for survey in surveys if (outcome := self._survey_outcome(survey)) is not None]

    def _survey_outcome(self, survey: dict[str, Any]) -> dict[str, Any] | None:
        result = survey.get("result")
        if not isinstance(result, dict):
            return None
        survey_id = _clean_text(survey.get("id"))
        outcome = self.curation_handoffs.get(survey_id.casefold())
        if outcome is None:
            outcome = _recover_worker_checkpoint(
                self.runner.analysis_data,
                self.state["run_dir"],
                f"landscape:{survey_id}",
            )
        outcome = dict(outcome or result)
        _attach_survey_metadata(outcome, survey, survey_id, include_task_id=True)
        return outcome

    def _recover_interrupted_surveys(self) -> None:
        """Attach the latest worker handoff before retrying an interrupted survey."""
        changed = False
        for survey in self.surveys:
            if _clean_text(survey.get("status")).lower() != "running":
                continue
            task_id = f"landscape:{_clean_text(survey.get('id'))}"
            checkpoint = _recover_worker_checkpoint(
                self.runner.analysis_data,
                self.state["run_dir"],
                task_id,
            )
            if checkpoint is not None:
                survey["result"] = _compact_analysis_result(checkpoint)
                survey["status"] = checkpoint["status"]
            else:
                survey["status"] = "failed"
                survey["result"] = _compact_analysis_result(
                    {
                        "status": "failed",
                        "summary": (
                            "The previous process ended while this landscape "
                            "survey was running and left no recoverable handoff."
                        ),
                        "artifact_ids": [],
                        "published_result_ids": [],
                    }
                )
            survey["completed_at"] = _now_iso()
            changed = True
        if changed:
            _write_json(self.plan_path, self.surveys)
            _checkpoint_discovery_state(self.state)

    def _run_stage(self, planned: list[dict]) -> None:
        self._execute_surveys(planned, retry_incomplete=False)
        self._execute_surveys(planned, retry_incomplete=True)

    def _execute_surveys(self, planned: list[dict], *, retry_incomplete: bool) -> None:
        for phase in _LANDSCAPE_PHASE_ORDER:
            phase_surveys = [
                survey
                for survey in planned
                if survey.get("phase") == phase
                and (
                    _clean_text(survey.get("status")).lower() == "pending"
                    if not retry_incomplete
                    else _clean_text(survey.get("status")).lower() in {"partial", "failed", "timed_out"}
                    and int(survey.get("analysis_slots_used") or 0) < DISCOVERY_LANDSCAPE_ATTEMPT_MAX
                )
            ]
            if not phase_surveys:
                continue
            workers = self.runner._effective_parallel_workers(len(phase_surveys))
            if workers > 1:
                with ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix=f"discovery-landscape-{phase}",
                ) as pool:
                    futures = [
                        pool.submit(
                            self._run_survey,
                            survey,
                            parallel_execution=True,
                        )
                        for survey in phase_surveys
                    ]
                    for future in futures:
                        future.result()
            else:
                for survey in phase_surveys:
                    raise_if_cancelled()
                    if self._run_survey(survey, parallel_execution=False) is None:
                        break
            if self.runner._landscape_analyses_used >= self.runner.config.max_landscape_analyses:
                break
            if self.runner._deadline is not None and time.monotonic() >= self.runner._deadline:
                break

    def _curate_results(self, analyzed: list[dict]) -> tuple[dict, dict, list[dict]]:
        planned = self.surveys
        aggregated = _aggregate_results(analyzed)
        curator_payload = {
            **self.runner._role_payload("landscape_curator", self.state),
            "scope_map": self.scope_map,
            "landscape_plan": planned,
            "landscape_analysis": aggregated,
        }
        try:
            curated_payload = self.runner.role_client.invoke("landscape_curator", curator_payload)
        except ExecutionCancelled:
            raise
        except Exception as exc:
            logger.warning("Discovery landscape curator failed (%s).", exc)
            curated_payload = {
                "landscape_summary": str(aggregated.get("summary") or ""),
                "observations": [],
                "coverage_updates": [],
            }
        validated_updates = _validated_landscape_coverage_updates(
            planned,
            analyzed,
            _list_of_dicts(curated_payload.get("coverage_updates")),
        )
        return aggregated, curated_payload, validated_updates

    def _record_observations(
        self, results: list[dict], curated: dict, coverage_updates: list[dict]
    ) -> tuple[list, list]:
        _apply_coverage_updates(self.state["coverage_ledger"], coverage_updates)
        coverage_ids = {
            _clean_text(item.get("domain_id")).casefold(): _clean_text(item.get("domain_id"))
            for item in coverage_updates
            if _clean_text(item.get("status")).lower() in {"surveyed", "signal", "surveyed_no_clear_signal"}
        }
        observations, provisional_observations = _validated_landscape_observations(
            self.surveys,
            results,
            curated.get("observations"),
        )
        observations = [
            observation
            for observation in observations
            if _clean_text(observation.get("domain")).casefold() in coverage_ids
        ]
        provisional_observations = [
            observation
            for observation in provisional_observations
            if _clean_text(observation.get("domain")).casefold() in coverage_ids
        ]
        self.state["observations"] = _merge_by_key(self.state.get("observations", []), observations, "id")
        canonical_observation_ids = {
            _clean_text(item.get("id")).casefold()
            for item in self.state["observations"]
            if _clean_text(item.get("id"))
        }
        self.state["provisional_landscape_notes"] = [
            item
            for item in _merge_by_key(
                self.state.get("provisional_landscape_notes", []),
                provisional_observations,
                "id",
            )
            if _clean_text(item.get("id")).casefold() not in canonical_observation_ids
        ]
        return observations, provisional_observations

    def _survey_manifest(self) -> list[dict]:
        survey_manifest = []
        for survey in self.surveys:
            compact_result = survey.get("result") or {}
            survey_manifest.append(
                {
                    "id": survey.get("id"),
                    "phase": survey.get("phase"),
                    "domain_ids": survey.get("domain_ids") or [],
                    "construct_families": survey.get("construct_families") or [],
                    "modalities": survey.get("modalities") or [],
                    "plan_stage": survey.get("plan_stage") or "initial",
                    "status": survey.get("status") or "pending",
                    "attempts": int(survey.get("attempts") or 0),
                    "analysis_slots_used": int(survey.get("analysis_slots_used") or 0),
                    "runtime_interruptions": int(survey.get("runtime_interruptions") or 0),
                    "artifact_ids": compact_result.get("artifact_ids") or [],
                    "published_result_ids": (compact_result.get("published_result_ids") or []),
                }
            )
        return survey_manifest

    def _canonical_summary(self) -> str:
        canonical_summary = "\n".join(
            (
                f"[{item.get('assay')}/{item.get('domain')}; "
                f"source={item.get('source_analysis_id')}] "
                f"{item.get('observation')}"
            )
            for item in self.state.get("observations") or []
            if _clean_text(item.get("observation"))
            and _clean_text(item.get("evidence_status")).lower() == "complete"
        )
        if not canonical_summary:
            canonical_summary = (
                "No evidence-bound observation from a completed landscape worker "
                "was available to seed hypothesis generation."
            )
        return canonical_summary

    def _publish(
        self,
        results: list[dict],
        result: dict,
        curated: dict,
        coverage_updates: list[dict],
        *,
        initial_count: int,
        gaps: dict,
        used_fallback_plan: bool,
    ) -> None:
        _write_json(self.plan_path, self.surveys)
        observations, provisional_observations = self._record_observations(results, curated, coverage_updates)
        breadth_gate = _landscape_breadth_gate(
            coverage_updates,
            planned_surveys=self.surveys,
            results=results,
        )
        all_surveys_complete = bool(self.surveys) and all(
            _clean_text(survey.get("status")).lower() == "complete" for survey in self.surveys
        )
        landscape_status = "complete" if breadth_gate["passed"] and all_surveys_complete else "partial"
        if all_surveys_complete and not observations:
            pending = {
                "status": "curation_pending",
                "reason": (
                    "Completed landscape surveys yielded zero validated, evidence-bound curator observations."
                ),
                "survey_count": len(results),
                "survey_ids": [item.get("survey_id") for item in results],
                "updated_at": _now_iso(),
            }
            _write_json(
                Path(self.state["run_dir"]) / "landscape_curation_pending.json",
                pending,
            )
            self.state["landscape_curation_pending"] = True
        phase_counts = {
            phase: sum(1 for item in results if item.get("phase") == phase)
            for phase in _LANDSCAPE_PHASE_ORDER
        }
        survey_manifest = self._survey_manifest()
        canonical_summary = self._canonical_summary()
        findings = {
            "summary": str(curated.get("landscape_summary") or result.get("summary") or ""),
            "canonical_summary": canonical_summary,
            "analysis_summary": str(result.get("summary") or ""),
            "artifact_ids": [str(item) for item in result.get("artifact_ids") or []],
            "published_result_ids": [str(item) for item in result.get("published_result_ids") or []],
            "coverage_updates": coverage_updates,
            "observation_ids": [item["id"] for item in observations],
            "provisional_observation_ids": [item["id"] for item in provisional_observations],
            "provisional_observation_count": len(self.state.get("provisional_landscape_notes") or []),
            "survey_count": len(results),
            "initial_survey_budget": self.initial_budget,
            "adaptive_survey_budget": self.adaptive_budget,
            "initial_survey_count": initial_count,
            "adaptive_survey_count": sum(
                1 for item in results if item.get("plan_stage") == "adaptive_expansion"
            ),
            "survey_manifest": survey_manifest,
            "phase_counts": phase_counts,
            "breadth_gate": breadth_gate,
            "plan_gaps": gaps,
            "used_fallback_plan": used_fallback_plan,
            "status": landscape_status,
            "completed_at": _now_iso(),
        }
        self.state["landscape_findings"] = findings
        self.state["updated_at"] = _now_iso()
        _append_jsonl(
            Path(self.state["run_dir"]) / "rounds.jsonl",
            {
                "round": 0,
                "kind": "phenotype_landscape",
                "started_at": self.started_at,
                "surveys": survey_manifest,
                "scope_map": self.scope_map,
                "landscape_findings": findings,
            },
        )
        _write_json(
            Path(self.state["run_dir"]) / "coverage_ledger.json",
            self.state["coverage_ledger"],
        )
        _write_json(
            Path(self.state["run_dir"]) / "landscape_coverage_matrix.json",
            coverage_updates,
        )
        _write_json(Path(self.state["run_dir"]) / "observations.json", self.state["observations"])
        _write_json(
            Path(self.state["run_dir"]) / "provisional_landscape_notes.json",
            self.state.get("provisional_landscape_notes") or [],
        )
        _checkpoint_discovery_state(self.state)
