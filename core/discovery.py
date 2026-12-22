"""Coordinate a Discovery run, from the first survey to the final report.

DiscoveryRunner owns the experiment state and the shared role and worker clients.
Budget, preflight, survey and round methods live in core._discovery. The remaining
modules there operate on explicit records and can be tested independently.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from core._discovery.budget import DiscoveryBudgetMixin
from core._discovery.checkpoints import (
    _append_jsonl,
    _checkpoint_discovery_state,
    _definition_preflight_slot_usage,
    _legacy_analysis_slot_usage,
    _record_established_findings,
    _record_hypothesis_outcomes,
    _recover_worker_checkpoint,
    _registry_record_run,
    _terminal_hypothesis_outcomes,
    _validated_established_findings,
    _write_json,
    load_discovery_run_state,
)
from core._discovery.checkpoints import _dataset_fingerprint as _dataset_fingerprint
from core._discovery.checkpoints import discovery_run_dir as discovery_run_dir
from core._discovery.closure import _close_hypothesis, _hypothesis_is_closed
from core._discovery.config import (
    DISCOVERY_APPLICABILITY_STATUS_MARKER as DISCOVERY_APPLICABILITY_STATUS_MARKER,
)
from core._discovery.config import (
    DISCOVERY_BRANCH_HYPOTHESIS_MAX,
    DISCOVERY_DEPTH_GUIDANCE,
    DISCOVERY_EVIDENCE_DIRECTIONS,
    DISCOVERY_EVIDENCE_NOTE_MAX_CHARS,
    DISCOVERY_HYPOTHESIS_VERDICTS,
    DISCOVERY_INITIAL_HYPOTHESIS_MAX,
    DISCOVERY_LITERATURE_CHECKS_PER_ROUND,
    DISCOVERY_LITERATURE_RESULTS_TOP,
    DISCOVERY_NO_SCHEDULABLE_ROUNDS_MAX,
    DISCOVERY_PAYLOAD_RECENT_ROUNDS,
    DISCOVERY_STATUS_BLOCKED,
    DISCOVERY_STATUS_CANCELLED,
    DISCOVERY_STATUS_PARTIAL,
    DISCOVERY_STATUS_RUNNING,
    DISCOVERY_THEORY_LITERATURE_CHECKS_MAX,
    AnalysisRunner,
    DiscoveryBudgetExhausted,
    DiscoveryConfig,
    DiscoveryResumeGoalMismatch,
    DiscoveryRuntimeInterrupted,
)
from core._discovery.config import (
    DISCOVERY_CARRIED_DIRECTIONS_CAP as DISCOVERY_CARRIED_DIRECTIONS_CAP,
)
from core._discovery.config import (
    DISCOVERY_CHAIN_LINKS_PER_ROUND as DISCOVERY_CHAIN_LINKS_PER_ROUND,
)
from core._discovery.config import (
    DISCOVERY_CLOSURE_NOTE_MAX_CHARS as DISCOVERY_CLOSURE_NOTE_MAX_CHARS,
)
from core._discovery.config import (
    DISCOVERY_CLOSURE_RESERVE_MIN as DISCOVERY_CLOSURE_RESERVE_MIN,
)
from core._discovery.config import (
    DISCOVERY_CLOSURE_TASKS_PER_HYPOTHESIS as DISCOVERY_CLOSURE_TASKS_PER_HYPOTHESIS,
)
from core._discovery.config import (
    DISCOVERY_CONFIDENCE_LEVELS as DISCOVERY_CONFIDENCE_LEVELS,
)
from core._discovery.config import (
    DISCOVERY_DEFINITION_MANIFEST_MAX_BYTES as DISCOVERY_DEFINITION_MANIFEST_MAX_BYTES,
)
from core._discovery.config import (
    DISCOVERY_DEFINITION_MANIFEST_MAX_ITEMS as DISCOVERY_DEFINITION_MANIFEST_MAX_ITEMS,
)
from core._discovery.config import (
    DISCOVERY_DEFINITION_RECOMPILE_MAX as DISCOVERY_DEFINITION_RECOMPILE_MAX,
)
from core._discovery.config import DISCOVERY_DEPTHS as DISCOVERY_DEPTHS
from core._discovery.config import (
    DISCOVERY_DIRECTIONAL_MODEL_VERDICTS as DISCOVERY_DIRECTIONAL_MODEL_VERDICTS,
)
from core._discovery.config import (
    DISCOVERY_DISPOSITION_PROSE_MARKERS as DISCOVERY_DISPOSITION_PROSE_MARKERS,
)
from core._discovery.config import (
    DISCOVERY_ESTABLISHED_FINDINGS_CAP as DISCOVERY_ESTABLISHED_FINDINGS_CAP,
)
from core._discovery.config import (
    DISCOVERY_EVIDENCE_DISPOSITION_MARKER as DISCOVERY_EVIDENCE_DISPOSITION_MARKER,
)
from core._discovery.config import (
    DISCOVERY_EXPLORATION_MIN_DOWNSTREAM as DISCOVERY_EXPLORATION_MIN_DOWNSTREAM,
)
from core._discovery.config import (
    DISCOVERY_EXPLORATION_MIN_ROUNDS as DISCOVERY_EXPLORATION_MIN_ROUNDS,
)
from core._discovery.config import (
    DISCOVERY_EXPLORATION_RESERVE_FRACTION as DISCOVERY_EXPLORATION_RESERVE_FRACTION,
)
from core._discovery.config import (
    DISCOVERY_EXPLORATION_STALL_ROUNDS as DISCOVERY_EXPLORATION_STALL_ROUNDS,
)
from core._discovery.config import (
    DISCOVERY_HYPOTHESIS_CLOSURE_STATUSES as DISCOVERY_HYPOTHESIS_CLOSURE_STATUSES,
)
from core._discovery.config import (
    DISCOVERY_INTERACTION_GOAL_MARKERS as DISCOVERY_INTERACTION_GOAL_MARKERS,
)
from core._discovery.config import (
    DISCOVERY_LANDSCAPE_ATTEMPT_MAX as DISCOVERY_LANDSCAPE_ATTEMPT_MAX,
)
from core._discovery.config import (
    DISCOVERY_LITERATURE_ABSTRACT_MAX_CHARS as DISCOVERY_LITERATURE_ABSTRACT_MAX_CHARS,
)
from core._discovery.config import (
    DISCOVERY_LITERATURE_AUTHORS_MAX as DISCOVERY_LITERATURE_AUTHORS_MAX,
)
from core._discovery.config import (
    DISCOVERY_LITERATURE_CHECK_MAX as DISCOVERY_LITERATURE_CHECK_MAX,
)
from core._discovery.config import (
    DISCOVERY_LITERATURE_HEDGE_TOKENS as DISCOVERY_LITERATURE_HEDGE_TOKENS,
)
from core._discovery.config import (
    DISCOVERY_LITERATURE_QUERY_WORDS as DISCOVERY_LITERATURE_QUERY_WORDS,
)
from core._discovery.config import (
    DISCOVERY_MAX_DECISIVE_EVIDENCE_UPDATES as DISCOVERY_MAX_DECISIVE_EVIDENCE_UPDATES,
)
from core._discovery.config import (
    DISCOVERY_MAX_VISUAL_IMAGES_PER_CALL as DISCOVERY_MAX_VISUAL_IMAGES_PER_CALL,
)
from core._discovery.config import (
    DISCOVERY_MECHANICAL_FAILURE_MARKERS as DISCOVERY_MECHANICAL_FAILURE_MARKERS,
)
from core._discovery.config import (
    DISCOVERY_MODEL_BOARD_LIVE_CAP as DISCOVERY_MODEL_BOARD_LIVE_CAP,
)
from core._discovery.config import (
    DISCOVERY_MODEL_BOARD_TOTAL_CAP as DISCOVERY_MODEL_BOARD_TOTAL_CAP,
)
from core._discovery.config import (
    DISCOVERY_MODEL_PREDICTIONS_CAP as DISCOVERY_MODEL_PREDICTIONS_CAP,
)
from core._discovery.config import (
    DISCOVERY_NULL_BLOCKING_WARNINGS as DISCOVERY_NULL_BLOCKING_WARNINGS,
)
from core._discovery.config import (
    DISCOVERY_PARTIAL_REATTEMPT_MAX as DISCOVERY_PARTIAL_REATTEMPT_MAX,
)
from core._discovery.config import (
    DISCOVERY_PAYLOAD_MAX_HYPOTHESES as DISCOVERY_PAYLOAD_MAX_HYPOTHESES,
)
from core._discovery.config import (
    DISCOVERY_PLANNING_REJECTIONS_CAP as DISCOVERY_PLANNING_REJECTIONS_CAP,
)
from core._discovery.config import DISCOVERY_PROFILES as DISCOVERY_PROFILES
from core._discovery.config import (
    DISCOVERY_QA_IMPACT_MARKER as DISCOVERY_QA_IMPACT_MARKER,
)
from core._discovery.config import (
    DISCOVERY_QA_SCOPE_MARKER as DISCOVERY_QA_SCOPE_MARKER,
)
from core._discovery.config import (
    DISCOVERY_REGISTRY_DEFINITIONS_CAP as DISCOVERY_REGISTRY_DEFINITIONS_CAP,
)
from core._discovery.config import (
    DISCOVERY_REVIEW_POLICY_CAP as DISCOVERY_REVIEW_POLICY_CAP,
)
from core._discovery.config import (
    DISCOVERY_SCIENTIFIC_OUTCOME_MARKER as DISCOVERY_SCIENTIFIC_OUTCOME_MARKER,
)
from core._discovery.config import (
    DISCOVERY_STATUS_COMPLETE as DISCOVERY_STATUS_COMPLETE,
)
from core._discovery.config import (
    DISCOVERY_STRUCTURED_BLOCK_TOKENS as DISCOVERY_STRUCTURED_BLOCK_TOKENS,
)
from core._discovery.config import (
    DISCOVERY_TASK_MAX_MINUTES as DISCOVERY_TASK_MAX_MINUTES,
)
from core._discovery.config import (
    DISCOVERY_TASK_MIN_TIMEOUT_SECONDS as DISCOVERY_TASK_MIN_TIMEOUT_SECONDS,
)
from core._discovery.config import DISCOVERY_TASK_STATUSES as DISCOVERY_TASK_STATUSES
from core._discovery.config import (
    DISCOVERY_TERMINAL_HYPOTHESIS_VERDICTS as DISCOVERY_TERMINAL_HYPOTHESIS_VERDICTS,
)
from core._discovery.config import (
    DISCOVERY_TRIAGE_PER_ROUND_CAP as DISCOVERY_TRIAGE_PER_ROUND_CAP,
)
from core._discovery.config import (
    DiscoveryPreflightInterrupted as DiscoveryPreflightInterrupted,
)
from core._discovery.config import (
    _analysis_timeout_seconds as _analysis_timeout_seconds,
)
from core._discovery.definitions import (
    _decision_component_status,
    _definition_protocol_manifest,
    _migrate_legacy_definition_workflow,
)
from core._discovery.definitions import (
    _definition_component_contract_issues as _definition_component_contract_issues,
)
from core._discovery.definitions import (
    _definition_component_scope_issues as _definition_component_scope_issues,
)
from core._discovery.definitions import (
    _definition_fingerprint as _definition_fingerprint,
)
from core._discovery.definitions import (
    _downgrade_unresolved_component_adjustments as _downgrade_unresolved_component_adjustments,
)
from core._discovery.definitions import _freeze_definition as _freeze_definition
from core._discovery.definitions import (
    _freeze_definition_batch as _freeze_definition_batch,
)
from core._discovery.definitions import (
    _missing_required_decision_components as _missing_required_decision_components,
)
from core._discovery.definitions import (
    _reusable_input_table_id as _reusable_input_table_id,
)
from core._discovery.definitions import (
    _settle_component_scopes as _settle_component_scopes,
)
from core._discovery.deflation import _deflation_hold_reasons as _deflation_hold_reasons
from core._discovery.deflation import (
    _deflation_pending_hypothesis_ids as _deflation_pending_hypothesis_ids,
)
from core._discovery.deflation import (
    _guard_deflationary_verdicts as _guard_deflationary_verdicts,
)
from core._discovery.deflation import (
    _record_deflationary_status as _record_deflationary_status,
)
from core._discovery.deflation import (
    _synthesize_deflationary_tasks as _synthesize_deflationary_tasks,
)
from core._discovery.evidence import _apply_evidence_updates as _apply_evidence_updates
from core._discovery.evidence import (
    _apply_verdict_reconciliation,
    _director_evidence_context,
    _evidence_ledger,
    _published_result_ids,
)
from core._discovery.evidence import (
    _guard_evidence_updates_for_decision_components as _guard_evidence_updates_for_decision_components,
)
from core._discovery.evidence import _merge_review_policy as _merge_review_policy
from core._discovery.hypotheses import (
    _GOAL_FACTOR_GENERIC_WORDS,
    _branch_request_key,
    _derive_scientific_direction_graph,
    _ensure_hypothesis_theme_links,
    _exploration_branch_candidates,
    _factor_tokens,
    _hypothesis_goal_coverage_issues,
    _literature_query,
    _literature_result_record,
    _merge_branch_requests,
    _normalize_hypotheses,
    _normalize_research_themes,
    _scope_literature_queries,
    _select_hypotheses_for_literature_check,
)
from core._discovery.landscape import _apply_coverage_updates as _apply_coverage_updates
from core._discovery.landscape import _landscape_breadth_gate as _landscape_breadth_gate
from core._discovery.landscape import _landscape_plan_gaps as _landscape_plan_gaps
from core._discovery.landscape import (
    _normalize_landscape_surveys as _normalize_landscape_surveys,
)
from core._discovery.landscape import (
    _validated_landscape_coverage_updates as _validated_landscape_coverage_updates,
)
from core._discovery.landscape import (
    _validated_landscape_observations as _validated_landscape_observations,
)
from core._discovery.lifecycle import _apply_closure_updates as _apply_closure_updates
from core._discovery.lifecycle import (
    _apply_design_triage_closure as _apply_design_triage_closure,
)
from core._discovery.lifecycle import (
    _apply_hypothesis_dependencies,
    _close_open_hypotheses_at_budget_boundary,
    _decisive_result_digest,
    _failed_applicability_blockers,
    _reopen_budget_closed_work,
)
from core._discovery.lifecycle import (
    _reconciled_decisive_analyses as _reconciled_decisive_analyses,
)
from core._discovery.lifecycle import (
    _reopen_hypotheses_with_passing_definitions as _reopen_hypotheses_with_passing_definitions,
)
from core._discovery.lifecycle import (
    _settle_hypothesis_dependency_links as _settle_hypothesis_dependency_links,
)
from core._discovery.materialization import _bind_resolved_input_contracts
from core._discovery.materialization import (
    _merge_analysis_tasks as _merge_analysis_tasks,
)
from core._discovery.materialization import (
    _synthesize_materialization_tasks as _synthesize_materialization_tasks,
)
from core._discovery.models import (
    _normalize_model_board,
    _retire_models_with_contradicted_dependencies,
    _score_model_consistency,
)
from core._discovery.outcomes import (
    _analysis_result_status,
    _apply_materialization_completion_contract,
    _apply_task_completion_contract,
    _compact_analysis_result,
    _deterministic_contract_failure,
    _effective_result_qa_impact,
    _extract_applicability_status,
    _extract_qa_impact,
    _failure_fingerprint,
    _mechanical_failure_summary,
    _reconcile_result_qa,
    _recover_contract_completed_tasks_on_resume,
    _retry_result_context,
)
from core._discovery.outcomes import _decision_result_route as _decision_result_route
from core._discovery.outcomes import (
    _evidence_disposition_note as _evidence_disposition_note,
)
from core._discovery.outcomes import (
    _extract_evidence_disposition as _extract_evidence_disposition,
)
from core._discovery.outcomes import _extract_qa_scope as _extract_qa_scope
from core._discovery.outcomes import (
    _extract_scientific_outcome as _extract_scientific_outcome,
)
from core._discovery.payloads import (
    _adjudication_hypothesis_cards,
    _analysis_data_summary,
    _analysis_task_summaries,
    _cap_payload_hypotheses,
    _compact_hypothesis_cards,
    _compact_landscape_findings,
    _compact_role_output,
    _compact_round_analysis_summaries,
    _definition_hypothesis_cards,
    _normalize_next_directions,
    _planning_hypothesis_cards,
    _summarize_value,
)
from core._discovery.planning import (
    _bind_frozen_definition_protocols as _bind_frozen_definition_protocols,
)
from core._discovery.planning import _normalize_triage as _normalize_triage
from core._discovery.planning import (
    _unplanned_closure_components as _unplanned_closure_components,
)
from core._discovery.preflight import DefinitionPreflightMixin
from core._discovery.prompts import (
    DECLARED_DESIGN_FACTS_RULE as DECLARED_DESIGN_FACTS_RULE,
)
from core._discovery.prompts import (
    _analysis_task_prompt,
    _declared_design_facts,
    _declared_design_preamble,
    _role_system_prompt,
)
from core._discovery.prompts import (
    _source_artifact_manifest as _source_artifact_manifest,
)
from core._discovery.rounds import DiscoveryRoundsMixin
from core._discovery.scheduling import (
    _critical_incomplete_task_ids,
    _defer_unexecutable_analysis_tasks,
    _discovery_completion,
    _hypothesis_decision_coverage,
    _task_definitions_ready,
)
from core._discovery.scheduling import (
    _drop_unschedulable_tasks as _drop_unschedulable_tasks,
)
from core._discovery.scheduling import _select_analysis_tasks as _select_analysis_tasks
from core._discovery.schemas import (
    _DISCOVERY_ROLE_OUTPUT_MODELS,
    _DROPPED_PLANNER_TASKS,
)
from core._discovery.schemas import _AnalysisPlanOutput as _AnalysisPlanOutput
from core._discovery.schemas import _ArtifactContract as _ArtifactContract
from core._discovery.schemas import _Definition as _Definition
from core._discovery.schemas import _DefinitionsOutput as _DefinitionsOutput
from core._discovery.schemas import _DirectorOutput as _DirectorOutput
from core._discovery.schemas import _HypothesesOutput as _HypothesesOutput
from core._discovery.schemas import _Hypothesis as _Hypothesis
from core._discovery.schemas import (
    _take_dropped_planner_tasks as _take_dropped_planner_tasks,
)
from core._discovery.startup import (
    start_discovery_from_landscape as start_discovery_from_landscape,
)
from core._discovery.startup import start_discovery_run
from core._discovery.surveys import LandscapeSurveyMixin
from core._discovery.tasks import (
    _compact_decision_contract,
    _task_budget_category,
)
from core._discovery.tasks import _normalize_analysis_tasks as _normalize_analysis_tasks
from core._discovery.tasks import (
    _task_decision_contract_issues as _task_decision_contract_issues,
)
from core._discovery.tasks import (
    _task_decision_contract_warnings as _task_decision_contract_warnings,
)
from core._discovery.values import (
    _clamp_int,
    _clean_text,
    _iso_elapsed_seconds,
    _list_of_dicts,
    _merge_by_key,
    _now_iso,
)
from core.agent_context import build_discovery_context_prompt
from core.cancellation import ExecutionCancelled, raise_if_cancelled
from core.discovery_contracts import (
    artifact_contract_mismatch_reasons,
    definition_compiler_payload,
    definition_source_context,
    json_fingerprint,
    outcome_restricted_value,
)
from core.discovery_reasoning import (
    apply_predictive_scores,
    assess_predictions,
    bind_task_predictions,
    model_branch_candidates,
    register_predictions,
    scientific_opportunities,
    scientific_progress_metrics,
)
from core.discovery_result import (
    RUNTIME_TRANSPORT_FAILURE_KIND,
    is_runtime_transport_failure,
)
from core.discovery_review import (
    guard_reviewed_proposal,
    review_packets,
    validated_assessments,
)
from core.discovery_statistics import statistical_policy, validation_mode
from core.experiment_design import get_experiment_design
from core.llm import OPENAI_MODEL
from core.message_utils import extract_json_object
from core.operational_definitions import list_definitions
from core.runtime_inference import create_runtime_llm

logger = logging.getLogger(__name__)


class DiscoveryRoleClient:
    """Role-specific LLM client for discovery-mode reasoning."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        analysis_data: dict[str, Any] | None = None,
        settings: dict[str, Any] | None = None,
    ):
        self.model_name = model_name or OPENAI_MODEL
        self.analysis_data = analysis_data
        self.settings = dict(settings or {})
        role_effort = str(self.settings.get("discovery/role_reasoning_effort") or "").strip()
        inherited_effort = (self.analysis_data or {}).get("reasoning_effort")
        if role_effort:
            self.reasoning_effort = role_effort
        elif str(inherited_effort or "").strip().lower() == "xhigh":
            # Coordination roles are capped at high; only an explicit
            # discovery/role_reasoning_effort setting raises them.
            self.reasoning_effort = "high"
        else:
            self.reasoning_effort = inherited_effort
        self._role_llms: dict[str, Any] = {}

    def _get_llm(self, role: str):
        output_model = _DISCOVERY_ROLE_OUTPUT_MODELS.get(role)
        if output_model is None:
            raise ValueError(f"Unknown Discovery role: {role}")
        if role not in self._role_llms:
            self._role_llms[role] = create_runtime_llm(
                self.model_name,
                analysis_data=self.analysis_data,
                settings=self.settings,
                temperature=0.2,
                output_schema=output_model.model_json_schema(),
                reasoning_effort=self.reasoning_effort,
            )
        return self._role_llms[role]

    def invoke(self, role: str, payload: dict[str, Any]) -> dict[str, Any]:
        system = _role_system_prompt(role)
        user = json.dumps(payload, indent=2, sort_keys=True, default=str)
        llm = self._get_llm(role)
        output_model = _DISCOVERY_ROLE_OUTPUT_MODELS[role]

        def parse_response(response: Any) -> Any:
            if isinstance(response, dict):
                return response
            if hasattr(response, "content"):
                content = getattr(response, "content", "")
                if isinstance(content, list):
                    text = "\n".join(
                        item.get("text", "") if isinstance(item, dict) else str(item) for item in content
                    ).strip()
                else:
                    text = str(content or "").strip()
                return extract_json_object(text)
            if isinstance(response, BaseModel):
                return response.model_dump()
            return None

        messages = [SystemMessage(content=system), HumanMessage(content=user)]
        last_error: ValidationError | None = None
        for attempt in range(2):
            parsed = parse_response(llm.invoke(messages))
            try:
                return output_model.model_validate(parsed).model_dump()
            except ValidationError as exc:
                last_error = exc
                if attempt:
                    break
                messages.extend(
                    [
                        AIMessage(content=json.dumps(parsed, default=str) if parsed is not None else "null"),
                        HumanMessage(
                            content=json.dumps(
                                {
                                    "instruction": (
                                        "Repair the previous response so it matches the strict output "
                                        "schema. Preserve valid scientific content, add every required "
                                        "field, remove forbidden fields, and return only the corrected "
                                        "JSON object."
                                    ),
                                    "validation_errors": exc.errors(include_url=False),
                                },
                                default=str,
                            )
                        ),
                    ]
                )
        raise ValueError(
            f"Discovery role {role!r} returned an invalid structured response "
            f"after one repair attempt: {last_error}"
        ) from last_error


class DiscoveryRunner(
    DiscoveryBudgetMixin,
    DefinitionPreflightMixin,
    DiscoveryRoundsMixin,
    LandscapeSurveyMixin,
):
    """Run a bounded discovery loop over the active experiment state."""

    def __init__(
        self,
        *,
        analysis_data: dict,
        config: DiscoveryConfig | dict[str, Any] | None,
        model_name: str | None = None,
        settings: dict[str, Any] | None = None,
        role_client: Any | None = None,
        analysis_runner: AnalysisRunner | None = None,
        callbacks: Any = None,
        allow_resume_goal_change: bool = False,
    ):
        self.analysis_data = analysis_data
        self.config = (
            config if isinstance(config, DiscoveryConfig) else DiscoveryConfig.from_dict(config)
        ).normalized()
        self.model_name = model_name or analysis_data.get("model_option") or OPENAI_MODEL
        self.settings = dict(settings or {})
        self.role_client = role_client or DiscoveryRoleClient(
            self.model_name,
            analysis_data=self.analysis_data,
            settings=self.settings,
        )
        self.analysis_runner = analysis_runner or self._default_analysis_runner
        self.callbacks = callbacks
        self.allow_resume_goal_change = bool(allow_resume_goal_change)
        # Landscape and downstream scientific work are intentionally distinct
        # resources: breadth gathering must never consume closure capacity.
        self._landscape_analyses_used = 0
        self._analyses_used = 0
        self._analysis_usage_by_category: dict[str, int] = {}
        self._reserved_decisive_task_ids: set[str] = set()
        self._max_react_analyses = int(self.config.max_react_analyses)
        self._max_rounds = int(self.config.max_rounds)
        self._active_state: dict[str, Any] | None = None
        self._exploration_reserve: dict[str, Any] | None = None
        self._literature_checks_used = 0
        self._deadline = None
        self._runtime_segment_started_monotonic: float | None = None
        self._budget_lock = threading.Lock()
        self._ledger_lock = threading.Lock()
        self._context_cache_lock = threading.Lock()
        self._discovery_context_cache: str | None = None

    def run(self, resume_state: dict[str, Any] | None = None) -> dict[str, Any]:
        from core.discovery_resources import discovery_execution

        with discovery_execution(self.analysis_data, run_dir=(resume_state or {}).get("run_dir")):
            if resume_state and resume_state.get("run_dir"):
                path = Path(str(resume_state["run_dir"])) / "state.json"
                if path.is_file():
                    latest = load_discovery_run_state(path.parent)
                    if str(latest.get("updated_at") or "") > str(resume_state.get("updated_at") or ""):
                        resume_state = latest
            return self._run_owned(resume_state)

    def _run_owned(self, resume_state: dict[str, Any] | None = None) -> dict[str, Any]:
        state: dict[str, Any] | None = None
        try:
            run_entry_monotonic = time.monotonic()
            resume_limits = (
                (resume_state or {}).get("execution_limits")
                if isinstance((resume_state or {}).get("execution_limits"), dict)
                else {}
            )
            resume_usage = (
                (resume_state or {}).get("analysis_budget_usage")
                if isinstance((resume_state or {}).get("analysis_budget_usage"), dict)
                else {}
            )
            resume_downstream = (
                resume_usage.get("downstream") if isinstance(resume_usage.get("downstream"), dict) else {}
            )
            resume_config = (
                (resume_state or {}).get("config")
                if isinstance((resume_state or {}).get("config"), dict)
                else {}
            )
            prior_downstream_limit = int(
                resume_limits.get("max_react_analyses")
                or resume_downstream.get("maximum")
                or resume_config.get("max_react_analyses")
                or self.config.max_react_analyses
            )
            prior_round_limit = int(
                resume_limits.get("max_rounds") or resume_config.get("max_rounds") or self.config.max_rounds
            )
            if resume_state is not None:
                state = self._prepare_resume(resume_state)
            else:
                state = start_discovery_run(self.analysis_data, self.config)
            self._active_state = state
            state["execution_id"] = (self.analysis_data.get("_discovery_execution") or {}).get("id", "")
            self._apply_run_execution_limits(state)
            self._init_exploration_reserve(state)
            if resume_state is not None and (
                self._max_react_analyses > prior_downstream_limit or self._max_rounds > prior_round_limit
            ):
                continuation = _reopen_budget_closed_work(state)
                continuation.update(
                    {
                        "at": _now_iso(),
                        "prior_downstream_limit": prior_downstream_limit,
                        "prior_round_limit": prior_round_limit,
                        "max_react_analyses": self._max_react_analyses,
                        "max_rounds": self._max_rounds,
                    }
                )
                state.setdefault("continuations", []).append(continuation)
                self._rebuild_materialization_reservations(state)
                self._reconcile_analysis_task_lifecycle(
                    state,
                    max(
                        (
                            int(item.get("round") or 0)
                            for item in state.get("rounds") or []
                            if isinstance(item, dict)
                        ),
                        default=0,
                    ),
                )
            self._sync_analysis_budget_usage()
            self._runtime_segment_started_monotonic = run_entry_monotonic
            elapsed_runtime_s = max(0.0, float(state.get("runtime_elapsed_s") or 0.0))
            remaining_runtime_s = max(0.0, self.config.max_minutes * 60.0 - elapsed_runtime_s)
            deadline = run_entry_monotonic + remaining_runtime_s
            self._deadline = deadline
            completed_rounds = sum(1 for entry in state.get("rounds") or [] if not entry.get("kind"))
            round_indices = (
                ()
                if _clean_text(state.get("stop_reason"))
                else range(completed_rounds + 1, self._max_rounds + 1)
            )
            for round_index in round_indices:
                raise_if_cancelled()
                if time.monotonic() >= deadline:
                    state["stop_reason"] = "Discovery wall-clock budget exhausted."
                    break
                if self._analyses_used >= self._max_react_analyses:
                    logger.info("Discovery analysis budget exhausted; proceeding to synthesis.")
                    state["stop_reason"] = "Discovery analysis-call budget exhausted."
                    break
                try:
                    round_record = self._run_round(state, round_index)
                except DiscoveryBudgetExhausted as exc:
                    state["stop_reason"] = _clean_text(exc) or (
                        "The execution budget ended during a required operational-definition preflight."
                    )
                    state["in_progress_round"] = {}
                    state["updated_at"] = _now_iso()
                    _checkpoint_discovery_state(state)
                    break
                state["rounds"].append(round_record)
                state["updated_at"] = _now_iso()
                _append_jsonl(Path(state["run_dir"]) / "rounds.jsonl", round_record)
                _write_json(Path(state["run_dir"]) / "scope_map.json", state["scope_map"])
                _write_json(
                    Path(state["run_dir"]) / "coverage_ledger.json",
                    state["coverage_ledger"],
                )
                _write_json(Path(state["run_dir"]) / "hypotheses.json", state["hypotheses"])
                _write_json(Path(state["run_dir"]) / "direction_graph.json", state["direction_graph"])
                _checkpoint_discovery_state(state)
                if round_record.get("status") == DISCOVERY_STATUS_BLOCKED:
                    state["status"] = DISCOVERY_STATUS_BLOCKED
                    state["active"] = False
                    state["blocked_reason"] = round_record.get("block_reason", "")
                    self._settle_runtime_elapsed(state)
                    state["updated_at"] = _now_iso()
                    _write_json(Path(state["run_dir"]) / "state.json", state)
                    self.analysis_data["discovery"] = state
                    return state
                if round_record.get("scientific_progress") or round_record.get("workflow_progress"):
                    state["consecutive_no_progress_rounds"] = 0
                else:
                    state["consecutive_no_progress_rounds"] = (
                        int(state.get("consecutive_no_progress_rounds") or 0) + 1
                    )
                if round_record.get("no_schedulable_work"):
                    state["consecutive_no_schedulable_rounds"] = (
                        int(state.get("consecutive_no_schedulable_rounds") or 0) + 1
                    )
                else:
                    state["consecutive_no_schedulable_rounds"] = 0
                decision_coverage = _hypothesis_decision_coverage(state)
                # Persist the progress counter independently of optional
                # literature work so an interrupted run resumes with the
                # correct diminishing-return state.
                _checkpoint_discovery_state(state)
                if (
                    int(state.get("consecutive_no_schedulable_rounds") or 0)
                    >= DISCOVERY_NO_SCHEDULABLE_ROUNDS_MAX
                ):
                    if self._exploration_before_stop(state, round_index):
                        continue
                    state["stop_reason"] = (
                        "No executable scientific task remained after applying the "
                        "definition, dependency, design, and budget contracts in "
                        f"{DISCOVERY_NO_SCHEDULABLE_ROUNDS_MAX} consecutive rounds."
                    )
                    state["updated_at"] = _now_iso()
                    _checkpoint_discovery_state(state)
                    break
                if (
                    int(state.get("consecutive_no_progress_rounds") or 0) >= 2
                    and bool(state.get("hypotheses"))
                    and not round_record.get("landscape_breadth_incomplete")
                    and not decision_coverage["missing"]
                    and not decision_coverage["incomplete"]
                    and not decision_coverage["tested_inconclusive"]
                    and not _critical_incomplete_task_ids(state.get("analysis_tasks") or [])
                ):
                    if self._exploration_before_stop(state, round_index):
                        continue
                    state["stop_reason"] = (
                        "Two consecutive rounds added no decisive evidence after all "
                        "high-value hypotheses received decision coverage."
                    )
                    state["updated_at"] = _now_iso()
                    _checkpoint_discovery_state(state)
                    break
                self._run_literature_checks(state, limit=DISCOVERY_LITERATURE_CHECKS_PER_ROUND)

            self._run_literature_checks(state)
            latest_round = max(
                (int(item.get("round") or 0) for item in state.get("rounds") or [] if isinstance(item, dict)),
                default=0,
            )
            self._reconcile_analysis_task_lifecycle(state, latest_round)
            completion = _discovery_completion(
                state,
                deadline_reached=bool(self._deadline is not None and time.monotonic() >= self._deadline),
                analysis_budget_exhausted=(self._analyses_used >= self._max_react_analyses),
            )
            if (
                completion["status"] == DISCOVERY_STATUS_PARTIAL
                and (
                    completion.get("critical_incomplete_task_ids")
                    or completion.get("missing_decision_hypothesis_ids")
                    or (completion.get("hypothesis_decision_coverage") or {}).get("tested_inconclusive")
                )
                and not completion.get("deadline_reached")
                and not completion.get("analysis_budget_exhausted")
            ):
                # Unused budget plus stranded critical tasks: spend the budget
                # on finishing instead of reporting partial.
                raise_if_cancelled()
                try:
                    completion_record = self._run_completion_round(state)
                except ExecutionCancelled:
                    raise
                except Exception as exc:
                    logger.warning("Discovery completion round failed (%s).", exc)
                    completion_record = None
                if completion_record is not None:
                    state["rounds"].append(completion_record)
                    _append_jsonl(Path(state["run_dir"]) / "rounds.jsonl", completion_record)
                    _write_json(Path(state["run_dir"]) / "hypotheses.json", state["hypotheses"])
                    _checkpoint_discovery_state(state)
                completion = _discovery_completion(
                    state,
                    deadline_reached=bool(self._deadline is not None and time.monotonic() >= self._deadline),
                    analysis_budget_exhausted=(self._analyses_used >= self._max_react_analyses),
                )
            deadline_reached = bool(self._deadline is not None and time.monotonic() >= self._deadline)
            budget_exhausted = self._analyses_used >= self._max_react_analyses
            rounds_exhausted = (
                sum(
                    1
                    for entry in state.get("rounds") or []
                    if isinstance(entry, dict) and not entry.get("kind")
                )
                >= self._max_rounds
            )
            if deadline_reached or budget_exhausted or rounds_exhausted:
                _close_open_hypotheses_at_budget_boundary(
                    state.get("hypotheses") or [],
                    reason=(
                        "The run wall-clock budget ended before another decisive analysis could execute."
                        if deadline_reached
                        else "The analysis-call budget ended before another decisive analysis could execute."
                        if budget_exhausted
                        else "The configured round budget ended before another decisive analysis could execute."
                    ),
                )
                _write_json(
                    Path(state["run_dir"]) / "evidence_ledger.json",
                    _evidence_ledger(state.get("hypotheses") or []),
                )
                completion = _discovery_completion(
                    state,
                    deadline_reached=deadline_reached,
                    analysis_budget_exhausted=budget_exhausted,
                )
            latest_round = max(
                (int(item.get("round") or 0) for item in state.get("rounds") or [] if isinstance(item, dict)),
                default=0,
            )
            if int(state.get("model_board_updated_round") or 0) < latest_round:
                self._update_live_model_board(
                    state,
                    latest_round,
                    force=True,
                )
            synthesis_payload = self._role_payload("synthesis", state)
            synthesis_payload["evidence_ledger"] = _evidence_ledger(state.get("hypotheses", []))
            synthesis_payload["model_board"] = state.get("model_board") or []
            synthesis_payload["run_completion"] = completion
            report_payload = self._invoke_role("synthesis", synthesis_payload)
            evidence_eligible_ids = {
                _clean_text(item.get("id")).casefold()
                for item in state.get("hypotheses") or []
                if isinstance(item, dict)
                and _clean_text(item.get("id"))
                and any(
                    isinstance(evidence, dict)
                    and _clean_text(evidence.get("direction")).lower() in DISCOVERY_EVIDENCE_DIRECTIONS
                    for evidence in item.get("evidence") or []
                )
            }
            reconciliation = [
                item
                for item in _list_of_dicts(report_payload.get("verdict_reconciliation"))
                if _clean_text(item.get("id")).lower() in evidence_eligible_ids
            ]
            if reconciliation:
                _apply_verdict_reconciliation(
                    state["hypotheses"],
                    reconciliation,
                    published_result_ids=_published_result_ids(self.analysis_data),
                )
                _write_json(Path(state["run_dir"]) / "hypotheses.json", state["hypotheses"])
                _write_json(
                    Path(state["run_dir"]) / "evidence_ledger.json",
                    _evidence_ledger(state["hypotheses"]),
                )
            self._reconcile_analysis_task_lifecycle(state, latest_round)
            completion = _discovery_completion(
                state,
                deadline_reached=deadline_reached,
                analysis_budget_exhausted=budget_exhausted,
            )
            latest_round = max(
                (int(item.get("round") or 0) for item in state.get("rounds") or [] if isinstance(item, dict)),
                default=0,
            )
            state["model_board"] = _score_model_consistency(
                _retire_models_with_contradicted_dependencies(
                    _normalize_model_board(
                        _list_of_dicts(state.get("model_board")),
                        state["hypotheses"],
                    ),
                    state["hypotheses"],
                ),
                state["hypotheses"],
                latest_round,
            )
            apply_predictive_scores(state)
            _write_json(Path(state["run_dir"]) / "model_board.json", state["model_board"])
            findings = _validated_established_findings(
                _list_of_dicts(report_payload.get("established_findings")),
                state.get("hypotheses") or [],
                evidence_eligible_ids,
            )
            _record_established_findings(
                self.analysis_data,
                findings,
                run_id=str(state.get("run_id") or ""),
            )
            hypothesis_outcomes = _terminal_hypothesis_outcomes(
                state.get("hypotheses") or [],
                run_id=str(state.get("run_id") or ""),
                dataset_fingerprint=_clean_text(state.get("dataset_fingerprint")),
            )
            _write_json(
                Path(state["run_dir"]) / "hypothesis_outcomes.json",
                hypothesis_outcomes,
            )
            _record_hypothesis_outcomes(self.analysis_data, hypothesis_outcomes)
            _registry_record_run(self.analysis_data, state)
            report = str(
                report_payload.get("report") or "# Discovery Report\n\nNo report was produced."
            ).strip()
            report_path = Path(state["run_dir"]) / "final_report.md"
            report_path.write_text(report + "\n", encoding="utf-8")
            state["final_report_path"] = str(report_path)
            state["scientific_progress_metrics"] = scientific_progress_metrics(state)
            state["completion"] = completion
            state["status"] = completion["status"]
            state["active"] = False
            state["updated_at"] = _now_iso()
            _write_json(Path(state["run_dir"]) / "state.json", state)
            try:
                from core.discovery_report import generate_discovery_report

                report_outputs = generate_discovery_report(state["run_dir"])
            except Exception:
                logger.warning("Discovery report rendering failed.", exc_info=True)
                report_outputs = {}
            if report_outputs.get("html_path"):
                state["final_report_html_path"] = report_outputs["html_path"]
            if report_outputs.get("pdf_path"):
                state["final_report_pdf_path"] = report_outputs["pdf_path"]
            if "hypothesis_evidence_figures" in report_outputs:
                state["hypothesis_evidence_figures"] = report_outputs["hypothesis_evidence_figures"]
            self._settle_runtime_elapsed(state)
            state["updated_at"] = _now_iso()
            _write_json(Path(state["run_dir"]) / "state.json", state)
            self.analysis_data["discovery"] = state
            return state
        except ExecutionCancelled:
            self._finalize_interrupted_run(state, DISCOVERY_STATUS_CANCELLED)
            raise
        except Exception as exc:
            self._finalize_interrupted_run(
                state,
                DISCOVERY_STATUS_BLOCKED,
                blocked_reason=str(exc),
            )
            raise

    def _settle_runtime_elapsed(self, state: dict[str, Any]) -> None:
        """Persist active runtime without charging time spent offline."""

        started = self._runtime_segment_started_monotonic
        if started is not None:
            state["runtime_elapsed_s"] = round(
                max(0.0, float(state.get("runtime_elapsed_s") or 0.0)) + max(0.0, time.monotonic() - started),
                3,
            )
            self._runtime_segment_started_monotonic = time.monotonic()
        state["runtime_segment_started_at"] = _now_iso()
        self._sync_analysis_budget_usage()

    def _migrate_runtime_transport_failures(self, state: dict[str, Any]) -> bool:
        """Undo legacy scientific decisions that were caused by transport loss."""

        preflights = _list_of_dicts(state.get("definition_preflights"))

        def runtime_preflight(item: dict[str, Any]) -> bool:
            return _clean_text(
                item.get("status")
            ).lower() == "runtime_interrupted" or is_runtime_transport_failure(item.get("result") or item)

        def runtime_reason(item: dict[str, Any]) -> bool:
            return is_runtime_transport_failure({"summary": item.get("reason")})

        def valid_preflight_decision(item: dict[str, Any]) -> bool:
            result = item.get("result") if isinstance(item.get("result"), dict) else {}
            status = _clean_text(item.get("status")).lower()
            applicability = _extract_applicability_status(result)
            return (
                _analysis_result_status(result) == "complete"
                and _extract_qa_impact(result) != "tool_failure"
                and (
                    (status == "passed" and applicability == "passed")
                    or (status == "failed" and applicability == "failed")
                )
            )

        runtime_preflights = [item for item in preflights if runtime_preflight(item)]
        runtime_triage = [item for item in _list_of_dicts(state.get("design_triage")) if runtime_reason(item)]
        runtime_recompiles = [
            item for item in _list_of_dicts(state.get("definition_recompiles")) if runtime_reason(item)
        ]
        incomplete_preflights = [
            item for item in preflights if not runtime_preflight(item) and not valid_preflight_decision(item)
        ]
        if not (runtime_preflights or runtime_triage or runtime_recompiles or incomplete_preflights):
            return False

        archived = state.setdefault("runtime_interruptions", [])
        for stage, records in (
            ("definition_preflight", runtime_preflights),
            ("definition_recompile", runtime_recompiles),
            ("design_triage", runtime_triage),
            ("definition_preflight_incomplete", incomplete_preflights),
        ):
            for record in records:
                archived.append(
                    {
                        "at": _now_iso(),
                        "stage": stage,
                        "migrated_legacy_record": record,
                    }
                )
        state["definition_preflights"] = [item for item in preflights if valid_preflight_decision(item)]
        state["design_triage"] = [
            item for item in _list_of_dicts(state.get("design_triage")) if not runtime_reason(item)
        ]
        state["definition_recompiles"] = [
            item for item in _list_of_dicts(state.get("definition_recompiles")) if not runtime_reason(item)
        ]
        affected_hypotheses = {
            _clean_text(item.get("hypothesis_id")).casefold()
            for item in runtime_triage
            if _clean_text(item.get("hypothesis_id"))
        }
        for hypothesis in state.get("hypotheses") or []:
            closure_runtime = is_runtime_transport_failure({"summary": hypothesis.get("closure_reason")})
            if (
                _clean_text(hypothesis.get("id")).casefold() not in affected_hypotheses
                and not closure_runtime
            ):
                continue
            hypothesis["closure_status"] = "open"
            hypothesis["closure_reason"] = (
                "Reopened because the prior construct triage was produced by a "
                "Codex app-server transport interruption, not an applicability result."
            )
            hypothesis.pop("closed_at", None)
            hypothesis.pop("closed_round", None)
        for round_record in state.get("rounds") or []:
            if not isinstance(round_record, dict):
                continue
            round_record["triage"] = [
                item
                for item in _list_of_dicts(round_record.get("triage"))
                if not is_runtime_transport_failure({"summary": item.get("reason")})
            ]
        state["definitions_need_retry"] = True
        state["operational_definitions_initialized"] = False
        state["consecutive_no_progress_rounds"] = 0
        state.pop("stop_reason", None)
        state["runtime_contract_migration_count"] = (
            int(state.get("runtime_contract_migration_count") or 0) + 1
        )
        return True

    def _prepare_resume(self, state: dict[str, Any]) -> dict[str, Any]:
        """Rebuild runner counters from a checkpointed state and requeue work.

        Tasks stuck in ``running`` were interrupted by a crash; mark them failed
        so the planner can reissue them, and restore budget counters from the
        ledger so resumed runs never overspend.
        """
        # Validation requirements are frozen with a run, including legacy runs.
        self.config.validation_mode = validation_mode(
            (state.get("config") or {}).get("validation_mode", "strict")
        )
        checkpoint_goal = _clean_text((state.get("config") or {}).get("goal"))
        requested_goal = _clean_text(self.config.goal)
        if (
            checkpoint_goal
            and requested_goal
            and checkpoint_goal != requested_goal
            and not self.allow_resume_goal_change
        ):
            raise DiscoveryResumeGoalMismatch(
                "The selected Discovery run was created for a different goal. "
                f"Checkpointed goal: {checkpoint_goal!r}; requested goal: {requested_goal!r}. "
                "Resume with explicit goal-change confirmation to replace it."
            )
        landscape = state.get("landscape_findings")
        if (
            isinstance(landscape, dict)
            and (
                _clean_text(landscape.get("status")).lower() == "partial"
                or (
                    landscape.get("survey_manifest")
                    and all(
                        _clean_text(item.get("status")).lower() == "complete"
                        for item in _list_of_dicts(landscape.get("survey_manifest"))
                    )
                )
            )
            and not (landscape.get("observation_ids") or state.get("observations"))
        ):
            state["landscape_findings"] = {}
            state["landscape_curation_pending"] = True
        previous_status = _clean_text(state.get("status")).lower()
        if state.get("runtime_elapsed_s") is None:
            elapsed_runtime_s = _iso_elapsed_seconds(state.get("started_at"), state.get("updated_at"))
        else:
            elapsed_runtime_s = max(0.0, float(state.get("runtime_elapsed_s") or 0.0)) + _iso_elapsed_seconds(
                state.get("runtime_segment_started_at"), state.get("updated_at")
            )
        state["runtime_elapsed_s"] = round(elapsed_runtime_s, 3)
        state["runtime_segment_started_at"] = _now_iso()
        if previous_status == DISCOVERY_STATUS_RUNNING and bool(state.get("active")) and state.get("run_dir"):
            _append_jsonl(
                Path(str(state["run_dir"])) / "failures.jsonl",
                {
                    "at": _now_iso(),
                    "type": "unclean_shutdown_detected",
                    "reason": (
                        "The prior parent process ended without finalizing Discovery state; "
                        "the exact external cause is unavailable."
                    ),
                    "last_checkpoint_at": state.get("updated_at"),
                },
            )
        _migrate_legacy_definition_workflow(state, self.analysis_data)
        # Migrate pre-branching Discovery state into the atomic lifecycle. The
        # Retired one-shot lifecycle fields must never reactivate their old
        # orchestration behavior on resume.
        state.pop("hypothesis_portfolio_initialized", None)
        state.pop("adaptive_hypothesis_expansion_complete", None)
        state.pop("theorist_synthesis_complete", None)
        state.pop("residuals", None)
        state["research_themes"] = _normalize_research_themes(_list_of_dicts(state.get("research_themes")))
        legacy_lifecycle = int(state.get("lifecycle_version") or 1) < 2
        state["hypotheses"] = _normalize_hypotheses(_list_of_dicts(state.get("hypotheses")))
        if legacy_lifecycle:
            for hypothesis in state["hypotheses"]:
                if _clean_text(hypothesis.get("verdict")).lower() == "inconclusive":
                    _close_hypothesis(
                        hypothesis,
                        "closed_design",
                        "Legacy run migration preserved the prior run's completed triage.",
                    )
            state["lifecycle_version"] = 2
        state.setdefault("definition_preflights", [])
        state["research_themes"], state["hypotheses"] = _ensure_hypothesis_theme_links(
            state["research_themes"],
            state["hypotheses"],
            existing_hypotheses=[],
            pending_branches=[],
        )
        runtime_contract_migrated = self._migrate_runtime_transport_failures(state)
        state.setdefault("hypothesis_generation_rounds", [])
        state.setdefault("branch_requests", [])
        migrated_branches = []
        for item in _list_of_dicts(state.get("branch_requests")):
            entry = dict(item)
            if not (
                _clean_text(entry.get("source_hypothesis_id"))
                and _clean_text(entry.get("action"))
                and _clean_text(entry.get("scientific_question"))
            ):
                continue
            entry["id"] = _clean_text(entry.get("id")) or (
                "branch_" + hashlib.sha256(_branch_request_key(entry).encode("utf-8")).hexdigest()[:12]
            )
            status = _clean_text(entry.get("status")).lower()
            entry["status"] = status if status in {"pending", "consumed", "closed"} else "pending"
            migrated_branches.append(entry)
        state["branch_requests"] = migrated_branches
        state.setdefault("model_board_updated_round", 0)
        state["model_board"] = _normalize_model_board(
            _list_of_dicts(state.get("model_board")),
            state["hypotheses"],
        )
        if not state.get("reasoning_version"):
            state["prediction_history_legacy"] = True
            register_predictions(state, state["model_board"], len(state.get("rounds") or []))
            state.pop("prediction_history_legacy", None)
            state["reasoning_version"] = 1
        state.setdefault("prediction_registry", [])
        state.setdefault("prediction_assessments", [])
        state.setdefault("scientific_reviews", [])
        state.setdefault("reasoning_metrics", {"roles": {}})
        apply_predictive_scores(state)
        contract_recoveries = _recover_contract_completed_tasks_on_resume(state, self.analysis_data)
        if contract_recoveries:
            state.setdefault("contract_recoveries", []).append(
                {
                    "at": _now_iso(),
                    "tasks": contract_recoveries,
                }
            )
        state["direction_graph"] = _derive_scientific_direction_graph(state)
        state["config"] = self.config.to_dict()
        for task in state.get("analysis_tasks") or []:
            if _clean_text(task.get("status")).lower() == "running":
                task_id = _clean_text(task.get("id"))
                recovered = _recover_worker_checkpoint(
                    self.analysis_data,
                    str(state.get("run_dir") or ""),
                    task_id,
                )
                if recovered is not None:
                    task["status"] = _analysis_result_status(recovered)
                    task["result"] = _compact_analysis_result(recovered)
                else:
                    task["status"] = "failed"
                    task["result"] = {
                        "status": "failed",
                        "summary": ("Interrupted by a crash before completion; eligible for replanning."),
                    }
                task["completed_at"] = _now_iso()
        # Legacy landscape observations were not bound to a source worker or
        # durable evidence. They must not re-enter hypothesis generation when
        # an older run is resumed. Evidence-bound partial notes remain visible
        # only in the provisional ledger.
        resumed_observations = _list_of_dicts(state.get("observations"))
        state["observations"] = [
            item
            for item in resumed_observations
            if _clean_text(item.get("evidence_status")).lower() == "complete"
            and _clean_text(item.get("source_analysis_id"))
            and (item.get("artifact_ids") or item.get("published_result_ids"))
        ]
        resumed_provisional = [
            item
            for item in resumed_observations
            if _clean_text(item.get("evidence_status")).lower() == "partial"
            and _clean_text(item.get("source_analysis_id"))
            and (item.get("artifact_ids") or item.get("published_result_ids"))
        ]
        state["provisional_landscape_notes"] = _merge_by_key(
            _list_of_dicts(state.get("provisional_landscape_notes")),
            resumed_provisional,
            "id",
        )
        state["active_task_id"] = ""
        in_progress = (
            dict(state.get("in_progress_round")) if isinstance(state.get("in_progress_round"), dict) else {}
        )
        replay_analyses: list[dict[str, Any]] = []
        replayed_task_ids: set[str] = set()
        for analysis in _list_of_dicts(in_progress.get("analyses")):
            task_id = _clean_text(analysis.get("task_id")).casefold()
            if (
                not task_id
                or task_id in replayed_task_ids
                or _analysis_result_status(analysis.get("result") or {}) != "complete"
            ):
                continue
            replay_analyses.append(analysis)
            replayed_task_ids.add(task_id)
        if replay_analyses:
            in_progress["analyses"] = replay_analyses
            in_progress["replay_pending"] = True
            state["in_progress_round"] = in_progress
        else:
            state["in_progress_round"] = {}
        state["status"] = DISCOVERY_STATUS_RUNNING
        state["active"] = True
        # A checkpointed blocker describes the previous execution attempt. It
        # must not leak into the resumed run after the runner has accepted the
        # checkpoint and returned it to the running state.
        state["blocked_reason"] = ""
        self._analyses_used = 0
        self._landscape_analyses_used = 0
        self._analysis_usage_by_category = {}
        self._reserved_decisive_task_ids = set()
        for task in state.get("analysis_tasks") or []:
            if task.get("analysis_slots_used") is None:
                slots, interruptions = _legacy_analysis_slot_usage(
                    state.get("run_dir") or "",
                    _clean_text(task.get("id")),
                    int(task.get("attempts") or 0),
                    task.get("result") if isinstance(task.get("result"), dict) else None,
                )
                task["analysis_slots_used"] = slots
                task["runtime_interruptions"] = interruptions
            task_slots = max(0, int(task.get("analysis_slots_used") or 0))
            self._analyses_used += task_slots
            if task_slots:
                category = _task_budget_category(task)
                self._analysis_usage_by_category[category] = (
                    self._analysis_usage_by_category.get(category, 0) + 1
                )
                if task_slots > 1:
                    self._analysis_usage_by_category["retry"] = (
                        self._analysis_usage_by_category.get("retry", 0) + task_slots - 1
                    )
        preflight_slots = sum(
            _definition_preflight_slot_usage(item)
            for item in _list_of_dicts(state.get("definition_preflights"))
        )
        self._analyses_used += preflight_slots
        if preflight_slots:
            self._analysis_usage_by_category["definition_preflight"] = preflight_slots
        for interruption in _list_of_dicts(state.get("runtime_interruptions")):
            if not _clean_text(interruption.get("stage")).startswith("definition_preflight"):
                continue
            migrated = interruption.get("migrated_legacy_record")
            if isinstance(migrated, dict):
                migrated_slots = _definition_preflight_slot_usage(migrated)
                self._analyses_used += migrated_slots
                self._analysis_usage_by_category["definition_preflight"] = (
                    self._analysis_usage_by_category.get("definition_preflight", 0) + migrated_slots
                )
        landscape = state.get("landscape_findings") or {}
        landscape_attempts = 0
        run_dir = Path(str(state.get("run_dir") or ""))
        landscape_plan_path = run_dir / "landscape_plan.json"
        if landscape_plan_path.is_file():
            try:
                landscape_plan = _list_of_dicts(json.loads(landscape_plan_path.read_text(encoding="utf-8")))
                for item in landscape_plan:
                    if item.get("analysis_slots_used") is None:
                        slots, interruptions = _legacy_analysis_slot_usage(
                            state.get("run_dir") or "",
                            f"landscape:{_clean_text(item.get('id'))}",
                            int(item.get("attempts") or 0),
                            item.get("result") if isinstance(item.get("result"), dict) else None,
                        )
                        item["analysis_slots_used"] = slots
                        item["runtime_interruptions"] = interruptions
                    landscape_attempts += max(0, int(item.get("analysis_slots_used") or 0))
                if runtime_contract_migrated:
                    _write_json(landscape_plan_path, landscape_plan)
            except (OSError, TypeError, ValueError):
                landscape_attempts = 0
        if landscape_attempts:
            self._landscape_analyses_used += landscape_attempts
        elif landscape:
            landscape_attempts = max(
                1,
                int(landscape.get("survey_count") or len(landscape.get("surveys") or []) or 1),
            )
            self._landscape_analyses_used += landscape_attempts
        if landscape_attempts:
            self._analysis_usage_by_category["landscape"] = landscape_attempts
        self._rebuild_materialization_reservations(state)
        state["analysis_budget_usage"] = {
            "total": self._analyses_used + self._landscape_analyses_used,
            "maximum": (self._max_react_analyses + self.config.max_landscape_analyses),
            "remaining": max(0, self._max_react_analyses - self._analyses_used)
            + max(
                0,
                self.config.max_landscape_analyses - self._landscape_analyses_used,
            ),
            "landscape": {
                "used": self._landscape_analyses_used,
                "maximum": self.config.max_landscape_analyses,
                "remaining": max(
                    0,
                    self.config.max_landscape_analyses - self._landscape_analyses_used,
                ),
            },
            "downstream": {
                "used": self._analyses_used,
                "maximum": self._max_react_analyses,
                "remaining": max(0, self._max_react_analyses - self._analyses_used),
            },
            "by_category": dict(self._analysis_usage_by_category),
        }
        self._literature_checks_used = sum(
            1
            for hypothesis in state.get("hypotheses") or []
            if isinstance(hypothesis.get("literature_check"), dict)
        )
        latest_round = max(
            (int(item.get("round") or 0) for item in state.get("rounds") or [] if isinstance(item, dict)),
            default=0,
        )
        self._reconcile_analysis_task_lifecycle(state, latest_round)
        self.analysis_data["discovery"] = state
        _write_json(Path(state["run_dir"]) / "observations.json", state["observations"])
        _write_json(
            Path(state["run_dir"]) / "provisional_landscape_notes.json",
            state["provisional_landscape_notes"],
        )
        _checkpoint_discovery_state(state)
        return state

    def _finalize_interrupted_run(
        self,
        state: dict[str, Any] | None,
        status: str,
        *,
        blocked_reason: str = "",
    ) -> None:
        if state is None:
            state = self.analysis_data.get("discovery")
        if not isinstance(state, dict):
            return
        # Parallel discovery can have several live analyses.  The historical
        # singular field is retained as a compatibility view, but interruption
        # must terminalize every running ledger entry rather than whichever
        # worker happened to write ``active_task_id`` last.
        task_status = "partial" if status == DISCOVERY_STATUS_CANCELLED else "failed"
        for task in state.get("analysis_tasks") or []:
            if not isinstance(task, dict):
                continue
            if _clean_text(task.get("status")).lower() != "running":
                continue
            task["status"] = task_status
            task["completed_at"] = _now_iso()
            task["result"] = {
                "status": task_status,
                "summary": blocked_reason
                or "Discovery execution was interrupted before this task completed.",
                "artifact_ids": [],
                "published_result_ids": [],
            }
            try:
                self._record_task_event(
                    state,
                    task,
                    "interrupted",
                    int((state.get("in_progress_round") or {}).get("round") or 0),
                )
            except Exception:
                logger.warning("Could not persist interrupted discovery task.", exc_info=True)
        state["active_task_id"] = ""
        state["active_task_ids"] = []
        in_progress = state.get("in_progress_round")
        if not (isinstance(in_progress, dict) and _list_of_dicts(in_progress.get("analyses"))):
            state["in_progress_round"] = {}
        else:
            in_progress["interrupted_at"] = _now_iso()
            in_progress["replay_pending"] = True
        state["status"] = status
        state["active"] = False
        if blocked_reason:
            state["blocked_reason"] = blocked_reason
        self._settle_runtime_elapsed(state)
        state["updated_at"] = _now_iso()
        run_dir = state.get("run_dir")
        if run_dir:
            try:
                _write_json(Path(run_dir) / "state.json", state)
                if blocked_reason:
                    _append_jsonl(
                        Path(run_dir) / "failures.jsonl",
                        {
                            "at": _now_iso(),
                            "type": "runner_exception",
                            "reason": blocked_reason,
                            "status": status,
                        },
                    )
            except Exception:
                logger.warning("Could not persist interrupted discovery state.", exc_info=True)
        self.analysis_data["discovery"] = state

    def _prepare_hypothesis_frontier(
        self,
        state: dict[str, Any],
        round_index: int,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Seed or extend the atomic hypothesis frontier from durable evidence.

        Initial landscape observations produce non-verdict research themes and
        atomic hypotheses. Later rounds consume explicit evidence-grounded
        branch requests. There is deliberately no one-shot expansion flag: a
        scientific branch may emerge after any decisive round, while bounded
        per-round generation prevents uncontrolled frontier drift.
        """

        existing = [item for item in state.get("hypotheses") or [] if isinstance(item, dict)]
        pending_branches = [
            item
            for item in state.get("branch_requests") or []
            if isinstance(item, dict)
            and _clean_text(item.get("status")).lower() == "pending"
            and _clean_text(item.get("action")).lower() not in {"defer", "stop"}
        ]
        initial = not existing
        checkpoint_branch_ids: set[str] = set()
        if not initial and not pending_branches and self._exploration_checkpoint_due(state, round_index):
            # The director rarely asks for branches when most results are
            # inconclusive, so the run asks once by itself, from the results
            # that most need an explanation.
            candidates = _exploration_branch_candidates(state)
            forced_reserve = state.get("exploration_reserve")
            if isinstance(forced_reserve, dict) and forced_reserve.pop("force_checkpoint", None):
                if not candidates:
                    forced_reserve["checkpoint_round"] = int(round_index)
                    forced_reserve["checkpoint_branch_ids"] = []
            if candidates:
                state["branch_requests"] = _merge_branch_requests(
                    state.get("branch_requests") or [], candidates, round_index
                )
                pending_branches = [
                    item
                    for item in state.get("branch_requests") or []
                    if isinstance(item, dict)
                    and _clean_text(item.get("status")).lower() == "pending"
                    and _clean_text(item.get("action")).lower() not in {"defer", "stop"}
                ]
                checkpoint_branch_ids = {
                    _clean_text(item.get("id")).casefold()
                    for item in pending_branches
                    if _clean_text(item.get("origin")) == "exploration_checkpoint"
                }
                reserve = state.get("exploration_reserve")
                if isinstance(reserve, dict):
                    reserve["checkpoint_round"] = int(round_index)
                    reserve["checkpoint_branch_ids"] = sorted(checkpoint_branch_ids)
        if not initial and not pending_branches:
            return [], []

        stage = "initial_seeding" if initial else "round_branching"
        request = self._role_payload("hypothesis", state)
        request["planning_stage"] = stage
        goal_factors = _goal_design_factors(self.config.goal, self.analysis_data) if initial else {}
        if goal_factors:
            request["goal_factors"] = [
                {"factor": name, "levels": levels} for name, levels in goal_factors.items()
            ]
        request["established_findings"] = state.get("carried_established_findings") or []
        request["prior_hypothesis_outcomes"] = state.get("carried_hypothesis_outcomes") or []
        if initial:
            request["max_new_hypotheses"] = DISCOVERY_INITIAL_HYPOTHESIS_MAX
            if state.get("carried_directions"):
                request["carried_directions"] = state["carried_directions"]
            request["instruction"] = (
                "Create non-verdict research themes and a diverse initial frontier of "
                "atomic hypotheses after the completed landscape. Every hypothesis has "
                "one primary prediction; split distinct contexts, components, mechanisms, "
                "and generalizations into separate hypotheses."
            )
        else:
            capped_existing, _ = _cap_payload_hypotheses(existing)
            request["existing_hypotheses"] = _compact_hypothesis_cards(capped_existing)
            request["research_themes"] = state.get("research_themes") or []
            request["branch_requests"] = pending_branches[:DISCOVERY_BRANCH_HYPOTHESIS_MAX]
            request["max_new_hypotheses"] = DISCOVERY_BRANCH_HYPOTHESIS_MAX
            request["instruction"] = (
                "Return only genuinely new atomic hypotheses requested by completed "
                "evidence. Preserve parent and theme links; never rephrase, replace, or "
                "re-emit an existing hypothesis."
            )

        proposed_payload = self._invoke_role("hypothesis", request)
        proposed_themes = _normalize_research_themes(
            _list_of_dicts(proposed_payload.get("themes")),
            existing=state.get("research_themes") or [],
        )
        proposed = _normalize_hypotheses(_list_of_dicts(proposed_payload.get("hypotheses")))
        if initial:
            coverage_issues = _hypothesis_goal_coverage_issues(self.config.goal, proposed)
            if coverage_issues:
                corrected_payload = self._invoke_role(
                    "hypothesis",
                    {
                        **request,
                        "candidate_frontier": proposed,
                        "coverage_correction": coverage_issues,
                        "instruction": (
                            "Return a complete replacement initial frontier within max_new_hypotheses. Preserve "
                            "valid atomic claims, but include separate estimand_type=main_effect and "
                            "estimand_type=interaction hypotheses required by the goal. Do not replace the "
                            "interaction with condition-stratified contrasts."
                        ),
                    },
                )
                corrected = _normalize_hypotheses(_list_of_dicts(corrected_payload.get("hypotheses")))
                remaining_coverage_issues = _hypothesis_goal_coverage_issues(self.config.goal, corrected)
                if not remaining_coverage_issues:
                    proposed = corrected
                else:
                    state["hypothesis_coverage_warnings"] = remaining_coverage_issues
            if goal_factors:
                proposed = self._anchor_frontier_to_goal(state, request, proposed, goal_factors, round_index)
        existing_ids = {
            _clean_text(item.get("id")).casefold() for item in existing if _clean_text(item.get("id"))
        }
        if initial:
            proposed = proposed[:DISCOVERY_INITIAL_HYPOTHESIS_MAX]
            for item in proposed:
                item["origin_branch_id"] = ""
        else:
            proposed = [
                item for item in proposed if _clean_text(item.get("id")).casefold() not in existing_ids
            ][:DISCOVERY_BRANCH_HYPOTHESIS_MAX]
            proposed = proposed[:DISCOVERY_BRANCH_HYPOTHESIS_MAX]
            for item in proposed:
                item["origin"] = "round_generated"

        themes = _merge_by_key(state.get("research_themes") or [], proposed_themes, "id")
        themes, proposed = _ensure_hypothesis_theme_links(
            themes,
            proposed,
            existing_hypotheses=existing,
            pending_branches=pending_branches,
        )
        if not initial:
            allowed_branch_ids = {
                _clean_text(item.get("id")).casefold()
                for item in pending_branches[:DISCOVERY_BRANCH_HYPOTHESIS_MAX]
                if _clean_text(item.get("id"))
            }
            proposed = [
                item
                for item in proposed
                if _clean_text(item.get("origin_branch_id")).casefold() in allowed_branch_ids
            ]

        new_ids = [_clean_text(item.get("id")) for item in proposed if _clean_text(item.get("id"))]
        state["research_themes"] = themes
        state["hypotheses"] = _merge_by_key(existing, proposed, "id")
        if not initial:
            consumed_ids = {
                _clean_text(item.get("origin_branch_id")).casefold()
                for item in proposed
                if _clean_text(item.get("origin_branch_id"))
            }
            for item in state.get("branch_requests") or []:
                if _clean_text(item.get("id")).casefold() in consumed_ids:
                    item["status"] = "consumed"
                    item["consumed_round"] = round_index
                elif (
                    _clean_text(item.get("id")).casefold() in checkpoint_branch_ids
                    and _clean_text(item.get("status")).lower() == "pending"
                ):
                    # The checkpoint asks once; an unused request is not resent.
                    item["status"] = "closed"
                    item["closed_reason"] = "not taken up at the exploration checkpoint"
            if checkpoint_branch_ids:
                reserve = state.get("exploration_reserve")
                if isinstance(reserve, dict):
                    reserve["checkpoint_hypothesis_ids"] = list(new_ids)
                if not new_ids:
                    self._release_exploration_reserve(
                        state,
                        "the exploration checkpoint proposed no new hypothesis",
                        round_index,
                    )
        state.setdefault("hypothesis_generation_rounds", []).append(
            {
                "round": round_index,
                "stage": stage,
                "hypothesis_ids": new_ids,
                "theme_ids": [item.get("id") for item in proposed_themes],
                "consumed_branch_ids": sorted(consumed_ids) if not initial else [],
            }
        )
        state["direction_graph"] = _derive_scientific_direction_graph(state)
        state["updated_at"] = _now_iso()
        _write_json(
            Path(state["run_dir"]) / "research_themes.json",
            state["research_themes"],
        )
        _write_json(Path(state["run_dir"]) / "hypotheses.json", state["hypotheses"])
        _write_json(
            Path(state["run_dir"]) / "hypothesis_generation_rounds.json",
            state["hypothesis_generation_rounds"],
        )
        _write_json(
            Path(state["run_dir"]) / "branch_requests.json",
            state.get("branch_requests") or [],
        )
        _write_json(Path(state["run_dir"]) / "direction_graph.json", state["direction_graph"])
        _checkpoint_discovery_state(state)
        return proposed, new_ids

    def _anchor_frontier_to_goal(
        self,
        state: dict[str, Any],
        request: dict[str, Any],
        proposed: list[dict[str, Any]],
        goal_factors: dict[str, list[str]],
        round_index: int,
    ) -> list[dict[str, Any]]:
        """Keep the goal's design factor inside most estimands of the frontier."""

        exempt = {"main_effect"} if _hypothesis_goal_coverage_issues(self.config.goal, []) else set()
        allowed = max(1, len(proposed) // 4)
        off_goal = _annotate_goal_alignment(proposed, goal_factors, exempt_estimands=exempt)
        corrected_ids: list[str] = []
        if len(off_goal) > allowed:
            corrected_payload = self._invoke_role(
                "hypothesis",
                {
                    **request,
                    "candidate_frontier": proposed,
                    "goal_anchoring_correction": {
                        "goal_factors": request.get("goal_factors") or [],
                        "off_goal_hypothesis_ids": off_goal,
                        "allowed_context_hypotheses": allowed,
                        "message": (
                            "The goal names the listed design factor(s), but the listed hypotheses contrast "
                            "only other factors. Return a complete replacement frontier within "
                            "max_new_hypotheses: rewrite each listed hypothesis so its primary prediction "
                            "contrasts a goal factor (a goal-factor effect within one context, a "
                            "goal-factor-by-context interaction, or a goal-factor-specific pattern), keep at most "
                            "allowed_context_hypotheses of them as explicit low-priority context, and leave the "
                            "aligned hypotheses unchanged."
                        ),
                    },
                    "instruction": (
                        "Return the complete replacement initial frontier anchored to the goal factors."
                    ),
                },
            )
            corrected = _normalize_hypotheses(_list_of_dicts(corrected_payload.get("hypotheses")))
            if corrected:
                corrected_ids = [
                    _clean_text(item.get("id")) for item in corrected if _clean_text(item.get("id"))
                ]
                proposed = corrected
                off_goal = _annotate_goal_alignment(proposed, goal_factors, exempt_estimands=exempt)
        priority_rank = {"high": 0, "medium": 1, "low": 2}
        off_goal_items = sorted(
            (item for item in proposed if _clean_text(item.get("id")) in off_goal),
            key=lambda item: (
                priority_rank.get(_clean_text(item.get("priority")).lower(), 1),
                -_clamp_int(item.get("scientific_importance"), 3, minimum=1, maximum=5),
            ),
        )
        demoted: list[str] = []
        for item in off_goal_items[allowed:]:
            item["priority"] = "low"
            item["goal_alignment"] = "context"
            demoted.append(_clean_text(item.get("id")))
        state["goal_anchoring"] = {
            "round": round_index,
            "goal_factors": {name: levels for name, levels in goal_factors.items()},
            "off_goal_hypothesis_ids": off_goal,
            "allowed_context_hypotheses": allowed,
            "corrected_frontier": bool(corrected_ids),
            "demoted_hypothesis_ids": demoted,
        }
        return proposed

    def _admit_hypothesis_frontier(self, state: dict[str, Any], round_index: int = 0) -> list[str]:
        """Keep broad ideas durable while operationalizing a bounded active set.

        Admission precedes costly preflight. Already-started work survives
        resume; new hypotheses wait until an active chain settles, and a
        hypothesis that needs another hypothesis's result waits until that
        result exists (``depends_on_hypotheses``).
        """
        hypotheses = state.get("hypotheses") or []
        started = {
            _clean_text(value).casefold()
            for item in [*(state.get("definitions") or []), *(state.get("analysis_tasks") or [])]
            for value in item.get("hypothesis_ids") or []
        }
        dependencies = _apply_hypothesis_dependencies(state, round_index, started)
        waiting_keys = {value.casefold() for value in dependencies["waiting"]}
        active = []
        queued = []
        held = []
        for hypothesis in hypotheses:
            if _hypothesis_is_closed(hypothesis):
                hypothesis["admission_status"] = "settled"
            elif (
                hypothesis.get("admission_status") == "active"
                or _clean_text(hypothesis.get("id")).casefold() in started
            ):
                hypothesis["admission_status"] = "active"
                active.append(hypothesis)
            else:
                hypothesis["admission_status"] = "queued"
                if _clean_text(hypothesis.get("id")).casefold() in waiting_keys:
                    held.append(hypothesis)
                else:
                    queued.append(hypothesis)
        queued.sort(
            key=lambda h: {"high": 0, "medium": 1, "low": 2}.get(_clean_text(h.get("priority")).lower(), 1)
        )
        capacity = min(
            max(1, int(self.config.parallel_analyses)), max(0, self._max_react_analyses - self._analyses_used)
        )
        admitted = queued[: max(0, capacity - len(active))]
        if self._held_exploration_slots() > 0:
            # Hypotheses generated from this run's results enter at once: the
            # reserve holds their budget, and waiting for an initial chain to
            # settle could leave no rounds to test them.
            admitted_ids = {id(item) for item in admitted}
            admitted.extend(
                [
                    item
                    for item in queued
                    if id(item) not in admitted_ids
                    and _clean_text(item.get("origin")).lower() == "round_generated"
                ][:DISCOVERY_BRANCH_HYPOTHESIS_MAX]
            )
            admitted_ids = {id(item) for item in admitted}
            queued = admitted + [item for item in queued if id(item) not in admitted_ids]
        for hypothesis in admitted:
            hypothesis["admission_status"] = "active"
        state["hypothesis_admission"] = {
            "active_ids": [h["id"] for h in [*active, *admitted]],
            "queued_ids": [h["id"] for h in [*queued[len(admitted) :], *held]],
            "waiting_on_dependencies": {h["id"]: list(h.get("waiting_on") or []) for h in held},
        }
        return [h["id"] for h in admitted]

    def _update_live_model_board(
        self,
        state: dict[str, Any],
        round_index: int,
        *,
        evidence_updates: list[dict[str, Any]] | None = None,
        unexplained_results: list[str] | None = None,
        force: bool = False,
        bootstrap: bool = False,
    ) -> None:
        """Update competing scientific accounts after an evidence-bearing round."""

        if not force and not evidence_updates:
            return
        decided = [
            item
            for item in state.get("hypotheses") or []
            if _clean_text(item.get("verdict")).lower() in (DISCOVERY_HYPOTHESIS_VERDICTS - {"untested"})
        ]
        if not decided and not (bootstrap and state.get("hypotheses")):
            _checkpoint_discovery_state(state)
            return
        assess_predictions(state, evidence_updates or [], round_index)
        apply_predictive_scores(state)
        evidence_fingerprint = json_fingerprint(
            {
                "hypotheses": [
                    {k: h.get(k) for k in ("id", "verdict", "directional_status", "closure_status")}
                    for h in state.get("hypotheses") or []
                ],
                "results": [
                    {
                        "id": t.get("id"),
                        "status": t.get("status"),
                        "published_result_ids": (t.get("result") or {}).get("published_result_ids"),
                        "artifact_ids": (t.get("result") or {}).get("artifact_ids"),
                    }
                    for t in state.get("analysis_tasks") or []
                    if t.get("result")
                ],
                "unexplained_results": unexplained_results or [],
            }
        )
        if not bootstrap and state.get("theory_evidence_fingerprint") == evidence_fingerprint:
            apply_predictive_scores(state)
            state.setdefault("reasoning_metrics", {}).setdefault("theorist_skipped_unchanged", 0)
            state["reasoning_metrics"]["theorist_skipped_unchanged"] += 1
            _checkpoint_discovery_state(state)
            return
        model_board = state.get("model_board") or []
        design = get_experiment_design(self.analysis_data)
        try:
            theorist_payload = self._invoke_role(
                "theorist",
                {
                    **self._role_payload("theorist", state),
                    "evidence_ledger": _evidence_ledger(state.get("hypotheses") or []),
                    "round_index": round_index,
                    "round_evidence_updates": evidence_updates or [],
                    "bootstrap_accounts": bootstrap,
                    "unexplained_results": unexplained_results or [],
                    "experiment_design": (_summarize_value(design, max_items=24) if design else {}),
                },
            )
        except ExecutionCancelled:
            raise
        except Exception as exc:
            logger.warning("Discovery live theory update unavailable (%s).", exc)
            _checkpoint_discovery_state(state)
            return
        composed = _normalize_model_board(
            _list_of_dicts(theorist_payload.get("models")),
            state.get("hypotheses") or [],
        )
        composed_ids = {_clean_text(item.get("id")).casefold() for item in composed}
        retired = [
            item
            for item in _list_of_dicts(model_board)
            if _clean_text(item.get("status")).lower() == "retired"
            and _clean_text(item.get("id")).casefold() not in composed_ids
        ]
        state["model_board"] = _score_model_consistency(
            _retire_models_with_contradicted_dependencies(
                _normalize_model_board([*composed, *retired], state.get("hypotheses") or []),
                state.get("hypotheses") or [],
            ),
            state.get("hypotheses") or [],
            round_index,
        )
        register_predictions(state, state["model_board"], round_index)
        apply_predictive_scores(state)
        state["theory_evidence_fingerprint"] = evidence_fingerprint
        if not force and round_index < self._max_rounds and self._analyses_used < self._max_react_analyses:
            candidates = model_branch_candidates(state)
            if candidates:
                state["branch_requests"] = _merge_branch_requests(
                    state.get("branch_requests") or [], candidates, round_index
                )
                _write_json(Path(state["run_dir"]) / "branch_requests.json", state["branch_requests"])
        for name in ("prediction_registry", "prediction_assessments"):
            _write_json(Path(state["run_dir"]) / f"{name}.json", state.get(name) or [])
        _write_json(Path(state["run_dir"]) / "model_board.json", state["model_board"])
        state["model_board_updated_round"] = round_index
        state["direction_graph"] = _derive_scientific_direction_graph(state)
        _write_json(Path(state["run_dir"]) / "direction_graph.json", state["direction_graph"])
        _checkpoint_discovery_state(state)

    def _record_unresolved_inputs(self, task: dict[str, Any], unresolved: list[dict[str, Any]]) -> None:
        """Keep the exact contract mismatch on the task so a repair can target it."""

        lines: list[str] = []
        for contract in unresolved:
            label = (
                _clean_text(contract.get("artifact_id"))
                or _clean_text(contract.get("artifact_type"))
                or "input"
            )
            reasons = artifact_contract_mismatch_reasons(self.analysis_data, contract)
            lines.append(f"{label}: " + "; ".join(reasons))
        task["input_contract_issues"] = lines[:8]

    def _record_worker_qa_impact(self, task: dict[str, Any], result: dict[str, Any]) -> None:
        """Propagate only evidence-wide QA; artifact-specific failures stay local."""
        try:
            from core.derived_artifact_registry import (
                apply_qa_impact_to_derived_artifacts,
            )

            impact = _effective_result_qa_impact(task, result)
            if impact in {"pass", "cosmetic"}:
                apply_qa_impact_to_derived_artifacts(
                    self.analysis_data,
                    list(result.get("artifact_ids") or []),
                    impact,
                )
        except Exception:
            logger.warning("Could not record worker QA impact.", exc_info=True)

    def _effective_parallel_workers(self, selected_count: int) -> int:
        workers = max(1, int(getattr(self.config, "parallel_analyses", 1) or 1))
        if workers > 1 and not getattr(self.analysis_runner, "parallel_safe", False):
            # In-process analysis runners share the REPL singleton and global
            # cancel events; only runners that declare isolation may fan out.
            logger.info(
                "parallel_analyses=%d requested but the analysis runner is not "
                "parallel-safe; executing serially.",
                workers,
            )
            workers = 1
        return max(1, min(workers, max(1, selected_count)))

    def _execute_selected_tasks(
        self,
        state: dict[str, Any],
        selected: list[dict[str, Any]],
        analyses: list[dict[str, Any]],
        hypotheses_by_id: dict[str, dict[str, Any]],
        round_index: int,
        *,
        include_partial: bool = False,
        allowed_task_ids: set[str] | None = None,
    ) -> None:
        if not selected:
            return
        scheduled_ids = {
            _clean_text(task.get("id")).lower() for task in selected if _clean_text(task.get("id"))
        }
        schedule_lock = threading.Lock()
        continuation_budget = [len(selected)]

        def reserve_ok(task: dict[str, Any]) -> bool:
            remaining = self._max_react_analyses - self._analyses_used
            if _task_budget_category(task) in {
                "decisive",
                "preparation",
                "construct_validation",
            }:
                return remaining > 0
            return remaining > self._closure_reserve(round_index, remaining)

        def chain_continuations(finished: dict[str, Any]) -> list[dict[str, Any]]:
            """Dependents of a just-finished task start in the same round."""
            finished_id = _clean_text(finished.get("id")).lower()
            if not finished_id:
                return []
            follow: list[dict[str, Any]] = []
            with schedule_lock:
                tasks = state.get("analysis_tasks") or []
                complete_ids = {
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
                satisfiable = complete_ids | partial_ids
                for task in tasks:
                    if continuation_budget[0] <= 0:
                        break
                    task_id = _clean_text(task.get("id")).lower()
                    if not task_id or task_id in scheduled_ids:
                        continue
                    if allowed_task_ids is not None and task_id not in allowed_task_ids:
                        continue
                    if _clean_text(task.get("status")).lower() != "pending":
                        continue
                    if not reserve_ok(task):
                        continue
                    dependencies = {_clean_text(value).lower() for value in task.get("depends_on") or []}
                    if finished_id not in dependencies:
                        continue
                    if not dependencies.issubset(satisfiable):
                        continue
                    if not _task_definitions_ready(
                        task,
                        state.get("definitions") or [],
                    ):
                        continue
                    unresolved = _bind_resolved_input_contracts(task, self.analysis_data)
                    if unresolved:
                        # A nominally complete prerequisite that did not
                        # satisfy the dependent's exact contract cannot unlock
                        # inference. It remains pending for explicit repair.
                        self._record_unresolved_inputs(task, unresolved)
                        continue
                    partial_used = sorted(dependencies & partial_ids)
                    if partial_used:
                        task["partial_prerequisites"] = partial_used
                    scheduled_ids.add(task_id)
                    continuation_budget[0] -= 1
                    follow.append(task)
            return follow

        workers = self._effective_parallel_workers(len(selected))
        if workers <= 1:
            queue: list[dict[str, Any]] = list(selected)
            while queue:
                task = queue.pop(0)
                raise_if_cancelled()
                if _clean_text(task.get("task_type")).lower() != "data_preparation":
                    unresolved = _bind_resolved_input_contracts(task, self.analysis_data)
                    if unresolved:
                        self._record_unresolved_inputs(task, unresolved)
                        with schedule_lock:
                            scheduled_ids.discard(_clean_text(task.get("id")).lower())
                        continue
                if not self._claim_analysis_slot(_task_budget_category(task), task=task):
                    break
                self._run_selected_task(state, task, analyses, hypotheses_by_id, round_index, parallel=False)
                queue.extend(chain_continuations(task))
            return
        abort = threading.Event()
        errors: list[BaseException] = []

        def worker(task: dict[str, Any]) -> list[dict[str, Any]]:
            if abort.is_set():
                return []
            try:
                raise_if_cancelled()
                if _clean_text(task.get("task_type")).lower() != "data_preparation":
                    unresolved = _bind_resolved_input_contracts(task, self.analysis_data)
                    if unresolved:
                        self._record_unresolved_inputs(task, unresolved)
                        with schedule_lock:
                            scheduled_ids.discard(_clean_text(task.get("id")).lower())
                        return []
                if not self._claim_analysis_slot(_task_budget_category(task), task=task):
                    return []
                self._run_selected_task(state, task, analyses, hypotheses_by_id, round_index, parallel=True)
                return chain_continuations(task)
            except BaseException as exc:
                abort.set()
                errors.append(exc)
                return []

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="discovery-analysis") as pool:
            pending_futures = {pool.submit(worker, task) for task in selected}
            while pending_futures:
                done, pending_futures = wait(pending_futures, return_when=FIRST_COMPLETED)
                for future in done:
                    for follow_task in future.result():
                        pending_futures.add(pool.submit(worker, follow_task))
        for exc in errors:
            if isinstance(exc, ExecutionCancelled):
                raise exc
        if errors:
            raise errors[0]

    def _run_selected_task(
        self,
        state: dict[str, Any],
        task: dict[str, Any],
        analyses: list[dict[str, Any]],
        hypotheses_by_id: dict[str, dict[str, Any]],
        round_index: int,
        *,
        parallel: bool,
    ) -> None:
        task_id = _clean_text(task.get("id"))
        prior_status = _clean_text(task.get("status")).lower()
        prior_result = dict(task.get("result") or {})
        _bind_resolved_input_contracts(task, self.analysis_data)
        with self._ledger_lock:
            bind_task_predictions(state, task)
            task["status"] = "running"
            task["started_at"] = _now_iso()
            task["attempts"] = int(task.get("attempts") or 0) + 1
            task["analysis_slots_used"] = int(task.get("analysis_slots_used") or 0) + 1
            active_task_ids = state.setdefault("active_task_ids", [])
            if task_id not in active_task_ids:
                active_task_ids.append(task_id)
            state["active_task_id"] = task_id
            self._record_task_event(state, task, "started", round_index)
            _checkpoint_discovery_state(state)
        prompt = _analysis_task_prompt(
            task,
            hypotheses_by_id,
            state.get("definitions") or [],
            timeout_s=self._task_timeout_seconds(task),
            validation=self.config.validation_mode,
        )
        partial_prerequisites = [
            _clean_text(value) for value in task.get("partial_prerequisites") or [] if _clean_text(value)
        ]
        if partial_prerequisites:
            prompt += (
                "\n\nCaution: prerequisite task(s) "
                + ", ".join(partial_prerequisites)
                + " finished only partially. Treat their outputs as provisional, state "
                "this caveat explicitly in your result, and do not present conclusions "
                "that depend on their unfinished portions as established."
            )
        if prior_status in {"partial", "failed", "timed_out"}:
            prompt += (
                f"\n\nThis is a re-attempt of a previously {prior_status} task. "
                "Repair or complete only the unfinished portion without redoing work "
                "that already produced durable artifacts. Previous result: "
                + _retry_result_context(prior_result)
            )
        analysis_result = self._execute_analysis(
            prompt,
            task_id=task_id,
            timeout_s=self._task_timeout_seconds(task),
            parallel=parallel,
            attempt=int(task.get("attempts") or 1),
            output_contracts=task.get("output_contracts") or [],
        )
        if is_runtime_transport_failure(analysis_result):
            self._record_task_runtime_interruption(state, task, analysis_result, round_index)
            raise DiscoveryRuntimeInterrupted(
                f"Codex app-server transport interrupted Discovery task {task_id}."
            )
        failure = _mechanical_failure_summary(analysis_result)
        failure_fingerprint = _failure_fingerprint(analysis_result)
        prior_failure_fingerprint = _clean_text(
            prior_result.get("failure_fingerprint") or task.get("failure_fingerprint")
        )
        retried = False
        if (
            failure
            and _analysis_result_status(analysis_result) != "timed_out"
            and not _deterministic_contract_failure(analysis_result)
            and (not prior_failure_fingerprint or failure_fingerprint != prior_failure_fingerprint)
            and self._claim_analysis_slot(
                "retry",
                hypothesis_ids=task.get("hypothesis_ids") or [],
                task=task,
            )
        ):
            retry_prompt = (
                f"{prompt}\n\nThe previous attempt failed with: {failure}. "
                "Repair only that mechanical issue. Preserve this task's single question and method; "
                "do not broaden the analysis."
            )
            with self._ledger_lock:
                task["attempts"] = int(task.get("attempts") or 0) + 1
                task["analysis_slots_used"] = int(task.get("analysis_slots_used") or 0) + 1
            analysis_result = self._execute_analysis(
                retry_prompt,
                task_id=task_id,
                timeout_s=self._task_timeout_seconds(task),
                parallel=parallel,
                attempt=int(task.get("attempts") or 1),
                output_contracts=task.get("output_contracts") or [],
            )
            retried = True
            if is_runtime_transport_failure(analysis_result):
                self._record_task_runtime_interruption(
                    state,
                    task,
                    analysis_result,
                    round_index,
                    budget_category="retry",
                )
                raise DiscoveryRuntimeInterrupted(
                    f"Codex app-server transport interrupted Discovery task {task_id}."
                )
        analysis_result = _apply_task_completion_contract(
            task,
            analysis_result,
        )
        analysis_result = _apply_materialization_completion_contract(
            task,
            analysis_result,
            self.analysis_data,
        )
        analysis_result = _reconcile_result_qa(task, analysis_result)
        final_failure_fingerprint = _failure_fingerprint(analysis_result)
        if final_failure_fingerprint:
            analysis_result["failure_fingerprint"] = final_failure_fingerprint
        if _deterministic_contract_failure(analysis_result):
            analysis_result["retryable"] = False
        self._record_worker_qa_impact(task, analysis_result)
        analysis_entry = {
            "task_id": task_id,
            "hypothesis_ids": list(task.get("hypothesis_ids") or []),
            "hypothesis_id": (task.get("hypothesis_ids") or [""])[0],
            "prompt": prompt,
            "result": analysis_result,
            "decision_contract": _compact_decision_contract(task),
            "evidence_tier": "exploratory_same_data",
        }
        if _clean_text(task.get("deflationary_of")):
            analysis_entry["deflationary_of"] = _clean_text(task.get("deflationary_of"))
            analysis_entry["deflationary_covariate"] = _clean_text(task.get("deflationary_covariate"))
        if retried:
            analysis_entry["retried_after_failure"] = failure
        with self._ledger_lock:
            # The task ledger may have been replaced while the analysis ran;
            # re-resolve by id so completion lands in the live ledger instead
            # of an orphaned copy (which would deadlock dependent tasks).
            for ledger_task in state.get("analysis_tasks") or []:
                if _clean_text(ledger_task.get("id")).lower() == task_id.lower():
                    if ledger_task is not task:
                        ledger_task.update(task)
                        task = ledger_task
                    break
            task_status = _analysis_result_status(analysis_result)
            task["status"] = task_status
            task["completed_at"] = _now_iso()
            task["last_round"] = round_index
            task["result"] = _compact_analysis_result(analysis_result)
            if final_failure_fingerprint:
                task["failure_repeat_count"] = (
                    int(task.get("failure_repeat_count") or 0) + 1
                    if final_failure_fingerprint == prior_failure_fingerprint
                    else 1
                )
                task["failure_fingerprint"] = final_failure_fingerprint
            if (
                analysis_result.get("completion_contract_issues")
                and int(task.get("failure_repeat_count") or 0) >= 2
            ):
                analysis_result["retryable"] = False
                task["result"]["retryable"] = False
            if analysis_result.get("retryable") is not None:
                task["retryable"] = bool(analysis_result.get("retryable"))
            if _deterministic_contract_failure(analysis_result):
                state["next_directions"] = _normalize_next_directions(
                    [
                        *(state.get("next_directions") or []),
                        *[
                            {
                                "hypothesis_id": _clean_text(hypothesis_id),
                                "action": (
                                    "Plan a corrected task revision using logical artifact-contract "
                                    "resolution; do not retry the conflicting immutable id."
                                ),
                                "priority": "high",
                                "reason": "Deterministic artifact-contract conflict.",
                            }
                            for hypothesis_id in task.get("hypothesis_ids") or []
                            if _clean_text(hypothesis_id)
                        ],
                    ]
                )
            for hypothesis_id in task.get("hypothesis_ids") or []:
                hypothesis = hypotheses_by_id.get(_clean_text(hypothesis_id).lower())
                if hypothesis is None:
                    continue
                hypothesis["analysis_count"] = int(hypothesis.get("analysis_count") or 0) + 1
                hypothesis["last_analyzed_round"] = round_index
            analyses.append(analysis_entry)
            state["in_progress_round"]["analyses"].append(analysis_entry)
            active_task_ids = [
                value
                for value in state.get("active_task_ids") or []
                if _clean_text(value).lower() != task_id.lower()
            ]
            state["active_task_ids"] = active_task_ids
            state["active_task_id"] = active_task_ids[-1] if active_task_ids else ""
            state["updated_at"] = _now_iso()
            self._record_task_event(state, task, task_status, round_index)

    def _record_task_runtime_interruption(
        self,
        state: dict[str, Any],
        task: dict[str, Any],
        result: dict[str, Any],
        round_index: int,
        *,
        budget_category: str | None = None,
    ) -> None:
        """Requeue transport-interrupted work without spending scientific budget."""

        durable = bool(
            result.get("durable_work") or result.get("artifact_ids") or result.get("published_result_ids")
        )
        if not durable:
            self._refund_analysis_slot(budget_category or _task_budget_category(task), task=task)
        task_id = _clean_text(task.get("id"))
        with self._ledger_lock:
            if not durable:
                task["analysis_slots_used"] = max(0, int(task.get("analysis_slots_used") or 0) - 1)
            task["runtime_interruptions"] = int(task.get("runtime_interruptions") or 0) + 1
            task["status"] = "pending"
            task["completed_at"] = _now_iso()
            task["result"] = _compact_analysis_result(result)
            state.setdefault("runtime_interruptions", []).append(
                {
                    "at": _now_iso(),
                    "stage": "analysis_task",
                    "task_id": task_id,
                    "round": round_index,
                    "durable_work": durable,
                    "error": _clean_text(result.get("error"))[:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS],
                }
            )
            active_task_ids = [
                value
                for value in state.get("active_task_ids") or []
                if _clean_text(value).lower() != task_id.lower()
            ]
            state["active_task_ids"] = active_task_ids
            state["active_task_id"] = active_task_ids[-1] if active_task_ids else ""
            state["updated_at"] = _now_iso()
            self._record_task_event(state, task, "runtime_interrupted", round_index)

    def _reconcile_analysis_task_lifecycle(
        self, state: dict[str, Any], round_index: int
    ) -> list[dict[str, Any]]:
        """Persist deterministic task deferrals at scheduler phase boundaries."""

        recovered = _recover_contract_completed_tasks_on_resume(state, self.analysis_data, phase="scheduler")
        if recovered:
            for item in recovered:
                _append_jsonl(
                    Path(state["run_dir"]) / "analysis_task_events.jsonl",
                    {
                        "at": _now_iso(),
                        "round": round_index,
                        "event": "contract_reconciled",
                        "execution_id": state.get("execution_id"),
                        **item,
                    },
                )
            _write_json(Path(state["run_dir"]) / "analysis_tasks.json", state.get("analysis_tasks") or [])
            _checkpoint_discovery_state(state)
        changed = _defer_unexecutable_analysis_tasks(state, round_index=round_index)
        if not changed:
            return []
        run_dir = Path(state["run_dir"])
        _write_json(run_dir / "analysis_tasks.json", state.get("analysis_tasks") or [])
        for task in changed:
            _append_jsonl(
                run_dir / "analysis_task_events.jsonl",
                {
                    "at": _now_iso(),
                    "round": round_index,
                    "event": "deferred",
                    "task_id": task.get("id"),
                    "status": task.get("status"),
                    "attempts": task.get("attempts", 0),
                    "reason": task.get("deferred_reason"),
                    "superseded_by": task.get("superseded_by"),
                },
            )
        logger.info(
            "Deferred %d permanently unexecutable Discovery task(s): %s",
            len(changed),
            ", ".join(_clean_text(task.get("id")) for task in changed),
        )
        _checkpoint_discovery_state(state)
        return changed

    def _record_task_event(
        self,
        state: dict[str, Any],
        task: dict[str, Any],
        event: str,
        round_index: int,
    ) -> None:
        run_dir = Path(state["run_dir"])
        _write_json(run_dir / "analysis_tasks.json", state.get("analysis_tasks") or [])
        _write_json(run_dir / "hypotheses.json", state.get("hypotheses") or [])
        _append_jsonl(
            run_dir / "analysis_task_events.jsonl",
            {
                "at": _now_iso(),
                "round": round_index,
                "event": event,
                "execution_id": state.get("execution_id"),
                "task_id": task.get("id"),
                "status": task.get("status"),
                "attempts": task.get("attempts", 0),
            },
        )
        _checkpoint_discovery_state(state)

    def _execute_analysis(
        self,
        prompt: str,
        *,
        task_id: str,
        timeout_s: int,
        parallel: bool = False,
        attempt: int = 1,
        output_contracts: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        started = time.monotonic()
        preamble = getattr(self, "_declared_design_preamble_cache", None)
        if preamble is None:
            preamble = _declared_design_preamble(self.analysis_data)
            self._declared_design_preamble_cache = preamble
        if preamble and not prompt.startswith("Declared design facts"):
            prompt = preamble + prompt
        contracts = [copy.deepcopy(value) for value in output_contracts or [] if isinstance(value, dict)]
        runtime = {
            "task_id": task_id,
            "timeout_s": max(1, int(timeout_s)),
            "deadline_monotonic": started + max(1, int(timeout_s)),
            # Workers check their declared outputs before finishing.
            "output_contracts": contracts,
        }
        if not parallel:
            # The shared runtime slot is single-task; concurrent workers must
            # not clobber each other's deadlines (isolation arrives with the
            # parallel-safe subprocess runner).
            self.analysis_data["_discovery_task_runtime"] = runtime
        try:
            runner_kwargs: dict[str, Any] = {}
            if getattr(self.analysis_runner, "accepts_attempt", False):
                runner_kwargs = {
                    "timeout_s": max(1, int(timeout_s)),
                    "task_id": task_id,
                    "attempt": max(1, int(attempt)),
                }
            elif getattr(self.analysis_runner, "accepts_task_id", False):
                runner_kwargs = {"timeout_s": max(1, int(timeout_s)), "task_id": task_id}
            elif getattr(self.analysis_runner, "accepts_timeout", False):
                runner_kwargs = {"timeout_s": max(1, int(timeout_s))}
            if contracts and getattr(self.analysis_runner, "accepts_output_contracts", False):
                runner_kwargs["output_contracts"] = contracts
            result = self.analysis_runner(prompt, self.analysis_data, self.callbacks, **runner_kwargs)
            if not isinstance(result, dict):
                result = {"summary": str(result)}
            result = dict(result)
            result.setdefault("status", _analysis_result_status(result))
            result["elapsed_s"] = round(time.monotonic() - started, 3)
            result["task_id"] = task_id
            return result
        except ExecutionCancelled:
            raise
        except Exception as exc:
            result = {
                "summary": f"Analysis failed and was skipped: {exc}",
                "error": str(exc),
                "status": "failed",
                "elapsed_s": round(time.monotonic() - started, 3),
                "task_id": task_id,
                "artifact_ids": [],
                "published_result_ids": [],
            }
            if is_runtime_transport_failure(exc):
                result.update(
                    {
                        "failure_kind": RUNTIME_TRANSPORT_FAILURE_KIND,
                        "retryable": True,
                        "durable_work": False,
                    }
                )
            return result
        finally:
            if not parallel:
                self.analysis_data.pop("_discovery_task_runtime", None)
            self._invalidate_discovery_context()

    def _run_literature_checks(self, state: dict[str, Any], *, limit: int | None = None) -> None:
        budget = self.config.literature_checks - self._literature_checks_used
        if limit is not None:
            budget = min(budget, limit)
        if budget <= 0:
            return
        candidates = _select_hypotheses_for_literature_check(state.get("hypotheses", []), budget)
        if not candidates:
            return
        for hypothesis in candidates:
            raise_if_cancelled()
            self._literature_checks_used += 1
            query = _literature_query(hypothesis)
            try:
                results = [_literature_result_record(item) for item in _scholar_search(query)]
                hypothesis["literature_check"] = {
                    "query": query,
                    "results": results[:DISCOVERY_LITERATURE_RESULTS_TOP],
                    "checked": True,
                }
            except ExecutionCancelled:
                raise
            except Exception as exc:
                hypothesis["literature_check"] = {
                    "checked": False,
                    "reason": _clean_text(str(exc))[:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS],
                }
        state["updated_at"] = _now_iso()
        _write_json(Path(state["run_dir"]) / "hypotheses.json", state["hypotheses"])
        _checkpoint_discovery_state(state)

    def _run_theory_literature_checks(self, state: dict[str, Any]) -> None:
        """Search broad scientific context before the first hypothesis frontier.

        These results seed theory formation; they are never treated as evidence
        that the current experiment supports a claim. Focused hypothesis-level
        checks still run later against the remaining literature budget.
        """
        budget = min(
            DISCOVERY_THEORY_LITERATURE_CHECKS_MAX,
            max(0, self.config.literature_checks - self._literature_checks_used),
        )
        queries = _scope_literature_queries(state.get("scope_map") or {})[:budget]
        records: list[dict[str, Any]] = []
        for query in queries:
            raise_if_cancelled()
            self._literature_checks_used += 1
            try:
                results = [_literature_result_record(item) for item in _scholar_search(query)]
                records.append(
                    {
                        "query": query,
                        "results": results[:DISCOVERY_LITERATURE_RESULTS_TOP],
                        "checked": True,
                        "epistemic_role": "theoretical_context",
                    }
                )
            except ExecutionCancelled:
                raise
            except Exception as exc:
                records.append(
                    {
                        "query": query,
                        "results": [],
                        "checked": False,
                        "reason": _clean_text(str(exc))[:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS],
                        "epistemic_role": "theoretical_context",
                    }
                )
        state["theory_literature"] = records
        state["theory_literature_complete"] = True
        state["updated_at"] = _now_iso()
        _write_json(Path(state["run_dir"]) / "theory_literature.json", records)
        _checkpoint_discovery_state(state)

    def _base_payload(self, state: dict[str, Any]) -> dict[str, Any]:
        context = self.analysis_data.get("analysis_context") or {}
        return {
            "goal": self.config.goal,
            "config": self.config.to_dict(),
            "statistical_policy": statistical_policy(self.config.validation_mode),
            "discovery_strategy": DISCOVERY_DEPTH_GUIDANCE[self.config.discovery_depth],
            "compact_agent_context": self._discovery_context_prompt(),
            "declared_design_facts": _declared_design_facts(self.analysis_data),
            "analysis_context_keys": sorted(str(key) for key, value in context.items() if value),
            "analysis_data_summary": _analysis_data_summary(self.analysis_data),
            "discovery_state": {
                "run_id": state.get("run_id"),
                "round_count": len(state.get("rounds") or []),
            },
        }

    def _discovery_context_prompt(self) -> str:
        """Reuse one context snapshot until an analysis can change artifacts.

        Building the digest discovers coordinate artifacts on disk. Large
        experiments made that scan several seconds long, and the old runner
        repeated it for every adjacent role call even when no state had
        changed. Analysis completion is the invalidation boundary because it
        is the operation that may publish new reusable inputs.
        """

        with self._context_cache_lock:
            if self._discovery_context_cache is None:
                self._discovery_context_cache = build_discovery_context_prompt(self.analysis_data)
            return self._discovery_context_cache

    def _invalidate_discovery_context(self) -> None:
        with self._context_cache_lock:
            self._discovery_context_cache = None

    def _role_payload(self, role: str, state: dict[str, Any]) -> dict[str, Any]:
        """Project durable Discovery state onto one role's actual ownership.

        The old generic payload copied the complete scientific state both at
        top level and inside ``discovery_state``.  Late-round coordinator calls
        consequently approached the model context limit even though each role
        needed only a small subset.  Durable state remains complete on disk;
        this method supplies a compact, loss-aware view for the current role.
        """

        payload = self._base_payload(state)
        scope_map = state.get("scope_map") or {}
        coverage = state.get("coverage_ledger") or {}
        landscape = state.get("landscape_findings") or {}
        hypotheses, hypotheses_dropped = _cap_payload_hypotheses(state.get("hypotheses") or [])
        if role in {"operational_definitions", "analysis_planner"}:
            hypotheses = [h for h in hypotheses if h.get("admission_status") != "queued"]
        definitions = state.get("definitions") or []
        # The report writer gets every round; other roles get the recent ones.
        round_summaries, compressed_rounds = _compact_round_analysis_summaries(
            state.get("rounds") or [],
            recent=None if role == "synthesis" else DISCOVERY_PAYLOAD_RECENT_ROUNDS,
        )
        truncation: list[str] = []
        if hypotheses_dropped and role in {
            "hypothesis",
            "analysis_planner",
            "director",
            "synthesis",
        }:
            truncation.append(f"hypotheses capped to {len(hypotheses)}; full ledger in hypotheses.json")
        if compressed_rounds and role in {"hypothesis", "synthesis"}:
            truncation.append(
                f"only the last {DISCOVERY_PAYLOAD_RECENT_ROUNDS} compact round summaries "
                "are supplied; full history is in rounds.jsonl"
            )

        if role in {"landscape_planner", "landscape_curator", "hypothesis", "synthesis"}:
            payload["scope_map"] = scope_map
        if role in {"hypothesis", "analysis_planner", "director", "synthesis"}:
            payload["coverage_ledger"] = coverage
        if role in {"hypothesis", "synthesis"}:
            payload["landscape_findings"] = _compact_landscape_findings(landscape)
            payload["observations"] = state.get("observations") or []
            payload["theory_literature"] = state.get("theory_literature") or []
        if role == "synthesis":
            payload["robustness_recommendations"] = state.get("robustness_recommendations") or []
        if role == "hypothesis":
            payload["research_themes"] = state.get("research_themes") or []
            payload["branch_requests"] = [
                item
                for item in state.get("branch_requests") or []
                if isinstance(item, dict) and _clean_text(item.get("status")).lower() == "pending"
            ][:DISCOVERY_BRANCH_HYPOTHESIS_MAX]
            payload["analysis_summaries"] = round_summaries
            payload["model_board"] = state.get("model_board") or []
        if role == "operational_definitions":
            payload["hypotheses"] = _definition_hypothesis_cards(hypotheses)
            payload["origin_observations"] = state.get("observations") or []
            payload.update(
                definition_source_context(
                    self.analysis_data,
                    hypotheses,
                    state.get("observations") or [],
                )
            )
            excluded_definition_ids = {
                _clean_text(value).casefold()
                for value in state.get("excluded_definition_ids") or []
                if _clean_text(value)
            }
            accepted_definition_library = [
                item
                for item in list_definitions(
                    analysis_data=self.analysis_data,
                    include_nonaccepted=False,
                )
                if _clean_text(item.get("id")).casefold() not in excluded_definition_ids
            ]
            payload["accepted_definition_library"] = [
                {
                    "id": item.get("id"),
                    "term": item.get("term"),
                    "definition": item.get("definition"),
                    "scope": item.get("scope") or {},
                    "status": item.get("status"),
                }
                for item in accepted_definition_library[:25]
            ]
            if state.get("carried_definitions"):
                payload["prior_run_definitions"] = state["carried_definitions"]
            if definitions:
                payload["existing_definitions"] = _definition_protocol_manifest(definitions)
            if state.get("definition_recompiles"):
                payload["definition_recompiles"] = state["definition_recompiles"]
            failed_blockers = _failed_applicability_blockers(state)
            if failed_blockers:
                payload["failed_applicability_blockers"] = failed_blockers
        if role == "analysis_planner":
            payload["hypotheses"] = _planning_hypothesis_cards(hypotheses)
            payload["frozen_definition_protocols"] = _definition_protocol_manifest(
                definitions, analysis_data=self.analysis_data
            )
            payload["decision_component_status"] = _decision_component_status(state)
            payload["planning_rejections"] = _list_of_dicts(state.get("planning_rejections"))
            payload["existing_tasks"] = _analysis_task_summaries(
                state.get("analysis_tasks") or [], finished_summary_chars=300
            )
            payload["next_directions"] = state.get("next_directions") or []
            payload["review_policy"] = state.get("review_policy") or []
            payload["robustness_recommendations"] = state.get("robustness_recommendations") or []
            payload["model_board"] = state.get("model_board") or []
            payload["scientific_opportunities"] = scientific_opportunities(state)
        elif role == "director":
            payload["hypotheses"] = _adjudication_hypothesis_cards(hypotheses)
            payload["frozen_definition_protocols"] = _definition_protocol_manifest(definitions)
            payload["evidence_context"] = _director_evidence_context(state, self.analysis_data, hypotheses)
            payload["decision_component_status"] = _decision_component_status(
                state,
                {_clean_text(item.get("id")) for item in hypotheses if _clean_text(item.get("id"))},
            )
            payload["next_directions"] = state.get("next_directions") or []
            payload["review_policy"] = state.get("review_policy") or []
            payload["design_triage"] = state.get("design_triage") or []
            payload["model_board"] = state.get("model_board") or []
        elif role == "theorist":
            payload["research_themes"] = state.get("research_themes") or []
            payload["hypotheses"] = _adjudication_hypothesis_cards(hypotheses)
            payload["round_syntheses"] = [
                {
                    "round": item.get("round"),
                    "evidence_updates": item.get("evidence_updates") or [],
                    "unexplained_results": item.get("unexplained_results") or [],
                }
                for item in (state.get("rounds") or [])[-DISCOVERY_PAYLOAD_RECENT_ROUNDS:]
                if isinstance(item, dict)
            ]
            payload["model_board"] = state.get("model_board") or []
            payload["scientific_opportunities"] = scientific_opportunities(state)
            payload["prediction_assessments"] = (state.get("prediction_assessments") or [])[-24:]
            if not state.get("model_board"):
                payload["landscape_findings"] = _compact_landscape_findings(landscape)
        elif role == "synthesis":
            payload["research_themes"] = state.get("research_themes") or []
            payload["hypotheses"] = _adjudication_hypothesis_cards(hypotheses)
            payload["frozen_definition_protocols"] = _definition_protocol_manifest(definitions)
            payload["analysis_tasks"] = _analysis_task_summaries(state.get("analysis_tasks") or [])
            payload["analysis_summaries"] = round_summaries
            payload["decisive_results"] = _decisive_result_digest(state)
            payload["direction_graph"] = state.get("direction_graph") or {}
            payload["next_directions"] = state.get("next_directions") or []
            payload["review_policy"] = state.get("review_policy") or []
            payload["model_board"] = state.get("model_board") or []
            payload["artifact_integrity"] = state.get("artifact_integrity") or {}
            payload["prediction_assessments"] = state.get("prediction_assessments") or []
            payload["scientific_reviews"] = state.get("scientific_reviews") or []
            payload["scientific_progress_metrics"] = scientific_progress_metrics(state)
        if truncation:
            payload["payload_truncation"] = truncation
        if role == "operational_definitions":
            return definition_compiler_payload(payload, self.analysis_data)
        return payload

    def _review_director_proposal(self, payload: dict[str, Any], proposal: dict[str, Any]) -> dict[str, Any]:
        """One evidence-only review batch, cached by exact methods and evidence."""
        state = self._active_state
        if state is None or payload.get("deflationary_checks_required"):
            return proposal
        packets = review_packets(payload, proposal)
        review_design = outcome_restricted_value(get_experiment_design(self.analysis_data))
        tasks = {t.get("id"): t for t in state.get("analysis_tasks") or []}
        manifest_by_key = {
            (d.get("term"), d.get("definition_hash")): d
            for d in payload.get("frozen_definition_protocols") or []
        }
        for packet in packets:
            task = tasks.get(packet["task_id"], {})
            references = task.get("definition_protocols") or []
            wanted = {(d.get("term"), d.get("definition_hash")) for d in references}
            # Tasks store references, not the full rules. Resolve exactly the
            # selected methods, including ones omitted by the general payload cap.
            for definition in _definition_protocol_manifest(
                [
                    d
                    for d in state.get("definitions") or []
                    if (d.get("term"), d.get("definition_hash")) in wanted
                ]
            ):
                manifest_by_key[(definition["term"], definition["definition_hash"])] = definition
            packet["frozen_definition_protocols"] = [
                copy.deepcopy(manifest_by_key.get((d.get("term"), d.get("definition_hash")), d))
                for d in references
            ]
            packet["method"] = task.get("method")
            packet["input_contracts"] = copy.deepcopy(task.get("input_contracts") or [])
            packet["decision_component_ids"] = list(task.get("decision_component_ids") or [])
            packet["design_fingerprint"] = json_fingerprint(review_design)
            packet["id"] = "review_" + json_fingerprint({k: v for k, v in packet.items() if k != "id"})[:24]
        ledger = state.setdefault("scientific_reviews", [])
        cached = {item["id"]: item for item in ledger}
        pending = [p for p in packets if p["id"] not in cached]
        metrics = state.setdefault("reasoning_metrics", {})
        used = int(metrics.get("scientific_review_batches") or 0)
        maximum = max(1, min(12, int(self.config.max_rounds)))
        time_available = self._deadline is None or self._deadline - time.monotonic() > 90
        if pending and used < maximum and time_available:
            selected = pending[:3]
            metrics["scientific_review_batches"] = used + 1
            # Reserve and checkpoint before the call, including interrupted calls.
            for packet in selected:
                entry = {
                    "id": packet["id"],
                    "task_id": packet["task_id"],
                    "status": "unavailable",
                    "assessments": [],
                    "reason": "Review reserved; no completed assessment yet.",
                }
                ledger.append(entry)
                cached[entry["id"]] = entry
            _checkpoint_discovery_state(state)
            try:
                output = self._invoke_role(
                    "scientific_reviewer",
                    {
                        "packets": selected,
                        "statistical_policy": statistical_policy(self.config.validation_mode),
                        "experiment_design": review_design,
                    },
                )
                assessments = validated_assessments(output, selected)
                for packet in selected:
                    items = [a for a in assessments if a["task_id"] == packet["task_id"]]
                    entry = cached[packet["id"]]
                    complete = set(packet["hypothesis_ids"]).issubset({a["hypothesis_id"] for a in items})
                    entry.update(
                        status="complete" if complete else "unavailable",
                        assessments=items,
                        reason="" if complete else "No grounded assessment for every linked hypothesis.",
                    )
            except ExecutionCancelled:
                raise
            except Exception as exc:
                logger.warning("Independent scientific review unavailable: %s", exc)
                for packet in selected:
                    cached[packet["id"]]["reason"] = str(exc)[:500]
            _checkpoint_discovery_state(state)
        assessments = [a for p in packets for a in cached.get(p["id"], {}).get("assessments", [])]
        result = guard_reviewed_proposal(proposal, assessments)
        reviewed_tasks = {
            p["task_id"] for p in packets if cached.get(p["id"], {}).get("status") == "complete"
        }
        for update in result.get("evidence_updates") or []:
            relevant = [p for p in packets if update.get("hypothesis_id") in p["hypothesis_ids"]]
            if relevant and any(p["task_id"] not in reviewed_tasks for p in relevant):
                update["note"] = (
                    str(update.get("note") or "")
                    + " Independent scientific review was not completed for all relevant tasks."
                )
        if state.get("run_dir"):
            _write_json(Path(state["run_dir"]) / "scientific_reviews.json", ledger)
        return result

    def _invoke_role(self, role: str, payload: dict[str, Any]) -> dict[str, Any]:
        raise_if_cancelled()
        if role == "analysis_planner":
            _DROPPED_PLANNER_TASKS.set(())
        started = time.monotonic()
        retried = False
        try:
            result = self.role_client.invoke(role, payload)
        except ExecutionCancelled:
            raise
        except Exception as exc:
            if role == "scientific_reviewer":
                self._record_role_call(
                    role,
                    payload,
                    {"call_error": str(exc)[:500]},
                    elapsed_s=time.monotonic() - started,
                    retried=False,
                )
                raise
            logger.warning("Discovery role %r failed (%s); retrying once.", role, exc)
            time.sleep(1.0)
            raise_if_cancelled()
            retried = True
            try:
                result = self.role_client.invoke(role, payload)
            except Exception as retry_error:
                self._record_role_call(
                    role,
                    payload,
                    {"call_error": str(retry_error)[:500]},
                    elapsed_s=time.monotonic() - started,
                    retried=True,
                )
                raise
        result = result if isinstance(result, dict) else {"text": str(result)}
        self._record_role_call(
            role,
            payload,
            result,
            elapsed_s=time.monotonic() - started,
            retried=retried,
        )
        if role == "director":
            result = self._review_director_proposal(payload, result)
        return result

    def _record_role_call(
        self,
        role: str,
        payload: dict[str, Any],
        result: dict[str, Any],
        *,
        elapsed_s: float,
        retried: bool,
    ) -> None:
        """Append one coordinator model call to the run's role ledger."""

        state = self._active_state if isinstance(self._active_state, dict) else {}
        roles = state.setdefault("reasoning_metrics", {}).setdefault("roles", {})
        totals = roles.setdefault(
            role, {"calls": 0, "elapsed_s": 0.0, "payload_characters": 0, "unchanged_outputs": 0}
        )
        output_fingerprint = json_fingerprint(result)
        totals["calls"] += 1
        totals["elapsed_s"] = round(totals["elapsed_s"] + elapsed_s, 3)
        totals["payload_characters"] += len(json.dumps(payload, default=str))
        totals["unchanged_outputs"] += int(totals.get("last_output_fingerprint") == output_fingerprint)
        totals["last_output_fingerprint"] = output_fingerprint
        run_dir = _clean_text(state.get("run_dir"))
        trace_level = _clean_text(getattr(self.config, "trace_level", "")).lower()
        if not run_dir or trace_level == "off":
            return
        in_progress = (
            state.get("in_progress_round") if isinstance(state.get("in_progress_round"), dict) else {}
        )
        record: dict[str, Any] = {
            "role": role,
            "recorded_at": _now_iso(),
            "round": int(in_progress.get("round") or 0) or len(state.get("rounds") or []) + 1,
            "elapsed_s": round(float(elapsed_s), 3),
            "retried": retried,
            "payload_bytes": len(json.dumps(payload, default=str)),
            "output_bytes": len(json.dumps(result, default=str)),
        }
        if trace_level == "full":
            record["payload"] = payload
            record["output"] = result
        else:
            record["output"] = _compact_role_output(result)
        try:
            _append_jsonl(Path(run_dir) / "role_calls.jsonl", record)
        except OSError:
            logger.warning("Could not persist the Discovery role ledger.", exc_info=True)

    @staticmethod
    def _default_analysis_runner(
        prompt: str, analysis_data: dict[str, Any], callbacks: Any = None
    ) -> dict[str, Any]:
        return {
            "summary": "Analysis runner is not connected in this context.",
            "status": "partial",
            "prompt": prompt,
            "artifact_ids": [],
            "published_result_ids": [],
        }


def _design_factor_levels(design: Any) -> dict[str, list[str]]:
    payload = design if isinstance(design, dict) else {}
    factors = payload.get("experimental_factors")
    if not isinstance(factors, dict):
        nested = payload.get("design")
        factors = nested.get("experimental_factors") if isinstance(nested, dict) else None
    levels: dict[str, list[str]] = {}
    for name, value in factors.items() if isinstance(factors, dict) else []:
        key = _clean_text(name)
        if not key or not isinstance(value, list):
            continue
        levels[key] = [_clean_text(item) for item in value if _clean_text(item)]
    return levels


def _level_words(level: str) -> list[str]:
    return [
        word
        for word in _factor_tokens(level).split()
        if len(word) >= 5 and word not in _GOAL_FACTOR_GENERIC_WORDS
    ]


def _text_mentions_factor(text: str, name: str, levels: list[str]) -> bool:
    padded = f" {_factor_tokens(text)} "
    name_tokens = _factor_tokens(name)
    if name_tokens and f" {name_tokens} " in padded:
        return True
    for level in levels:
        level_tokens = _factor_tokens(level)
        if level_tokens and f" {level_tokens} " in padded:
            return True
        if any(f" {word} " in padded for word in _level_words(level)):
            return True
    return False


def _goal_design_factors(goal: str, analysis_data: dict[str, Any] | None) -> dict[str, list[str]]:
    """Return the experimental design factors the goal names, with their levels."""

    if not _clean_text(goal):
        return {}
    try:
        design = get_experiment_design(analysis_data)
    except Exception:
        design = {}
    return {
        name: levels
        for name, levels in _design_factor_levels(design).items()
        if _text_mentions_factor(goal, name, levels)
    }


def _hypothesis_contrasts_goal_factor(hypothesis: dict[str, Any], goal_factors: dict[str, list[str]]) -> bool:
    declared = {
        _factor_tokens(value) for value in hypothesis.get("contrasted_factors") or [] if _factor_tokens(value)
    }
    for name, levels in goal_factors.items():
        name_tokens = _factor_tokens(name)
        if any(
            name_tokens == item or name_tokens in item.split() or item in name_tokens.split()
            for item in declared
        ):
            return True
        if any(_factor_tokens(level) in declared for level in levels):
            return True
    if declared:
        return False
    prediction = next(iter(_list_of_dicts(hypothesis.get("predictions"))), {})
    text = " ".join(
        [
            _clean_text(hypothesis.get("claim")),
            _clean_text(prediction.get("prediction")),
            _clean_text(hypothesis.get("discriminating_prediction")),
        ]
    )
    return any(_text_mentions_factor(text, name, levels) for name, levels in goal_factors.items())


def _annotate_goal_alignment(
    hypotheses: list[dict[str, Any]],
    goal_factors: dict[str, list[str]],
    *,
    exempt_estimands: set[str] | None = None,
) -> list[str]:
    """Mark each hypothesis primary or context and return the off-goal candidates."""

    exempt = exempt_estimands or set()
    off_goal: list[str] = []
    for hypothesis in hypotheses:
        if not isinstance(hypothesis, dict):
            continue
        if not goal_factors:
            hypothesis["goal_alignment"] = "primary"
            continue
        aligned = _hypothesis_contrasts_goal_factor(hypothesis, goal_factors)
        hypothesis["goal_alignment"] = "primary" if aligned else "context"
        if aligned:
            continue
        if _clean_text(hypothesis.get("level")).lower() == "technical":
            continue
        if _clean_text(hypothesis.get("priority")).lower() not in {"high", "medium"}:
            continue
        if _clean_text(hypothesis.get("estimand_type")).lower() in exempt:
            continue
        hypothesis_id = _clean_text(hypothesis.get("id"))
        if hypothesis_id:
            off_goal.append(hypothesis_id)
    return off_goal


def _scholar_search(query: str) -> list[dict[str, Any]]:
    from tools.interactive.research_context import google_scholar

    if not google_scholar.serp_api_key:
        raise RuntimeError("SERP_API_KEY is not configured")
    return google_scholar.search(
        query,
        enrich=True,
        enrichment_limit=DISCOVERY_LITERATURE_RESULTS_TOP,
    )
