"""Structured role responses, validation and saved-response compatibility."""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from core._discovery.config import DISCOVERY_TASK_MAX_MINUTES
from core._discovery.values import _clamp_int, _clean_text

logger = logging.getLogger(__name__)


class _DiscoveryRoleModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _AdjustmentVariable(_DiscoveryRoleModel):
    name: str
    timing: Literal[
        "pre_exposure",
        "time_invariant",
        "concurrent",
        "post_exposure",
        "unknown",
    ]
    causal_role: Literal[
        "confounder",
        "technical",
        "mediator",
        "outcome",
        "feedback",
        "effect_modifier",
        "unknown",
    ]
    use: Literal[
        "primary_adjustment",
        "stratification",
        "sensitivity_only",
        "not_adjusted",
    ]
    rationale: str


class _DefinitionDecisionComponent(_DiscoveryRoleModel):
    """One prespecified result needed before an evidentiary verdict can close."""

    id: str
    description: str
    component_type: Literal[
        "primary",
        "sensitivity",
        "influence",
        "construct_validation",
    ]
    required_for_closure: bool
    closure_basis: Literal["unspecified", "primary", "measurement_validity", "claim_scope", "robustness"]
    closure_rationale: str
    hypothesis_ids: list[str]
    estimand_kind: Literal[
        "unspecified",
        "association",
        "total_effect",
        "direct_effect",
        "interaction",
        "descriptive",
    ]
    adjustment_variables: list[_AdjustmentVariable]


class _Definition(_DiscoveryRoleModel):
    term: str
    definition: str
    status: Literal["frozen"]
    rationale: str
    hypothesis_ids: list[str]
    source_artifact_ids: list[str]
    exact_protocol_reuse: bool
    applicability_required: bool
    minimum_eligible_fraction: float
    required_decision_components: list[_DefinitionDecisionComponent]
    # Empty for a new definition; for a feasibility repair this names the
    # exact term being replaced. Broad hypothesis membership is not a safe
    # lineage key because definitions commonly serve the same hypotheses.
    recompile_of: str


class _DefinitionsOutput(_DiscoveryRoleModel):
    definitions: list[_Definition]

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_definitions(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        definitions = []
        for item in normalized.get("definitions") or []:
            if isinstance(item, dict):
                item = dict(item)
                components = []
                for component in item.get("required_decision_components") or []:
                    if isinstance(component, dict):
                        component = dict(component)
                        component.setdefault("hypothesis_ids", [])
                        component.setdefault("closure_basis", "unspecified")
                        component.setdefault("closure_rationale", "")
                        component.setdefault("estimand_kind", "unspecified")
                        component.setdefault("adjustment_variables", [])
                    components.append(component)
                item["required_decision_components"] = components
            definitions.append(item)
        normalized["definitions"] = definitions
        return normalized

    @model_validator(mode="after")
    def validate_unique_recompile_lineages(self) -> "_DefinitionsOutput":
        lineages = [
            _clean_text(item.recompile_of).casefold()
            for item in self.definitions
            if _clean_text(item.recompile_of)
        ]
        if len(lineages) != len(set(lineages)):
            raise ValueError(
                "Each non-empty recompile_of lineage may appear only once per "
                "operational-definition response."
            )
        return self


class _ScopeDomain(_DiscoveryRoleModel):
    id: str
    domain: str
    primary_question: str
    biological_question: str
    biological_processes: list[str]
    competing_explanations: list[str]
    rationale: str
    data_ready: bool
    blocked_reason: str
    entities: list[str]
    evidence_sources: list[str]
    relevant_modalities: list[str]
    literature_query: str


class _AssayScope(_DiscoveryRoleModel):
    assay: str
    assay_purpose: str
    experimental_unit: str
    entities: list[str]
    available_modalities: list[str]
    biological_processes: list[str]
    theoretical_frameworks: list[str]
    domains: list[_ScopeDomain]


class _ScopeOutput(_DiscoveryRoleModel):
    experiment_summary: str
    biological_system: str
    assays: list[_AssayScope]
    cross_assay_questions: list[str]
    literature_queries: list[str]
    unknowns: list[str]


class _CoverageUpdate(_DiscoveryRoleModel):
    domain_id: str
    status: Literal[
        "unexamined",
        "surveyed",
        "signal",
        "surveyed_no_clear_signal",
        "blocked",
        "deferred",
    ]
    summary: str
    analysis_id: str
    artifact_ids: list[str]


class _LandscapeObservation(_DiscoveryRoleModel):
    id: str
    assay: str
    domain: str
    observation: str
    biological_relevance: str
    modalities: list[str]
    source_analysis_id: str
    artifact_ids: list[str]
    published_result_ids: list[str]
    interpretation_limits: str

    @model_validator(mode="after")
    def validate_evidence_binding(self) -> "_LandscapeObservation":
        if not self.source_analysis_id.strip():
            raise ValueError("A landscape observation requires source_analysis_id.")
        if not (self.artifact_ids or self.published_result_ids):
            raise ValueError(
                "A landscape observation requires at least one durable artifact or published result id."
            )
        return self


class _LandscapeOutput(_DiscoveryRoleModel):
    landscape_summary: str
    observations: list[_LandscapeObservation]
    coverage_updates: list[_CoverageUpdate]


class _HypothesisPrediction(_DiscoveryRoleModel):
    prediction: str
    expected_pattern: str
    falsifying_pattern: str
    modalities: list[str]


class _ResearchTheme(_DiscoveryRoleModel):
    """Non-verdict scientific question that organizes atomic hypotheses."""

    id: str
    question: str
    biological_scope: str
    rationale: str
    observation_ids: list[str]
    priority: Literal["high", "medium", "low"]


class _Hypothesis(_DiscoveryRoleModel):
    id: str
    claim: str
    biological_process: str
    scientific_rationale: str
    source_basis: list[
        Literal[
            "experiment_design",
            "assay_knowledge",
            "literature",
            "data_observation",
            "general_biology",
            "common_reasoning",
            "creative_synthesis",
        ]
    ]
    theory_basis: list[str]
    literature_connections: list[str]
    data_motivation: str
    alternative_explanations: list[str]
    # Hypotheses are atomic evidence units. Related predictions belong in
    # sibling/child hypotheses under the same non-verdict research theme.
    predictions: list[_HypothesisPrediction]
    falsifying_result: str
    required_modalities: list[str]
    interpretation_limits: str
    priority: Literal["high", "medium", "low"]
    novelty: int
    scientific_importance: int
    explanatory_scope: int
    discriminating_power: int
    feasibility: int
    assay: str
    domain: str
    level: Literal["primary", "integrative", "mechanistic", "creative", "technical"]
    theme_id: str
    parent_id: str
    origin: Literal[
        "a_priori",
        "landscape_generated",
        "round_generated",
        "literature_generated",
    ]
    origin_observation_ids: list[str]
    origin_branch_id: str
    competes_with: str
    depends_on_hypotheses: list[str]
    discriminating_prediction: str
    literature_query: str
    estimand_type: Literal[
        "main_effect",
        "interaction",
        "condition_stratified",
        "within_condition",
        "descriptive",
        "technical",
    ]
    contrasted_factors: list[str]

    @model_validator(mode="before")
    @classmethod
    def default_contrasted_factors(cls, value: Any) -> Any:
        if isinstance(value, dict) and "contrasted_factors" not in value:
            value = {**value, "contrasted_factors": []}
        if isinstance(value, dict) and "depends_on_hypotheses" not in value:
            value = {**value, "depends_on_hypotheses": []}
        return value

    @model_validator(mode="after")
    def validate_scientific_contract(self) -> "_Hypothesis":
        required_text = {
            "claim": self.claim,
            "biological_process": self.biological_process,
            "scientific_rationale": self.scientific_rationale,
            "falsifying_result": self.falsifying_result,
            "interpretation_limits": self.interpretation_limits,
        }
        missing = [name for name, value in required_text.items() if not _clean_text(value)]
        if missing:
            raise ValueError("Scientific hypothesis fields cannot be empty: " + ", ".join(missing))
        if not self.source_basis:
            raise ValueError("A scientific hypothesis must identify at least one source_basis.")
        if len(self.predictions) != 1 or any(
            not _clean_text(item.expected_pattern) or not _clean_text(item.falsifying_pattern)
            for item in self.predictions
        ):
            raise ValueError(
                "An atomic scientific hypothesis must provide exactly one expected and falsifying prediction."
            )
        if self.level != "technical" and not self.alternative_explanations:
            raise ValueError("A nontechnical scientific hypothesis must name an alternative explanation.")
        return self


class _HypothesesOutput(_DiscoveryRoleModel):
    themes: list[_ResearchTheme]
    hypotheses: list[_Hypothesis]


class _ArtifactContractEntry(_DiscoveryRoleModel):
    key: str
    value_json: str

    @model_validator(mode="after")
    def validate_json_value(self) -> "_ArtifactContractEntry":
        if not self.key.strip():
            raise ValueError("An artifact-contract entry requires a key.")
        try:
            json.loads(self.value_json)
        except (TypeError, ValueError) as exc:
            raise ValueError("Artifact-contract value_json must encode one valid JSON value.") from exc
        return self


class _ArtifactContract(_DiscoveryRoleModel):
    artifact_id: str
    artifact_type: str
    definition_hash: str
    required_columns: list[str]
    # Strict Structured Outputs cannot express a free-form JSON object. Keep
    # the LLM boundary closed and losslessly restore these entries to the
    # runtime's dictionary-shaped artifact contract during normalization.
    scope_entries: list[_ArtifactContractEntry]
    parameter_entries: list[_ArtifactContractEntry]
    require_qa: bool
    strict_artifact_id: bool
    description: str

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_mappings(cls, value: Any) -> Any:
        """Accept pre-migration dict contracts without exposing open schemas."""

        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        normalized.setdefault("strict_artifact_id", False)
        for legacy_name, entry_name in (
            ("scope", "scope_entries"),
            ("parameters", "parameter_entries"),
        ):
            legacy = normalized.pop(legacy_name, None)
            if entry_name not in normalized and isinstance(legacy, dict):
                normalized[entry_name] = [
                    {
                        "key": str(key),
                        "value_json": json.dumps(item, sort_keys=True, separators=(",", ":"), default=str),
                    }
                    for key, item in legacy.items()
                ]
        return normalized

    @model_validator(mode="after")
    def validate_unique_entries(self) -> "_ArtifactContract":
        for field_name in ("scope_entries", "parameter_entries"):
            keys = [item.key.strip() for item in getattr(self, field_name)]
            if len(keys) != len(set(keys)):
                raise ValueError(f"Artifact-contract {field_name} keys must be unique.")
        return self


class _DecisionContract(_DiscoveryRoleModel):
    estimand: str
    contrast_count: int
    direction: Literal["two_sided", "greater", "less", "mixed"]
    decision_structure: Literal[
        "single",
        "conjunction",
        "disjunction",
        "omnibus",
        "estimation",
    ]
    error_control: Literal[
        "single_test",
        "intersection_union",
        "familywise",
        "fdr",
        "estimation_only",
    ]
    smallest_meaningful_effect: float | None
    expected_ci_half_width: float | None
    minimum_detectable_effect: float | None
    precision_basis: str
    resolution: Literal["resolvable", "estimation_only", "requires_new_data"]
    adaptive: bool
    estimand_kind: Literal[
        "association",
        "total_effect",
        "direct_effect",
        "interaction",
        "descriptive",
    ]
    adjustment_variables: list["_AdjustmentVariable"]


class _AnalysisTask(_DiscoveryRoleModel):
    id: str
    hypothesis_ids: list[str]
    question: str
    task_type: Literal[
        "data_preparation",
        "descriptive",
        "inferential",
        "discriminating",
        "qa",
        "integration",
    ]
    prediction: str
    method: str
    inputs: list[str]
    deliverables: list[str]
    success_criteria: list[str]
    estimated_minutes: int
    computational_cost: Literal["low", "medium", "high"]
    priority: Literal["high", "medium", "low"]
    workstream: Literal[
        "scientific",
        "construct_validation",
        "maintenance",
        "presentation",
    ]
    decision_role: Literal["decisive", "supporting", "prerequisite"]
    depends_on: list[str]
    definition_terms: list[str]
    input_contracts: list[_ArtifactContract]
    output_contracts: list[_ArtifactContract]
    decision_contract: _DecisionContract | None
    decision_component_ids: list[str]

    @model_validator(mode="after")
    def validate_bounded_task(self) -> "_AnalysisTask":
        if not self.id.strip():
            raise ValueError("An analysis task requires a stable id.")
        if not 1 <= len(self.hypothesis_ids) <= 2:
            raise ValueError("An analysis task must address one hypothesis or one explicit competing pair.")
        if not self.question.strip() or not self.method.strip():
            raise ValueError("An analysis task requires one question and one method.")
        if not self.deliverables or not self.success_criteria:
            raise ValueError("An analysis task requires durable deliverables and explicit success criteria.")
        if not 1 <= int(self.estimated_minutes) <= DISCOVERY_TASK_MAX_MINUTES:
            raise ValueError(f"estimated_minutes must be between 1 and {DISCOVERY_TASK_MAX_MINUTES}.")
        return self


class _TriageEntry(_DiscoveryRoleModel):
    hypothesis_id: str
    reason: str
    blocker_type: Literal[
        "missing_data",
        "design",
        "sample_size",
        "construct",
        "unavailable_modality",
    ]


# A role can be validated concurrently for independent experiments. Publish
# rejections in the caller's context so only that plan can consume them.
_DROPPED_PLANNER_TASKS: ContextVar[tuple[dict[str, Any], ...]] = ContextVar(
    "dropped_planner_tasks", default=()
)


def _take_dropped_planner_tasks() -> list[dict[str, Any]]:
    """Consume the schema failures from the most recent plan in this context."""
    dropped = _DROPPED_PLANNER_TASKS.get()
    _DROPPED_PLANNER_TASKS.set(())
    return list(dropped)


def _normalize_planner_task(task: dict[str, Any]) -> dict[str, Any]:
    """Fill optional fields from older providers without modifying their input."""
    item = dict(task)
    item["estimated_minutes"] = _clamp_int(
        item.get("estimated_minutes"), 10, minimum=1, maximum=DISCOVERY_TASK_MAX_MINUTES
    )
    item.setdefault("definition_terms", [])
    item.setdefault("input_contracts", [])
    item.setdefault("output_contracts", [])
    item.setdefault("decision_contract", None)
    item.setdefault("decision_component_ids", [])
    # Artifact defaults belong to _ArtifactContract.accept_legacy_mappings.
    contract = item["decision_contract"]
    if isinstance(contract, dict):
        item["decision_contract"] = {
            "estimand_kind": "association",
            "adjustment_variables": [],
            **contract,
        }
    item.pop("validates_definition_terms", None)
    task_type = _clean_text(item.get("task_type")).lower()
    item.setdefault("workstream", "construct_validation" if task_type == "qa" else "scientific")
    if task_type == "data_preparation":
        default_role = "prerequisite"
    elif task_type in {"inferential", "discriminating"}:
        default_role = "decisive"
    else:
        default_role = "supporting"
    item.setdefault("decision_role", default_role)
    return item


class _AnalysisPlanOutput(_DiscoveryRoleModel):
    tasks: list[_AnalysisTask]
    triage: list[_TriageEntry]

    @model_validator(mode="before")
    @classmethod
    def drop_invalid_tasks(cls, value: Any) -> Any:
        """Keep valid work when a provider emits a malformed sibling task."""
        _DROPPED_PLANNER_TASKS.set(())
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        dropped = []
        if isinstance(value.get("tasks"), list):
            kept = []
            for raw in value["tasks"]:
                item = _normalize_planner_task(raw) if isinstance(raw, dict) else raw
                try:
                    kept.append(_AnalysisTask.model_validate(item))
                except ValidationError as exc:
                    detail = "; ".join(
                        f"{'.'.join(str(part) for part in error.get('loc') or ()) or 'task'}: {error.get('msg')}"
                        for error in exc.errors()[:6]
                    )
                    task_id = str(item.get("id") or "") if isinstance(item, dict) else ""
                    dropped.append({"task_id": task_id, "reason": "schema_invalid", "detail": detail[:600]})
                    logger.warning("Dropping invalid planner task %s: %s", task_id or "<unnamed>", detail)
            normalized["tasks"] = kept

        triage = []
        entries = value.get("triage")
        for entry in entries if isinstance(entries, (list, tuple)) else ():
            if isinstance(entry, dict):
                entry = {"blocker_type": "design", **entry}
            try:
                triage.append(_TriageEntry.model_validate(entry))
            except ValidationError:
                logger.warning("Dropping invalid triage entry: %s", str(entry)[:120])
        normalized["triage"] = triage
        _DROPPED_PLANNER_TASKS.set(tuple(dropped))
        return normalized


class _Critique(_DiscoveryRoleModel):
    target: str
    issue: str
    severity: Literal["high", "medium", "low"]


class _ScientificReviewAssessment(_DiscoveryRoleModel):
    task_id: str
    hypothesis_id: str
    severity: Literal["none", "low", "medium", "high"]
    issue: str
    evidence_refs: list[str]
    defect_kind: Literal[
        "none",
        "replication_unit",
        "computation_error",
        "protocol_violation",
        "measurement_invalid",
        "uncertainty_error",
        "causal_scope",
        "optional_robustness",
        "interpretation_limit",
    ]
    decision_component_ids: list[str]


class _ScientificReviewOutput(_DiscoveryRoleModel):
    assessments: list[_ScientificReviewAssessment]


class _StandingConstraint(_DiscoveryRoleModel):
    id: str
    constraint: str
    applies_to: str


class _ModelPrediction(_DiscoveryRoleModel):
    prediction: str
    if_this_account: str
    if_rival: str
    hypothesis_id: str
    testable_now: bool
    predicted_verdict: Literal[
        "supported",
        "partially_supported",
        "not_supported",
        "contradicted",
        "inconclusive",
        "confounded",
        "untested",
    ]


class _ModelAccount(_DiscoveryRoleModel):
    id: str
    account: str
    manipulation_link: str
    explains: list[str]
    unexplained: list[str]
    assumptions: list[str]
    depends_on_hypotheses: list[str]
    rival_of: str
    discriminating_predictions: list[_ModelPrediction]
    status: Literal["viable", "provisionally_leading", "weakened", "retired"]
    retirement_reason: str
    account_type: Literal["biological", "deflationary"]


class _ModelBoardOutput(_DiscoveryRoleModel):
    models: list[_ModelAccount]

    @model_validator(mode="before")
    @classmethod
    def drop_invalid_models(cls, value: Any) -> Any:
        # One malformed account must not abort composition; fill benign
        # defaults for secondary fields, then keep only valid accounts.
        if isinstance(value, dict):
            value = dict(value)
            kept = []
            for item in value.get("models") or []:
                if isinstance(item, dict):
                    item = dict(item)
                    item.setdefault("assumptions", [])
                    item.setdefault("depends_on_hypotheses", [])
                    item.setdefault("rival_of", "")
                    if item.get("status") == "active":
                        item["status"] = "viable"
                    item.setdefault("status", "viable")
                    item.setdefault("retirement_reason", "")
                    item.setdefault("account_type", "biological")
                    predictions = []
                    for prediction in item.get("discriminating_predictions") or []:
                        if isinstance(prediction, dict):
                            prediction = dict(prediction)
                            prediction.setdefault("hypothesis_id", "")
                            prediction.setdefault("testable_now", True)
                            prediction.setdefault("predicted_verdict", "untested")
                        predictions.append(prediction)
                    item["discriminating_predictions"] = predictions
                try:
                    _ModelAccount.model_validate(item)
                    kept.append(item)
                except ValidationError:
                    logger.warning("Dropping invalid model account: %s", str(item)[:120])
            value["models"] = kept
        return value


class _EvidenceUpdate(_DiscoveryRoleModel):
    hypothesis_id: str
    direction: Literal["supports", "contradicts", "mixed"]
    note: str
    confidence: Literal["low", "medium", "high"]
    verdict: Literal[
        "supported",
        "partially_supported",
        "not_supported",
        "contradicted",
        "inconclusive",
        "confounded",
        "untested",
    ]
    evidence_tier: Literal[
        "exploratory_same_data",
        "held_out",
        "independent_replication",
    ]
    directional_status: Literal[
        "supports_prediction",
        "contradicts_prediction",
        "unresolved",
    ]
    meaningfulness_status: Literal[
        "above_threshold",
        "inside_null_region",
        "unresolved",
        "not_prespecified",
    ]


class _ClosureUpdate(_DiscoveryRoleModel):
    hypothesis_id: str
    closure_status: Literal[
        "open",
        "closed_evidence",
        "closed_design",
        "closed_budget",
    ]
    reason: str
    followup_kind: Literal["same_estimand", "child_hypothesis", "none"]


class _BranchRequest(_DiscoveryRoleModel):
    source_hypothesis_id: str
    action: Literal[
        "decompose",
        "child",
        "rival",
        "boundary",
        "generalize",
        "defer",
        "stop",
    ]
    scientific_question: str
    reason: str
    priority: Literal["high", "medium", "low"]


class _NextDirection(_DiscoveryRoleModel):
    hypothesis_id: str
    action: str
    priority: Literal["high", "medium", "low"]
    reason: str


class _DeflationaryCheck(_DiscoveryRoleModel):
    """The simplest artifactual account that could produce a supporting result."""

    hypothesis_id: str
    source_task_id: str
    alternative_kind: Literal[
        "baseline_coupling",
        "shared_driver",
        "composition",
        "coverage",
        "measurement",
        "other",
        "none",
    ]
    covariate: str
    covariate_timing: Literal[
        "pre_exposure",
        "time_invariant",
        "concurrent",
        "post_exposure",
        "unknown",
    ]
    covariate_role: Literal[
        "confounder",
        "technical",
        "mediator",
        "outcome",
        "feedback",
        "effect_modifier",
        "unknown",
    ]
    method: str
    rationale: str

    @model_validator(mode="after")
    def require_none_waiver_reason(self) -> "_DeflationaryCheck":
        """Require an auditable reason before waiving the deflationary twin."""

        if self.alternative_kind == "none" and not _clean_text(self.rationale):
            raise ValueError("alternative_kind='none' requires a non-empty rationale")
        return self


class _DirectorOutput(_DiscoveryRoleModel):
    critiques: list[_Critique]
    standing_constraints: list[_StandingConstraint]
    next_directions: list[_NextDirection]
    branch_requests: list[_BranchRequest]
    unexplained_results: list[str]
    evidence_updates: list[_EvidenceUpdate]
    coverage_updates: list[_CoverageUpdate]
    closure_updates: list[_ClosureUpdate]
    deflationary_checks: list[_DeflationaryCheck]

    @model_validator(mode="before")
    @classmethod
    def normalize_review_entries(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        # Discard legacy free-form graphs. Durable record IDs define the relationships.
        normalized.pop("direction_graph", None)
        normalized.setdefault("branch_requests", [])
        normalized.setdefault("unexplained_results", [])
        normalized.setdefault("closure_updates", [])
        deflationary_checks = []
        for item in normalized.get("deflationary_checks") or []:
            try:
                _DeflationaryCheck.model_validate(item)
                deflationary_checks.append(item)
            except ValidationError:
                logger.warning("Dropping invalid deflationary check: %s", str(item)[:120])
        normalized["deflationary_checks"] = deflationary_checks
        evidence_updates = []
        for item in normalized.get("evidence_updates") or []:
            if isinstance(item, dict):
                item = dict(item)
                verdict = _clean_text(item.get("verdict")).lower()
                if verdict == "undecided":
                    item["verdict"] = "inconclusive"
                elif verdict == "refuted":
                    item["verdict"] = "contradicted"
                item.setdefault("evidence_tier", "exploratory_same_data")
                direction = _clean_text(item.get("direction")).lower()
                item.setdefault(
                    "directional_status",
                    "supports_prediction"
                    if direction == "supports"
                    else "contradicts_prediction"
                    if direction == "contradicts"
                    else "unresolved",
                )
                item.setdefault("meaningfulness_status", "unresolved")
            evidence_updates.append(item)
        normalized["evidence_updates"] = evidence_updates
        kept_critiques = []
        for item in normalized.get("critiques") or []:
            try:
                _Critique.model_validate(item)
                kept_critiques.append(item)
            except ValidationError:
                logger.warning("Dropping invalid critique: %s", str(item)[:120])
        normalized["critiques"] = kept_critiques
        kept = []
        for item in normalized.get("standing_constraints") or []:
            try:
                _StandingConstraint.model_validate(item)
                kept.append(item)
            except ValidationError:
                logger.warning("Dropping invalid standing constraint: %s", str(item)[:120])
        normalized["standing_constraints"] = kept
        return normalized


class _EstablishedFinding(_DiscoveryRoleModel):
    id: str
    claim: str
    verdict: str


class _VerdictReconciliation(_DiscoveryRoleModel):
    id: str
    final_verdict: Literal[
        "supported",
        "partially_supported",
        "not_supported",
        "contradicted",
        "inconclusive",
        "confounded",
        "untested",
    ]
    overturns_ledger: bool
    reason: str
    published_result_ids: list[str]


class _SynthesisOutput(_DiscoveryRoleModel):
    report: str
    established_findings: list[_EstablishedFinding]
    verdict_reconciliation: list[_VerdictReconciliation]

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_verdicts(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        reconciliations = []
        for item in normalized.get("verdict_reconciliation") or []:
            if isinstance(item, dict):
                item = dict(item)
                item.setdefault("published_result_ids", [])
                verdict = _clean_text(item.get("final_verdict")).lower()
                if verdict == "refuted":
                    item["final_verdict"] = "contradicted"
                elif verdict == "undecided":
                    item["final_verdict"] = "inconclusive"
            reconciliations.append(item)
        normalized["verdict_reconciliation"] = reconciliations
        return normalized


class _LandscapeSurvey(_DiscoveryRoleModel):
    id: str
    phase: Literal[
        "modality_readiness",
        "construct_breadth",
        "domain_integration",
    ]
    domain_ids: list[str]
    construct_families: list[str]
    modalities: list[str]
    prompt: str

    @model_validator(mode="after")
    def validate_landscape_survey(self) -> "_LandscapeSurvey":
        if not self.id.strip() or not self.prompt.strip():
            raise ValueError("A landscape survey requires an id and executable prompt.")
        if self.phase != "modality_readiness" and not self.domain_ids:
            raise ValueError("Construct and domain landscape surveys must declare covered domain_ids.")
        if self.phase == "construct_breadth" and not self.construct_families:
            raise ValueError("A construct-breadth survey must declare its construct families.")
        if not self.modalities:
            raise ValueError("Every landscape survey must declare the modalities it uses.")
        return self


class _LandscapePlanOutput(_DiscoveryRoleModel):
    surveys: list[_LandscapeSurvey]


_DISCOVERY_ROLE_OUTPUT_MODELS: dict[str, type[_DiscoveryRoleModel]] = {
    "scope_mapper": _ScopeOutput,
    "landscape_planner": _LandscapePlanOutput,
    "landscape_curator": _LandscapeOutput,
    "operational_definitions": _DefinitionsOutput,
    "hypothesis": _HypothesesOutput,
    "analysis_planner": _AnalysisPlanOutput,
    "director": _DirectorOutput,
    "scientific_reviewer": _ScientificReviewOutput,
    "theorist": _ModelBoardOutput,
    "synthesis": _SynthesisOutput,
}
