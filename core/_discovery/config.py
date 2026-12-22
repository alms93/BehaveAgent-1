"""Discovery profiles, limits, execution settings and interruption types."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

from core._discovery.values import _clamp_int, _clean_text
from core.discovery_statistics import validation_mode

DISCOVERY_STATUS_RUNNING = "running"
DISCOVERY_STATUS_COMPLETE = "complete"
DISCOVERY_STATUS_PARTIAL = "partial"
DISCOVERY_STATUS_CANCELLED = "cancelled"
DISCOVERY_STATUS_BLOCKED = "blocked"

DISCOVERY_MAX_VISUAL_IMAGES_PER_CALL = 3
DISCOVERY_ESTABLISHED_FINDINGS_CAP = 40

DISCOVERY_HYPOTHESIS_VERDICTS = {
    "supported",
    "partially_supported",
    "not_supported",
    "contradicted",
    "inconclusive",
    "confounded",
    "untested",
}

# Runs saved without explicit closure leave inconclusive hypotheses open for triage.
DISCOVERY_TERMINAL_HYPOTHESIS_VERDICTS = DISCOVERY_HYPOTHESIS_VERDICTS - {
    "untested",
    "inconclusive",
}
DISCOVERY_DIRECTIONAL_MODEL_VERDICTS = {"supported", "contradicted"}
DISCOVERY_HYPOTHESIS_CLOSURE_STATUSES = {
    "open",
    "awaiting_triage",
    "closed_evidence",
    "closed_design",
    "closed_budget",
}

DISCOVERY_MAX_DECISIVE_EVIDENCE_UPDATES = 2
DISCOVERY_CONFIDENCE_LEVELS = {"low", "medium", "high"}
DISCOVERY_EVIDENCE_DIRECTIONS = {"supports", "contradicts", "mixed"}
DISCOVERY_EVIDENCE_NOTE_MAX_CHARS = 200

# Preserve estimates in closure reasons used by planning, synthesis and reporting.
DISCOVERY_CLOSURE_NOTE_MAX_CHARS = 800

DISCOVERY_LITERATURE_CHECK_MAX = 3
DISCOVERY_LITERATURE_CHECKS_PER_ROUND = 2
DISCOVERY_THEORY_LITERATURE_CHECKS_MAX = 2
DISCOVERY_LITERATURE_QUERY_WORDS = 12
DISCOVERY_LITERATURE_RESULTS_TOP = 3
DISCOVERY_LITERATURE_ABSTRACT_MAX_CHARS = 1600
DISCOVERY_LITERATURE_AUTHORS_MAX = 8
DISCOVERY_LITERATURE_HEDGE_TOKENS = {"provisionally", "possibly", "tentatively"}

DISCOVERY_CARRIED_DIRECTIONS_CAP = 10
DISCOVERY_REVIEW_POLICY_CAP = 12
DISCOVERY_TRIAGE_PER_ROUND_CAP = 4
DISCOVERY_REGISTRY_DEFINITIONS_CAP = 24
DISCOVERY_MODEL_BOARD_LIVE_CAP = 3
DISCOVERY_MODEL_BOARD_TOTAL_CAP = 6
DISCOVERY_MODEL_PREDICTIONS_CAP = 5
DISCOVERY_CHAIN_LINKS_PER_ROUND = 2

DISCOVERY_PARTIAL_REATTEMPT_MAX = 3
DISCOVERY_LANDSCAPE_ATTEMPT_MAX = 2
DISCOVERY_CLOSURE_RESERVE_MIN = 2
DISCOVERY_NO_SCHEDULABLE_ROUNDS_MAX = 2
DISCOVERY_CLOSURE_TASKS_PER_HYPOTHESIS = 4
DISCOVERY_PLANNING_REJECTIONS_CAP = 20
DISCOVERY_DEFINITION_RECOMPILE_MAX = 1

DISCOVERY_STRUCTURED_BLOCK_TOKENS = (
    "protocol_blocked",
    "blocked",
    "non_estimable",
    "not_estimable",
    "inapplicable",
)
DISCOVERY_DISPOSITION_PROSE_MARKERS = (
    "protocol_blocked",
    "blocked_input",
    "non-estimable",
    "not estimable",
    "eligibility failure",
    "applicability failure",
)
DISCOVERY_NULL_BLOCKING_WARNINGS = {
    "missing_smallest_meaningful_effect",
    "missing_realized_precision_estimate",
    "minimum_detectable_effect_exceeds_meaningful_effect",
    "expected_interval_too_wide_for_meaningful_effect",
}
DISCOVERY_INTERACTION_GOAL_MARKERS = (
    "interaction",
    "interact with",
    "modulat",
    "moderat",
    "depend on",
    "depends on",
    "dependent on",
    "context-dependent",
    "condition-dependent",
    "differ between condition",
    "differs between condition",
    "differ across condition",
)

DISCOVERY_SCIENTIFIC_OUTCOME_MARKER = "SCIENTIFIC_OUTCOME:"
DISCOVERY_EVIDENCE_DISPOSITION_MARKER = "EVIDENCE_DISPOSITION:"
DISCOVERY_APPLICABILITY_STATUS_MARKER = "APPLICABILITY_STATUS:"
DISCOVERY_QA_IMPACT_MARKER = "QA_IMPACT:"
DISCOVERY_QA_SCOPE_MARKER = "QA_SCOPE:"
DISCOVERY_MECHANICAL_FAILURE_MARKERS = (
    "traceback",
    "keyerror",
    "typeerror",
    "valueerror",
    "attributeerror",
    "indexerror",
    "filenotfounderror",
    "modulenotfounderror",
    "jsondecodeerror",
    "validationerror",
    "schema error",
    "schema mismatch",
    "invalid schema",
    "no such file",
    "missing required key",
)

DISCOVERY_PAYLOAD_MAX_HYPOTHESES = 20
DISCOVERY_PAYLOAD_RECENT_ROUNDS = 2
DISCOVERY_DEFINITION_MANIFEST_MAX_ITEMS = 24
DISCOVERY_DEFINITION_MANIFEST_MAX_BYTES = 48 * 1024
DISCOVERY_INITIAL_HYPOTHESIS_MAX = 12
DISCOVERY_BRANCH_HYPOTHESIS_MAX = 3

# Reserve capacity for new hypotheses only when a second cycle is affordable.
DISCOVERY_EXPLORATION_RESERVE_FRACTION = 0.2
DISCOVERY_EXPLORATION_MIN_DOWNSTREAM = 20
DISCOVERY_EXPLORATION_MIN_ROUNDS = 4
DISCOVERY_EXPLORATION_STALL_ROUNDS = 2

DISCOVERY_TASK_STATUSES = {
    "pending",
    "running",
    "complete",
    "partial",
    "failed",
    "timed_out",
    "deferred",
}
DISCOVERY_TASK_MAX_MINUTES = 60
DISCOVERY_TASK_MIN_TIMEOUT_SECONDS = 300

DISCOVERY_DEPTHS = {"quick", "balanced", "deep"}
DISCOVERY_DEPTH_GUIDANCE = {
    "quick": (
        "Cover the primary data-ready biological questions and stop after testing the strongest assay-level "
        "explanations; add a focused follow-up only when it can change a biological interpretation."
    ),
    "balanced": (
        "Cover every important data-ready biological process, test plausible alternative explanations, "
        "and pursue at most one high-value mechanistic branch per supported primary hypothesis."
    ),
    "deep": (
        "Cover every important data-ready biological process before pursuing multiple competing mechanistic "
        "or creative branches, unexplained patterns, and cross-assay synthesis."
    ),
}

_DEPTH_ALIASES = {"shallow": "quick", "standard": "balanced"}

DISCOVERY_PROFILES = {
    "medium": {
        "discovery_depth": "balanced",
        "max_rounds": 3,
        "max_landscape_analyses": 1,
        "max_react_analyses": 8,
        "max_tool_calls": 25,
        "max_vlm_calls": 20,
        "max_minutes": 90,
        "literature_checks": 6,
    },
    "high": {
        "discovery_depth": "deep",
        "max_rounds": 6,
        "max_landscape_analyses": 6,
        "max_react_analyses": 24,
        "max_tool_calls": 40,
        "max_vlm_calls": 48,
        "max_minutes": 300,
        "literature_checks": 12,
    },
    "max": {
        "discovery_depth": "deep",
        "max_rounds": 12,
        "max_landscape_analyses": 24,
        "max_react_analyses": 72,
        "max_tool_calls": 60,
        "max_vlm_calls": 120,
        "max_minutes": 840,
        "literature_checks": 30,
        "parallel_analyses": 5,
    },
    "ultimate": {
        "discovery_depth": "deep",
        "max_rounds": 15,
        "max_landscape_analyses": 28,
        "max_react_analyses": 80,
        "max_tool_calls": 80,
        "max_vlm_calls": 160,
        "max_minutes": 1080,
        "literature_checks": 40,
    },
}


def discovery_profile_summary(name: str) -> str:
    """Describe a profile from its actual budget, for every interface."""
    preset = DISCOVERY_PROFILES[name]
    minutes = int(preset["max_minutes"])
    limit = f"{minutes / 60:g} h" if minutes >= 60 else f"{minutes} min"
    surveys = int(preset["max_landscape_analyses"])
    return (
        f"{preset['max_rounds']} rounds, {surveys} survey{'s' if surveys != 1 else ''} and "
        f"{preset['max_react_analyses']} analyses, stops after {limit}"
    )


@dataclass
class DiscoveryConfig:
    """User-controlled budget and guardrails for discovery mode."""

    goal: str = "Discover plausible behavioral hypotheses from the active experiment."
    max_rounds: int = 3
    max_minutes: int = 20
    max_landscape_analyses: int = 1
    # Downstream definition, preparation, and hypothesis-directed analyses.
    # Landscape surveys have their own independent budget above.
    max_react_analyses: int = 2
    max_tool_calls: int = 20
    max_vlm_calls: int = 4
    allow_gpu: bool = True
    allow_vlm: bool = True
    existing_artifacts_only: bool = False
    discovery_depth: str = "balanced"
    literature_checks: int = DISCOVERY_LITERATURE_CHECK_MAX
    parallel_analyses: int = 3
    # Set only for an explicit user override such as ``--discovery-parallel``.
    # Named profiles otherwise own their concurrency default.
    parallel_analyses_override: bool = False
    profile: str = "custom"
    trace_level: str = "errors"
    # Opt-in continuation: inherit frozen run-local protocols and established
    # findings from a prior discovery run on the same videos.  Off by default
    # so a fresh run does not inherit prior conclusions. Data reuse still
    # makes same-dataset findings exploratory, not independent replication.
    dataset_memory: bool = False
    validation_mode: str = "exploratory"

    def normalized(self) -> "DiscoveryConfig":
        profile = str(self.profile or "custom").strip().lower()
        if profile not in DISCOVERY_PROFILES:
            profile = "custom"
        preset = DISCOVERY_PROFILES.get(profile, {})

        def resolved(field: str) -> Any:
            # A named profile is an authoritative preset.  Manual budget edits
            # are represented by ``profile=custom`` (the GUI switches to it as
            # soon as a budget field changes).  Letting persisted field values
            # override a named profile made profile updates silently inherit
            # stale budgets from older releases.
            if field == "parallel_analyses" and self.parallel_analyses_override:
                return self.parallel_analyses
            if field in preset:
                return preset[field]
            return getattr(self, field)

        depth = str(resolved("discovery_depth") or "balanced").strip().lower()
        depth = _DEPTH_ALIASES.get(depth, depth)
        if depth not in DISCOVERY_DEPTHS:
            depth = "balanced"
        existing_artifacts_only = bool(self.existing_artifacts_only)
        trace_level = _clean_text(self.trace_level).lower()
        if trace_level not in {"off", "errors", "full"}:
            trace_level = "errors"
        return DiscoveryConfig(
            goal=_clean_text(self.goal)
            or "Discover plausible behavioral hypotheses from the active experiment.",
            max_rounds=_clamp_int(resolved("max_rounds"), 3, minimum=1, maximum=25),
            max_minutes=_clamp_int(resolved("max_minutes"), 20, minimum=1, maximum=24 * 60),
            max_landscape_analyses=_clamp_int(resolved("max_landscape_analyses"), 1, minimum=1, maximum=40),
            max_react_analyses=_clamp_int(resolved("max_react_analyses"), 2, minimum=1, maximum=160),
            max_tool_calls=_clamp_int(resolved("max_tool_calls"), 20, minimum=1, maximum=500),
            max_vlm_calls=_clamp_int(resolved("max_vlm_calls"), 4, minimum=0, maximum=200),
            allow_gpu=bool(self.allow_gpu) and not existing_artifacts_only,
            allow_vlm=bool(self.allow_vlm),
            existing_artifacts_only=existing_artifacts_only,
            discovery_depth=depth,
            literature_checks=_clamp_int(
                resolved("literature_checks"),
                DISCOVERY_LITERATURE_CHECK_MAX,
                minimum=0,
                maximum=50,
            ),
            parallel_analyses=_clamp_int(resolved("parallel_analyses"), 3, minimum=1, maximum=6),
            parallel_analyses_override=bool(self.parallel_analyses_override),
            profile=profile,
            trace_level=trace_level,
            dataset_memory=bool(self.dataset_memory),
            validation_mode=validation_mode(self.validation_mode),
        )

    def to_dict(self) -> dict[str, Any]:
        normalized = self.normalized()
        return asdict(normalized)

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "DiscoveryConfig":
        if not isinstance(value, dict):
            return cls().normalized()
        return cls(
            goal=value.get("goal", cls.goal),
            max_rounds=value.get("max_rounds", cls.max_rounds),
            max_minutes=value.get("max_minutes", cls.max_minutes),
            max_landscape_analyses=value.get("max_landscape_analyses", cls.max_landscape_analyses),
            max_react_analyses=value.get("max_react_analyses", cls.max_react_analyses),
            max_tool_calls=value.get("max_tool_calls", cls.max_tool_calls),
            max_vlm_calls=value.get("max_vlm_calls", cls.max_vlm_calls),
            allow_gpu=value.get("allow_gpu", cls.allow_gpu),
            allow_vlm=value.get("allow_vlm", cls.allow_vlm),
            existing_artifacts_only=value.get("existing_artifacts_only", cls.existing_artifacts_only),
            discovery_depth=value.get("discovery_depth", cls.discovery_depth),
            literature_checks=value.get("literature_checks", cls.literature_checks),
            parallel_analyses=value.get("parallel_analyses", cls.parallel_analyses),
            parallel_analyses_override=value.get(
                "parallel_analyses_override", cls.parallel_analyses_override
            ),
            profile=value.get("profile", cls.profile),
            trace_level=value.get("trace_level", cls.trace_level),
            dataset_memory=value.get("dataset_memory", cls.dataset_memory),
            validation_mode=value.get("validation_mode", cls.validation_mode),
        ).normalized()


def _analysis_timeout_seconds(config: DiscoveryConfig) -> int:
    """Return the hard wall-clock allowance for one analysis worker.

    Discovery's total budget is divided among several independent researchers.
    Workers run in parallel, so one analysis slot owns parallel_analyses times
    its plain share of the wall clock. A two-share ceiling gives a difficult
    task room to finish while preventing one task from consuming an entire
    run. The policy is derived rather than a second user-facing knob so saved
    configs remain reproducible and simple.
    """
    parallel = max(1, int(getattr(config, "parallel_analyses", 1) or 1))
    per_slot_s = (max(1, int(config.max_minutes)) * 60 * parallel) / max(1, int(config.max_react_analyses))
    return int(
        max(
            DISCOVERY_TASK_MIN_TIMEOUT_SECONDS,
            min(DISCOVERY_TASK_MAX_MINUTES * 60, per_slot_s * 2),
        )
    )


AnalysisRunner = Callable[[str, dict[str, Any], Any], dict[str, Any]]


class DiscoveryRuntimeInterrupted(RuntimeError):
    """A retryable model transport ended an orchestration wave."""


class DiscoveryPreflightInterrupted(RuntimeError):
    """A preflight did not produce a valid applicability decision."""


class DiscoveryBudgetExhausted(RuntimeError):
    """A required preflight reached the run's execution boundary."""


class DiscoveryResumeGoalMismatch(RuntimeError):
    """A resume attempted to replace the checkpointed scientific goal silently."""
