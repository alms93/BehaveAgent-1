"""Prospective statistical policy for the Discovery orchestrator.

Measurement contracts remain immutable after compilation. This module chooses
which newly proposed validation components gate completion and describes how
exploratory results may be interpreted; it never chooses a test from outcomes.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

VALIDATION_MODES = ("exploratory", "strict")


def validation_mode(value: Any) -> str:
    mode = str(value or "exploratory").strip().lower()
    if mode not in VALIDATION_MODES:
        raise ValueError(f"Unknown Discovery validation mode: {mode!r}")
    return mode


def compile_validation_policy(definitions: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    """Set prospective closure requirements without altering reused protocols."""
    mode = validation_mode(mode)
    compiled = deepcopy(definitions)
    for definition in compiled:
        if definition.get("definition_hash") or definition.get("exact_protocol_reuse"):
            continue
        definition["validation_mode"] = mode
        for component in definition.get("required_decision_components") or []:
            kind = component.get("component_type", "primary")
            basis = component.get("closure_basis", "unspecified")
            rationale = str(component.get("closure_rationale") or "").strip()
            essential = kind in {"primary", "construct_validation"} or (
                basis in {"measurement_validity", "claim_scope"} and bool(rationale)
            )
            requested = bool(component.get("required_for_closure", True))
            component["required_for_closure"] = essential or (mode == "strict" and requested)
            if requested and not component["required_for_closure"]:
                component["closure_rationale"] = (
                    "Additional robustness is reported as a limitation or follow-up; "
                    "it does not prevent completion of the primary exploratory estimate."
                )
    return compiled


def statistical_policy(mode: str) -> dict[str, Any]:
    """A compact, shared contract for compiler, planner, director, and worker."""
    strict = validation_mode(mode) == "strict"
    return {
        "validation_mode": mode,
        "completion": (
            "Complete all prospectively required validation components before closure."
            if strict
            else "A valid primary estimate with uncertainty can close as an exploratory finding, "
            "including an inconclusive or fragile finding. Additional robustness does not gate "
            "closure unless it establishes measurement validity or an explicit part of the claim."
        ),
        "test_selection": (
            "Match the estimator, contrast count, dependence structure, and error control to the "
            "stated question. An average effect cannot establish an effect in every condition. "
            "Use a direct interaction test for differences between effects. Omnibus and "
            "multi-contrast questions are allowed when the scientific claim requires them."
        ),
        "uncertainty": (
            "Retain biological replication, pairing/clustering, appropriate uncertainty and "
            "multiplicity control. Do not tune thresholds or choose an estimator to obtain significance. "
            "Sensitivity compares estimates and uncertainty, not just significance labels."
        ),
        "computation": (
            "One primary question may use one reusable analysis function to compute its estimate, "
            "interval and inexpensive prespecified diagnostics. Resampling for the primary interval "
            "is part of that estimator. Save the method and inputs for subsequent tasks."
        ),
        "interpretation": (
            "Attenuation after adjustment alone proves neither mediation nor confounding. "
            "Report the adjusted association and assumptions; do not infer a causal pathway "
            "from a variable's label or from crossing a significance threshold."
        ),
        "evidence": (
            "Hypotheses selected from this landscape and tested on the same data are exploratory. "
            "Strict validation, a new run, and dataset-memory settings do not create independent "
            "replication. Stronger evidence requires independently documented validation data."
        ),
    }
