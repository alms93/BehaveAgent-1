"""Initialize a new Discovery run or fork a completed landscape survey."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable

from core._discovery.checkpoints import (
    _append_jsonl,
    _checkpoint_discovery_state,
    _dataset_fingerprint,
    _established_findings,
    _hypothesis_outcomes,
    _memory_eligible_established_findings,
    _record_established_findings,
    _record_hypothesis_outcomes,
    _registry_lookup,
    _write_json,
    discovery_run_dir,
    load_discovery_run_state,
)
from core._discovery.config import (
    DISCOVERY_CARRIED_DIRECTIONS_CAP,
    DISCOVERY_ESTABLISHED_FINDINGS_CAP,
    DISCOVERY_REGISTRY_DEFINITIONS_CAP,
    DISCOVERY_STATUS_COMPLETE,
    DISCOVERY_STATUS_PARTIAL,
    DISCOVERY_STATUS_RUNNING,
    DISCOVERY_TASK_MAX_MINUTES,
    DiscoveryConfig,
    _analysis_timeout_seconds,
)
from core._discovery.definitions import _freeze_definition_batch
from core._discovery.landscape import _apply_coverage_updates
from core._discovery.models import _normalize_model_board
from core._discovery.payloads import _normalize_next_directions
from core._discovery.values import (
    _clean_text,
    _list_of_dicts,
    _merge_by_key,
    _now_iso,
    _run_id,
)
from core.artifact_paths import memory_dir
from core.state_utils import clear_pending_action

logger = logging.getLogger(__name__)


def start_discovery_run(
    analysis_data: dict,
    config: DiscoveryConfig | dict[str, Any] | None,
    *,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Initialize durable discovery state for one run."""
    normalized = (
        config if isinstance(config, DiscoveryConfig) else DiscoveryConfig.from_dict(config)
    ).normalized()
    rid = run_id or _run_id()
    run_dir = discovery_run_dir(analysis_data, rid)
    run_dir.mkdir(parents=True, exist_ok=True)
    prior_state = analysis_data.get("discovery")
    carried_directions: list[dict[str, Any]] = []
    if (
        normalized.dataset_memory
        and isinstance(prior_state, dict)
        and prior_state.get("status") in (DISCOVERY_STATUS_COMPLETE, DISCOVERY_STATUS_PARTIAL)
    ):
        carried_directions = _normalize_next_directions(prior_state.get("next_directions") or [])[
            :DISCOVERY_CARRIED_DIRECTIONS_CAP
        ]
    # Cross-run memory is explicit. Historical findings remain stored in the
    # experiment for provenance, but a fresh independent run must not receive
    # them (or prior directions) in its reasoning payload. Completed runs are
    # still registered so a later opt-in continuation remains possible.
    carried_definitions: list[dict[str, Any]] = []
    carried_established_findings: list[dict[str, Any]] = (
        _memory_eligible_established_findings(_established_findings(analysis_data))[
            -DISCOVERY_ESTABLISHED_FINDINGS_CAP:
        ]
        if normalized.dataset_memory
        else []
    )
    carried_hypothesis_outcomes: list[dict[str, Any]] = (
        _hypothesis_outcomes(analysis_data)[-DISCOVERY_ESTABLISHED_FINDINGS_CAP:]
        if normalized.dataset_memory
        else []
    )
    carried_model_board: list[dict[str, Any]] = []
    dataset_fingerprint = _dataset_fingerprint(analysis_data)
    if dataset_fingerprint and normalized.dataset_memory:
        prior_entry = _registry_lookup(dataset_fingerprint)
        if isinstance(prior_entry, dict) and _clean_text(prior_entry.get("run_id")) != rid:
            carried_definitions = _list_of_dicts(prior_entry.get("definitions"))[
                :DISCOVERY_REGISTRY_DEFINITIONS_CAP
            ]
            carried_model_board = _normalize_model_board(_list_of_dicts(prior_entry.get("model_board")))
            prior_findings = _memory_eligible_established_findings(
                _list_of_dicts(prior_entry.get("established_findings"))
            )
            if prior_findings:
                carried_established_findings = _merge_by_key(
                    carried_established_findings, prior_findings, "claim"
                )[-DISCOVERY_ESTABLISHED_FINDINGS_CAP:]
                _record_established_findings(
                    analysis_data,
                    prior_findings,
                    run_id=_clean_text(prior_entry.get("run_id")) or "prior-run",
                )
            prior_outcomes = _list_of_dicts(prior_entry.get("hypothesis_outcomes"))
            if prior_outcomes:
                carried_hypothesis_outcomes = _merge_by_key(
                    carried_hypothesis_outcomes, prior_outcomes, "claim"
                )[-DISCOVERY_ESTABLISHED_FINDINGS_CAP:]
                _record_hypothesis_outcomes(analysis_data, prior_outcomes)
    carried_definitions, carried_definition_warnings = _freeze_definition_batch([], carried_definitions)
    analysis_timeout_s = _analysis_timeout_seconds(normalized)
    try:
        from core.derived_artifact_registry import derived_artifact_validation_issues

        artifact_issues = derived_artifact_validation_issues(analysis_data)
    except Exception:
        logger.warning("Could not complete deterministic artifact-integrity preflight.", exc_info=True)
        artifact_issues = []
    artifact_integrity = {
        "checked_at": _now_iso(),
        "issue_count": len(artifact_issues),
        "issues": artifact_issues[:100],
        "truncated": len(artifact_issues) > 100,
    }
    started_at = _now_iso()
    state = {
        "lifecycle_version": 3,
        "active": True,
        "run_id": rid,
        "status": DISCOVERY_STATUS_RUNNING,
        "started_at": started_at,
        "updated_at": started_at,
        "runtime_elapsed_s": 0.0,
        "runtime_segment_started_at": started_at,
        "config": normalized.to_dict(),
        "run_dir": str(run_dir),
        "rounds": [],
        "research_themes": [],
        "hypotheses": [],
        "hypothesis_generation_rounds": [],
        "branch_requests": [],
        "operational_definitions_initialized": False,
        "definitions_need_retry": False,
        "analysis_tasks": [],
        "runtime_interruptions": [],
        "active_task_id": "",
        "active_task_ids": [],
        "in_progress_round": {},
        "consecutive_no_progress_rounds": 0,
        "consecutive_no_schedulable_rounds": 0,
        "analysis_budget_usage": {
            "total": 0,
            "maximum": (normalized.max_landscape_analyses + normalized.max_react_analyses),
            "remaining": (normalized.max_landscape_analyses + normalized.max_react_analyses),
            "landscape": {
                "used": 0,
                "maximum": normalized.max_landscape_analyses,
                "remaining": normalized.max_landscape_analyses,
            },
            "downstream": {
                "used": 0,
                "maximum": normalized.max_react_analyses,
                "remaining": normalized.max_react_analyses,
            },
            "protected_decisive_reserve": 0,
            "by_category": {},
        },
        "execution_policy": {
            "analysis_timeout_s": analysis_timeout_s,
            "max_task_minutes": min(
                DISCOVERY_TASK_MAX_MINUTES,
                max(1, int(analysis_timeout_s // 60)),
            ),
            "one_question_per_task": True,
            "max_hypotheses_per_task": 2,
            "checkpoint_after_each_task": True,
        },
        "definitions": carried_definitions,
        "definition_preflights": [],
        "scope_map": {},
        "coverage_ledger": {},
        "landscape_findings": {},
        "observations": [],
        "provisional_landscape_notes": [],
        "theory_literature": [],
        "theory_literature_complete": False,
        "direction_graph": {"nodes": [], "edges": []},
        "next_directions": [],
        "carried_directions": carried_directions,
        "carried_definitions": carried_definitions,
        "carried_established_findings": carried_established_findings,
        "carried_hypothesis_outcomes": carried_hypothesis_outcomes,
        "design_triage": [],
        "definition_compile_warnings": carried_definition_warnings,
        "planning_rejections": [],
        "deflationary_checks": [],
        "review_policy": [],
        "model_board": carried_model_board,
        "reasoning_version": 1,
        "prediction_registry": [],
        "prediction_assessments": [],
        "scientific_reviews": [],
        "reasoning_metrics": {"roles": {}},
        "model_board_updated_round": 0,
        "artifact_integrity": artifact_integrity,
        "dataset_fingerprint": dataset_fingerprint,
        "hypothesis_evidence_figures": [],
        "final_report_path": "",
        "blocked_reason": "",
    }
    analysis_data["discovery"] = state
    from core.discovery_resources import initialize_discovery_resources

    initialize_discovery_resources(analysis_data)
    clear_pending_action(analysis_data, "discovery_operational_definition_review")
    _write_json(run_dir / "config.json", normalized.to_dict())
    (run_dir / "rounds.jsonl").touch(exist_ok=True)
    _write_json(run_dir / "scope_map.json", {})
    _write_json(run_dir / "coverage_ledger.json", {})
    _write_json(run_dir / "observations.json", [])
    _write_json(run_dir / "provisional_landscape_notes.json", [])
    _write_json(run_dir / "theory_literature.json", [])
    _write_json(run_dir / "research_themes.json", [])
    _write_json(run_dir / "hypotheses.json", [])
    _write_json(run_dir / "hypothesis_generation_rounds.json", [])
    _write_json(run_dir / "branch_requests.json", [])
    _write_json(run_dir / "evidence_ledger.json", [])
    _write_json(run_dir / "hypothesis_outcomes.json", [])
    _write_json(run_dir / "model_board.json", carried_model_board)
    _write_json(run_dir / "analysis_tasks.json", [])
    (run_dir / "analysis_task_events.jsonl").touch(exist_ok=True)
    _write_json(run_dir / "direction_graph.json", state["direction_graph"])
    _write_json(run_dir / "artifact_integrity.json", artifact_integrity)
    _checkpoint_discovery_state(state)
    return state


def _load_json_object(path: Any) -> dict[str, Any]:
    text = _clean_text(path)
    if not text:
        return {}
    try:
        payload = json.loads(Path(text).read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def start_discovery_from_landscape(
    analysis_data: dict,
    config: DiscoveryConfig | dict[str, Any] | None,
    *,
    source_run_dir: str | Path,
    excluded_definition_ids: Iterable[str] = (),
    run_id: str | None = None,
) -> dict[str, Any]:
    """Start an isolated downstream run from one completed landscape.

    This is deliberately separate from ordinary resume: only the validated
    landscape observations and their exact durable evidence cross the boundary.
    Hypotheses, definitions, tasks, verdicts, literature, and elapsed wall time
    all start fresh. Source landscape slots remain accounted in the independent
    landscape budget and do not reduce downstream closure capacity.
    """

    from core import state_store

    source_dir = Path(source_run_dir).expanduser().resolve()
    source = load_discovery_run_state(source_dir)
    landscape = source.get("landscape_findings")
    if not isinstance(landscape, dict) or _clean_text(landscape.get("status")).lower() != "complete":
        raise ValueError("Only a completed Discovery landscape can be reused.")
    breadth_gate = landscape.get("breadth_gate") or {}
    if not isinstance(breadth_gate, dict) or not breadth_gate.get("passed"):
        raise ValueError("The source landscape did not pass its breadth gate.")

    observations = [
        copy.deepcopy(item)
        for item in _list_of_dicts(source.get("observations"))
        if _clean_text(item.get("evidence_status")).lower() == "complete"
        and _clean_text(item.get("source_analysis_id"))
        and (item.get("artifact_ids") or item.get("published_result_ids"))
    ]
    expected_observation_ids = {
        _clean_text(value).casefold()
        for value in landscape.get("observation_ids") or []
        if _clean_text(value)
    }
    actual_observation_ids = {
        _clean_text(item.get("id")).casefold() for item in observations if _clean_text(item.get("id"))
    }
    if not observations or actual_observation_ids != expected_observation_ids:
        raise ValueError("The source landscape's complete evidence-bound observations are incomplete.")

    plan_path = source_dir / "landscape_plan.json"
    try:
        landscape_plan = _list_of_dicts(json.loads(plan_path.read_text(encoding="utf-8")))
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot load the source landscape plan: {exc}") from exc
    if not landscape_plan or any(
        _clean_text(item.get("status")).lower() != "complete" for item in landscape_plan
    ):
        raise ValueError("The source landscape plan is not fully complete.")
    landscape_slots = sum(max(0, int(item.get("analysis_slots_used") or 0)) for item in landscape_plan)
    if landscape_slots <= 0:
        raise ValueError("The source landscape has no accountable analysis slots.")

    required_result_ids = {
        _clean_text(value)
        for observation in observations
        for value in observation.get("published_result_ids") or []
        if _clean_text(value)
    }
    required_artifact_ids = {
        _clean_text(value) for value in landscape.get("artifact_ids") or [] if _clean_text(value)
    }
    recovered_results: dict[str, dict[str, Any]] = {}
    recovered_artifacts: dict[str, dict[str, Any]] = {}
    for checkpoint_path in sorted((source_dir / "worker_checkpoints").glob("landscape_*/attempt-*.json")):
        try:
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            continue
        exports = checkpoint.get("exports") if isinstance(checkpoint, dict) else {}
        exports = exports if isinstance(exports, dict) else {}
        for record in _list_of_dicts(exports.get("published_results")):
            record_id = _clean_text(record.get("id"))
            if record_id in required_result_ids:
                recovered_results[record_id] = copy.deepcopy(record)
        for record in _list_of_dicts(exports.get("derived_artifacts")):
            record_id = _clean_text(record.get("id"))
            if record_id in required_artifact_ids:
                recovered_artifacts[record_id] = copy.deepcopy(record)
    missing_results = sorted(required_result_ids - set(recovered_results))
    missing_artifacts = sorted(required_artifact_ids - set(recovered_artifacts))
    if missing_results or missing_artifacts:
        details = []
        if missing_results:
            details.append("results=" + ", ".join(missing_results))
        if missing_artifacts:
            details.append("artifacts=" + ", ".join(missing_artifacts))
        raise ValueError("The source landscape evidence is incomplete: " + "; ".join(details))

    from core.derived_artifact_registry import materialize_imported_record

    target_registry_dir = memory_dir(analysis_data, "derived", "registry")
    source_experiment_root = source_dir.parents[2] if len(source_dir.parents) > 2 else source_dir
    artifact_file_warnings: list[dict[str, Any]] = []
    for artifact_id, record in list(recovered_artifacts.items()):
        source_record_path = _clean_text(record.get("record_path"))
        full_record = _load_json_object(source_record_path)
        imported_record = copy.deepcopy(
            full_record if _clean_text(full_record.get("id")) == _clean_text(record.get("id")) else record
        )
        imported_record = materialize_imported_record(
            analysis_data,
            imported_record,
            source_experiment_root=source_experiment_root,
            warnings=artifact_file_warnings,
        )
        safe_artifact_id = (
            re.sub(r"[^a-zA-Z0-9_.-]+", "_", artifact_id).strip("._-")
            or hashlib.sha256(artifact_id.encode("utf-8")).hexdigest()[:16]
        )
        target_record_path = target_registry_dir / f"{safe_artifact_id}.json"
        if source_record_path:
            imported_record["source_record_path"] = source_record_path
        imported_record["record_path"] = str(target_record_path)
        _write_json(target_record_path, imported_record)
        recovered_artifacts[artifact_id] = imported_record

    memory = state_store.memory(analysis_data)
    existing_artifacts = memory.get("derived_artifacts")
    if not isinstance(existing_artifacts, dict):
        existing_artifacts = {}
    memory["derived_artifacts"] = {
        **existing_artifacts,
        **recovered_artifacts,
    }
    existing_results = {
        _clean_text(item.get("id")): copy.deepcopy(item)
        for item in _list_of_dicts(memory.get("python_repl_results"))
        if _clean_text(item.get("id"))
    }
    existing_results.update(recovered_results)
    memory["python_repl_results"] = list(existing_results.values())

    state = start_discovery_run(analysis_data, config, run_id=run_id)
    state["scope_map"] = copy.deepcopy(source.get("scope_map") or {})
    state["landscape_findings"] = copy.deepcopy(landscape)
    state["observations"] = observations
    state["provisional_landscape_notes"] = []
    state["coverage_ledger"] = {}
    _apply_coverage_updates(
        state["coverage_ledger"],
        _list_of_dicts(landscape.get("coverage_updates")),
    )
    state["theory_literature"] = []
    state["theory_literature_complete"] = False
    state["excluded_definition_ids"] = sorted(
        {_clean_text(value) for value in excluded_definition_ids if _clean_text(value)}
    )
    source_digest = hashlib.sha256(
        json.dumps(
            {
                "landscape_findings": landscape,
                "observations": observations,
                "landscape_plan": landscape_plan,
            },
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()
    imported_at = _now_iso()
    provenance = {
        "source_run_id": _clean_text(source.get("run_id")),
        "source_run_dir": str(source_dir),
        "source_dataset_fingerprint": _clean_text(source.get("dataset_fingerprint")),
        "source_digest_sha256": source_digest,
        "analysis_slots_used": landscape_slots,
        "observation_ids": sorted(actual_observation_ids),
        "published_result_ids": sorted(required_result_ids),
        "artifact_ids": sorted(required_artifact_ids),
        "artifact_file_warnings": artifact_file_warnings[:50],
        "excluded_definition_ids": state["excluded_definition_ids"],
        "imported_at": imported_at,
    }
    state["landscape_import"] = provenance
    # The fork is a prepared checkpoint, not a live process. Keeping ``active``
    # false prevents the session loader's stale-process guard from cancelling
    # it before an explicit resume hands it to DiscoveryRunner.
    state["active"] = False
    state["updated_at"] = imported_at

    target_dir = Path(state["run_dir"])
    for filename in (
        "landscape_initial_plan.json",
        "landscape_expansion_plan.json",
        "landscape_coverage_matrix.json",
    ):
        source_path = source_dir / filename
        if not source_path.is_file():
            continue
        try:
            payload = json.loads(source_path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError) as exc:
            raise ValueError(f"Cannot load source {filename}: {exc}") from exc
        _write_json(target_dir / filename, payload)
    _write_json(target_dir / "landscape_plan.json", landscape_plan)
    _write_json(target_dir / "landscape_import.json", provenance)
    _write_json(
        target_dir / "imported_landscape_results.json",
        list(recovered_results.values()),
    )
    _write_json(target_dir / "scope_map.json", state["scope_map"])
    _write_json(target_dir / "coverage_ledger.json", state["coverage_ledger"])
    _write_json(target_dir / "observations.json", state["observations"])
    _append_jsonl(
        target_dir / "rounds.jsonl",
        {
            "round": 0,
            "kind": "imported_phenotype_landscape",
            "started_at": imported_at,
            "landscape_import": provenance,
            "scope_map": state["scope_map"],
            "landscape_findings": state["landscape_findings"],
        },
    )
    _checkpoint_discovery_state(state)
    return state
