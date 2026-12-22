"""Definition preflight and recovery for DiscoveryRunner."""

from __future__ import annotations

import copy
import json
import logging
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from core._discovery.checkpoints import (
    _checkpoint_discovery_state,
    _write_json,
)
from core._discovery.config import (
    DISCOVERY_CLOSURE_NOTE_MAX_CHARS,
    DISCOVERY_DEFINITION_RECOMPILE_MAX,
    DISCOVERY_EVIDENCE_NOTE_MAX_CHARS,
    DiscoveryBudgetExhausted,
    DiscoveryPreflightInterrupted,
    DiscoveryRuntimeInterrupted,
    _analysis_timeout_seconds,
)
from core._discovery.definitions import (
    _definition_fingerprint,
    _definition_preflight_issues,
    _downgrade_unresolved_component_adjustments,
    _freeze_definition,
    _reusable_input_table_id,
    _settle_component_scopes,
)
from core._discovery.outcomes import (
    _analysis_result_status,
    _apply_task_completion_contract,
    _compact_analysis_result,
    _extract_applicability_status,
    _extract_qa_impact,
)
from core._discovery.prompts import _source_artifact_manifest
from core._discovery.values import _clean_text, _list_of_dicts, _now_iso
from core.discovery_contracts import bind_definition_provenance
from core.discovery_result import (
    is_runtime_transport_failure,
    result_block_instruction,
)
from core.discovery_statistics import compile_validation_policy

logger = logging.getLogger(__name__)


class DefinitionPreflightMixin:
    """Check candidate definitions and recompile infeasible measurement protocols."""

    def _preflight_candidate_definitions(
        self,
        state: dict[str, Any],
        definitions: list[dict[str, Any]],
        round_index: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Run a narrow group-blind applicability gate only for novel rules.

        Only a completed, explicit applicability failure may enter protocol
        recompilation. Runtime loss and incomplete output are orchestration
        failures, not evidence about whether the construct is feasible.
        """

        definitions = compile_validation_policy(definitions, self.config.validation_mode)
        accepted_by_index: dict[int, dict[str, Any]] = {}
        failed_by_index: dict[int, dict[str, Any]] = {}
        ledger = state.setdefault("definition_preflights", [])
        candidates: list[dict[str, Any]] = []
        for definition_index, definition in enumerate(definitions):
            if definition.get("canonical_protocol_artifact_id") or not bool(
                definition.get("applicability_required")
            ):
                accepted_by_index[definition_index] = definition
                continue
            candidate_hash = _definition_fingerprint(definition)
            prior = next(
                (
                    item
                    for item in reversed(ledger)
                    if _clean_text(item.get("candidate_hash")) == candidate_hash
                    and _clean_text(item.get("status")).lower() == "passed"
                ),
                None,
            )
            if prior is not None:
                definition["applicability_preflight"] = dict(prior)
                accepted_by_index[definition_index] = definition
                continue
            archived_attempts = sum(
                1
                for item in _list_of_dicts(state.get("runtime_interruptions"))
                if _clean_text(item.get("stage")).startswith("definition_preflight")
                and isinstance(item.get("migrated_legacy_record"), dict)
                and _clean_text(item["migrated_legacy_record"].get("candidate_hash")) == candidate_hash
            )
            attempt = (
                1
                + archived_attempts
                + sum(1 for item in ledger if _clean_text(item.get("candidate_hash")) == candidate_hash)
            )
            candidates.append(
                {
                    "definition_index": definition_index,
                    "definition": definition,
                    "candidate_hash": candidate_hash,
                    "attempt": attempt,
                }
            )

        def budget_boundary() -> str:
            return (
                "The run wall-clock budget ended during a required label-blind applicability preflight."
                if self._deadline is not None and time.monotonic() >= self._deadline
                else "The analysis-call budget ended during a required label-blind applicability preflight."
            )

        def commit_record(record: dict[str, Any]) -> None:
            """Durably expose each completed preflight before its peers finish."""

            with self._ledger_lock:
                ledger.append(record)
                if _clean_text(record.get("status")).lower() in {
                    "budget_exhausted",
                    "runtime_interrupted",
                    "incomplete",
                }:
                    state["definitions_need_retry"] = True
                if _clean_text(record.get("status")).lower() == "passed" and not _clean_text(
                    record.get("input_table_artifact_id")
                ):
                    state["definition_compile_warnings"] = [
                        *_list_of_dicts(state.get("definition_compile_warnings")),
                        {
                            "type": "preflight_input_table_missing",
                            "term": _clean_text(record.get("term")),
                            "candidate_hash": _clean_text(record.get("candidate_hash")),
                            "recorded_at": _now_iso(),
                        },
                    ][-50:]
                state["updated_at"] = _now_iso()
                if state.get("run_dir"):
                    _write_json(
                        Path(state["run_dir"]) / "definition_preflights.json",
                        ledger,
                    )
                _checkpoint_discovery_state(state)

        def budget_record(candidate: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            definition = candidate["definition"]
            boundary = budget_boundary()
            record = {
                "candidate_hash": candidate["candidate_hash"],
                "term": _clean_text(definition.get("term")),
                "recompile_of": _clean_text(definition.get("recompile_of")),
                "hypothesis_ids": list(definition.get("hypothesis_ids") or []),
                "status": "budget_exhausted",
                "result": {
                    "status": "blocked",
                    "summary": boundary,
                    "artifact_ids": [],
                    "published_result_ids": [],
                },
                "analysis_slots_used": 0,
                "runtime_interruptions": 0,
                "round": round_index,
                "recorded_at": _now_iso(),
            }
            commit_record(record)
            return "budget_exhausted", record

        def execute_candidate(candidate: dict[str, Any], *, parallel: bool) -> tuple[str, dict[str, Any]]:
            definition = candidate["definition"]
            candidate_hash = candidate["candidate_hash"]
            slot_claimed = self._claim_analysis_slot(
                "definition_preflight",
                hypothesis_ids=definition.get("hypothesis_ids") or [],
            )
            if not slot_claimed:
                return budget_record(candidate)
            task_id = f"definition-preflight-{candidate_hash}"
            frozen_hash = (
                _clean_text(_freeze_definition(copy.deepcopy(definition)).get("definition_hash"))
                or candidate_hash
            )
            source_manifest = _source_artifact_manifest(
                self.analysis_data, definition.get("source_artifacts") or []
            )
            prompt = (
                "Discovery operational-definition applicability preflight. Evaluate only whether the candidate "
                "rule can be applied deterministically to the available dataset. Apply it from the raw inputs and "
                "the cited primitives: when a cited primitive exists only as a summary, recompute its row-level "
                "values from the raw data with the cited rule or saved method exactly; report a measurement as "
                "unavailable only when the raw inputs themselves lack the information. A declared design fact that "
                "cannot be confirmed independently is never a reason for failure; list it as an assumption. A "
                "requirement that no available data could ever decide is a limitation of the rule: report it and "
                "pass applicability when the measurable requirements are met. Read the source artifacts listed "
                "below and the raw inputs; do not open other result folders, README files, or written summaries. "
                "Do not load genotype, condition, "
                "treatment, outcome summaries, effect sizes, or p-values. Check schema, units, geometry, required "
                "inputs, denominator coverage, and nondegeneracy across all otherwise eligible experimental units. "
                "Do not tune thresholds or compare alternative rules. Publish one compact coverage/eligibility "
                "artifact. Also register the definition-bound per-unit input table the rule produces: one row per "
                "experimental unit and per phase or condition the rule distinguishes, carrying identifiers, the "
                "rule's measured values, and validity fields, with no group labels and no contrasts. Register it "
                "under an artifact_type ending in _feature_table with an explicit columns list and "
                "parameters.definition_hash equal to the definition hash below, so dependent analyses reuse it "
                "instead of recomputing it. "
                + result_block_instruction()
                + " Report analysis_status complete, evidence_disposition technical_only, qa_impact pass, and "
                "applicability_status passed only when the eligible fraction meets the declared minimum, "
                "otherwise failed.\n\n"
                f"Candidate term: {_clean_text(definition.get('term'))}\n"
                f"Definition hash: {frozen_hash}\n"
                f"Candidate rule: {_clean_text(definition.get('definition'))}\n"
                f"Minimum eligible fraction: {float(definition.get('minimum_eligible_fraction') or 0.8):.6g}\n"
                f"Source artifacts: {json.dumps(definition.get('source_artifacts') or [], default=str)}\n"
                f"Source artifact manifest (paths, types, columns): {json.dumps(source_manifest, default=str)}"
            )
            outcome = self._execute_analysis(
                prompt,
                task_id=task_id,
                timeout_s=_analysis_timeout_seconds(self.config),
                parallel=parallel,
                attempt=candidate["attempt"],
            )
            outcome = _apply_task_completion_contract(
                {
                    "id": task_id,
                    "task_type": "qa",
                    "decision_role": "prerequisite",
                },
                dict(outcome),
            )
            result_status = _analysis_result_status(outcome)
            runtime_interrupted = is_runtime_transport_failure(outcome)
            passed = (
                result_status == "complete"
                and _extract_applicability_status(outcome) == "passed"
                and _extract_qa_impact(outcome) not in {"science_critical", "tool_failure"}
            )
            validated_failure = (
                result_status == "complete"
                and _extract_applicability_status(outcome) == "failed"
                and _extract_qa_impact(outcome) != "tool_failure"
            )
            record_status = (
                "runtime_interrupted"
                if runtime_interrupted
                else "passed"
                if passed
                else "failed"
                if validated_failure
                else "incomplete"
            )
            record = {
                "candidate_hash": candidate_hash,
                "term": _clean_text(definition.get("term")),
                "recompile_of": _clean_text(definition.get("recompile_of")),
                "hypothesis_ids": list(definition.get("hypothesis_ids") or []),
                "status": record_status,
                "result": _compact_analysis_result(outcome),
                "analysis_slots_used": (
                    1
                    if slot_claimed
                    and (
                        not runtime_interrupted
                        or bool(
                            outcome.get("durable_work")
                            or outcome.get("artifact_ids")
                            or outcome.get("published_result_ids")
                        )
                    )
                    else 0
                ),
                "runtime_interruptions": 1 if runtime_interrupted else 0,
                "round": round_index,
                "recorded_at": _now_iso(),
            }
            record["input_table_artifact_id"] = (
                _reusable_input_table_id(
                    self.analysis_data,
                    list(outcome.get("artifact_ids") or []),
                    frozen_hash,
                )
                if passed
                else ""
            )
            if (
                passed
                and not record["input_table_artifact_id"]
                and self._claim_analysis_slot(
                    "definition_preflight",
                    hypothesis_ids=definition.get("hypothesis_ids") or [],
                )
            ):
                repair = _apply_task_completion_contract(
                    {"id": task_id, "task_type": "qa", "decision_role": "prerequisite"},
                    dict(
                        self._execute_analysis(
                            prompt
                            + "\n\nThe previous attempt reported applicability passed but registered no "
                            "reusable _feature_table carrying parameters.definition_hash equal to the "
                            "definition hash above with an explicit columns list. Register that table now "
                            "from the values already computed; do not recompute eligibility or change the "
                            "applicability decision.",
                            task_id=task_id,
                            timeout_s=_analysis_timeout_seconds(self.config),
                            parallel=parallel,
                            attempt=candidate["attempt"] + 1,
                        )
                    ),
                )
                record["input_table_retry"] = True
                if is_runtime_transport_failure(repair) and not (
                    repair.get("durable_work")
                    or repair.get("artifact_ids")
                    or repair.get("published_result_ids")
                ):
                    self._refund_analysis_slot(
                        "definition_preflight",
                        hypothesis_ids=definition.get("hypothesis_ids") or [],
                    )
                else:
                    record["analysis_slots_used"] = int(record["analysis_slots_used"]) + 1
                    merged_ids = list(
                        dict.fromkeys(
                            [
                                *[str(v) for v in outcome.get("artifact_ids") or [] if str(v)],
                                *[str(v) for v in repair.get("artifact_ids") or [] if str(v)],
                            ]
                        )
                    )
                    record["result"]["artifact_ids"] = merged_ids
                    record["input_table_artifact_id"] = _reusable_input_table_id(
                        self.analysis_data, merged_ids, frozen_hash
                    )
            if passed:
                definition["applicability_preflight"] = record
            if runtime_interrupted:
                if not bool(outcome.get("durable_work")):
                    self._refund_analysis_slot(
                        "definition_preflight",
                        hypothesis_ids=definition.get("hypothesis_ids") or [],
                    )
            commit_record(record)
            if passed:
                return "passed", record
            if validated_failure:
                return "failed", record
            if runtime_interrupted:
                return "runtime_interrupted", record
            return "incomplete", record

        fatal_results: list[tuple[int, str, dict[str, Any]]] = []
        raised_errors: list[tuple[int, BaseException]] = []

        def collect_result(candidate: dict[str, Any], result: tuple[str, dict[str, Any]]) -> None:
            result_kind, record = result
            definition_index = int(candidate["definition_index"])
            definition = candidate["definition"]
            if result_kind == "passed":
                accepted_by_index[definition_index] = definition
            elif result_kind == "failed":
                failed_by_index[definition_index] = {
                    "definition": definition,
                    "record": record,
                }
            elif result_kind == "incomplete":
                # A preflight that ended without an applicability decision (for
                # example at its task deadline) leaves only its own definition
                # undecided: it is neither frozen nor closed, its hypotheses stay
                # open, and the other definitions and the run continue.
                undecided = {
                    "term": _clean_text(definition.get("term")),
                    "hypothesis_ids": list(definition.get("hypothesis_ids") or []),
                    "round": round_index,
                    "reason": _clean_text((record.get("result") or {}).get("summary"))[
                        :DISCOVERY_EVIDENCE_NOTE_MAX_CHARS
                    ]
                    or "The applicability preflight ended without a decision.",
                    "recorded_at": _now_iso(),
                }
                with self._ledger_lock:
                    state["definition_preflights_undecided"] = [
                        *_list_of_dicts(state.get("definition_preflights_undecided")),
                        undecided,
                    ][-50:]
            else:
                fatal_results.append((definition_index, result_kind, record))

        # Do not enqueue work that cannot possibly claim a downstream slot.
        # This preserves the old budget-boundary behavior while allowing every
        # admitted applicability check to fan out through the established
        # parallel-safe subprocess runner.
        with self._budget_lock:
            available_slots = max(0, self._max_react_analyses - self._analyses_used)
        scheduled = candidates[:available_slots]
        first_unscheduled = candidates[available_slots] if available_slots < len(candidates) else None
        workers = self._effective_parallel_workers(len(scheduled)) if scheduled else 1

        if workers <= 1:
            for candidate in scheduled:
                try:
                    result = execute_candidate(candidate, parallel=False)
                except BaseException as exc:
                    raised_errors.append((candidate["definition_index"], exc))
                    break
                collect_result(candidate, result)
                if result[0] in {
                    "budget_exhausted",
                    "runtime_interrupted",
                }:
                    break
        else:
            # Submit only one active wave at a time. A fatal result stops new
            # admissions, while peers already in flight may finish and commit
            # their durable work for the next resume attempt.
            next_candidate = 0
            with ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="discovery-definition-preflight",
            ) as pool:
                pending: dict[Any, dict[str, Any]] = {}
                while next_candidate < len(scheduled) and len(pending) < workers:
                    candidate = scheduled[next_candidate]
                    next_candidate += 1
                    pending[pool.submit(execute_candidate, candidate, parallel=True)] = candidate
                stop_admitting = False
                while pending:
                    done, _ = wait(set(pending), return_when=FIRST_COMPLETED)
                    completed = sorted(
                        ((pending.pop(future), future) for future in done),
                        key=lambda item: int(item[0]["definition_index"]),
                    )
                    for candidate, future in completed:
                        try:
                            result = future.result()
                        except BaseException as exc:
                            raised_errors.append((candidate["definition_index"], exc))
                            stop_admitting = True
                            continue
                        collect_result(candidate, result)
                        if result[0] in {
                            "budget_exhausted",
                            "runtime_interrupted",
                        }:
                            stop_admitting = True
                    while not stop_admitting and next_candidate < len(scheduled) and len(pending) < workers:
                        candidate = scheduled[next_candidate]
                        next_candidate += 1
                        pending[pool.submit(execute_candidate, candidate, parallel=True)] = candidate

        if not fatal_results and not raised_errors and first_unscheduled is not None:
            collect_result(first_unscheduled, budget_record(first_unscheduled))

        if raised_errors or fatal_results:
            ordered_failures: list[tuple[int, str, Any]] = [
                (index, "exception", exc) for index, exc in raised_errors
            ] + [(index, result_kind, record) for index, result_kind, record in fatal_results]
            _index, failure_kind, payload = min(ordered_failures, key=lambda item: item[0])
            if failure_kind == "exception":
                raise payload
            if failure_kind == "budget_exhausted":
                raise DiscoveryBudgetExhausted(
                    _clean_text((payload.get("result") or {}).get("summary")) or budget_boundary()
                )
            if failure_kind == "runtime_interrupted":
                raise DiscoveryRuntimeInterrupted(
                    "Codex app-server transport interrupted an operational-definition preflight."
                )
            raise DiscoveryPreflightInterrupted(
                "Operational-definition preflight ended without a completed, explicit "
                "applicability decision; no protocol rewrite or hypothesis closure was allowed."
            )
        if state.get("run_dir"):
            _write_json(Path(state["run_dir"]) / "definition_preflights.json", ledger)
        accepted = [
            accepted_by_index[index] for index in range(len(definitions)) if index in accepted_by_index
        ]
        failed = [failed_by_index[index] for index in range(len(definitions)) if index in failed_by_index]
        return accepted, failed

    def _recompile_definitions(
        self,
        state: dict[str, Any],
        failures: list[dict[str, Any]],
        round_index: int,
        base_request: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Offer one label-blind rewrite of a rule that failed applicability."""

        ledger = state.setdefault("definition_recompiles", [])
        accepted: list[dict[str, Any]] = []
        triage: list[dict[str, Any]] = []
        requests: list[dict[str, Any]] = []
        exhausted: list[dict[str, Any]] = []
        budget_left = self._analyses_used < self._max_react_analyses

        def lineage_of(definition: dict[str, Any]) -> str:
            return _clean_text(definition.get("recompile_of")) or _clean_text(definition.get("term"))

        for entry in failures:
            definition = entry.get("definition") or {}
            record = entry.get("record") or {}
            if _clean_text(record.get("status")).lower() != "failed":
                logger.warning(
                    "Ignoring non-scientific definition preflight outcome during recompile: %s",
                    record.get("status"),
                )
                continue
            lineage = lineage_of(definition)
            prior = sum(
                1 for item in ledger if _clean_text(item.get("lineage")).casefold() == lineage.casefold()
            )
            if not lineage or prior >= DISCOVERY_DEFINITION_RECOMPILE_MAX or not budget_left:
                exhausted.append(entry)
                continue
            result = record.get("result") or {}
            requests.append(
                {
                    "term": _clean_text(definition.get("term")),
                    "definition": _clean_text(
                        definition.get("compiler_definition") or definition.get("definition")
                    ),
                    "rationale": _clean_text(definition.get("rationale")),
                    "hypothesis_ids": [
                        _clean_text(value)
                        for value in definition.get("hypothesis_ids") or []
                        if _clean_text(value)
                    ],
                    "minimum_eligible_fraction": definition.get("minimum_eligible_fraction"),
                    "source_artifact_ids": list(definition.get("source_artifact_ids") or []),
                    "preflight_summary": _clean_text(result.get("summary"))[:1500],
                    "preflight_artifact_ids": [
                        str(value) for value in result.get("artifact_ids") or [] if str(value)
                    ],
                    "lineage": lineage,
                    "revision": prior + 2,
                }
            )
        if requests:
            payload = {
                **base_request,
                "definitions_requiring_recompile": requests,
                "instruction": (
                    "Each listed rule failed a label-blind applicability preflight: its eligibility or "
                    "geometry construction leaves too few experimental units for the estimand. Return one "
                    "replacement protocol per listed term under a new term name that appends the revision "
                    "number, keeping the same measured construct and hypothesis_ids and setting recompile_of "
                    "to that exact listed term. Every listed term must have exactly one separately linked "
                    "replacement; never infer, copy, or share lineage links between requests. Repair only the "
                    "feasibility defect named in preflight_summary, for "
                    "example a counterfactual geometry or coverage rule the data can satisfy. Group labels, "
                    "condition labels, and biological outcomes were never inspected and must not inform the "
                    "revision. Do not restate other frozen terms."
                ),
            }
            revised_payload = self._invoke_role("operational_definitions", payload)
            request_by_term = {_clean_text(item["term"]).casefold(): item for item in requests}
            existing_terms = {
                _clean_text(item.get("term")).casefold()
                for item in state.get("definitions") or []
                if isinstance(item, dict)
            }
            kept: list[dict[str, Any]] = []
            assigned_request_terms: set[str] = set()
            for item in _list_of_dicts(revised_payload.get("definitions")):
                term = _clean_text(item.get("term"))
                key = term.casefold()
                if not term or key in existing_terms or key in request_by_term:
                    continue
                origin_key = _clean_text(item.get("recompile_of")).casefold()
                origin = request_by_term.get(origin_key)
                lineage_issue = ""
                if not origin_key:
                    lineage_issue = "missing_recompile_of"
                elif origin is None:
                    lineage_issue = "unknown_recompile_of"
                elif origin_key in assigned_request_terms:
                    lineage_issue = "duplicate_recompile_of"
                if lineage_issue:
                    state["definition_compile_warnings"] = [
                        *_list_of_dicts(state.get("definition_compile_warnings")),
                        {
                            "type": "invalid_definition_recompile_lineage",
                            "term": term,
                            "recompile_of": _clean_text(item.get("recompile_of")),
                            "issue": lineage_issue,
                            "round": round_index,
                            "recorded_at": _now_iso(),
                        },
                    ][-50:]
                    continue
                if _definition_preflight_issues(item):
                    continue
                assigned_request_terms.add(origin_key)
                item["recompile_of"] = origin["lineage"]
                item["revision"] = origin["revision"]
                item["hypothesis_ids"] = list(origin["hypothesis_ids"])
                kept.append(item)
                ledger.append(
                    {
                        "lineage": origin["lineage"],
                        "replacement_term": term,
                        "round": round_index,
                        "reason": origin["preflight_summary"][:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS],
                        "recorded_at": _now_iso(),
                    }
                )
            if kept:
                recompile_warnings: list[dict[str, Any]] = []
                for item in kept:
                    recompile_warnings.extend(_downgrade_unresolved_component_adjustments(item))
                    recompile_warnings.extend(_settle_component_scopes(item))
                if recompile_warnings:
                    state["definition_compile_warnings"] = [
                        *_list_of_dicts(state.get("definition_compile_warnings")),
                        *recompile_warnings,
                    ][-50:]
                kept, provenance_warnings = bind_definition_provenance(
                    kept,
                    analysis_data=self.analysis_data,
                    hypotheses=state.get("hypotheses") or [],
                    observations=state.get("observations") or [],
                )
                if provenance_warnings:
                    state["definition_compile_warnings"] = [
                        *_list_of_dicts(state.get("definition_compile_warnings")),
                        *provenance_warnings,
                    ][-50:]
                accepted, _refailed = self._preflight_candidate_definitions(state, kept, round_index)
            covered = {_clean_text(item.get("recompile_of")).casefold() for item in accepted}
            for request in requests:
                if request["lineage"].casefold() not in covered:
                    exhausted.append(
                        {
                            "definition": {
                                "term": request["term"],
                                "hypothesis_ids": request["hypothesis_ids"],
                            },
                            "record": {
                                "result": {
                                    "summary": (
                                        "A label-blind revision was attempted after the preflight failure "
                                        "but no feasible replacement protocol passed: "
                                        + request["preflight_summary"]
                                    )
                                }
                            },
                        }
                    )
        for entry in exhausted:
            definition = entry.get("definition") or {}
            record = entry.get("record") or {}
            reason = _clean_text((record.get("result") or {}).get("summary"))[
                :DISCOVERY_CLOSURE_NOTE_MAX_CHARS
            ] or (
                "The operational rule failed label-blind applicability preflight and no "
                "feasible revision was found."
            )
            triage.extend(
                {
                    "hypothesis_id": _clean_text(hypothesis_id),
                    "reason": reason,
                    "blocker_type": "construct",
                    "round": round_index,
                }
                for hypothesis_id in definition.get("hypothesis_ids") or []
                if _clean_text(hypothesis_id)
            )
        if state.get("run_dir"):
            _write_json(Path(state["run_dir"]) / "definition_recompiles.json", ledger)
        return accepted, triage
