"""Persist, recover and index Discovery runs and established findings."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

from core._discovery.closure import _hypothesis_closure_status, _hypothesis_is_closed
from core._discovery.config import (
    DISCOVERY_ESTABLISHED_FINDINGS_CAP,
    DISCOVERY_MODEL_BOARD_LIVE_CAP,
    DISCOVERY_REGISTRY_DEFINITIONS_CAP,
)
from core._discovery.definitions import _definition_fingerprint
from core._discovery.outcomes import _analysis_result_status
from core._discovery.values import (
    _clean_text,
    _list_of_dicts,
    _merge_by_key,
    _now_iso,
)
from core.artifact_paths import memory_dir
from core.discovery_reasoning import scientific_progress_metrics
from core.discovery_result import is_runtime_transport_failure
from core.file_store import atomic_write_json

logger = logging.getLogger(__name__)


_DISCOVERY_REGISTRY_LOCK = threading.RLock()


def discovery_run_dir(analysis_data: dict, run_id: str) -> Path:
    return memory_dir(analysis_data, "discovery", run_id)


def _write_json(path: Path, payload: Any) -> None:
    """Keep the checkpoint format stable across resumes."""
    atomic_write_json(path, payload, sort_keys=True, newline=False, sync=False)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def _checkpoint_discovery_state(state: dict[str, Any]) -> None:
    """Persist the latest recoverable orchestration state.

    Long discovery analyses can be interrupted outside BehaveAgent's normal
    cancellation path.  Component ledgers are useful, but a current state file
    is the single durable record consumers use to distinguish a running,
    blocked, or complete run.  Checkpoint it at every phase boundary.
    """
    run_dir = state.get("run_dir")
    if run_dir:
        if state.get("reasoning_version"):
            state["scientific_progress_metrics"] = scientific_progress_metrics(state)
        persisted = state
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
            persisted = copy.deepcopy(state)
            persisted["landscape_findings"] = {}
            persisted["landscape_curation_pending"] = True
        _write_json(Path(str(run_dir)) / "state.json", persisted)


def load_discovery_run_state(run_dir: str | Path) -> dict[str, Any]:
    """Load and validate the durable state owned by one Discovery run directory."""

    directory = Path(run_dir).expanduser().resolve()
    state_path = directory / "state.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot load Discovery run state from {state_path}: {exc}") from exc
    if not isinstance(state, dict) or not _clean_text(state.get("run_id")):
        raise ValueError(f"Invalid Discovery run state in {state_path}.")
    recorded_dir = Path(str(state.get("run_dir") or directory)).expanduser().resolve()
    if recorded_dir != directory:
        raise ValueError(
            f"Discovery state belongs to a different run directory: {recorded_dir} (selected {directory})."
        )
    state["run_dir"] = str(directory)
    return state


def _recover_worker_checkpoint(
    analysis_data: dict[str, Any],
    run_dir: str | Path,
    task_id: str,
) -> dict[str, Any] | None:
    """Return and merge the latest durable handoff for an interrupted worker."""
    safe_task_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", task_id).strip("_")
    checkpoint_root = Path(run_dir) / "worker_checkpoints"
    legacy_path = checkpoint_root / f"{safe_task_id or 'analysis'}.json"
    attempt_dir = checkpoint_root / (safe_task_id or "analysis")
    candidates = [legacy_path]
    if attempt_dir.is_dir():
        candidates.extend(sorted(attempt_dir.glob("attempt-*.json")))
    loaded: list[tuple[bool, int, dict[str, Any]]] = []
    for checkpoint_path in candidates:
        try:
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            modified_ns = checkpoint_path.stat().st_mtime_ns
        except (OSError, TypeError, ValueError):
            continue
        if not isinstance(checkpoint, dict):
            continue
        durable = bool(checkpoint.get("artifact_ids") or checkpoint.get("published_result_ids"))
        complete = durable and _analysis_result_status(checkpoint) == "complete"
        loaded.append((complete, modified_ns, checkpoint))
    if not loaded:
        return None
    # A later failed retry must never erase an earlier complete durable handoff.
    checkpoint = max(loaded, key=lambda item: (item[0], item[1]))[2]

    from core.discovery_analysis_worker import merge_worker_exports

    checkpoint = dict(checkpoint)
    merge_worker_exports(analysis_data, checkpoint.pop("exports", None))
    durable = bool(checkpoint.get("artifact_ids") or checkpoint.get("published_result_ids"))
    checkpoint["status"] = (
        "complete"
        if durable and _analysis_result_status(checkpoint) == "complete"
        else "partial"
        if durable
        else "timed_out"
    )
    return checkpoint


def _legacy_analysis_slot_usage(
    run_dir: str | Path,
    task_id: str,
    attempts: int,
    final_result: dict[str, Any] | None = None,
) -> tuple[int, int]:
    """Derive billable slots and runtime interruptions for an old worker ledger."""

    safe_task_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", task_id).strip("_") or "analysis"
    attempt_dir = Path(run_dir) / "worker_checkpoints" / safe_task_id
    slots = 0
    runtime_interruptions = 0
    for attempt in range(1, max(0, int(attempts)) + 1):
        checkpoint: dict[str, Any] | None = None
        checkpoint_path = attempt_dir / f"attempt-{attempt:03d}.json"
        try:
            loaded = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                checkpoint = loaded
        except (OSError, TypeError, ValueError):
            pass
        candidate = checkpoint
        if candidate is None and attempt == attempts and isinstance(final_result, dict):
            candidate = final_result
        durable = bool(
            isinstance(candidate, dict)
            and (candidate.get("artifact_ids") or candidate.get("published_result_ids"))
        )
        if candidate is not None and is_runtime_transport_failure(candidate):
            runtime_interruptions += 1
            if not durable:
                continue
        slots += 1
    return slots, runtime_interruptions


def _definition_preflight_slot_usage(record: dict[str, Any]) -> int:
    """Return whether a preflight consumed a scientific analysis slot."""

    if record.get("analysis_slots_used") is not None:
        return max(0, int(record.get("analysis_slots_used") or 0))
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    durable = bool(result.get("artifact_ids") or result.get("published_result_ids"))
    if is_runtime_transport_failure(result or record) and not durable:
        return 0
    if "no analysis-call budget remained" in _clean_text(result.get("summary")).lower():
        return 0
    return 1


def _established_findings(analysis_data: dict[str, Any]) -> list[dict[str, Any]]:
    return _list_of_dicts(analysis_data.get("discovery_established_findings"))


def _hypothesis_outcomes(analysis_data: dict[str, Any]) -> list[dict[str, Any]]:
    return _list_of_dicts(analysis_data.get("discovery_hypothesis_outcomes"))


def _discovery_registry_path() -> Path:
    return Path.home() / ".behaveagent" / "discovery_dataset_registry.json"


def _dataset_fingerprint(analysis_data: dict[str, Any]) -> str:
    """Stable sampled-content identity across copied experiment folders.

    Videos define most behavioral datasets, but video-only identity is unsafe
    for multimodal experiments: the same movie can legitimately be paired with
    different neural or tabular source data. Include registered scientific,
    array, and table inputs while excluding reports and generated artifacts.
    """

    def file_entry(kind: str, raw_path: Any, *, sample_bytes: int) -> str:
        path = Path(str(raw_path)).expanduser()
        try:
            size = path.stat().st_size
            sample = hashlib.sha256()
            with path.open("rb") as handle:
                sample.update(handle.read(sample_bytes))
                if size > sample_bytes:
                    handle.seek(max(0, size - sample_bytes))
                    sample.update(handle.read(sample_bytes))
            content_id = sample.hexdigest()[:16]
        except OSError:
            size = -1
            content_id = "unreadable"
        return f"{kind}:{path.name}:{size}:{content_id}"

    videos = (analysis_data.get("video_metadata") or {}).get("videos") or {}
    entries: list[str] = []
    if isinstance(videos, dict):
        for item in videos.values():
            if not (isinstance(item, dict) and item.get("path")):
                continue
            entries.append(file_entry("video", item["path"], sample_bytes=1024 * 1024))

    context = analysis_data.get("analysis_context")
    raw_data_files = context.get("data_files") if isinstance(context, dict) else []
    if isinstance(raw_data_files, dict):
        raw_data_files = raw_data_files.values()
    for item in raw_data_files or []:
        if not isinstance(item, dict) or not item.get("path"):
            continue
        kind = _clean_text(item.get("kind")).lower()
        if kind not in {"scientific_binary", "array_data", "table_data"}:
            continue
        entries.append(file_entry("data", item["path"], sample_bytes=64 * 1024))
    if not entries:
        return ""
    digest = hashlib.sha256("\n".join(sorted(entries)).encode("utf-8")).hexdigest()
    return digest[:16]


def _registry_lookup(fingerprint: str) -> dict[str, Any] | None:
    with _DISCOVERY_REGISTRY_LOCK:
        try:
            payload = json.loads(_discovery_registry_path().read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
    entry = payload.get(fingerprint) if isinstance(payload, dict) else None
    return entry if isinstance(entry, dict) else None


def _registry_record_run(analysis_data: dict[str, Any], state: dict[str, Any]) -> None:
    fingerprint = _clean_text(state.get("dataset_fingerprint")) or _dataset_fingerprint(analysis_data)
    if not fingerprint:
        return
    frozen = [
        {
            "term": _clean_text(item.get("term")),
            "definition": _clean_text(item.get("definition")),
            "status": "frozen",
            "definition_hash": _clean_text(item.get("definition_hash")) or _definition_fingerprint(item),
            "rationale": _clean_text(item.get("rationale")),
        }
        for item in _list_of_dicts(state.get("definitions"))
        if _clean_text(item.get("status")).lower() == "frozen" and _clean_text(item.get("term"))
    ][:DISCOVERY_REGISTRY_DEFINITIONS_CAP]
    entry = {
        "run_id": _clean_text(state.get("run_id")),
        "run_dir": _clean_text(state.get("run_dir")),
        "recorded_at": _now_iso(),
        "definitions": frozen,
        "established_findings": _established_findings(analysis_data)[-DISCOVERY_ESTABLISHED_FINDINGS_CAP:],
        "hypothesis_outcomes": _hypothesis_outcomes(analysis_data)[-DISCOVERY_ESTABLISHED_FINDINGS_CAP:],
        "model_board": [
            entry
            for entry in _list_of_dicts(state.get("model_board"))
            if _clean_text(entry.get("status")).lower() != "retired"
        ][:DISCOVERY_MODEL_BOARD_LIVE_CAP],
    }
    path = _discovery_registry_path()
    with _DISCOVERY_REGISTRY_LOCK:
        try:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                payload = {}
            if not isinstance(payload, dict):
                payload = {}
            payload[fingerprint] = entry
            _write_json(path, payload)
        except OSError:
            logger.warning("Could not update discovery dataset registry at %s", path)


def _completed_hypothesis_ids_from_analyses(
    analyses: list[dict[str, Any]],
) -> set[str]:
    completed: set[str] = set()
    for item in analyses:
        if not isinstance(item, dict):
            continue
        if _analysis_result_status(item.get("result") or {}) != "complete":
            continue
        hypothesis_ids = item.get("hypothesis_ids") or []
        if not hypothesis_ids and item.get("hypothesis_id"):
            hypothesis_ids = [item.get("hypothesis_id")]
        completed.update(_clean_text(value).lower() for value in hypothesis_ids if _clean_text(value))
    return completed


def _validated_established_findings(
    proposed: list[dict[str, Any]],
    hypotheses: list[dict[str, Any]],
    eligible_ids: set[str],
) -> list[dict[str, Any]]:
    """Keep only positive claims supported beyond exploratory same-data reuse."""

    by_id = {
        _clean_text(item.get("id")).lower(): item
        for item in hypotheses
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    validated: list[dict[str, Any]] = []
    for item in proposed:
        hypothesis_id = _clean_text(item.get("id")).lower()
        hypothesis = by_id.get(hypothesis_id)
        if hypothesis is None or hypothesis_id not in eligible_ids:
            continue
        verdict = _clean_text(hypothesis.get("verdict")).lower()
        if verdict not in {"supported", "partially_supported"}:
            continue
        evidence_tiers = {
            _clean_text(evidence.get("evidence_tier")).lower()
            for evidence in hypothesis.get("evidence") or []
            if isinstance(evidence, dict)
        }
        replication_tiers = evidence_tiers & {"held_out", "independent_replication"}
        if not replication_tiers:
            continue
        evidence_tier = (
            "independent_replication" if "independent_replication" in replication_tiers else "held_out"
        )
        validated.append(
            {
                "id": hypothesis.get("id"),
                "claim": hypothesis.get("claim"),
                "verdict": verdict,
                "evidence_tier": evidence_tier,
                "verification_scope": "replicated_or_held_out",
            }
        )
    return validated


def _terminal_hypothesis_outcomes(
    hypotheses: list[dict[str, Any]], *, run_id: str, dataset_fingerprint: str = ""
) -> list[dict[str, Any]]:
    """Serialize closed outcomes without promoting exploratory results to facts."""

    outcomes: list[dict[str, Any]] = []
    for item in hypotheses:
        if not isinstance(item, dict):
            continue
        claim = _clean_text(item.get("claim"))
        verdict = _clean_text(item.get("verdict")).lower()
        if not claim or not _hypothesis_is_closed(item):
            continue
        evidence_tiers = list(
            dict.fromkeys(
                _clean_text(evidence.get("evidence_tier")).lower()
                for evidence in item.get("evidence") or []
                if isinstance(evidence, dict) and _clean_text(evidence.get("evidence_tier"))
            )
        )
        outcomes.append(
            {
                "id": _clean_text(item.get("id")),
                "claim": claim,
                "verdict": verdict,
                "confidence": _clean_text(item.get("confidence")).lower() or "low",
                "theme_id": _clean_text(item.get("theme_id")),
                "origin": _clean_text(item.get("origin")) or "landscape_generated",
                "origin_observation_ids": [
                    _clean_text(value)
                    for value in item.get("origin_observation_ids") or []
                    if _clean_text(value)
                ],
                "closure_status": _hypothesis_closure_status(item),
                "closure_reason": _clean_text(item.get("closure_reason")),
                "evidence_tiers": evidence_tiers,
                "dataset_fingerprint": dataset_fingerprint,
                "run_id": run_id,
            }
        )
    return outcomes


def _record_hypothesis_outcomes(analysis_data: dict[str, Any], outcomes: list[dict[str, Any]]) -> None:
    compact = [
        {
            "id": _clean_text(item.get("id")),
            "claim": _clean_text(item.get("claim")),
            "verdict": _clean_text(item.get("verdict")).lower(),
            "confidence": _clean_text(item.get("confidence")).lower() or "low",
            "theme_id": _clean_text(item.get("theme_id")),
            "origin": _clean_text(item.get("origin")) or "landscape_generated",
            "origin_observation_ids": [
                _clean_text(value) for value in item.get("origin_observation_ids") or [] if _clean_text(value)
            ],
            "closure_status": _clean_text(item.get("closure_status")).lower(),
            "closure_reason": _clean_text(item.get("closure_reason")),
            "evidence_tiers": [
                _clean_text(value).lower() for value in item.get("evidence_tiers") or [] if _clean_text(value)
            ],
            "dataset_fingerprint": _clean_text(item.get("dataset_fingerprint")),
            "run_id": _clean_text(item.get("run_id")),
        }
        for item in outcomes
        if _clean_text(item.get("claim"))
        and _clean_text(item.get("closure_status")).lower().startswith("closed_")
    ]
    if not compact:
        return
    merged = _merge_by_key(_hypothesis_outcomes(analysis_data), compact, "claim")
    analysis_data["discovery_hypothesis_outcomes"] = merged[-DISCOVERY_ESTABLISHED_FINDINGS_CAP:]


def _record_established_findings(
    analysis_data: dict[str, Any],
    findings: list[dict[str, Any]],
    *,
    run_id: str = "",
) -> None:
    compact: list[dict[str, Any]] = []
    for item in findings:
        claim = _clean_text(item.get("claim") or item.get("finding") or item.get("description"))
        if not claim:
            continue
        verdict = _clean_text(item.get("verdict")).lower()
        evidence_tier = _clean_text(item.get("evidence_tier")).lower()
        if evidence_tier not in {"held_out", "independent_replication"}:
            continue
        compact.append(
            {
                "id": _clean_text(item.get("id")) or f"finding-{len(compact) + 1}",
                "claim": claim,
                "verdict": ("partially_established" if verdict == "partially_supported" else "established"),
                "evidence_tier": evidence_tier,
                "verification_scope": "replicated_or_held_out",
                "run_id": run_id,
            }
        )
    if not compact:
        return
    merged = _merge_by_key(_established_findings(analysis_data), compact, "claim")
    analysis_data["discovery_established_findings"] = merged[-DISCOVERY_ESTABLISHED_FINDINGS_CAP:]


def _memory_eligible_established_findings(
    findings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Exclude legacy or exploratory claims from factual cross-run memory."""
    return [
        dict(item)
        for item in findings
        if isinstance(item, dict)
        and _clean_text(item.get("evidence_tier")).lower() in {"held_out", "independent_replication"}
    ]
