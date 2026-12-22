"""Run-wide Discovery resource coordination across isolated workers."""

from __future__ import annotations

import json
import os
import threading
import uuid
from contextlib import contextmanager, nullcontext
from functools import wraps
from pathlib import Path
from typing import Any, Iterator

from core.file_store import atomic_write_json

try:  # BehaveAgent's supported Linux/macOS runtimes provide fcntl.
    import fcntl
except ImportError:  # pragma: no cover - Windows uses byte-range ownership locks.
    fcntl = None


_FALLBACK_LOCK = threading.Lock()
_EXECUTION_LOCK = threading.RLock()
_EXECUTIONS: dict[str, dict[str, Any]] = {}


class DiscoveryAlreadyRunning(RuntimeError):
    """Another coordinator (or its surviving workers) owns this experiment."""


@contextmanager
def discovery_execution(analysis_data: dict[str, Any], *, run_dir: Any = None):
    """Own the experiment's shared artifacts for the entire Discovery execution.

    Reentrancy requires the same execution token and thread, allowing the
    shared runtime to wrap a direct runner without allowing a second launch.
    Workers inherit the descriptor on POSIX: a killed coordinator cannot
    release ownership while its workers are still publishing artifacts.
    """
    from core.artifact_paths import experiment_root

    root = experiment_root(analysis_data)
    # Explicit resumes may select a run outside the currently loaded session.
    directory = Path(str(run_dir)).expanduser().resolve() if run_dir else None
    if (
        directory
        and directory.parent.name == "discovery"
        and directory.parent.parent.name == "long_term_memory"
    ):
        root = directory.parent.parent.parent
    path = str(root / ".discovery-execution.lock")
    previous = analysis_data.get("_discovery_execution")
    thread_id = threading.get_ident()
    with _EXECUTION_LOCK:
        held = _EXECUTIONS.get(path)
        nested = bool(
            held
            and held["pid"] == os.getpid()
            and held["thread"] == thread_id
            and isinstance(previous, dict)
            and previous.get("id") == held["id"]
        )
        if held and not nested and held["pid"] == os.getpid():
            raise DiscoveryAlreadyRunning(
                f"Discovery is already running for {root.name}. Attach to the active run or wait for it to finish."
            )
        if not nested:
            root.mkdir(parents=True, exist_ok=True)
            handle = open(path, "a+")
            try:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                else:  # Windows uses a process-safe byte-range lock.
                    import msvcrt

                    handle.seek(0)
                    if not handle.read(1):
                        handle.write(" ")
                        handle.flush()
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except (OSError, BlockingIOError) as exc:
                handle.close()
                raise DiscoveryAlreadyRunning(
                    f"Discovery is already running for {root.name}; its coordinator or workers still own the experiment."
                ) from exc
            held = {"id": uuid.uuid4().hex, "pid": os.getpid(), "thread": thread_id, "handle": handle}
            _EXECUTIONS[path] = held
        analysis_data["_discovery_execution"] = {"id": held["id"], "pid": held["pid"], "lock_path": path}
    try:
        yield analysis_data["_discovery_execution"]
    finally:
        if previous is None:
            analysis_data.pop("_discovery_execution", None)
        else:
            analysis_data["_discovery_execution"] = previous
        if not nested:
            with _EXECUTION_LOCK:
                _EXECUTIONS.pop(path, None)
                # Do not LOCK_UN: inherited worker descriptors must retain the
                # lock if an exceptional parent exit leaves a child alive.
                held["handle"].close()


def discovery_execution_fds(analysis_data: dict[str, Any]) -> tuple[int, ...]:
    """Descriptors to inherit when launching an isolated analysis worker."""
    token = analysis_data.get("_discovery_execution") or {}
    with _EXECUTION_LOCK:
        held = _EXECUTIONS.get(str(token.get("lock_path") or ""))
        if fcntl is not None and held and held["pid"] == os.getpid() and held["id"] == token.get("id"):
            return (held["handle"].fileno(),)
    return ()


def exclusive_discovery_runtime(function):
    """Acquire ownership before the runtime loads state or writes metrics."""

    @wraps(function)
    def owned(analysis_data, *args, **kwargs):
        data = dict(analysis_data or {})
        with discovery_execution(data, run_dir=kwargs.get("resume_run_dir")):
            result = function(data, *args, **kwargs)
            result.analysis_data.pop("_discovery_execution", None)
            return result

    return owned


_BUDGET_OVERRIDE_FILENAME = "budget_overrides.json"
_DISCOVERY_DOWNSTREAM_OVERRIDE_MAX = 500
_DISCOVERY_ROUND_OVERRIDE_MAX = 100
_GPU_TOOL_NAMES = frozenset({"tracking_and_pose_estimation", "NEUROSAM", "pointing_tool"})


def _run_dir(analysis_data: dict[str, Any]) -> Path | None:
    discovery = analysis_data.get("discovery")
    if not isinstance(discovery, dict) or not discovery.get("active"):
        return None
    value = str(discovery.get("run_dir") or "").strip()
    return Path(value) if value else None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_json(path, payload, sort_keys=True, sync=False)


def _completed_visual_calls(analysis_data: dict[str, Any]) -> int:
    run_metrics = analysis_data.get("run_metrics")
    tools = run_metrics.get("tools") if isinstance(run_metrics, dict) else {}
    records = tools.get("batch_records") if isinstance(tools, dict) else []
    return sum(
        1
        for record in records or []
        if isinstance(record, dict) and "visual_inspect_tool" in (record.get("tool_names") or [])
    )


def initialize_discovery_resources(analysis_data: dict[str, Any]) -> None:
    """Initialize run-scoped counters once before workers are launched."""
    run_dir = _run_dir(analysis_data)
    usage = {"visual_inspect_calls": 0}
    analysis_data["discovery_budget_usage"] = dict(usage)
    if run_dir is not None:
        _write_json_atomic(run_dir / "budget_usage.json", usage)


def read_discovery_budget_usage(analysis_data: dict[str, Any]) -> dict[str, Any]:
    run_dir = _run_dir(analysis_data)
    if run_dir is not None:
        try:
            payload = json.loads((run_dir / "budget_usage.json").read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                payload = dict(payload)
                payload["visual_inspect_calls"] = max(0, int(payload.get("visual_inspect_calls") or 0))
                return payload
        except (OSError, ValueError, TypeError):
            pass
    usage = analysis_data.get("discovery_budget_usage")
    if not isinstance(usage, dict):
        return {"visual_inspect_calls": 0}
    normalized = dict(usage)
    normalized["visual_inspect_calls"] = max(0, int(usage.get("visual_inspect_calls") or 0))
    return normalized


def record_discovery_analysis_budget_usage(
    analysis_data: dict[str, Any],
    *,
    total: int,
    by_category: dict[str, int],
    maximum: int,
    protected_reserve: int = 0,
    downstream_total: int | None = None,
    downstream_maximum: int | None = None,
    landscape_total: int | None = None,
    landscape_maximum: int | None = None,
) -> None:
    """Merge coordinator analysis usage without racing worker visual claims."""

    run_dir = _run_dir(analysis_data)
    payload_update = {
        "analysis_calls_total": max(0, int(total)),
        "analysis_calls_max": max(0, int(maximum)),
        "analysis_calls_remaining": max(0, int(maximum) - int(total)),
        "protected_decisive_reserve": max(0, int(protected_reserve)),
        "analysis_calls_by_category": {
            str(key): max(0, int(value)) for key, value in sorted(by_category.items()) if str(key)
        },
    }
    if downstream_total is not None and downstream_maximum is not None:
        payload_update.update(
            {
                "downstream_analysis_calls_total": max(0, int(downstream_total)),
                "downstream_analysis_calls_max": max(0, int(downstream_maximum)),
                "downstream_analysis_calls_remaining": max(
                    0, int(downstream_maximum) - int(downstream_total)
                ),
            }
        )
    if landscape_total is not None and landscape_maximum is not None:
        payload_update.update(
            {
                "landscape_analysis_calls_total": max(0, int(landscape_total)),
                "landscape_analysis_calls_max": max(0, int(landscape_maximum)),
                "landscape_analysis_calls_remaining": max(0, int(landscape_maximum) - int(landscape_total)),
            }
        )
    if run_dir is None or fcntl is None:
        with _FALLBACK_LOCK:
            usage = read_discovery_budget_usage(analysis_data)
            usage.update(payload_update)
            analysis_data["discovery_budget_usage"] = usage
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".budget_usage.lock").open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            usage_path = run_dir / "budget_usage.json"
            try:
                payload = json.loads(usage_path.read_text(encoding="utf-8"))
                usage = dict(payload) if isinstance(payload, dict) else {}
            except (OSError, ValueError, TypeError):
                usage = {}
            usage.setdefault("visual_inspect_calls", 0)
            usage.update(payload_update)
            _write_json_atomic(usage_path, usage)
            analysis_data["discovery_budget_usage"] = dict(usage)
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def discovery_visual_call_limit(analysis_data: dict[str, Any], configured_max: int) -> int:
    """Resolve the run's visual-call ceiling, including a durable live override.

    Discovery workers are isolated subprocesses and inherit a turn-start copy
    of the configuration.  A run-scoped override is therefore the only safe
    way to extend a live run without falsifying the durable usage counter or
    restarting completed work.  The named profile remains unchanged.
    """
    maximum = max(0, min(200, int(configured_max)))
    run_dir = _run_dir(analysis_data)
    if run_dir is None:
        return maximum
    try:
        payload = json.loads((run_dir / _BUDGET_OVERRIDE_FILENAME).read_text(encoding="utf-8"))
        override = int(payload.get("max_vlm_calls")) if isinstance(payload, dict) else maximum
    except (OSError, TypeError, ValueError):
        return maximum
    return max(0, min(200, override))


def discovery_execution_limits(
    analysis_data: dict[str, Any],
    *,
    configured_downstream: int,
    configured_rounds: int,
) -> dict[str, int]:
    """Return opt-in run-local execution ceilings for one active run.

    Named profiles remain authoritative defaults.  A durable run-local file
    may only extend, never shrink, their downstream and round ceilings.  This
    keeps a continuation auditable without changing defaults for later runs.
    """

    downstream = max(1, int(configured_downstream))
    rounds = max(1, int(configured_rounds))
    run_dir = _run_dir(analysis_data)
    if run_dir is None:
        return {"max_react_analyses": downstream, "max_rounds": rounds}
    try:
        payload = json.loads((run_dir / _BUDGET_OVERRIDE_FILENAME).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("budget override must be a JSON object")
        requested_downstream = int(payload.get("max_react_analyses", downstream))
        requested_rounds = int(payload.get("max_rounds", rounds))
    except (OSError, TypeError, ValueError):
        return {"max_react_analyses": downstream, "max_rounds": rounds}
    return {
        "max_react_analyses": max(
            downstream,
            min(_DISCOVERY_DOWNSTREAM_OVERRIDE_MAX, requested_downstream),
        ),
        "max_rounds": max(
            rounds,
            min(_DISCOVERY_ROUND_OVERRIDE_MAX, requested_rounds),
        ),
    }


def claim_discovery_visual_call(analysis_data: dict[str, Any], max_calls: int) -> tuple[bool, int]:
    """Claim one visual call from the single run-wide budget."""
    maximum = discovery_visual_call_limit(analysis_data, max_calls)
    run_dir = _run_dir(analysis_data)
    if run_dir is None or fcntl is None:
        with _FALLBACK_LOCK:
            usage = read_discovery_budget_usage(analysis_data)
            used = max(
                usage["visual_inspect_calls"],
                _completed_visual_calls(analysis_data),
            )
            claimed = used < maximum
            if claimed:
                used += 1
            merged = dict(usage)
            merged["visual_inspect_calls"] = used
            analysis_data["discovery_budget_usage"] = merged
            return claimed, used

    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / ".budget_usage.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            usage_path = run_dir / "budget_usage.json"
            try:
                payload = json.loads(usage_path.read_text(encoding="utf-8"))
                has_durable_usage = isinstance(payload, dict)
            except (OSError, ValueError, TypeError):
                payload = {}
                has_durable_usage = False
            # The durable counter records actual VLM budget claims. Generic
            # run metrics count tool invocations, including fingerprint-cache
            # hits, so they are only a recovery source when no durable counter
            # survived.
            used = (
                max(0, int(payload.get("visual_inspect_calls") or 0))
                if has_durable_usage
                else _completed_visual_calls(analysis_data)
            )
            claimed = used < maximum
            if claimed:
                used += 1
                payload["visual_inspect_calls"] = used
                _write_json_atomic(usage_path, payload)
            payload["visual_inspect_calls"] = used
            analysis_data["discovery_budget_usage"] = dict(payload)
            return claimed, used
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def discovery_gpu_tools_pending(tool_names: list[str] | tuple[str, ...]) -> bool:
    return bool(_GPU_TOOL_NAMES.intersection(str(name) for name in tool_names or []))


@contextmanager
def discovery_gpu_slot(analysis_data: dict[str, Any]) -> Iterator[None]:
    """Serialize GPU-heavy tool batches within one parallel Discovery run."""
    run_dir = _run_dir(analysis_data)
    if run_dir is None or fcntl is None:
        with nullcontext():
            yield
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".gpu.lock").open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
