"""Session persistence and shared interactive conversation ownership.

This module is intentionally independent of Qt and terminal rendering. It owns
the durable session format and the complete conversation-turn transaction used
by every front end: append the human message, consume streamed message/state
events, commit the final outcome, and reject results from stale experiments.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import threading
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from core.background_maintenance import (
    BACKGROUND_RUN_BATCH_SIZE,
    MaintenancePatch,
    MaintenanceSpec,
    apply_maintenance_patch,
    pending_run_count,
    process_maintenance_batch,
)
from core.experiments import ExperimentManager
from core.file_store import atomic_write_json
from core.message_utils import (
    clean_incomplete_tool_sequences,
    redact_python_repl_tool_calls_payload,
)

SESSION_VERSION = "2.0"
logger = logging.getLogger(__name__)

# These fields are rebuilt for each run.  Persisting tool toggles makes a saved
# chat override the user's current settings, while diagnostics add substantial
# per-turn noise.  Removal happens on a copy and never mutates the live state.
TRANSIENT_ANALYSIS_DATA_KEYS = (
    "context_window_diagnostics",
    "_settings",
    "_progress_guard",
    "_codex_context_digest",
    "_optional_tool_prompt_keys",
)
_REHYDRATED_ANALYSIS_DATA_KEYS = ("_settings",)


def messages_to_dicts(messages: Any) -> list[dict[str, Any]]:
    """Convert LangChain messages to the durable dictionary representation."""
    result: list[dict[str, Any]] = []
    for message in messages or []:
        if isinstance(message, dict):
            payload = message
        elif hasattr(message, "model_dump"):
            payload = message.model_dump()
        elif hasattr(message, "dict"):
            payload = message.dict()
        else:
            try:
                payload = dict(message)
            except (TypeError, ValueError):
                payload = {"type": "unknown", "content": str(message)}
        result.append(redact_python_repl_tool_calls_payload(payload, reason="saved session"))
    return result


def dicts_to_messages(payloads: Any) -> list[Any]:
    """Reconstruct every valid durable message without rewriting history.

    Provider-safe cleanup belongs at the model execution boundary.  Applying it
    while loading a session would turn a recoverable interrupted/orphaned tool
    record into permanent data loss the next time the session is autosaved.
    """
    reconstructed: list[Any] = []
    message_types = {
        "ai": AIMessage,
        "human": HumanMessage,
        "system": SystemMessage,
        "tool": ToolMessage,
    }
    for payload in payloads or []:
        if not isinstance(payload, Mapping):
            continue
        normalized_type = str(payload.get("type") or "").lower()
        message_type = message_types.get(normalized_type)
        if message_type is None:
            continue
        try:
            reconstructed.append(message_type(**dict(payload)))
        except (AttributeError, KeyError, TypeError, ValueError):
            # A partially written tool record should not make the entire
            # experiment unloadable. Tool responses without a valid call id
            # have no safe conversational meaning and are discarded. For
            # visible chat roles, retain only their display content and let
            # the sequence sanitizer remove any neighboring orphan tools.
            if normalized_type == "tool":
                continue
            content = payload.get("content", "")
            try:
                fallback_type = {
                    "ai": AIMessage,
                    "human": HumanMessage,
                    "system": SystemMessage,
                }[normalized_type]
                reconstructed.append(fallback_type(content=content))
            except (KeyError, TypeError, ValueError):
                try:
                    reconstructed.append(fallback_type(content=str(content or "")))
                except (UnboundLocalError, TypeError, ValueError):
                    continue

    return reconstructed


def _safe_clone(value: Any) -> Any:
    """Clone containers even when one extension-owned leaf resists deepcopy."""
    if isinstance(value, dict):
        return {key: _safe_clone(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_safe_clone(child) for child in value]
    if isinstance(value, tuple):
        return tuple(_safe_clone(child) for child in value)
    if isinstance(value, set):
        return {_safe_clone(child) for child in value}
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


_MISSING = object()


def _values_equal(left: Any, right: Any) -> bool:
    if left is right:
        return True
    if (
        hasattr(left, "shape")
        and hasattr(right, "shape")
        and hasattr(left, "dtype")
        and hasattr(right, "dtype")
    ):
        try:
            import numpy as np

            return bool(np.array_equal(left, right, equal_nan=True))
        except (TypeError, ValueError):
            pass
    try:
        result = left == right
        if isinstance(result, bool):
            return result
        aggregate = getattr(result, "all", None)
        if callable(aggregate):
            return bool(aggregate())
        return False
    except Exception:
        return False


def _is_prefix(prefix: list[Any], value: list[Any]) -> bool:
    if len(prefix) > len(value):
        return False
    return all(_values_equal(left, right) for left, right in zip(prefix, value))


def _three_way_merge(base: Any, current: Any, result: Any) -> Any:
    """Merge a worker result while preserving newer interactive mutations."""
    if _values_equal(current, base):
        return _safe_clone(result)
    if _values_equal(result, base):
        return _safe_clone(current)

    if isinstance(base, Mapping) and isinstance(current, Mapping) and isinstance(result, Mapping):
        merged: dict[Any, Any] = {}
        for key in set(base) | set(current) | set(result):
            value = _three_way_merge(
                base.get(key, _MISSING),
                current.get(key, _MISSING),
                result.get(key, _MISSING),
            )
            if value is not _MISSING:
                merged[key] = value
        return merged

    if isinstance(base, list) and isinstance(current, list) and isinstance(result, list):
        if _is_prefix(base, current) and _is_prefix(base, result):
            merged = _safe_clone(result)
            for item in current[len(base) :]:
                if not any(_values_equal(item, existing) for existing in merged):
                    merged.append(_safe_clone(item))
            return merged

    # A same-leaf conflict means the user changed a value while the detached
    # worker was running. Keep that explicit, newer action.
    return _MISSING if current is _MISSING else _safe_clone(current)


def _copy_analysis_data(analysis_data: Any) -> dict[str, Any]:
    if not isinstance(analysis_data, Mapping):
        return {}
    return {key: _safe_clone(value) for key, value in analysis_data.items()}


def _session_payload(state: Mapping[str, Any]) -> dict[str, Any]:
    analysis_data = _copy_analysis_data(state.get("analysis_data", {}))
    try:
        from core.state_utils import compact_analysis_data_inplace

        compact_analysis_data_inplace(analysis_data)
    except Exception:
        pass

    try:
        from core import state_store

        context = analysis_data.get("analysis_context")
        if isinstance(context, dict):
            analysis_data["analysis_context"] = state_store.nest_context(context)
    except Exception:
        pass

    for key in TRANSIENT_ANALYSIS_DATA_KEYS:
        analysis_data.pop(key, None)

    return {
        "version": SESSION_VERSION,
        "messages": messages_to_dicts(state.get("messages", [])),
        "analysis_data": analysis_data,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def save_session(filepath: str | os.PathLike[str], state: Mapping[str, Any]) -> None:
    """Atomically save a session without mutating its live runtime state."""
    if not filepath:
        raise ValueError("filepath cannot be None or empty")
    if not isinstance(state, Mapping):
        raise TypeError("state must be a mapping")
    path = Path(filepath).expanduser()
    atomic_write_json(path, _session_payload(state), default=str)


def _migrate_session(session_data: dict[str, Any]) -> dict[str, Any]:
    """Migrate legacy sessions to the current readable schema."""
    version = session_data.get("version", "0.9")
    if version == "0.9":
        session_data.setdefault("analysis_data", {})
        session_data["version"] = "1.0"
    return session_data


def _reset_stale_discovery_state(analysis_data: dict[str, Any]) -> None:
    """Discovery runs never survive a process restart.

    A persisted ``discovery.active`` flag from a crashed run would otherwise
    grant the loaded session a permanent autonomy bypass.
    """
    discovery = analysis_data.get("discovery")
    if not isinstance(discovery, dict) or not discovery.get("active"):
        return
    discovery["active"] = False
    if str(discovery.get("status") or "") == "running":
        discovery["status"] = "cancelled"


def load_session(filepath: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a saved session into the flat runtime representation."""
    if not filepath:
        raise ValueError("filepath cannot be None or empty")
    path = Path(filepath).expanduser()
    with path.open("r", encoding="utf-8") as handle:
        session_data = json.load(handle)
    if not isinstance(session_data, dict):
        raise ValueError("session file must contain a JSON object")
    if session_data.get("version") not in ("1.0", SESSION_VERSION):
        session_data = _migrate_session(session_data)

    raw_analysis_data = session_data.get("analysis_data", {})
    analysis_data = dict(raw_analysis_data) if isinstance(raw_analysis_data, Mapping) else {}
    for key in TRANSIENT_ANALYSIS_DATA_KEYS:
        analysis_data.pop(key, None)
    _reset_stale_discovery_state(analysis_data)
    try:
        from core import state_store

        context = analysis_data.get("analysis_context")
        if isinstance(context, dict):
            analysis_data["analysis_context"] = state_store.flatten_context(context)
    except Exception:
        pass
    try:
        from core.state_utils import compact_analysis_data_inplace

        compact_analysis_data_inplace(analysis_data)
    except Exception:
        pass
    try:
        from core.experiment_design import persist_experiment_design

        persist_experiment_design(analysis_data)
    except Exception:
        logger.warning("Could not persist canonical experimental design during load.", exc_info=True)
    try:
        from core.geometry_registry import migrate_reviewed_pointing_geometries

        migrate_reviewed_pointing_geometries(analysis_data)
    except Exception:
        logger.warning("Could not migrate reviewed pointing geometry during load.", exc_info=True)

    return {
        "messages": dicts_to_messages(session_data.get("messages", [])),
        "analysis_data": analysis_data,
    }


def session_experiment_id(
    session_path: str | os.PathLike[str],
    state: Mapping[str, Any],
    experiment_manager: ExperimentManager,
) -> str | None:
    """Resolve session ownership from state, with a legacy path fallback."""
    analysis_data = state.get("analysis_data", {}) if isinstance(state, Mapping) else {}
    if isinstance(analysis_data, Mapping):
        experiment_id = str(analysis_data.get("experiment_id") or "").strip()
        if experiment_id:
            return experiment_id

    try:
        session_file = Path(session_path).expanduser().resolve()
        relative = session_file.relative_to(experiment_manager.experiments_dir.resolve())
        if len(relative.parts) >= 2:
            return str(relative.parts[0])
    except (OSError, ValueError):
        pass
    return None


@dataclass(frozen=True, slots=True)
class GenerationToken:
    """Identifies the active experiment state generation."""

    experiment_id: str | None
    generation: int


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    """One in-flight conversation turn owned by :class:`SessionRuntime`."""

    id: int
    token: GenerationToken
    baseline_state: dict[str, Any]
    started_at: str


@dataclass(frozen=True, slots=True)
class QueuedPrompt:
    """A user prompt scoped to the experiment generation that accepted it."""

    sequence: int
    text: str
    experiment_id: str | None
    generation: int
    enqueued_at: str


@dataclass(frozen=True, slots=True)
class ExperimentSwitchResult:
    """Outcome of an atomic session ownership switch."""

    experiment_id: str
    state: dict[str, Any]
    token: GenerationToken
    session_path: Path
    autosaved_previous: bool
    autoloaded: bool


class StaleGenerationError(RuntimeError):
    """Raised when a caller tries to mutate a superseded experiment state."""


StateFactory = Callable[[str], Mapping[str, Any]]
MaintenanceRunner = Callable[
    [Mapping[str, Any], MaintenanceSpec],
    MaintenancePatch | None,
]


class SessionRuntime:
    """Thread-safe owner for one interactive experiment session.

    Front ends hand a captured :class:`GenerationToken` to background work.
    Results from a run that was superseded by an experiment switch are rejected
    instead of being merged into the newly active experiment.
    """

    def __init__(
        self,
        experiment_manager: ExperimentManager,
        *,
        state: Mapping[str, Any] | None = None,
        experiment_id: str | None = None,
        autosave_filename: str = "autosave.json",
        state_factory: StateFactory | None = None,
        maintenance_runner: MaintenanceRunner | None = None,
    ):
        if not isinstance(experiment_manager, ExperimentManager):
            raise TypeError("experiment_manager must be an ExperimentManager")
        self.experiment_manager = experiment_manager
        self.autosave_filename = str(autosave_filename or "autosave.json")
        self._state_factory = state_factory
        self._lock = threading.RLock()
        self._state: dict[str, Any] = self._copy_state(state or self._empty_state())
        self._experiment_id = str(experiment_id).strip() if experiment_id else None
        self._generation = 0
        self._turn_sequence = 0
        self._active_turn: ConversationTurn | None = None
        self._turn_worker_analysis_base: dict[str, Any] | None = None
        self._prompt_sequence = 0
        self._prompt_queue: deque[QueuedPrompt] = deque()
        self._maintenance_runner = maintenance_runner or process_maintenance_batch
        self._maintenance_running = False
        self._maintenance_requested = False
        self._maintenance_spec: MaintenanceSpec | None = None
        self._maintenance_done = threading.Event()
        self._maintenance_done.set()
        if self._experiment_id:
            self._apply_experiment_context(self._state, self._experiment_id)

    @staticmethod
    def _empty_state() -> dict[str, Any]:
        return {"messages": [], "analysis_data": {"analysis_context": {}}}

    @staticmethod
    def _copy_state(state: Mapping[str, Any]) -> dict[str, Any]:
        cloned = _safe_clone(dict(state))
        if not isinstance(cloned, dict):
            return SessionRuntime._empty_state()
        cloned.setdefault("messages", [])
        cloned.setdefault("analysis_data", {})
        return cloned

    @property
    def experiment_id(self) -> str | None:
        with self._lock:
            return self._experiment_id

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def state(self) -> dict[str, Any]:
        """Return the live state owned by this runtime.

        This view exists for the single-threaded Qt adapter, whose established
        UI helpers update nested analysis fields on the GUI thread. Background
        workers must use the transaction/update methods instead.
        """
        with self._lock:
            return self._state

    @property
    def active_turn(self) -> ConversationTurn | None:
        with self._lock:
            return self._active_turn

    @property
    def pending_prompt_count(self) -> int:
        with self._lock:
            return len(self._prompt_queue)

    def capture_generation(self) -> GenerationToken:
        with self._lock:
            return GenerationToken(self._experiment_id, self._generation)

    def is_current(self, token: GenerationToken) -> bool:
        with self._lock:
            return self._token_is_current(token)

    def _token_is_current(self, token: GenerationToken) -> bool:
        return (
            isinstance(token, GenerationToken)
            and token.experiment_id == self._experiment_id
            and token.generation == self._generation
        )

    def _require_current(self, token: GenerationToken | None) -> None:
        if token is not None and not self._token_is_current(token):
            raise StaleGenerationError("session state belongs to a newer experiment generation")

    def invalidate_generation(self, *, clear_prompts: bool = True) -> GenerationToken:
        """Invalidate outstanding work and return the replacement token."""
        with self._lock:
            self._generation += 1
            self._active_turn = None
            self._turn_worker_analysis_base = None
            self._maintenance_requested = False
            self._maintenance_spec = None
            if clear_prompts:
                self._prompt_queue.clear()
            return GenerationToken(self._experiment_id, self._generation)

    def begin_turn(
        self,
        message: HumanMessage | str,
        *,
        token: GenerationToken | None = None,
    ) -> ConversationTurn:
        """Append a user message and open the shared turn transaction."""
        with self._lock:
            self._require_current(token)
            if self._active_turn is not None:
                raise RuntimeError("A conversation turn is already active.")
            human = (
                message
                if isinstance(message, HumanMessage)
                else HumanMessage(content=str(message or "").strip())
            )
            if not str(getattr(human, "content", "") or "").strip():
                raise ValueError("conversation message cannot be empty")
            messages = self._state.setdefault("messages", [])
            if not isinstance(messages, list):
                messages = list(messages or [])
                self._state["messages"] = messages
            messages.append(human)
            self._turn_sequence += 1
            current_token = GenerationToken(
                self._experiment_id,
                self._generation,
            )
            turn = ConversationTurn(
                id=self._turn_sequence,
                token=current_token,
                baseline_state=self._copy_state(self._state),
                started_at=datetime.now(timezone.utc).isoformat(),
            )
            self._active_turn = turn
            self._turn_worker_analysis_base = _copy_analysis_data(
                turn.baseline_state.get("analysis_data", {})
            )
            return turn

    def _turn_is_current(self, turn: ConversationTurn) -> bool:
        return (
            isinstance(turn, ConversationTurn)
            and self._active_turn is not None
            and turn.id == self._active_turn.id
            and turn.token == self._active_turn.token
            and self._token_is_current(turn.token)
        )

    def apply_turn_message(
        self,
        turn: ConversationTurn,
        message: Any,
    ) -> bool:
        """Commit one streamed assistant/tool message to live history."""
        with self._lock:
            if not self._turn_is_current(turn):
                return False
            messages = self._state.setdefault("messages", [])
            if not isinstance(messages, list):
                messages = list(messages or [])
                self._state["messages"] = messages
            messages.append(_safe_clone(message))
            return True

    def apply_turn_analysis(
        self,
        turn: ConversationTurn,
        analysis_data: Mapping[str, Any],
    ) -> bool:
        """Three-way merge a streamed analysis snapshot into live state."""
        if not isinstance(analysis_data, Mapping):
            return False
        with self._lock:
            if not self._turn_is_current(turn):
                return False
            worker_base = (
                self._turn_worker_analysis_base
                if isinstance(self._turn_worker_analysis_base, dict)
                else turn.baseline_state.get("analysis_data", {})
            )
            merged = _three_way_merge(
                _safe_clone(worker_base),
                self._state.get("analysis_data", {}),
                _safe_clone(dict(analysis_data)),
            )
            if not isinstance(merged, Mapping):
                return False
            self._state["analysis_data"] = _copy_analysis_data(merged)
            self._turn_worker_analysis_base = _copy_analysis_data(analysis_data)
            if self._experiment_id:
                self._apply_experiment_context(
                    self._state,
                    self._experiment_id,
                )
            return True

    def complete_turn(
        self,
        turn: ConversationTurn,
        *,
        messages: Any,
        analysis_data: Mapping[str, Any],
        status: str = "success",
        maintenance: MaintenanceSpec | None = None,
    ) -> bool:
        """Atomically finish a turn using identical rules for every frontend."""
        with self._lock:
            if not self._turn_is_current(turn):
                return False
            emitted_messages = list(messages or [])
            result_messages = list(turn.baseline_state.get("messages", []))
            result_messages.extend(emitted_messages)
            result = {
                "messages": result_messages,
                "analysis_data": _copy_analysis_data(analysis_data),
            }
            merged = _three_way_merge(
                self._copy_state(turn.baseline_state),
                self._state,
                self._copy_state(result),
            )
            if not isinstance(merged, Mapping):
                raise TypeError("completed conversation state must be a mapping")
            replacement = self._copy_state(merged)
            worker_base = (
                self._turn_worker_analysis_base
                if isinstance(self._turn_worker_analysis_base, dict)
                else turn.baseline_state.get("analysis_data", {})
            )
            merged_analysis = _three_way_merge(
                _safe_clone(worker_base),
                self._state.get("analysis_data", {}),
                _safe_clone(dict(analysis_data)),
            )
            if isinstance(merged_analysis, Mapping):
                replacement["analysis_data"] = _copy_analysis_data(merged_analysis)
            # The outcome is canonical for this turn. Stream events are
            # committed eagerly for crash safety/UI reloads, but merging those
            # same events back as "concurrent" list additions can duplicate a
            # sanitized cancellation record. Only fall back to the streamed
            # live history when an unexpected outer failure produced no
            # outcome messages at all.
            if emitted_messages:
                replacement["messages"] = result_messages
            else:
                replacement["messages"] = list(self._state.get("messages", []))
            if self._experiment_id:
                self._apply_experiment_context(
                    replacement,
                    self._experiment_id,
                )
            self._state = replacement
            self._active_turn = None
            self._turn_worker_analysis_base = None
            if status == "success" and isinstance(
                maintenance,
                MaintenanceSpec,
            ):
                self._request_background_maintenance_locked(maintenance)
            return True

    @property
    def background_maintenance_running(self) -> bool:
        with self._lock:
            return self._maintenance_running

    def wait_for_background_maintenance(
        self,
        timeout: float | None = None,
    ) -> bool:
        """Wait for the current daemon batch, primarily for tests/diagnostics."""
        return self._maintenance_done.wait(timeout)

    def _request_background_maintenance_locked(
        self,
        spec: MaintenanceSpec,
    ) -> None:
        self._maintenance_spec = MaintenanceSpec(
            model_name=str(spec.model_name or ""),
            settings=dict(spec.settings or {}),
        )
        analysis_data = self._state.get("analysis_data")
        if (
            pending_run_count(analysis_data if isinstance(analysis_data, Mapping) else {})
            < BACKGROUND_RUN_BATCH_SIZE
        ):
            return
        if self._maintenance_running:
            self._maintenance_requested = True
            return
        self._start_background_maintenance_locked()

    def _start_background_maintenance_locked(self) -> None:
        if self._maintenance_running or self._maintenance_spec is None:
            return
        token = GenerationToken(self._experiment_id, self._generation)
        self._maintenance_running = True
        self._maintenance_requested = False
        self._maintenance_done.clear()
        worker = threading.Thread(
            target=self._background_maintenance_worker,
            args=(token,),
            name="behaveagent-memory-maintenance",
            daemon=True,
        )
        worker.start()

    def _background_maintenance_worker(
        self,
        token: GenerationToken,
    ) -> None:
        try:
            while True:
                with self._lock:
                    if not self._token_is_current(token):
                        break
                    spec = self._maintenance_spec
                    if spec is None:
                        break
                    live_analysis = self._state.get("analysis_data")
                    if (
                        pending_run_count(live_analysis if isinstance(live_analysis, Mapping) else {})
                        < BACKGROUND_RUN_BATCH_SIZE
                    ):
                        break
                    snapshot = self._copy_state(self._state)
                try:
                    patch = self._maintenance_runner(snapshot, spec)
                except Exception:
                    logger.warning(
                        "Background memory maintenance failed; the batch remains pending.",
                        exc_info=True,
                    )
                    break
                if patch is None:
                    break
                with self._lock:
                    if not self._token_is_current(token):
                        break
                    analysis_data = self._state.setdefault(
                        "analysis_data",
                        {},
                    )
                    if not isinstance(analysis_data, dict):
                        analysis_data = {}
                        self._state["analysis_data"] = analysis_data
                    changed = apply_maintenance_patch(
                        analysis_data,
                        patch,
                    )
                    if changed <= 0:
                        break
                    reflection_analysis = _copy_analysis_data(analysis_data)
                    reflection_base = _safe_clone(analysis_data.get("skill_learning", {}))
                    try:
                        self.save(guard_empty_overwrite=False)
                    except Exception:
                        logger.warning(
                            "Background memory was updated in memory but could not be autosaved.",
                            exc_info=True,
                        )
                self._run_background_skill_reflection(
                    token,
                    spec,
                    reflection_analysis,
                    reflection_base,
                    list(patch.run_updates),
                )
        finally:
            with self._lock:
                self._maintenance_running = False
                retry_requested = self._maintenance_requested
                self._maintenance_requested = False
                current_data = self._state.get("analysis_data")
                should_restart = (
                    retry_requested
                    and self._maintenance_spec is not None
                    and pending_run_count(current_data if isinstance(current_data, Mapping) else {})
                    >= BACKGROUND_RUN_BATCH_SIZE
                )
                if should_restart:
                    self._start_background_maintenance_locked()
                else:
                    self._maintenance_done.set()

    def _run_background_skill_reflection(
        self,
        token: GenerationToken,
        spec: MaintenanceSpec,
        analysis_data: dict[str, Any],
        baseline_learning: Any,
        run_ids: list[str],
    ) -> None:
        """Preserve optional skill drafting without blocking a chat turn."""
        try:
            from core.skill_learning import maybe_autodraft_skill_batch

            maybe_autodraft_skill_batch(
                analysis_data,
                run_ids,
                spec.model_name,
                before_save=lambda: self.is_current(token),
            )
        except Exception:
            logger.warning(
                "Background skill reflection failed.",
                exc_info=True,
            )
            return
        updated_learning = analysis_data.get("skill_learning")
        if not isinstance(updated_learning, Mapping):
            return
        if updated_learning == baseline_learning:
            return
        with self._lock:
            if not self._token_is_current(token):
                return
            current_analysis = self._state.setdefault(
                "analysis_data",
                {},
            )
            if not isinstance(current_analysis, dict):
                return
            current_learning = current_analysis.get(
                "skill_learning",
                {},
            )
            merged = _three_way_merge(
                _safe_clone(baseline_learning),
                _safe_clone(current_learning),
                _safe_clone(dict(updated_learning)),
            )
            if isinstance(merged, Mapping):
                current_analysis["skill_learning"] = _safe_clone(dict(merged))
                try:
                    self.save(guard_empty_overwrite=False)
                except Exception:
                    logger.warning(
                        "Background skill-reflection state could not be autosaved.",
                        exc_info=True,
                    )

    def abandon_turn(
        self,
        turn: ConversationTurn,
        *,
        keep_user_message: bool = True,
    ) -> bool:
        """Close a turn that failed to start, optionally retaining its prompt."""
        with self._lock:
            if not self._turn_is_current(turn):
                return False
            if not keep_user_message:
                messages = list(turn.baseline_state.get("messages", []))
                if messages:
                    messages.pop()
                self._state["messages"] = messages
            self._active_turn = None
            self._turn_worker_analysis_base = None
            return True

    def snapshot(self, token: GenerationToken | None = None) -> dict[str, Any]:
        """Return a detached state snapshot."""
        with self._lock:
            self._require_current(token)
            return self._copy_state(self._state)

    @contextmanager
    def locked_state(self, token: GenerationToken | None = None) -> Iterator[dict[str, Any]]:
        """Mutate live state while holding its ownership lock.

        The yielded mapping must not be retained after leaving the context.
        """
        with self._lock:
            self._require_current(token)
            yield self._state

    def replace_state(
        self,
        state: Mapping[str, Any],
        *,
        token: GenerationToken | None = None,
    ) -> bool:
        """Replace state, returning ``False`` for a stale background result."""
        with self._lock:
            if token is not None and not self._token_is_current(token):
                return False
            replacement = self._copy_state(state)
            if self._experiment_id:
                self._apply_experiment_context(replacement, self._experiment_id)
            self._state = replacement
            return True

    def merge_background_result(
        self,
        *,
        baseline: Mapping[str, Any],
        result: Mapping[str, Any],
        token: GenerationToken,
    ) -> bool:
        """Three-way merge a detached job result into the current generation."""
        with self._lock:
            if not self._token_is_current(token):
                return False
            merged = _three_way_merge(
                self._copy_state(baseline),
                self._state,
                self._copy_state(result),
            )
            if not isinstance(merged, Mapping):
                raise TypeError("merged background state must be a mapping")
            replacement = self._copy_state(merged)
            if self._experiment_id:
                self._apply_experiment_context(replacement, self._experiment_id)
            self._state = replacement
            return True

    def update_analysis_data(
        self,
        update: Mapping[str, Any],
        *,
        token: GenerationToken | None = None,
    ) -> bool:
        """Deep-merge analysis data unless the generation is stale."""
        with self._lock:
            if token is not None and not self._token_is_current(token):
                return False
            from core.state_utils import deep_merge_inplace

            analysis_data = self._state.setdefault("analysis_data", {})
            if not isinstance(analysis_data, dict):
                analysis_data = {}
                self._state["analysis_data"] = analysis_data
            deep_merge_inplace(analysis_data, update)
            if self._experiment_id:
                self._apply_experiment_context(self._state, self._experiment_id)
            return True

    def append_message(self, message: Any, *, token: GenerationToken | None = None) -> bool:
        """Append one message unless the generation is stale."""
        with self._lock:
            if token is not None and not self._token_is_current(token):
                return False
            messages = self._state.setdefault("messages", [])
            if not isinstance(messages, list):
                messages = list(messages or [])
                self._state["messages"] = messages
            messages.append(message)
            return True

    def enqueue_prompt(self, text: str) -> QueuedPrompt:
        """Append a non-empty prompt to the active generation's FIFO queue."""
        prompt = str(text or "").strip()
        if not prompt:
            raise ValueError("prompt cannot be empty")
        with self._lock:
            self._prompt_sequence += 1
            queued = QueuedPrompt(
                sequence=self._prompt_sequence,
                text=prompt,
                experiment_id=self._experiment_id,
                generation=self._generation,
                enqueued_at=datetime.now(timezone.utc).isoformat(),
            )
            self._prompt_queue.append(queued)
            return queued

    def dequeue_prompt(self) -> QueuedPrompt | None:
        """Pop the next current-generation prompt, discarding stale entries."""
        with self._lock:
            while self._prompt_queue:
                prompt = self._prompt_queue.popleft()
                if prompt.experiment_id == self._experiment_id and prompt.generation == self._generation:
                    return prompt
            return None

    def queued_prompts(self) -> tuple[QueuedPrompt, ...]:
        with self._lock:
            return tuple(self._prompt_queue)

    def clear_prompts(self) -> int:
        with self._lock:
            count = len(self._prompt_queue)
            self._prompt_queue.clear()
            return count

    def _session_path(self, experiment_id: str | None = None) -> Path:
        target = experiment_id or self._experiment_id
        if not target:
            raise ValueError("no active experiment")
        return self.experiment_manager.get_session_path(target, self.autosave_filename)

    @staticmethod
    def _has_messages(state: Mapping[str, Any]) -> bool:
        return bool(state.get("messages", []) if isinstance(state, Mapping) else [])

    @staticmethod
    def _file_has_messages(path: Path) -> bool:
        if not path.exists():
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return False
        return bool(isinstance(payload, dict) and payload.get("messages"))

    def save(
        self,
        filepath: str | os.PathLike[str] | None = None,
        *,
        guard_empty_overwrite: bool = False,
    ) -> bool:
        """Save a consistent snapshot of the active state.

        ``guard_empty_overwrite`` protects a prior chat from a front end that
        has already cleared its in-memory state during shutdown or switching.
        """
        with self._lock:
            path = Path(filepath).expanduser() if filepath else self._session_path()
            if (
                guard_empty_overwrite
                and not self._has_messages(self._state)
                and self._file_has_messages(path)
            ):
                return False
            save_session(path, self._state)
            if self._experiment_id:
                self.experiment_manager.update_last_accessed(self._experiment_id)
            return True

    def _new_state(self, experiment_id: str, state_factory: StateFactory | None = None) -> dict[str, Any]:
        factory = state_factory or self._state_factory
        state = factory(experiment_id) if factory else self._empty_state()
        if not isinstance(state, Mapping):
            raise TypeError("state_factory must return a mapping")
        result = self._copy_state(state)
        self._apply_experiment_context(result, experiment_id)
        return result

    def _apply_experiment_context(self, state: dict[str, Any], experiment_id: str) -> None:
        context = self.experiment_manager.build_analysis_context(experiment_id)
        analysis_data = state.setdefault("analysis_data", {})
        if not isinstance(analysis_data, dict):
            analysis_data = {}
            state["analysis_data"] = analysis_data
        analysis_data.setdefault("analysis_context", {})
        for key, value in context.items():
            if key == "video_metadata":
                video_metadata = analysis_data.setdefault("video_metadata", {})
                if not isinstance(video_metadata, dict):
                    video_metadata = {}
                    analysis_data["video_metadata"] = video_metadata
                video_metadata["videos_folder"] = value["videos_folder"]
            else:
                analysis_data[key] = value

    @staticmethod
    def _rehydrate_transients(loaded_state: dict[str, Any], initialized_state: Mapping[str, Any]) -> None:
        loaded_analysis = loaded_state.setdefault("analysis_data", {})
        initialized_analysis = initialized_state.get("analysis_data", {})
        if not isinstance(loaded_analysis, dict) or not isinstance(initialized_analysis, Mapping):
            return
        for key in _REHYDRATED_ANALYSIS_DATA_KEYS:
            if key in initialized_analysis:
                try:
                    loaded_analysis[key] = copy.deepcopy(initialized_analysis[key])
                except Exception:
                    loaded_analysis[key] = initialized_analysis[key]

    def switch_experiment(
        self,
        experiment_id: str,
        *,
        autosave_current: bool = True,
        autoload: bool = True,
        state_factory: StateFactory | None = None,
        force_reload: bool = False,
    ) -> ExperimentSwitchResult:
        """Atomically transfer ownership to another experiment."""
        target = str(experiment_id or "").strip()
        if not self.experiment_manager.experiment_exists(target):
            raise ValueError(f"Experiment '{target}' was not found")

        with self._lock:
            if target == self._experiment_id and not force_reload:
                path = self._session_path(target)
                self.experiment_manager.update_last_accessed(target)
                return ExperimentSwitchResult(
                    experiment_id=target,
                    state=self._copy_state(self._state),
                    token=GenerationToken(target, self._generation),
                    session_path=path,
                    autosaved_previous=False,
                    autoloaded=False,
                )

            autosaved = False
            if autosave_current and self._experiment_id:
                autosaved = self.save(guard_empty_overwrite=True)

            initialized = self._new_state(target, state_factory)
            path = self._session_path(target)
            loaded = False
            replacement = initialized
            if autoload and path.exists():
                candidate = load_session(path)
                declared_owner = session_experiment_id(path, candidate, self.experiment_manager)
                if declared_owner and declared_owner != target:
                    raise ValueError(f"Session belongs to experiment '{declared_owner}', not '{target}'")
                replacement = candidate
                self._rehydrate_transients(replacement, initialized)
                self._apply_experiment_context(replacement, target)
                loaded = True

            self._experiment_id = target
            self._state = replacement
            self._generation += 1
            self._active_turn = None
            self._turn_worker_analysis_base = None
            self._maintenance_requested = False
            self._maintenance_spec = None
            self._prompt_queue.clear()
            self.experiment_manager.update_last_accessed(target)
            token = GenerationToken(target, self._generation)
            return ExperimentSwitchResult(
                experiment_id=target,
                state=self._copy_state(replacement),
                token=token,
                session_path=path,
                autosaved_previous=autosaved,
                autoloaded=loaded,
            )

    def load_from_path(
        self,
        session_path: str | os.PathLike[str],
        *,
        autosave_current: bool = True,
        state_factory: StateFactory | None = None,
    ) -> ExperimentSwitchResult:
        """Load a session into its owning experiment and invalidate stale work."""
        path = Path(session_path).expanduser().resolve()
        candidate = load_session(path)
        target = session_experiment_id(path, candidate, self.experiment_manager)
        if not target:
            raise ValueError("This session does not identify an experiment, so it cannot be loaded safely.")
        if not self.experiment_manager.experiment_exists(target):
            raise ValueError(
                f"Session belongs to experiment '{target}', but that experiment folder was not found."
            )

        with self._lock:
            autosaved = False
            if autosave_current and self._experiment_id and target != self._experiment_id:
                autosaved = self.save(guard_empty_overwrite=True)
            initialized = self._new_state(target, state_factory)
            self._rehydrate_transients(candidate, initialized)
            self._apply_experiment_context(candidate, target)
            self._experiment_id = target
            self._state = candidate
            self._generation += 1
            self._active_turn = None
            self._turn_worker_analysis_base = None
            self._prompt_queue.clear()
            self.experiment_manager.update_last_accessed(target)
            token = GenerationToken(target, self._generation)
            return ExperimentSwitchResult(
                experiment_id=target,
                state=self._copy_state(candidate),
                token=token,
                session_path=path,
                autosaved_previous=autosaved,
                autoloaded=True,
            )


__all__ = [
    "ConversationTurn",
    "ExperimentSwitchResult",
    "GenerationToken",
    "QueuedPrompt",
    "SESSION_VERSION",
    "SessionRuntime",
    "StaleGenerationError",
    "TRANSIENT_ANALYSIS_DATA_KEYS",
    "clean_incomplete_tool_sequences",
    "dicts_to_messages",
    "load_session",
    "messages_to_dicts",
    "save_session",
    "session_experiment_id",
]
