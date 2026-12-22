"""Responsive interactive terminal application for BehaveAgent."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from langchain_core.messages import HumanMessage

from behaveagent_cli.commands import (
    COMMAND_ARGUMENT_OPTIONS,
    COMMAND_EXAMPLES,
    COMMAND_GROUPS,
    COMMAND_HELP,
    COMMAND_SUMMARIES,
    ParsedCommand,
    command_completion_candidates,
    literal_prompt,
    parse_command,
    parse_discovery_arguments,
)
from behaveagent_cli.configuration_commands import (
    GLOBAL_ONLY_SETTINGS as GLOBAL_ONLY_SETTINGS,
)
from behaveagent_cli.configuration_commands import (
    PRELOAD_GLOBAL_SETTINGS as PRELOAD_GLOBAL_SETTINGS,
)
from behaveagent_cli.configuration_commands import (
    PROVIDER_DEFAULT_SETTING_KEYS as PROVIDER_DEFAULT_SETTING_KEYS,
)
from behaveagent_cli.configuration_commands import ConfigurationCommandsMixin
from behaveagent_cli.library_commands import LibraryCommandsMixin
from behaveagent_cli.render import (
    CLI_PROMPT_FRAGMENTS,
    CLI_PROMPT_TEXT,
    TerminalRenderer,
)
from behaveagent_cli.reviews import ReviewCommandsMixin
from core.agent_runtime import (
    RunOutcome,
    RuntimeEvent,
    discovery_config_from_settings,
    run_anchor_review_resume,
    run_discovery,
    run_turn,
    user_facing_runtime_error,
)
from core.experiment_data import (
    experiment_mention_inventory,
    import_and_register,
    is_video_path,
    prompt_with_experiment_mentions,
    register_data_file,
    register_video,
    resolve_experiment_mentions,
)
from core.experiments import ExperimentManager
from core.review_queue import (
    ReviewLease,
    ReviewQueue,
    ReviewQueueError,
)
from core.runtime_settings import (
    JsonSettingsStore,
    LayeredSettings,
    apply_runtime_settings,
    build_runtime_analysis_data,
    default_user_settings_path,
    repository_config_env_path,
)
from core.session_runtime import (
    ConversationTurn,
    GenerationToken,
    SessionRuntime,
)
from core.state_utils import (
    clear_pending_action,
    get_pending_action,
)
from core.tracking_progress import capture_tracking_progress

REPO_ROOT = Path(__file__).resolve().parents[1]


def _stream_is_terminal(stream: Any) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, OSError):
        return False


def _colored_cli_prompt_enabled(
    *,
    no_color: bool,
    environ: Any = None,
    input_stream: Any = None,
    output_stream: Any = None,
) -> bool:
    """Return whether prompt_toolkit should render the branded color prompt."""
    environment = os.environ if environ is None else environ
    if no_color or "NO_COLOR" in environment:
        return False
    if str(environment.get("TERM") or "").strip().lower() == "dumb":
        return False
    stdin = sys.stdin if input_stream is None else input_stream
    stdout = sys.stdout if output_stream is None else output_stream
    return _stream_is_terminal(stdin) and _stream_is_terminal(stdout)


def _cli_prompt_message(*, color_enabled: bool) -> str | list[tuple[str, str]]:
    if not color_enabled:
        return CLI_PROMPT_TEXT
    return list(CLI_PROMPT_FRAGMENTS)


@dataclass
class JobInfo:
    id: int
    kind: str
    description: str
    status: str
    token: GenerationToken
    baseline_state: dict[str, Any]
    turn: ConversationTurn | None
    cancel_event: threading.Event
    skip_event: threading.Event
    started_at: float
    thread: threading.Thread | None = None
    review_id: str | None = None
    review_action_type: str | None = None
    review_queue: ReviewQueue | None = None
    review_lease: ReviewLease | None = None


class BehaveAgentCLI(ConfigurationCommandsMixin, LibraryCommandsMixin, ReviewCommandsMixin):
    """Stateful terminal front end over the same graph and tracking runtime."""

    def __init__(
        self,
        *,
        experiment_id: str | None = None,
        experiments_dir: str | os.PathLike[str] | None = None,
        settings_path: str | os.PathLike[str] | None = None,
        model: str | None = None,
        runtime: str | None = None,
        codex_model: str | None = None,
        no_color: bool = False,
        auto_open_reviews: bool | None = None,
        renderer: TerminalRenderer | None = None,
    ):
        store = JsonSettingsStore(settings_path or default_user_settings_path())
        self.settings = LayeredSettings(store)
        initial_settings = self.settings.as_dict()
        self.renderer = renderer or TerminalRenderer(
            no_color=no_color,
            show_tool_details=bool(initial_settings.get("cli/show_tool_details", False)),
            render_markdown=bool(initial_settings.get("cli/render_markdown", True)),
        )
        self._no_color = bool(no_color or getattr(self.renderer, "no_color", False))
        configured_experiments = experiments_dir or initial_settings.get(
            "paths/sessions", "conversation_histories"
        )
        configured_path = Path(str(configured_experiments)).expanduser()
        if not configured_path.is_absolute():
            configured_path = REPO_ROOT / configured_path
        self.experiment_manager = ExperimentManager(configured_path)
        self.config_env_path = repository_config_env_path()
        selected = self._ensure_initial_experiment(experiment_id)
        self.session = SessionRuntime(
            self.experiment_manager,
            experiment_id=None,
            autosave_filename=str(initial_settings.get("session/autosave_filename", "autosave.json")),
            state_factory=self._new_experiment_state,
        )
        result = self.session.switch_experiment(
            selected,
            autosave_current=False,
            autoload=bool(self.settings.get("session/autoload_enabled", True)),
        )
        self._adopt_loaded_session_settings(result.state)
        # Explicit command-line arguments win over an autoloaded session.
        if model:
            self.settings.set("model/current", model)
        if runtime:
            self.settings.set(
                "agent/runtime",
                ("codex_subscription" if str(runtime).strip().lower() == "codex" else "direct_api"),
            )
        if codex_model is not None:
            self.settings.set("codex/model", str(codex_model).strip())
        if auto_open_reviews is not None:
            self.settings.set("cli/auto_open_reviews", auto_open_reviews)
        self._refresh_runtime_settings_in_state()

        self._job_lock = threading.RLock()
        self._job_condition = threading.Condition(self._job_lock)
        self._active_job: JobInfo | None = None
        self._job_counter = 0
        self._shutdown = threading.Event()
        self._closing = threading.Event()
        self._handled_terminal_reviews: set[str] = set()
        self._opened_review_ids: set[str] = set()
        self._last_artifacts: list[dict[str, Any]] = []
        self._review_watcher = threading.Thread(
            target=self._watch_reviews,
            name="behaveagent-review-watcher",
            daemon=True,
        )
        self._review_watcher.start()

    # Setup
    def _ensure_initial_experiment(self, requested: str | None) -> str:
        if requested:
            selected = str(requested).strip()
            if not self.experiment_manager.experiment_exists(selected):
                self.experiment_manager.create_experiment(selected, selected)
            return selected
        existing = self.experiment_manager.list_experiments()
        if existing:
            return str(existing[0]["id"])
        selected = "terminal"
        suffix = 1
        while self.experiment_manager.experiment_exists(selected):
            suffix += 1
            selected = f"terminal-{suffix}"
        self.experiment_manager.create_experiment(
            selected,
            "Terminal session",
            "Created by the BehaveAgent interactive CLI.",
        )
        return selected

    def _new_experiment_state(self, experiment_id: str) -> dict[str, Any]:
        root = self.experiment_manager.ensure_experiment_structure(experiment_id)
        base_settings = self.settings.global_store.as_dict(include_defaults=True)
        analysis = build_runtime_analysis_data(
            experiment_root=root,
            experiment_id=experiment_id,
            settings=base_settings,
        )
        analysis["runtime_setting_overrides"] = {}
        return {"messages": [], "analysis_data": analysis}

    def _adopt_loaded_session_settings(self, state: dict[str, Any]) -> None:
        analysis = state.get("analysis_data", {}) if isinstance(state, dict) else {}
        overrides = analysis.get("runtime_setting_overrides")
        self.settings.replace_session_overrides(
            {
                str(key): value
                for key, value in (overrides.items() if isinstance(overrides, dict) else ())
                if str(key) not in GLOBAL_ONLY_SETTINGS
            }
        )

    def _refresh_runtime_settings_in_state(self) -> None:
        effective_settings = self.settings.as_dict()
        with self.session.locked_state() as state:
            analysis = state.setdefault("analysis_data", {})
            apply_runtime_settings(
                analysis,
                effective_settings,
                model=str(effective_settings.get("model/current") or ""),
            )
            analysis["runtime_setting_overrides"] = dict(self.settings.session_overrides)
        self.session.autosave_filename = str(
            effective_settings.get("session/autosave_filename", "autosave.json")
        )
        if hasattr(self.renderer, "show_tool_details"):
            self.renderer.show_tool_details = bool(self.settings.get("cli/show_tool_details", False))
        if hasattr(self.renderer, "render_markdown"):
            self.renderer.render_markdown = bool(self.settings.get("cli/render_markdown", True))

    def _autosave(
        self,
        *,
        guard_empty_overwrite: bool = True,
        required: bool = False,
    ) -> bool:
        enabled = bool(self.settings.get("session/autosave_enabled", True))
        if not enabled and not required:
            return False
        try:
            saved = self.session.save(guard_empty_overwrite=guard_empty_overwrite)
            if required and not saved:
                raise OSError("The required session commit was blocked by the empty-state guard.")
            return bool(saved)
        except Exception as exc:
            self.renderer.warning(f"Autosave failed: {exc}")
            if required:
                raise
            return False

    def _handle_turn_runtime_event(
        self,
        turn: ConversationTurn,
        event: RuntimeEvent,
    ) -> None:
        """Commit shared conversation events before rendering them."""
        changed = False
        if event.kind == "message":
            message = event.data.get("message")
            if message is not None:
                changed = self.session.apply_turn_message(turn, message)
        elif event.kind == "state":
            analysis_data = event.data.get("analysis_data")
            if isinstance(analysis_data, dict):
                changed = self.session.apply_turn_analysis(
                    turn,
                    analysis_data,
                )
        if changed and event.kind == "message":
            self._autosave()
        self._handle_job_runtime_event(event)

    def _handle_job_runtime_event(self, event: RuntimeEvent) -> None:
        """Render user-facing job activity while keeping completion silent."""
        if event.kind == "status":
            if event.text == "Processing your request":
                event = RuntimeEvent(
                    kind="status",
                    text="Working",
                    data=event.data,
                )
            elif event.text == "Analysis complete":
                return
        # Runtime completion precedes the durable session commit. The finished
        # event still clears renderer state after that commit, but is not shown.
        if event.kind != "finished":
            self.renderer.runtime_event(event)

    def _handle_tracking_progress(self, payload: dict[str, Any]) -> None:
        """Render structured tracking progress without stdout protocol text."""
        self._handle_job_runtime_event(RuntimeEvent(kind="progress", data=dict(payload)))

    # Jobs
    def active_job(self) -> JobInfo | None:
        with self._job_lock:
            return self._active_job

    def submit_prompt(self, text: str) -> None:
        prompt = str(text or "").strip()
        if not prompt:
            return
        prompt = self._prepare_prompt_mentions(prompt)
        with self._job_lock:
            if self._closing.is_set() or self._shutdown.is_set():
                self.renderer.warning("BehaveAgent is shutting down; the prompt was not queued.")
                return
            if self._active_job is not None or self._anchor_review_blocked():
                queued = self.session.enqueue_prompt(prompt)
                self.renderer.print(
                    f"Queued prompt #{queued.sequence}; it will run when the current job/review finishes.",
                    style="yellow",
                )
                return
            self._start_prompt_job(prompt)

    def _experiment_mention_inventory(self) -> dict[str, str]:
        state = self.session.snapshot()
        return experiment_mention_inventory(
            state.get("analysis_data", {}),
            experiment_root=self.experiment_manager.get_experiment_path(self.session.experiment_id),
        )

    def _prepare_prompt_mentions(self, prompt: str) -> str:
        """Resolve and register CLI ``@`` references before starting a turn."""
        experiment_root = self.experiment_manager.get_experiment_path(self.session.experiment_id)
        registered = False
        with self.session.locked_state() as state:
            analysis = state.setdefault("analysis_data", {})
            paths = resolve_experiment_mentions(
                prompt,
                analysis,
                experiment_root=experiment_root,
            )
            for path in paths:
                if not os.path.isfile(path):
                    continue
                if is_video_path(path):
                    register_video(analysis, path)
                else:
                    register_data_file(
                        analysis,
                        path,
                        created_by="chat_mention",
                    )
                registered = True
        if registered:
            self._autosave()
        return prompt_with_experiment_mentions(prompt, paths)

    def _next_job(
        self,
        *,
        kind: str,
        description: str,
        token: GenerationToken,
        baseline_state: dict[str, Any],
        turn: ConversationTurn | None = None,
        review_id: str | None = None,
        review_action_type: str | None = None,
        review_queue: ReviewQueue | None = None,
        review_lease: ReviewLease | None = None,
        worker: Callable[[JobInfo], None] | None = None,
        thread_name: str | None = None,
    ) -> JobInfo:
        """Create a job and, for production jobs, publish/start it atomically."""
        with self._job_lock:
            if self._active_job is not None:
                raise RuntimeError("An agent/GPU job is already active.")
            if self._closing.is_set() or self._shutdown.is_set():
                raise RuntimeError("BehaveAgent is shutting down.")
            self._job_counter += 1
            job = JobInfo(
                id=self._job_counter,
                kind=kind,
                description=description,
                status="running",
                token=token,
                baseline_state=baseline_state,
                turn=turn,
                cancel_event=threading.Event(),
                skip_event=threading.Event(),
                started_at=time.monotonic(),
                review_id=review_id,
                review_action_type=review_action_type,
                review_queue=review_queue,
                review_lease=review_lease,
            )
            self._active_job = job
            if worker is not None:
                thread = threading.Thread(
                    target=worker,
                    args=(job,),
                    name=thread_name or f"behaveagent-{kind}-{job.id}",
                    daemon=False,
                )
                job.thread = thread
                try:
                    thread.start()
                except BaseException:
                    job.thread = None
                    if self._active_job is job:
                        self._active_job = None
                    self._job_condition.notify_all()
                    raise
            return job

    def _start_prompt_job(
        self,
        prompt: str,
        *,
        review_queue: ReviewQueue | None = None,
        review_manifest: dict[str, Any] | None = None,
        review_action_type: str | None = None,
    ) -> bool:
        lease: ReviewLease | None = None
        turn: ConversationTurn | None = None
        with self._job_lock:
            if self._active_job is not None:
                raise RuntimeError("An agent/GPU job is already active.")
            if self._closing.is_set() or self._shutdown.is_set():
                raise RuntimeError("BehaveAgent is shutting down.")
            if review_manifest is not None:
                if review_queue is None:
                    raise ValueError("A review queue is required for review continuation.")
                lease = review_queue.claim_resume(
                    str(review_manifest["id"]),
                    expected_revision=int(review_manifest["revision"]),
                    actor="behaveagent-cli",
                )
                if lease is None:
                    self.renderer.warning(f"Review {review_manifest['id']} is already being resumed.")
                    return False
                review_manifest = lease.manifest
                review_action_type = review_action_type or str(review_manifest.get("action_type") or "")
            try:
                token = self.session.capture_generation()
                turn = self.session.begin_turn(
                    HumanMessage(content=prompt),
                    token=token,
                )
                self._autosave()
                snapshot = turn.baseline_state
                run_settings = self.settings.as_dict()
                run_settings["frontend/kind"] = "cli"
                run_model = str(run_settings.get("model/current") or "")
                analysis = apply_runtime_settings(
                    snapshot.setdefault("analysis_data", {}),
                    run_settings,
                    model=run_model,
                )

                def work(active_job: JobInfo) -> None:
                    try:
                        with capture_tracking_progress(
                            self._handle_tracking_progress,
                            verbose_diagnostics=bool(
                                run_settings.get(
                                    "tracking/verbose_diagnostics",
                                    False,
                                )
                            ),
                        ):
                            outcome = run_turn(
                                snapshot.get("messages", []),
                                analysis,
                                model=run_model,
                                settings=run_settings,
                                sink=lambda event: self._handle_turn_runtime_event(
                                    turn,
                                    event,
                                ),
                                cancel_event=active_job.cancel_event,
                                skip_video_event=active_job.skip_event,
                                recursion_limit=int(run_settings.get("agent/recursion_limit", 400)),
                            )
                    except (Exception, SystemExit) as exc:
                        outcome = self._failed_outcome(exc, analysis)
                    self._complete_job(active_job, outcome)

                self._next_job(
                    kind="turn",
                    description=prompt[:100],
                    token=token,
                    baseline_state=snapshot,
                    turn=turn,
                    review_id=(str(review_manifest["id"]) if review_manifest is not None else None),
                    review_action_type=review_action_type,
                    review_queue=review_queue,
                    review_lease=lease,
                    worker=work,
                    thread_name=f"behaveagent-turn-{self._job_counter + 1}",
                )
            except BaseException as exc:
                if turn is not None:
                    self.session.abandon_turn(
                        turn,
                        keep_user_message=True,
                    )
                if lease is not None:
                    try:
                        if review_queue is not None:
                            current = review_queue.get(lease.review_id)
                            if current.get("status") == "resuming":
                                review_queue.fail(
                                    lease.review_id,
                                    expected_revision=int(current["revision"]),
                                    actor="behaveagent-cli",
                                    error=f"worker start failed: {exc}",
                                )
                    except ReviewQueueError:
                        pass
                    finally:
                        lease.release()
                raise
        return True

    def _start_discovery_job(
        self,
        goal: str,
        *,
        profile: str = "",
        parallel_analyses: int | None = None,
        dataset_memory: bool | None = None,
        validation_mode: str | None = None,
        resume_run_dir: str = "",
        confirm_goal_change: bool = False,
    ) -> JobInfo:
        with self._job_lock:
            if self._active_job is not None:
                raise RuntimeError("A job is already active.")
            token = self.session.capture_generation()
            snapshot = self.session.snapshot(token)
            run_settings = self.settings.as_dict()
            run_settings["frontend/kind"] = "cli"
            if profile:
                run_settings["discovery/profile"] = profile
            if parallel_analyses is not None:
                run_settings["discovery/parallel_analyses"] = parallel_analyses
            if dataset_memory is not None:
                run_settings["discovery/dataset_memory"] = dataset_memory
            if validation_mode is not None:
                run_settings["discovery/validation_mode"] = validation_mode
            run_model = str(run_settings.get("model/current") or "")
            analysis = apply_runtime_settings(
                snapshot.setdefault("analysis_data", {}),
                run_settings,
                model=run_model,
            )
            if resume_run_dir and not goal:
                from core.discovery import load_discovery_run_state

                resumed_state = load_discovery_run_state(resume_run_dir)
                goal = str((resumed_state.get("config") or {}).get("goal") or "")
            config = discovery_config_from_settings(
                run_settings,
                goal=goal,
                parallel_analyses_override=parallel_analyses,
            )

            def work(active_job: JobInfo) -> None:
                try:
                    with capture_tracking_progress(
                        self._handle_tracking_progress,
                        verbose_diagnostics=bool(
                            run_settings.get(
                                "tracking/verbose_diagnostics",
                                False,
                            )
                        ),
                    ):
                        outcome = run_discovery(
                            analysis,
                            model=run_model,
                            settings=run_settings,
                            config=config,
                            sink=self._handle_job_runtime_event,
                            cancel_event=active_job.cancel_event,
                            skip_video_event=active_job.skip_event,
                            recursion_limit=int(run_settings.get("agent/recursion_limit", 400)),
                            resume_run_dir=resume_run_dir or None,
                            confirm_goal_change=confirm_goal_change,
                        )
                except (Exception, SystemExit) as exc:
                    outcome = self._failed_outcome(exc, analysis)
                self._complete_job(active_job, outcome)

            return self._next_job(
                kind="discovery",
                description=config.goal,
                token=token,
                baseline_state=snapshot,
                worker=work,
                thread_name=(f"behaveagent-discovery-{self._job_counter + 1}"),
            )

    def _start_review_resume_job(
        self,
        queue: ReviewQueue,
        manifest: dict[str, Any],
    ) -> bool:
        lease: ReviewLease | None = None
        with self._job_lock:
            if self._active_job is not None:
                return False
            if self._closing.is_set() or self._shutdown.is_set():
                return False
            review_id = str(manifest["id"])
            action_type = str(manifest.get("action_type") or "anchor_review")
            snapshot = self.session.snapshot()
            try:
                current_queue = ReviewQueue.from_analysis_data(snapshot.get("analysis_data", {}))
            except (TypeError, ValueError, OSError):
                return False
            if current_queue.root != queue.root:
                return False
            manifest = queue.get(review_id)
            source_request = manifest.get("request") or {}
            analysis = snapshot.get("analysis_data", {})
            pending_request = get_pending_action(analysis, action_type)
            commits = analysis.get("review_continuation_commits")
            commit_record = commits.get(review_id) if isinstance(commits, dict) else None
            try:
                commit_revision_matches = int(commit_record.get("resume_revision", -1)) == int(
                    manifest.get("revision", -2)
                )
            except (AttributeError, TypeError, ValueError):
                commit_revision_matches = False
            committed = (
                isinstance(commit_record, dict)
                and bool(commit_record.get("resolved"))
                and str(commit_record.get("action_type") or "") == action_type
                and commit_revision_matches
                and pending_request != source_request
            )
            if manifest.get("status") == "resuming" and (
                committed or (pending_request is not None and pending_request != source_request)
            ):
                recovery_lease = queue.claim_resume(
                    review_id,
                    expected_revision=int(manifest["revision"]),
                    actor="behaveagent-cli-recovery",
                )
                if recovery_lease is None:
                    return False
                try:
                    queue.mark_resumed(
                        review_id,
                        expected_revision=int(recovery_lease.manifest["revision"]),
                        actor="behaveagent-cli-recovery",
                        result={
                            "status": "recovered_after_session_commit",
                            "commit_record_found": committed,
                        },
                    )
                finally:
                    recovery_lease.release()
                self._sync_pending_reviews()
                return False
            if manifest.get("status") == "resuming" and pending_request is None:
                # The process died after claiming but before committing a
                # result. Reconstruct the exact source gate and safely rerun.
                with self.session.locked_state() as state:
                    current_analysis = state.setdefault("analysis_data", {})
                    pending_actions = current_analysis.setdefault("pending_actions", {})
                    if not isinstance(pending_actions, dict):
                        pending_actions = {}
                        current_analysis["pending_actions"] = pending_actions
                    pending_actions[action_type] = dict(source_request)
                try:
                    self._autosave(
                        guard_empty_overwrite=False,
                        required=True,
                    )
                except BaseException:
                    with self.session.locked_state() as state:
                        current_analysis = state.setdefault("analysis_data", {})
                        if (
                            get_pending_action(
                                current_analysis,
                                action_type,
                            )
                            == source_request
                        ):
                            clear_pending_action(
                                current_analysis,
                                action_type,
                            )
                    raise
                snapshot = self.session.snapshot()
                pending_request = get_pending_action(
                    snapshot.get("analysis_data", {}),
                    action_type,
                )
            if pending_request != source_request:
                return False
            bindings = snapshot.get("analysis_data", {}).get("review_manifest_bindings")
            if not isinstance(bindings, dict) or str(bindings.get(action_type) or "") != review_id:
                return False
            lease = queue.claim_resume(
                review_id,
                expected_revision=int(manifest["revision"]),
                actor="behaveagent-cli",
            )
            if lease is None:
                return False
            try:
                request = queue.build_resume_request(review_id)
                token = self.session.capture_generation()
                snapshot = self.session.snapshot(token)

                def work(active_job: JobInfo) -> None:
                    try:
                        with capture_tracking_progress(
                            self._handle_tracking_progress,
                            verbose_diagnostics=bool(
                                self.settings.get(
                                    "tracking/verbose_diagnostics",
                                    False,
                                )
                            ),
                        ):
                            outcome = run_anchor_review_resume(
                                snapshot.get("analysis_data", {}),
                                request,
                                retry_request=lease.manifest.get("request") or {},
                                sink=self._handle_job_runtime_event,
                                cancel_event=active_job.cancel_event,
                                skip_video_event=active_job.skip_event,
                            )
                    except (Exception, SystemExit) as exc:
                        outcome = self._failed_outcome(exc, snapshot.get("analysis_data", {}))
                    self._complete_job(active_job, outcome)

                self._next_job(
                    kind="review_resume",
                    description=f"Resume {review_id}",
                    token=token,
                    baseline_state=snapshot,
                    review_id=review_id,
                    review_action_type=action_type,
                    review_queue=queue,
                    review_lease=lease,
                    worker=work,
                    thread_name=(f"behaveagent-review-{self._job_counter + 1}"),
                )
            except BaseException as exc:
                try:
                    current = queue.get(review_id)
                    if current.get("status") == "resuming":
                        queue.fail(
                            review_id,
                            expected_revision=int(current["revision"]),
                            actor="behaveagent-cli",
                            error=str(exc),
                        )
                finally:
                    lease.release()
                raise
        return True

    def _failed_outcome(self, exc: BaseException, analysis: dict[str, Any]) -> RunOutcome:
        """Report an error the runtime did not handle itself; it would otherwise end silently."""
        error = user_facing_runtime_error(exc) or type(exc).__name__
        self.renderer.error(error)
        return RunOutcome(status="error", messages=[], analysis_data=analysis, elapsed_s=0.0, error=error)

    def _complete_job(
        self,
        job: JobInfo,
        outcome: RunOutcome,
    ) -> None:
        job.status = outcome.status
        merged = False
        try:
            result_analysis = outcome.analysis_data
            if (
                job.review_queue is not None
                and job.review_id
                and job.review_action_type
                and outcome.status in {"cancelled", "error"}
            ):
                try:
                    canonical = job.review_queue.get(job.review_id).get("request")
                    if isinstance(canonical, dict):
                        pending_actions = result_analysis.setdefault("pending_actions", {})
                        if not isinstance(pending_actions, dict):
                            pending_actions = {}
                            result_analysis["pending_actions"] = pending_actions
                        pending_actions[job.review_action_type] = dict(canonical)
                except ReviewQueueError:
                    pass
            if (
                job.review_id
                and job.review_queue is not None
                and job.review_action_type
                and outcome.status in {"success", "blocked"}
            ):
                try:
                    source_request = job.review_queue.get(job.review_id).get("request")
                except ReviewQueueError:
                    source_request = None
                pending_after = get_pending_action(
                    result_analysis,
                    job.review_action_type,
                )
                resolved = job.review_action_type == "anchor_review" or (
                    isinstance(source_request, dict) and pending_after != source_request
                )
                if resolved:
                    commits = result_analysis.setdefault("review_continuation_commits", {})
                    if not isinstance(commits, dict):
                        commits = {}
                        result_analysis["review_continuation_commits"] = commits
                    commits[job.review_id] = {
                        "action_type": job.review_action_type,
                        "status": outcome.status,
                        "resolved": True,
                        "resume_revision": int(job.review_lease.manifest["revision"]),
                        "completed_at": (datetime.now().astimezone().isoformat()),
                    }
            current_settings = self.settings.as_dict()
            apply_runtime_settings(
                result_analysis,
                current_settings,
                model=str(current_settings.get("model/current") or ""),
            )
            result_analysis["runtime_setting_overrides"] = dict(self.settings.session_overrides)
            if job.turn is not None:
                merged = self.session.complete_turn(
                    job.turn,
                    messages=outcome.messages,
                    analysis_data=result_analysis,
                    status=outcome.status,
                    maintenance=outcome.maintenance,
                )
            else:
                result_messages = list(job.baseline_state.get("messages", []))
                result_messages.extend(outcome.messages)
                merged = self.session.merge_background_result(
                    baseline=job.baseline_state,
                    result={
                        "messages": result_messages,
                        "analysis_data": result_analysis,
                    },
                    token=job.token,
                )
            if merged:
                # Persist the worker result/commit marker before transitioning
                # its durable review. A restart can then reconcile either side
                # of this two-store commit.
                if job.review_queue is not None and job.review_id:
                    self._autosave(
                        guard_empty_overwrite=False,
                        required=True,
                    )
            else:
                self.renderer.warning(f"Discarded late result from job {job.id}; the experiment changed.")

            if job.review_queue is not None and job.review_id:
                self._finalize_review_job(job, outcome, merged=merged)
            if merged:
                # Finalize the previous review first. Otherwise a newly blocked
                # request with the same fingerprint deduplicates against the
                # still-resuming old manifest and disappears when it is marked
                # resumed.
                self._sync_pending_reviews()
                self._autosave()
                self.renderer.runtime_event(
                    RuntimeEvent(
                        kind="finished",
                        data={"status": outcome.status},
                    )
                )
        except Exception as exc:
            if job.turn is not None:
                self.session.abandon_turn(
                    job.turn,
                    keep_user_message=True,
                )
            self.renderer.error(f"Could not merge job {job.id}: {exc}")
            if job.review_queue is not None and job.review_id:
                try:
                    current = job.review_queue.get(job.review_id)
                    if current.get("status") == "resuming" and self.session.is_current(job.token):
                        canonical = current.get("request")
                        if job.review_action_type and isinstance(canonical, dict):
                            with self.session.locked_state(job.token) as state:
                                analysis = state.setdefault("analysis_data", {})
                                pending = analysis.setdefault("pending_actions", {})
                                if not isinstance(pending, dict):
                                    pending = {}
                                    analysis["pending_actions"] = pending
                                pending[job.review_action_type] = dict(canonical)
                                commits = analysis.get("review_continuation_commits")
                                if isinstance(commits, dict):
                                    commits.pop(job.review_id, None)
                            self._autosave(guard_empty_overwrite=False)
                    if current.get("status") == "resuming":
                        job.review_queue.fail(
                            job.review_id,
                            expected_revision=int(current["revision"]),
                            actor="behaveagent-cli",
                            error=f"result merge failed: {exc}",
                        )
                except ReviewQueueError as review_exc:
                    self.renderer.warning(f"Could not finalize review record: {review_exc}")
        finally:
            stop_working = getattr(self.renderer, "stop_working", None)
            if callable(stop_working):
                stop_working()
            if job.review_lease is not None:
                job.review_lease.release()
            with self._job_lock:
                if self._active_job is job:
                    self._active_job = None
            try:
                self._start_next_queued_prompt()
            finally:
                with self._job_condition:
                    self._job_condition.notify_all()

    def _finalize_review_job(
        self,
        job: JobInfo,
        outcome: RunOutcome,
        *,
        merged: bool,
    ) -> None:
        queue = job.review_queue
        if queue is None or not job.review_id:
            return
        try:
            current = queue.get(job.review_id)
            if current.get("status") != "resuming":
                raise ReviewQueueError(
                    f"Review {job.review_id} is no longer owned by this continuation "
                    f"(status={current.get('status')!r})."
                )
            error: str | None = None
            if not merged:
                error = "The active experiment changed before continuation completed."
            elif outcome.status not in {"success", "blocked"}:
                error = outcome.error or f"review continuation {outcome.status}"
            elif job.review_action_type and job.review_action_type != "anchor_review":
                request = current.get("request") or {}
                pending = get_pending_action(
                    self.session.snapshot().get("analysis_data", {}),
                    job.review_action_type,
                )
                if pending == request:
                    error = (
                        f"The {job.review_action_type} gate remained pending after the requested decision."
                    )
            if error:
                queue.fail(
                    job.review_id,
                    expected_revision=int(current["revision"]),
                    actor="behaveagent-cli",
                    error=error,
                )
            else:
                queue.mark_resumed(
                    job.review_id,
                    expected_revision=int(current["revision"]),
                    actor="behaveagent-cli",
                    result={"status": outcome.status},
                )
        except ReviewQueueError as exc:
            self.renderer.warning(f"Could not finalize review record: {exc}")

    def _start_next_queued_prompt(self) -> None:
        with self._job_lock:
            if self._closing.is_set() or self._shutdown.is_set() or self._active_job is not None:
                return
            if self._anchor_review_blocked():
                return
            if self._pending_tracking_model_gate() is not None:
                return
            queued = self.session.dequeue_prompt()
            if queued is not None:
                self._start_prompt_job(queued.text)

    def _spawn_sidecar(self, *args: str) -> None:
        subprocess.Popen(
            [sys.executable, "-m", "behaveagent_qt.sidecar", *args],
            cwd=str(REPO_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

    # Commands
    def execute_command(self, parsed: ParsedCommand) -> bool:
        name, args = parsed.name, list(parsed.args)
        aliases = {"exit": "quit", "stop": "cancel"}
        name = aliases.get(name, name)
        handler = getattr(self, f"_cmd_{name.replace('-', '_')}", None)
        if handler is None:
            suggestions = [command for command in COMMAND_HELP if command.startswith(name[:2])]
            suffix = f" Did you mean: {', '.join('/' + item for item in suggestions)}?" if suggestions else ""
            self.renderer.error(f"Unknown command /{name}.{suffix}")
            return True
        try:
            result = handler(args)
            return True if result is None else bool(result)
        except Exception as exc:
            self.renderer.error(str(exc))
            return True

    def _cmd_help(self, args: list[str]) -> None:
        if args:
            name = args[0].lstrip("/")
            if name not in COMMAND_HELP:
                raise ValueError(f"Unknown command /{name}")
            self.renderer.heading(f"/{name}")
            self.renderer.print(COMMAND_HELP[name])
            for option, description in COMMAND_ARGUMENT_OPTIONS.get((name,), {}).items():
                if name != "help":
                    self.renderer.print(f"  {option:<22} {description}")
            for index, example in enumerate(COMMAND_EXAMPLES.get(name, ())):
                self.renderer.print(("Example: " if index == 0 else "         ") + example)
            return
        self.renderer.heading("BehaveAgent commands")
        for group, names in COMMAND_GROUPS.items():
            self.renderer.print(f"\n{group}", style="bold")
            for name in names:
                self.renderer.print(f"  /{name:<17}{COMMAND_SUMMARIES.get(name, COMMAND_HELP[name])}")
        self.renderer.print(
            "\nType a question to start an analysis. `/help COMMAND` shows options and examples."
        )
        self.renderer.print("Use `//text` to send a prompt that begins with `/`.", style="dim")

    def _cmd_experiment(self, args: list[str]) -> None:
        action = args[0].lower() if args else "show"
        if action == "list":
            self.renderer.table(
                ["ID", "Name", "Last accessed"],
                [
                    [item["id"], item["name"], item.get("last_accessed", "")]
                    for item in self.experiment_manager.list_experiments()
                ],
            )
            return
        if action == "show":
            experiment_id = self.session.experiment_id
            metadata = self.experiment_manager.get_experiment_metadata(experiment_id)
            self.renderer.table(
                ["Field", "Value"],
                [
                    ["id", experiment_id],
                    ["name", metadata.get("name", experiment_id)],
                    ["description", metadata.get("description", "")],
                    ["path", self.experiment_manager.get_experiment_path(experiment_id)],
                ],
            )
            return
        with self._job_lock:
            if self._active_job is not None:
                raise RuntimeError("Cancel and let the active job finish before switching experiments.")
            if action == "new":
                if len(args) < 2:
                    raise ValueError("Usage: /experiment new ID [NAME]")
                experiment_id = args[1]
                name = " ".join(args[2:]) or experiment_id
                self.experiment_manager.create_experiment(experiment_id, name)
                action = "use"
                args = ["use", experiment_id]
            if action == "use":
                if len(args) < 2:
                    raise ValueError("Usage: /experiment use ID")
                result = self.session.switch_experiment(
                    args[1],
                    autosave_current=True,
                    autoload=bool(self.settings.get("session/autoload_enabled", True)),
                )
                self._adopt_loaded_session_settings(result.state)
                self._refresh_runtime_settings_in_state()
                self._handled_terminal_reviews.clear()
                self._opened_review_ids.clear()
                self.renderer.success(
                    f"Using experiment {result.experiment_id}"
                    + (" (autoloaded)" if result.autoloaded else "")
                )
                self._sync_pending_reviews()
                return
        raise ValueError("Usage: /experiment list|show|new|use")

    def _cmd_save(self, args: list[str]) -> None:
        path = Path(" ".join(args)).expanduser() if args else None
        self.session.save(path)
        self.renderer.success(f"Saved {path or self.session.experiment_id}.")

    def _cmd_load(self, args: list[str]) -> None:
        if not args:
            raise ValueError("Usage: /load PATH")
        with self._job_lock:
            if self._active_job is not None:
                raise RuntimeError("Cancel and let the active job finish before loading a session.")
            result = self.session.load_from_path(" ".join(args))
            self._adopt_loaded_session_settings(result.state)
            self._refresh_runtime_settings_in_state()
            self.renderer.success(f"Loaded {result.session_path}.")
            self._sync_pending_reviews()

    def _cmd_resume(self, _args: list[str]) -> None:
        with self._job_lock:
            if self._active_job is not None:
                raise RuntimeError("Cancel and let the active job finish before reloading.")
            result = self.session.switch_experiment(
                self.session.experiment_id,
                autosave_current=False,
                autoload=True,
                force_reload=True,
            )
            self._adopt_loaded_session_settings(result.state)
            self._refresh_runtime_settings_in_state()
            self._handled_terminal_reviews.clear()
            self._opened_review_ids.clear()
            manifests = self._sync_pending_reviews()
            if manifests:
                self._autosave()
            self.renderer.success("Reloaded autosave." if result.autoloaded else "No autosave was found.")

    def _cmd_add(self, args: list[str]) -> None:
        if not args:
            raise ValueError("Usage: /add PATH")
        source = Path(" ".join(args)).expanduser().resolve()
        if not source.is_file():
            raise ValueError(f"File not found: {source}")
        with self.session.locked_state() as state:
            imported, entry = import_and_register(
                state.setdefault("analysis_data", {}),
                source,
                experiment_manager=self.experiment_manager,
                experiment_id=self.session.experiment_id,
            )
        self._autosave()
        self.renderer.success(f"Added {imported} ({entry.get('kind', 'video')}).")

    def _cmd_files(self, _args: list[str]) -> None:
        analysis = self.session.snapshot().get("analysis_data", {})
        rows = []
        for name, item in (analysis.get("video_metadata", {}).get("videos", {}) or {}).items():
            if isinstance(item, dict):
                rows.append(["video", name, item.get("path", "")])
        context = analysis.get("analysis_context", {})
        for item in context.get("data_files", []) if isinstance(context, dict) else []:
            if isinstance(item, dict):
                rows.append([item.get("kind", "data"), item.get("name", ""), item.get("path", "")])
        if not rows:
            self.renderer.print("No files yet. Add a video or data file with /add PATH.")
            return
        self.renderer.table(["Kind", "Name", "Path"], rows)

    def _cmd_video(self, args: list[str]) -> None:
        analysis = self.session.snapshot().get("analysis_data", {})
        if not args:
            active = analysis.get("video_path")
            self.renderer.print(active or "No active video.")
            if active:
                self._spawn_sidecar("open", str(active))
            return
        path = Path(" ".join(args)).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"File not found: {path}")
        with self.session.locked_state() as state:
            register_video(state.setdefault("analysis_data", {}), path)
        self._autosave()
        self._spawn_sidecar("open", str(path))
        self.renderer.success(f"Active video: {path}")

    def _cmd_frame(self, args: list[str]) -> None:
        from core.media_review import extract_video_frame

        analysis = self.session.snapshot().get("analysis_data", {})
        active = analysis.get("video_path")
        frame_index = 0
        video = active
        if args:
            if len(args) == 1 and args[0].lstrip("-").isdigit():
                frame_index = int(args[0])
            else:
                video = args[0]
                if len(args) > 1:
                    frame_index = int(args[1])
        if not video:
            raise ValueError("No active video; use /video PATH or /frame VIDEO INDEX.")
        output_dir = Path(analysis["data_dir"]) / "review_frames"
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"{Path(video).stem}_frame_{frame_index:06d}.png"
        artifact = extract_video_frame(video, frame_index, output)
        self._spawn_sidecar("open", artifact.path)
        self.renderer.success(f"Opened {artifact.path}")

    def _cmd_artifacts(self, args: list[str]) -> None:
        from core.artifact_registry import build_artifact_registry

        kind = args[0] if args else None
        artifacts = build_artifact_registry(self.session.snapshot().get("analysis_data", {}))
        if kind:
            artifacts = [item for item in artifacts if item.get("kind") == kind]
        self._last_artifacts = artifacts
        self.renderer.table(
            ["#", "Kind", "Label", "Path"],
            [
                [index, item.get("kind", ""), item.get("label", ""), item.get("path", "")]
                for index, item in enumerate(artifacts, start=1)
            ],
        )

    def _cmd_open(self, args: list[str]) -> None:
        if not args:
            raise ValueError("Usage: /open INDEX|PATH")
        target = " ".join(args)
        if target.isdigit() and self._last_artifacts:
            index = int(target) - 1
            if not 0 <= index < len(self._last_artifacts):
                raise ValueError("Artifact index is out of range.")
            target = str(self._last_artifacts[index].get("path") or "")
        path = Path(target).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        self._spawn_sidecar("open", str(path))
        self.renderer.success(f"Opened {path}")

    def _cmd_discovery(self, args: list[str]) -> None:
        (
            profile,
            parallel_analyses,
            dataset_memory,
            goal,
            resume_run_dir,
            confirm_goal_change,
        ) = parse_discovery_arguments(args)
        self._start_discovery_job(
            goal,
            profile=profile,
            parallel_analyses=parallel_analyses,
            dataset_memory=dataset_memory,
            resume_run_dir=resume_run_dir,
            confirm_goal_change=confirm_goal_change,
        )

    def _cmd_jobs(self, _args: list[str]) -> None:
        job = self.active_job()
        rows = []
        if job:
            rows.append(
                [
                    job.id,
                    job.kind,
                    job.status,
                    round(time.monotonic() - job.started_at, 1),
                    job.description,
                ]
            )
        self.renderer.table(["ID", "Kind", "Status", "Seconds", "Description"], rows)
        queued = self.session.queued_prompts()
        if queued:
            self.renderer.table(
                ["Queued", "Prompt"],
                [[item.sequence, item.text] for item in queued],
            )

    def _cmd_status(self, _args: list[str]) -> None:
        analysis = self.session.snapshot().get("analysis_data", {})
        job = self.active_job()
        pending = analysis.get("pending_actions") or {}
        runtime = self.settings.get("agent/runtime", "direct_api")
        if runtime == "codex_subscription":
            try:
                from core.codex_auth import codex_runtime_status

                codex_status = codex_runtime_status(self.settings.as_dict())
                display_model = codex_status["resolved_model"]
                self._resolved_codex_model = display_model
            except Exception as exc:
                display_model = (
                    getattr(self, "_resolved_codex_model", "")
                    or self.settings.get("codex/model")
                    or f"unavailable ({user_facing_runtime_error(exc)})"
                )
        else:
            display_model = self.settings.get("model/current")
        self.renderer.table(
            ["Field", "Value"],
            [
                ["experiment", self.session.experiment_id],
                ["runtime", runtime],
                ["model", display_model],
                ["reasoning", self.settings.get("reasoning/effort")],
                ["active video", analysis.get("video_path") or "(none)"],
                ["job", f"{job.id}: {job.kind}" if job else "idle"],
                ["queued prompts", self.session.pending_prompt_count],
                ["pending actions", ", ".join(key for key, value in pending.items() if value) or "none"],
            ],
        )

    def _cmd_cancel(self, _args: list[str]) -> None:
        job = self.active_job()
        if not job:
            self.renderer.print("No active job.")
            return
        job.status = "cancelling"
        job.cancel_event.set()
        self.renderer.warning(f"Cancellation requested for job {job.id}.")

    def _cmd_skip(self, _args: list[str]) -> None:
        job = self.active_job()
        if not job:
            self.renderer.print("No active tracking job.")
            return
        job.skip_event.set()
        self.renderer.warning(f"Skip-current-video requested for job {job.id}.")

    def _cmd_history(self, args: list[str]) -> None:
        limit = int(args[0]) if args else 20
        messages = self.session.snapshot().get("messages", [])[-limit:]
        for message in messages:
            role = getattr(message, "type", message.__class__.__name__)
            text = self.renderer.message_text(message).strip().replace("\n", " ")
            self.renderer.print(f"{role}> {text[:500]}")

    def _cmd_clear(self, args: list[str]) -> None:
        if args and args[0] == "conversation":
            with self._job_lock:
                if self._active_job is not None:
                    raise RuntimeError("Cancel the active job before clearing the conversation.")
                with self.session.locked_state() as state:
                    state["messages"] = []
                self._autosave(guard_empty_overwrite=False)
                self.renderer.success("Conversation cleared; experiment artifacts were kept.")
            return
        self.renderer.print("\033[2J\033[H", end="")

    def _cmd_quit(self, _args: list[str]) -> bool:
        return not self.close()

    # Lifecycle
    def close(self, *, final: bool = False) -> bool:
        if self._shutdown.is_set():
            return True
        self._closing.set()
        job = self.active_job()
        if job is not None:
            job.cancel_event.set()
            if job.thread is not None:
                job.thread.join(timeout=10.0)
            if job.thread is not None and job.thread.is_alive():
                self.renderer.warning(
                    "The cooperative job is still stopping; BehaveAgent will not force-kill it."
                )
                if final:
                    self.renderer.warning(
                        "Input is closed, so queued work will stay disabled while "
                        "the current job finishes cooperatively."
                    )
                    self._finish_shutdown()
                else:
                    self._closing.clear()
                return False
        self._finish_shutdown()
        return True

    def _finish_shutdown(self) -> None:
        stop_working = getattr(self.renderer, "stop_working", None)
        if callable(stop_working):
            stop_working()
        dropped = self.session.clear_prompts()
        if dropped:
            self.renderer.warning(f"Discarded {dropped} queued prompt(s) during shutdown.")
        self._autosave()
        self._shutdown.set()
        with self._job_condition:
            self._job_condition.notify_all()
        if self._review_watcher is not threading.current_thread() and self._review_watcher.is_alive():
            self._review_watcher.join(timeout=1.0)

    def _dynamic_command_completion_options(
        self,
        text_before_cursor: str = "",
    ) -> dict[tuple[str, ...], dict[str, str]]:
        from behaveagent_cli.completion import (
            build_runtime_completion_options,
        )

        return build_runtime_completion_options(
            text_before_cursor,
            settings=self.settings,
            experiment_manager=self.experiment_manager,
            analysis_data=self.session.snapshot().get("analysis_data", {}),
            review_loader=lambda: self._review_queue().list_reviews(),
            last_artifacts=self._last_artifacts,
            resolved_codex_model=str(getattr(self, "_resolved_codex_model", "") or ""),
            codex_models=dict(getattr(self, "_codex_completion_models", {}) or {}),
        )

    def _read_prompt(self) -> str:
        try:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.completion import (
                Completer,
                Completion,
                PathCompleter,
                ThreadedCompleter,
            )
            from prompt_toolkit.document import Document
            from prompt_toolkit.patch_stdout import patch_stdout

            from behaveagent_cli.completion import (
                mention_completion_candidates,
                path_completion_fragment,
            )

            self._prompt_mention_inventory = self._experiment_mention_inventory()
            if not hasattr(self, "_prompt_session"):
                owner = self

                class SlashCommandCompleter(Completer):
                    def __init__(self):
                        self.path_completer = PathCompleter(
                            expanduser=True,
                        )

                    def get_completions(
                        self,
                        document,
                        complete_event,
                    ):
                        for candidate in mention_completion_candidates(
                            document.text_before_cursor,
                            dict(
                                getattr(
                                    owner,
                                    "_prompt_mention_inventory",
                                    {},
                                )
                                or {}
                            ),
                        ):
                            yield Completion(
                                candidate.text,
                                start_position=candidate.start_position,
                                display_meta=candidate.description,
                            )
                        for candidate in command_completion_candidates(
                            document.text_before_cursor,
                            dynamic_options=(
                                owner._dynamic_command_completion_options(document.text_before_cursor)
                            ),
                        ):
                            yield Completion(
                                candidate.text,
                                start_position=candidate.start_position,
                                display_meta=candidate.description,
                            )
                        fragment = path_completion_fragment(document.text_before_cursor)
                        if fragment is None:
                            return
                        path_document = Document(
                            fragment,
                            cursor_position=len(fragment),
                        )
                        for candidate in self.path_completer.get_completions(
                            path_document,
                            complete_event,
                        ):
                            yield Completion(
                                candidate.text,
                                start_position=candidate.start_position,
                                display=candidate.display,
                                display_meta="filesystem",
                            )

                history_path = default_user_settings_path().with_name("cli_history")
                history_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    from prompt_toolkit.history import FileHistory

                    history = FileHistory(str(history_path))
                except Exception:
                    history = None
                self._prompt_session = PromptSession(
                    history=history,
                    completer=ThreadedCompleter(SlashCommandCompleter()),
                    complete_while_typing=True,
                )
            with patch_stdout(raw=True):
                return self._prompt_session.prompt(
                    _cli_prompt_message(
                        color_enabled=_colored_cli_prompt_enabled(
                            no_color=self._no_color,
                        )
                    )
                )
        except ImportError:
            if not getattr(
                self,
                "_completion_fallback_warned",
                False,
            ):
                self.renderer.warning(
                    "Live slash-command completion is unavailable because "
                    "`prompt-toolkit` is not installed. Falling back to plain "
                    "input; install `prompt-toolkit>=3.0.43` to enable it."
                )
                self._completion_fallback_warned = True
            return input(CLI_PROMPT_TEXT)

    def _wait_for_interactive_job(self) -> None:
        """Keep the next input prompt below all output from the active turn."""
        with self._job_condition:
            while self._active_job is not None and not self._shutdown.is_set():
                self._job_condition.wait(timeout=0.25)

    def run_prompt_once(self, prompt: str, files: list[str] | None = None) -> int:
        """Run one prompt, save the session and exit. For scripts and servers.

        Returns 0 on success, 1 on an error, 2 when the agent needs a decision
        or review before it can continue, and 130 after Ctrl-C.
        """
        job: JobInfo | None = None
        try:
            for path in files or []:
                self._cmd_add([path])
            self.submit_prompt(prompt)
            job = self.active_job()
            if job is None:
                raise RuntimeError("The prompt was not started because a review or decision is pending.")
            while job.thread is not None and job.thread.is_alive():
                job.thread.join(timeout=0.5)
            with self._job_condition:
                while self._active_job is job:
                    self._job_condition.wait(timeout=0.1)
            if job.status != "success":
                return 1
            pending = self.session.snapshot().get("analysis_data", {}).get("pending_actions")
            if isinstance(pending, dict) and any(pending.values()):
                names = ", ".join(sorted(key for key, value in pending.items() if value))
                self.renderer.warning(f"Waiting for a decision: {names}. Open the experiment to continue.")
                return 2
            return 0
        except KeyboardInterrupt:
            if job is not None:
                job.cancel_event.set()
            return 130
        except Exception as exc:
            self.renderer.error(str(exc))
            return 1
        finally:
            self.close(final=True)

    def run_discovery_once(
        self,
        goal: str = "",
        *,
        profile: str = "",
        parallel_analyses: int | None = None,
        dataset_memory: bool | None = None,
        validation_mode: str | None = None,
        resume_run_dir: str = "",
    ) -> int:
        """Run exactly one Discovery job, commit it, close the CLI, and exit.

        This is the lifecycle owner for scheduled and clean-state runs.  The
        ordinary interactive CLI deliberately remains open after jobs; callers
        that need process-scoped automation must use this method instead of
        feeding ``/discovery`` into ``run_interactive()``.
        """
        job: JobInfo | None = None
        try:
            if self.session.pending_prompt_count:
                raise RuntimeError("One-shot Discovery requires an empty queued-prompt list.")
            snapshot = self.session.snapshot()
            analysis = snapshot.get("analysis_data", {})
            pending = analysis.get("pending_actions")
            if isinstance(pending, dict) and any(pending.values()):
                raise RuntimeError("One-shot Discovery cannot start while a review/action is pending.")
            resolved_goal = str(goal or "").strip()
            if not resolved_goal:
                resolved_goal = str((analysis.get("discovery_budget") or {}).get("goal") or "").strip()
            if not resolved_goal and not resume_run_dir:
                raise RuntimeError("No Discovery goal was supplied or saved in the prepared experiment.")

            job = self._start_discovery_job(
                resolved_goal,
                profile=profile,
                parallel_analyses=parallel_analyses,
                dataset_memory=dataset_memory,
                **({"validation_mode": validation_mode} if validation_mode is not None else {}),
                resume_run_dir=resume_run_dir,
            )
            while job.thread is not None and job.thread.is_alive():
                job.thread.join(timeout=0.5)
            with self._job_condition:
                while self._active_job is job:
                    self._job_condition.wait(timeout=0.1)
            return 0 if job.status in {"success", "blocked"} else 1
        except KeyboardInterrupt:
            if job is not None:
                job.cancel_event.set()
            return 130
        except Exception as exc:
            self.renderer.error(str(exc))
            return 1
        finally:
            # One-shot mode owns the frontend process. Always close its review
            # watcher and session after the terminal job commit; never leave an
            # idle interactive CLI waiting on stdin.
            self.close(final=True)

    def run_interactive(self) -> int:
        self.renderer.heading("BehaveAgent")
        runtime = self.settings.get("agent/runtime", "direct_api")
        if runtime == "codex_subscription":
            try:
                from core.codex_auth import codex_runtime_status

                codex_status = codex_runtime_status(self.settings.as_dict())
                display_model = codex_status["resolved_model"]
                self._resolved_codex_model = display_model
            except Exception as exc:
                display_model = self.settings.get("codex/model") or "Codex unavailable"
                self.renderer.warning(user_facing_runtime_error(exc))
        else:
            display_model = self.settings.get("model/current")
        self.renderer.print(
            f"Experiment: {self.session.experiment_id}  "
            f"Runtime: {'Codex Subscription' if runtime == 'codex_subscription' else 'Direct API'}  "
            f"Model: {display_model}  "
            f"Reasoning: {self.settings.get('reasoning/effort', 'high')}"
        )
        self.renderer.print(
            "Type /help for commands. Agent/GPU progress is shown inline.",
            style="dim",
        )
        if self._sync_pending_reviews():
            self._autosave()
        keep_running = True
        while keep_running and not self._shutdown.is_set():
            try:
                self._wait_for_interactive_job()
                if self._shutdown.is_set():
                    break
                line = self._read_prompt()
            except EOFError:
                if self.active_job() is not None:
                    self.renderer.warning("Input closed; cancelling the active job and shutting down.")
                self.close(final=True)
                break
            except KeyboardInterrupt:
                if self.active_job() is not None:
                    self._cmd_cancel([])
                    continue
                self.renderer.print()
                continue
            try:
                parsed = parse_command(line)
            except ValueError as exc:
                self.renderer.error(str(exc))
                continue
            if parsed is None:
                self.submit_prompt(literal_prompt(line))
            else:
                keep_running = self.execute_command(parsed)
        if not self._shutdown.is_set():
            self.close()
        return 0
