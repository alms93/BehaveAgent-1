"""Manage experiment context, autosave, session restoration and experiment switches."""

import json
import os
from pathlib import Path

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from behaveagent_qt.utils.settings import resolve_workspace_path
from core.runtime_settings import apply_runtime_settings
from core.session_runtime import (
    SessionRuntime,
)
from core.state_utils import (
    deep_merge_inplace,
    ensure_pending_actions,
    get_pending_action,
)


class SessionMixin:
    def _sessions_dir(self) -> str:
        """Resolve the configured sessions folder against the repo root."""
        return resolve_workspace_path(self.settings.get("paths/sessions", "conversation_histories"))

    def _build_experiment_analysis_context(self) -> dict:
        """Build analysis_data fields that should always point at the active experiment."""
        if not self.current_experiment_id:
            videos_folder = self.settings.get("paths/videos", "videos")
            return {
                "video_metadata": {"videos_folder": videos_folder},
            }

        exp_root = self.experiment_manager.ensure_experiment_structure(self.current_experiment_id).resolve()
        videos_dir = self.experiment_manager.get_videos_path(self.current_experiment_id).resolve()
        data_dir = self.experiment_manager.get_data_path(self.current_experiment_id).resolve()
        long_term_memory_dir = self.experiment_manager.get_long_term_memory_path(
            self.current_experiment_id
        ).resolve()
        plots_dir = self.experiment_manager.get_plots_path(self.current_experiment_id).resolve()
        return {
            "experiment_id": self.current_experiment_id,
            "experiment_root": str(exp_root),
            "working_directory": str(exp_root),
            "data_dir": str(data_dir),
            "long_term_memory_dir": str(long_term_memory_dir),
            "plots_dir": str(plots_dir),
            "video_metadata": {"videos_folder": str(videos_dir)},
        }

    def _new_session_state(self, experiment_id: str) -> dict:
        """Build a fresh state for the shared GUI/CLI session backend."""
        analysis_data = apply_runtime_settings(
            self.experiment_manager.build_analysis_context(experiment_id),
            self.settings,
            model=self.settings.get_model_option(),
        )
        ensure_pending_actions(analysis_data)
        return {"messages": [], "analysis_data": analysis_data}

    def _apply_experiment_context(self, analysis_data: dict | None = None) -> dict:
        """Merge active experiment paths into analysis_data."""
        target = analysis_data if isinstance(analysis_data, dict) else {}
        exp_context = self._build_experiment_analysis_context()
        ensure_pending_actions(target)
        deep_merge_inplace(target, exp_context)
        video_metadata = target.setdefault("video_metadata", {})
        video_metadata["videos_folder"] = exp_context["video_metadata"]["videos_folder"]
        return target

    def _get_autosave_session_path(self) -> str:
        """Get experiment-specific autosave path"""
        if not self.current_experiment_id:
            sessions_dir = self._sessions_dir()
            try:
                os.makedirs(sessions_dir, exist_ok=True)
            except Exception:
                sessions_dir = os.getcwd()
            filename = self.settings.get("session/autosave_filename", "autosave.json")
            return os.path.join(sessions_dir, filename)

        filename = self.settings.get("session/autosave_filename", "autosave.json")
        session_path = self.experiment_manager.get_session_path(self.current_experiment_id, filename)
        return str(session_path)

    def _schedule_autosave(self, reason: str = "autosave") -> None:
        """Coalesce rapid per-message autosave requests into one deferred save."""
        timer = self.__dict__.get("_autosave_timer")
        if timer is None:
            self._autosave_current_session(reason)
            return
        self._pending_autosave_reason = reason
        timer.start()

    def _flush_pending_autosave(self) -> None:
        """Persist a deferred autosave request now."""
        reason = self.__dict__.get("_pending_autosave_reason")
        self._pending_autosave_reason = None
        timer = self.__dict__.get("_autosave_timer")
        if timer is not None:
            timer.stop()
        if reason:
            self._autosave_current_session(reason)

    def _autosave_now(self, reason: str = "autosave") -> bool:
        """Persist immediately, superseding any pending deferred autosave."""
        timer = self.__dict__.get("_autosave_timer")
        if timer is not None:
            timer.stop()
        self._pending_autosave_reason = None
        return self._autosave_current_session(reason)

    def _autosave_current_session(self, reason: str = "autosave") -> bool:
        """Persist the active experiment session immediately."""
        if not self.current_experiment_id or not self.settings.get("session/autosave_enabled", True):
            return False
        try:
            autosave_path = self._get_autosave_session_path()
            if self._autosave_would_replace_messages_with_empty_state(autosave_path):
                self.status_bar.showMessage("Skipped autosave because current session has no messages")
                return False
            runtime = self.__dict__.get("session")
            if isinstance(runtime, SessionRuntime):
                runtime.autosave_filename = str(
                    self.settings.get(
                        "session/autosave_filename",
                        "autosave.json",
                    )
                )
                runtime.save(
                    autosave_path,
                    guard_empty_overwrite=True,
                )
            else:
                from behaveagent_qt.utils.session import save_session

                save_session(autosave_path, self.final_state)
            self.experiment_manager.update_last_accessed(self.current_experiment_id)
            return True
        except Exception as exc:
            print(f"Error {reason}: {exc}")
            return False

    def _persist_anchor_review_session_checkpoint(self, reason: str) -> None:
        """Persist a review transaction regardless of routine autosave policy."""
        if not self.current_experiment_id:
            raise RuntimeError("An active experiment is required to checkpoint an anchor review.")
        analysis_data = self.final_state.get("analysis_data", {})
        state_experiment_id = str(analysis_data.get("experiment_id") or "").strip()
        if state_experiment_id and state_experiment_id != str(self.current_experiment_id):
            raise RuntimeError("The anchor review session belongs to a different experiment.")

        runtime = self.__dict__.get("session")
        if isinstance(runtime, SessionRuntime):
            runtime.save(
                self._get_autosave_session_path(),
                guard_empty_overwrite=False,
            )
        else:
            from behaveagent_qt.utils.session import save_session

            save_session(
                self._get_autosave_session_path(),
                self.final_state,
            )
        try:
            self.experiment_manager.update_last_accessed(self.current_experiment_id)
        except Exception as exc:
            # The session checkpoint is already durable; metadata freshness must
            # not turn a completed checkpoint into a false failure.
            print(f"Error updating experiment access time after {reason}: {exc}")

    def _autosave_would_replace_messages_with_empty_state(self, autosave_path: str) -> bool:
        messages = []
        if isinstance(getattr(self, "final_state", None), dict):
            messages = self.final_state.get("messages", []) or []
        if messages or not os.path.exists(autosave_path):
            return False
        try:
            with open(autosave_path, "r") as handle:
                existing = json.load(handle)
        except Exception:
            return False
        return bool(isinstance(existing, dict) and existing.get("messages"))

    def _maybe_autoload_session(self):
        """Autoload last autosaved session if enabled and present."""
        try:
            if not self.current_experiment_id:
                return
            self._apply_experiment_context(self.final_state.setdefault("analysis_data", {}))
            if not self.settings.get("session/autoload_enabled", True):
                self._set_default_video_from_experiment_folder()
                self._load_videos_to_gallery()
                return
            autosave_path = self._get_autosave_session_path()
            if not os.path.exists(autosave_path):
                self._set_default_video_from_experiment_folder()
                self._load_videos_to_gallery()
                return
            with open(autosave_path, "r") as f:
                data = json.load(f)
            if not isinstance(data, dict) or "messages" not in data:
                return
            runtime = self.__dict__.get("session")
            if isinstance(runtime, SessionRuntime):
                runtime.switch_experiment(
                    self.current_experiment_id,
                    autosave_current=False,
                    autoload=True,
                    force_reload=True,
                    state_factory=self._new_session_state,
                )
                self.final_state = runtime.state
            else:
                from behaveagent_qt.utils.session import load_session

                self.final_state = load_session(autosave_path)
            self._apply_experiment_context(self.final_state.setdefault("analysis_data", {}))
            self._set_default_video_from_experiment_folder()
            self.report_panel.clear_artifacts()
            self.chat_panel.request_load_messages.emit(self.final_state["messages"])
            analysis_data = self.final_state.get("analysis_data", {})
            self.chat_panel.update_token_usage_display(
                analysis_data.get("token_usage"),
                analysis_data.get("context_window_diagnostics"),
            )
            self._load_videos_to_gallery()
            self._extract_plots_from_messages()
            self.status_bar.showMessage(f"Restored autosaved session from {autosave_path}")
        except Exception as e:
            # Never prevent app launch due to autosave issues
            import traceback

            print(f"Error autoloading session: {e}\n{traceback.format_exc()}")
            return
        finally:
            # A process may have died after committing the continuation result
            # to the session but before finalizing its durable review manifest.
            # Reconcile that half-finished transaction before opening any
            # canonical review gate restored by the session.
            self._reconcile_committed_anchor_reviews()
            analysis_data = getattr(self, "final_state", {}).get("analysis_data", {})
            if get_pending_action(analysis_data, "anchor_review"):
                QTimer.singleShot(0, self._maybe_run_anchor_review)
            if get_pending_action(analysis_data, "pointing_review"):
                QTimer.singleShot(0, self._maybe_run_pointing_review)

    def _session_experiment_id_from_loaded_state(self, session_path: str, loaded_state: dict) -> str | None:
        """Return the experiment a saved session belongs to.

        The saved ``experiment_id`` is authoritative.  The path fallback exists
        only for legacy/session files that predate storing the experiment id.
        """
        analysis_data = loaded_state.get("analysis_data", {}) if isinstance(loaded_state, dict) else {}
        if isinstance(analysis_data, dict):
            experiment_id = str(analysis_data.get("experiment_id") or "").strip()
            if experiment_id:
                return experiment_id

        try:
            session_file = Path(session_path).expanduser().resolve()
            experiments_dir = self.experiment_manager.experiments_dir.resolve()
            relative = session_file.relative_to(experiments_dir)
            if len(relative.parts) >= 2:
                return str(relative.parts[0])
        except Exception:
            pass
        return None

    def _prepare_for_session_experiment_load(self, target_experiment_id: str) -> bool:
        """Switch ownership before loading a session from another experiment."""
        worker = getattr(self, "graph_worker", None)
        if worker is not None and worker.isRunning():
            worker.stop()
            self.status_bar.showMessage(
                "Stopping the active run before loading a session. "
                "Retry the session load when stopping completes."
            )
            return False
        if target_experiment_id == self.current_experiment_id:
            return True
        self._accept_worker_signals = False
        runtime = self.__dict__.get("session")
        if isinstance(runtime, SessionRuntime):
            runtime.clear_prompts()
        else:
            pending = getattr(self, "_pending_user_messages", None)
            if isinstance(pending, list):
                pending.clear()

        self._autosave_now("autosaving before manual session load switch")
        self.current_experiment_id = target_experiment_id
        self._activate_experiment_workspace()
        self.experiment_manager.update_last_accessed(self.current_experiment_id)
        self._update_window_title()
        return True

    def _load_session_from_path(self, session_path: str) -> None:
        """Load a saved session into its owning experiment, never into another one."""
        from behaveagent_qt.utils.session import load_session

        loaded_state = load_session(session_path)
        target_experiment_id = self._session_experiment_id_from_loaded_state(session_path, loaded_state)
        if not target_experiment_id:
            raise ValueError("This session does not identify an experiment, so it cannot be loaded safely.")
        if not self.experiment_manager.experiment_exists(target_experiment_id):
            raise ValueError(
                f"Session belongs to experiment '{target_experiment_id}', but that experiment folder was not found."
            )

        if not self._prepare_for_session_experiment_load(target_experiment_id):
            raise RuntimeError(
                "The active run is still stopping. Retry loading this session "
                "after the status returns to Ready."
            )
        runtime = self.__dict__.get("session")
        if isinstance(runtime, SessionRuntime):
            runtime.load_from_path(
                session_path,
                autosave_current=False,
                state_factory=self._new_session_state,
            )
            self.final_state = runtime.state
        else:
            self.final_state = loaded_state
        self._apply_experiment_context(self.final_state.setdefault("analysis_data", {}))
        self._set_default_video_from_experiment_folder()
        self._latest_tracking_overlays = None
        self._latest_segmentation_overlays = None
        if hasattr(self, "report_panel") and self.report_panel is not None:
            self.report_panel.clear_artifacts()
        self.chat_panel.request_load_messages.emit(self.final_state["messages"])
        analysis_data = self.final_state.get("analysis_data", {})
        self.chat_panel.update_token_usage_display(
            analysis_data.get("token_usage"),
            analysis_data.get("context_window_diagnostics"),
        )
        self._load_videos_to_gallery()
        self._extract_plots_from_messages()
        self._reconcile_committed_anchor_reviews()
        if get_pending_action(analysis_data, "anchor_review"):
            QTimer.singleShot(0, self._maybe_run_anchor_review)
        if get_pending_action(analysis_data, "pointing_review"):
            QTimer.singleShot(0, self._maybe_run_pointing_review)
        self.status_bar.showMessage(f"Session loaded from {session_path}")

    def _begin_experiment_switch(self, target_experiment_id: str):
        """Stop any active run, then perform the confirmed experiment switch."""
        worker = getattr(self, "graph_worker", None)
        if worker is not None and worker.isRunning():
            self._pending_switch_experiment_id = target_experiment_id
            self._switch_after_worker_stops = True
            worker.stop()
            self.status_bar.showMessage(
                "Stopping the active operation safely before switching experiments..."
            )
            return
        self._perform_experiment_switch(target_experiment_id)

    def _perform_experiment_switch(self, target_experiment_id: str):
        """Commit the switch after the user confirmed and the worker stopped."""
        self._pending_switch_experiment_id = None
        self._finalize_review_after_worker_stop()
        # Reject any worker signals still queued from the stopped run so they do
        # not merge/append/autosave into the experiment we are switching to.
        self._accept_worker_signals = False
        runtime = self.__dict__.get("session")
        if isinstance(runtime, SessionRuntime):
            runtime.clear_prompts()
        else:
            self._pending_user_messages.clear()

        self._autosave_now("autosaving before experiment switch")

        self.current_experiment_id = target_experiment_id
        self._activate_experiment_workspace()
        self.experiment_manager.update_last_accessed(self.current_experiment_id)
        self._update_window_title()

        if isinstance(runtime, SessionRuntime):
            runtime.switch_experiment(
                self.current_experiment_id,
                autosave_current=False,
                autoload=False,
                state_factory=self._new_session_state,
            )
            self.final_state = runtime.state
        else:
            self.final_state = self._new_session_state(self.current_experiment_id)
        self._active_conversation_turn = None
        self.chat_panel.request_load_messages.emit([])
        self.chat_panel.update_token_usage_display(None)
        self.video_gallery.clear()
        self.report_panel.clear_artifacts()
        from PyQt6.QtCore import QTimer

        QTimer.singleShot(200, self._maybe_autoload_session)

    def _save_session(self):
        """Save current session"""
        if self.current_experiment_id:
            exp_path = self.experiment_manager.get_experiment_path(self.current_experiment_id)
            default_dir = str(exp_path)
        else:
            default_dir = self._sessions_dir()

        session_path, _ = QFileDialog.getSaveFileName(
            self, "Save Session", default_dir, "JSON Files (*.json)"
        )
        if session_path:
            try:
                runtime = self.__dict__.get("session")
                if isinstance(runtime, SessionRuntime):
                    runtime.save(
                        session_path,
                        guard_empty_overwrite=False,
                    )
                else:
                    from behaveagent_qt.utils.session import save_session

                    save_session(session_path, self.final_state)
                self.status_bar.showMessage(f"Session saved to {session_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save session:\n{str(e)}")

    def _load_session(self):
        """Load session"""
        if self.current_experiment_id:
            exp_path = self.experiment_manager.get_experiment_path(self.current_experiment_id)
            default_dir = str(exp_path)
        else:
            default_dir = self._sessions_dir()

        session_path, _ = QFileDialog.getOpenFileName(
            self, "Load Session", default_dir, "JSON Files (*.json)"
        )
        if session_path:
            try:
                self._load_session_from_path(session_path)
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load session:\n{str(e)}")
