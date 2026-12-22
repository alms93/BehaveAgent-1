"""Reconcile queued and saved corrections with the live anchor and pointing editors."""

import copy
import os
import uuid
from datetime import datetime, timezone

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QMessageBox

from behaveagent_qt.review_editor import anchor_editor_options, pointing_editor_options
from core.media_review import validate_anchor_review_entry
from core.review_queue import ReviewLease, ReviewQueue, ReviewQueueError
from core.state_utils import (
    clear_pending_action,
    ensure_pending_actions,
    get_pending_action,
)


class ReviewWorkflowMixin:
    @staticmethod
    def _restore_anchor_review_request(analysis_data: dict, request: dict) -> None:
        """Restore the durable source request without changing its fingerprint."""
        pending = ensure_pending_actions(analysis_data)
        pending["anchor_review"] = copy.deepcopy(request)

    def _reconcile_bound_rejected_anchor_review(
        self,
        analysis_data: dict,
    ) -> bool:
        """Apply a detached/previous rejection to its exact bound gate."""
        bindings = analysis_data.get("review_manifest_bindings")
        if not isinstance(bindings, dict):
            return False
        review_id = str(bindings.get("anchor_review") or "")
        if not review_id:
            return False
        try:
            queue = ReviewQueue.from_analysis_data(analysis_data)
            manifest = queue.get(review_id)
        except (OSError, TypeError, ValueError, ReviewQueueError):
            return False
        if (
            str(manifest.get("status") or "") != "rejected"
            or str(manifest.get("action_type") or "") != "anchor_review"
        ):
            return False

        before = copy.deepcopy(analysis_data)
        request = manifest.get("request") or {}
        pending = get_pending_action(analysis_data, "anchor_review")
        cancelled = pending == request
        if cancelled:
            clear_pending_action(analysis_data, "anchor_review")
            raw_video_path = str(request.get("raw_video_path") or "")
            if raw_video_path:
                video_name = os.path.basename(raw_video_path)
                tracking_state = analysis_data.setdefault("tracking_state", {})
                tracking_state.setdefault("tracking_status", {})[video_name] = "cancelled"
                tracking_state.setdefault("tracking_results", {})[video_name] = {
                    "message": "Anchor review rejected by user."
                }
        # A rejection bound to an older request must never clear a newer gate,
        # but its stale binding can be retired either way.
        bindings.pop("anchor_review", None)
        try:
            self._persist_anchor_review_session_checkpoint(f"applying rejected anchor review {review_id}")
        except Exception as exc:
            analysis_data.clear()
            analysis_data.update(before)
            self.status_bar.showMessage(f"Could not persist rejected anchor review {review_id}: {exc}")
            return False
        if cancelled:
            self.status_bar.showMessage("Anchor review cancelled")
        return True

    def _reconcile_committed_anchor_reviews(self) -> int:
        """Finalize resuming reviews whose result is already session-durable."""
        try:
            active_lease = self._active_review_lease
        except (AttributeError, RuntimeError):
            # Older restored windows can lack the in-memory lease.
            active_lease = None
        if active_lease is not None:
            return 0
        state = getattr(self, "final_state", None)
        if not isinstance(state, dict):
            return 0
        analysis_data = state.get("analysis_data", {})
        if not isinstance(analysis_data, dict):
            return 0
        self._reconcile_bound_rejected_anchor_review(analysis_data)
        commits = analysis_data.get("review_continuation_commits")
        if not isinstance(commits, dict):
            commits = {}
        try:
            queue = ReviewQueue.from_analysis_data(analysis_data)
            manifests = queue.list_reviews(
                statuses="resuming",
                action_type="anchor_review",
            )
        except (OSError, TypeError, ValueError, ReviewQueueError):
            return 0

        reconciled = 0
        restored = 0
        pending_request = get_pending_action(analysis_data, "anchor_review")
        for manifest in manifests:
            review_id = str(manifest.get("id") or "")
            record = commits.get(review_id)
            source_request = manifest.get("request")
            valid_commit = (
                isinstance(record, dict)
                and record.get("resolved") is True
                and str(record.get("action_type") or "") == "anchor_review"
                and str(record.get("status") or "") in {"success", "blocked"}
            )
            if valid_commit:
                try:
                    valid_commit = int(record.get("resume_revision", -1)) == int(manifest.get("revision", -2))
                except (TypeError, ValueError):
                    valid_commit = False
            # A marker is not sufficient by itself. If the exact source gate
            # remains canonical, the session does not prove that continuation
            # consumed it, so leave the review recoverable instead of falsely
            # declaring it complete.
            if valid_commit and pending_request == source_request:
                continue
            if not valid_commit and pending_request is None and isinstance(source_request, dict):
                # An interruption can leave the gate consumed without a committed
                # result. Retry from the immutable request in that case.
                self._restore_anchor_review_request(analysis_data, source_request)
                bindings = analysis_data.setdefault("review_manifest_bindings", {})
                if not isinstance(bindings, dict):
                    bindings = {}
                    analysis_data["review_manifest_bindings"] = bindings
                bindings["anchor_review"] = review_id
                try:
                    self._persist_anchor_review_session_checkpoint(
                        f"restoring abandoned anchor review {review_id}"
                    )
                except Exception as exc:
                    self.status_bar.showMessage(
                        f"Could not restore abandoned anchor review {review_id}: {exc}"
                    )
                    clear_pending_action(analysis_data, "anchor_review")
                    bindings.pop("anchor_review", None)
                    continue
                pending_request = source_request
                restored += 1
                continue
            if not valid_commit and pending_request == source_request:
                continue
            # A different durable canonical gate proves this older resuming
            # request has been superseded, even if its completion marker was
            # lost before the crash.
            try:
                lease = queue.claim_resume(
                    review_id,
                    expected_revision=int(manifest["revision"]),
                    actor="gui-recovery",
                )
            except ReviewQueueError:
                continue
            if lease is None:
                continue
            try:
                queue.mark_resumed(
                    review_id,
                    expected_revision=int(lease.manifest["revision"]),
                    actor="gui-recovery",
                    result={
                        "status": "recovered_after_session_commit",
                        "commit_record": (copy.deepcopy(record) if valid_commit else None),
                        "superseded_by_new_gate": not valid_commit,
                    },
                )
                reconciled += 1
            except ReviewQueueError:
                pass
            finally:
                lease.release()
        if reconciled:
            self.status_bar.showMessage(
                f"Recovered {reconciled} completed anchor review{'s' if reconciled != 1 else ''}"
            )
        elif restored:
            self.status_bar.showMessage(
                f"Restored {restored} interrupted anchor review{'s' if restored != 1 else ''}"
            )
        return reconciled

    def _release_anchor_review(self, lease: ReviewLease) -> None:
        try:
            lease.release()
        finally:
            self._active_review_queue = None
            self._active_review_lease = None
            self._active_review_source_request = None
            self._active_review_experiment_id = None

    def _rollback_anchor_resume(
        self, queue: ReviewQueue, lease: ReviewLease, request: dict, error: str
    ) -> None:
        """Restore the pending review if the worker could not take ownership."""
        try:
            queue.fail(
                lease.review_id,
                expected_revision=lease.manifest["revision"],
                error=error,
                actor="gui",
            )
        finally:
            try:
                self._restore_anchor_review_request(self.final_state["analysis_data"], request)
            finally:
                self._release_anchor_review(lease)

    def _finalize_active_anchor_review(self, worker_status: str) -> None:
        """Commit the durable review outcome owned by the active resume lease."""
        try:
            lease = self._active_review_lease
            queue = self._active_review_queue
        except (AttributeError, RuntimeError):
            return
        if lease is None or queue is None:
            return

        review_id = lease.review_id
        source_request = getattr(self, "_active_review_source_request", None)
        try:
            try:
                durable_manifest = queue.get(review_id)
                durable_request = durable_manifest.get("request")
                if isinstance(durable_request, dict):
                    source_request = durable_request
            except ReviewQueueError:
                pass

            expected_revision = int(lease.manifest["revision"])
            same_experiment = getattr(self, "_active_review_experiment_id", None) == getattr(
                self, "current_experiment_id", None
            )
            candidate_analysis_data = self.final_state.get("analysis_data")
            can_checkpoint = (
                self._accept_worker_signals
                and same_experiment
                and isinstance(source_request, dict)
                and isinstance(candidate_analysis_data, dict)
            )
            if not can_checkpoint:
                failure_message = (
                    "The active anchor review no longer owns the current "
                    "session, so its result could not be checkpointed."
                )
                try:
                    current = queue.get(review_id)
                    if current.get("status") == "resuming":
                        queue.fail(
                            review_id,
                            expected_revision=int(current["revision"]),
                            error=failure_message,
                            actor="gui",
                        )
                except ReviewQueueError as transition_error:
                    failure_message = f"{failure_message} Could not mark review failed: {transition_error}"
                self.status_bar.showMessage(failure_message)
                return
            analysis_data = candidate_analysis_data
            bindings = analysis_data.setdefault("review_manifest_bindings", {})
            if not isinstance(bindings, dict):
                bindings = {}
                analysis_data["review_manifest_bindings"] = bindings

            if worker_status in {"success", "blocked"}:
                if str(bindings.get("anchor_review") or "") == review_id:
                    bindings.pop("anchor_review", None)
                commits = analysis_data.setdefault("review_continuation_commits", {})
                if not isinstance(commits, dict):
                    commits = {}
                    analysis_data["review_continuation_commits"] = commits
                commits[review_id] = {
                    "action_type": "anchor_review",
                    "status": worker_status,
                    "resolved": True,
                    "resume_revision": expected_revision,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            else:
                bindings["anchor_review"] = review_id
                commits = analysis_data.get("review_continuation_commits")
                if isinstance(commits, dict):
                    commits.pop(review_id, None)
                self._restore_anchor_review_request(
                    analysis_data,
                    source_request,
                )

            try:
                self._persist_anchor_review_session_checkpoint(f"checkpointing anchor review {review_id}")
            except Exception as checkpoint_error:
                commits = analysis_data.get("review_continuation_commits")
                if isinstance(commits, dict):
                    commits.pop(review_id, None)
                self._restore_anchor_review_request(
                    analysis_data,
                    source_request,
                )
                bindings["anchor_review"] = review_id
                # The first write may have failed transiently. Make one
                # best-effort attempt to persist the recoverable source gate;
                # regardless, the durable review must never be marked resumed.
                try:
                    self._persist_anchor_review_session_checkpoint(f"restoring anchor review {review_id}")
                except Exception:
                    pass
                failure_message = (
                    f"Could not persist the anchor review continuation result: {checkpoint_error}"
                )
                try:
                    current = queue.get(review_id)
                    if current.get("status") == "resuming":
                        queue.fail(
                            review_id,
                            expected_revision=int(current["revision"]),
                            error=failure_message,
                            actor="gui",
                        )
                except ReviewQueueError as transition_error:
                    failure_message = f"{failure_message}; could not mark review failed: {transition_error}"
                self.status_bar.showMessage(failure_message)
                return

            if worker_status in {"success", "blocked"}:
                queue.mark_resumed(
                    review_id,
                    expected_revision=expected_revision,
                    actor="gui",
                    result={"status": worker_status},
                )
            else:
                error = str(
                    getattr(getattr(self, "graph_worker", None), "last_error", "")
                    or (
                        "Tracking continuation stopped by user."
                        if worker_status == "cancelled"
                        else "Tracking continuation failed."
                    )
                )
                queue.fail(
                    review_id,
                    expected_revision=expected_revision,
                    error=error,
                    actor="gui",
                )
        except Exception as exc:
            # If the session checkpoint succeeded but the manifest transition
            # failed, retain the commit marker. Restart reconciliation can
            # safely finish the second half of the transaction.
            self.status_bar.showMessage(f"Could not finalize anchor review {review_id}: {exc}")
        finally:
            self._release_anchor_review(lease)

    def _maybe_run_anchor_review(self):
        if self._handling_anchor_review or self.__dict__.get("_handling_pointing_review", False):
            return
        self._reconcile_committed_anchor_reviews()
        analysis_data = self.final_state.get("analysis_data", {})
        review_request = get_pending_action(analysis_data, "anchor_review")
        if not isinstance(review_request, dict) or not review_request.get("anchor_review_required"):
            return
        if hasattr(self, "graph_worker") and self.graph_worker.isRunning():
            QTimer.singleShot(150, self._maybe_run_anchor_review)
            return

        self._handling_anchor_review = True
        try:
            queue = ReviewQueue.from_analysis_data(analysis_data)
            manifest = queue.enqueue(
                "anchor_review",
                review_request,
                metadata={"experiment_id": self.current_experiment_id},
                actor="gui",
            )
            bindings = analysis_data.setdefault("review_manifest_bindings", {})
            if not isinstance(bindings, dict):
                bindings = {}
                analysis_data["review_manifest_bindings"] = bindings
            bindings["anchor_review"] = str(manifest["id"])
            try:
                # Persist the exact queue identity before an editor can make a
                # terminal decision. This lets either front end apply an
                # offline/detached rejection without creating a replacement.
                self._persist_anchor_review_session_checkpoint(f"binding anchor review {manifest['id']}")
            except Exception as exc:
                self.status_bar.showMessage(f"Could not persist anchor review {manifest['id']}: {exc}")
                QTimer.singleShot(500, self._maybe_run_anchor_review)
                return

            if manifest["status"] in {"pending", "open", "failed"}:
                edit_lease = queue.claim_edit(
                    manifest["id"],
                    expected_revision=manifest["revision"],
                    actor="gui",
                )
                if edit_lease is None:
                    self.status_bar.showMessage("Anchor review is open in another editor")
                    QTimer.singleShot(500, self._maybe_run_anchor_review)
                    return
                manifest = edit_lease.manifest
                try:
                    corrected_artifacts = []
                    entries = review_request.get("entries")
                    if not isinstance(entries, list) or not entries:
                        raise ValueError("Anchor review request does not contain review entries.")
                    for entry_index, entry in enumerate(entries):
                        if not isinstance(entry, dict):
                            raise ValueError(f"Anchor review entry {entry_index} is invalid.")
                        validate_anchor_review_entry(
                            entry,
                            fallback_video_path=review_request.get("raw_video_path"),
                        )
                        # A failed continuation keeps the approved corrections
                        # in the manifest; seed the reopened editor from them
                        # so the user's completed review is not redone.
                        seeded_coords_path = entry.get("anchor_coords_path")
                        for artifact in manifest.get("corrected_artifacts") or []:
                            if not isinstance(artifact, dict):
                                continue
                            if str(artifact.get("role") or "") != "reviewed_anchor_path":
                                continue
                            metadata = artifact.get("metadata") or {}
                            if str(metadata.get("entry_index")) != str(entry_index):
                                continue
                            candidate = str(artifact.get("path") or "")
                            if candidate and os.path.isfile(candidate):
                                seeded_coords_path = candidate
                        staging_path = (
                            queue.review_dir(manifest["id"])
                            / "artifacts"
                            / "staging"
                            / f"{entry_index:03d}_reviewed_{uuid.uuid4().hex}.npy"
                        )
                        corrected_path = self._open_review_dialog(
                            "anchor",
                            staging_path,
                            **anchor_editor_options(
                                review_request,
                                entry,
                                video_path=entry.get("video_path") or review_request.get("raw_video_path"),
                                coords_path=seeded_coords_path,
                                fallback_name="tracking run",
                            ),
                        )
                        if corrected_path is None:
                            queue.reject(
                                manifest["id"],
                                expected_revision=manifest["revision"],
                                actor="gui",
                                reason="anchor_review_cancelled",
                            )
                            if not self._reconcile_bound_rejected_anchor_review(analysis_data):
                                QTimer.singleShot(500, self._maybe_run_anchor_review)
                            return

                        corrected_artifacts.append(
                            {
                                "path": corrected_path,
                                "role": "reviewed_anchor_path",
                                "metadata": {
                                    "entry_index": entry_index,
                                },
                            }
                        )

                    manifest = queue.approve(
                        manifest["id"],
                        expected_revision=manifest["revision"],
                        corrected_artifacts=corrected_artifacts,
                        actor="gui",
                        reason="anchor_review_approved",
                    )
                except Exception as exc:
                    try:
                        current = queue.get(manifest["id"])
                        if current["status"] == "open":
                            queue.fail(
                                manifest["id"],
                                expected_revision=current["revision"],
                                error=str(exc),
                                actor="gui",
                            )
                    except ReviewQueueError:
                        pass
                    QMessageBox.critical(
                        self,
                        "Anchor Review Error",
                        f"Could not prepare the anchor review:\n{exc}",
                    )
                    self.status_bar.showMessage("Anchor review could not be prepared")
                    return
                finally:
                    edit_lease.release()

            if manifest["status"] not in {"approved", "resuming"}:
                return

            resume_lease = queue.claim_resume(
                manifest["id"],
                expected_revision=manifest["revision"],
                actor="gui",
            )
            if resume_lease is None:
                self.status_bar.showMessage("Anchor review continuation is running elsewhere")
                QTimer.singleShot(500, self._maybe_run_anchor_review)
                return

            try:
                resume_request = queue.build_resume_request(resume_lease.review_id)
            except Exception as exc:
                try:
                    queue.fail(
                        resume_lease.review_id,
                        expected_revision=resume_lease.manifest["revision"],
                        error=str(exc),
                        actor="gui",
                    )
                finally:
                    resume_lease.release()
                QMessageBox.critical(
                    self,
                    "Anchor Review Error",
                    f"Could not resume from the reviewed anchors:\n{exc}",
                )
                return

            if (
                get_pending_action(
                    self.final_state.get("analysis_data", {}),
                    "anchor_review",
                )
                != review_request
            ):
                try:
                    queue.fail(
                        resume_lease.review_id,
                        expected_revision=resume_lease.manifest["revision"],
                        error=("Canonical anchor review changed before resume."),
                        actor="gui",
                    )
                finally:
                    resume_lease.release()
                return

            clear_pending_action(self.final_state["analysis_data"], "anchor_review")
            review_mode = str(review_request.get("mode") or "")
            if review_mode == "paintpoint_manual_examples":
                self.status_bar.showMessage("Resuming tracking with PaintPoint examples...")
            else:
                self.status_bar.showMessage("Resuming tracking from reviewed anchors...")
            self._reset_live_deduplication()
            self._accept_worker_signals = True
            self._active_review_queue = queue
            self._active_review_lease = resume_lease
            self._active_review_source_request = review_request
            self._active_review_experiment_id = self.current_experiment_id
            try:
                started = self.graph_worker.execute_anchor_review_resume(
                    resume_request,
                    dict(self.final_state["analysis_data"]),
                    retry_request=review_request,
                )
            except Exception:
                self._rollback_anchor_resume(
                    queue, resume_lease, review_request, "Graph worker could not start anchor continuation."
                )
                raise
            if not started:
                self._rollback_anchor_resume(
                    queue, resume_lease, review_request, "Graph worker was already running."
                )
                QTimer.singleShot(150, self._maybe_run_anchor_review)
                return
            self._autosave_current_session("autosaving approved anchor review")
        except ReviewQueueError as exc:
            self.status_bar.showMessage(f"Anchor review changed in another process: {exc}")
            QTimer.singleShot(300, self._maybe_run_anchor_review)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Anchor Review Error",
                f"Could not run the anchor review:\n{exc}",
            )
            self.status_bar.showMessage("Anchor review failed")
        finally:
            self._handling_anchor_review = False

    def _apply_rejected_pointing_review(
        self,
        analysis_data: dict,
        review_id: str,
    ) -> None:
        """Clear the exact rejected pointing gate; outputs stay unusable."""
        clear_pending_action(analysis_data, "pointing_review")
        bindings = analysis_data.get("review_manifest_bindings")
        if isinstance(bindings, dict) and str(bindings.get("pointing_review") or "") == str(review_id):
            bindings.pop("pointing_review", None)
        try:
            self._persist_anchor_review_session_checkpoint(f"applying rejected pointing review {review_id}")
        except Exception as exc:
            self.status_bar.showMessage(f"Could not persist rejected pointing review {review_id}: {exc}")
            return
        self.status_bar.showMessage("Pointing review rejected — outputs remain unusable")

    def _reconcile_committed_pointing_reviews(self) -> int:
        """Finalize resuming pointing reviews whose result is session-durable."""
        state = getattr(self, "final_state", None)
        if not isinstance(state, dict):
            return 0
        analysis_data = state.get("analysis_data", {})
        if not isinstance(analysis_data, dict):
            return 0
        commits = analysis_data.get("review_continuation_commits")
        if not isinstance(commits, dict):
            commits = {}
        try:
            queue = ReviewQueue.from_analysis_data(analysis_data)
            manifests = queue.list_reviews(
                statuses="resuming",
                action_type="pointing_review",
            )
        except (OSError, TypeError, ValueError, ReviewQueueError):
            return 0
        bindings = analysis_data.get("review_manifest_bindings")
        if isinstance(bindings, dict):
            bound_id = str(bindings.get("pointing_review") or "")
            if bound_id:
                try:
                    bound = queue.get(bound_id)
                except (OSError, TypeError, ValueError, ReviewQueueError):
                    bound = None
                if (
                    isinstance(bound, dict)
                    and str(bound.get("status") or "") == "rejected"
                    and str(bound.get("action_type") or "") == "pointing_review"
                ):
                    if get_pending_action(analysis_data, "pointing_review") == bound.get("request"):
                        self._apply_rejected_pointing_review(analysis_data, bound_id)
                    else:
                        bindings.pop("pointing_review", None)
        reconciled = 0
        pending_request = get_pending_action(analysis_data, "pointing_review")
        for manifest in manifests:
            review_id = str(manifest.get("id") or "")
            record = commits.get(review_id)
            source_request = manifest.get("request")
            valid_commit = (
                isinstance(record, dict)
                and record.get("resolved") is True
                and str(record.get("action_type") or "") == "pointing_review"
            )
            if valid_commit:
                try:
                    valid_commit = int(record.get("resume_revision", -1)) == int(manifest.get("revision", -2))
                except (TypeError, ValueError):
                    valid_commit = False
            if not valid_commit or pending_request == source_request:
                continue
            try:
                lease = queue.claim_resume(
                    review_id,
                    expected_revision=int(manifest["revision"]),
                    actor="gui-recovery",
                )
            except ReviewQueueError:
                continue
            if lease is None:
                continue
            try:
                queue.mark_resumed(
                    review_id,
                    expected_revision=int(lease.manifest["revision"]),
                    actor="gui-recovery",
                    result={"status": "recovered_after_session_commit"},
                )
                reconciled += 1
            except ReviewQueueError:
                pass
            finally:
                lease.release()
        return reconciled

    def _maybe_run_pointing_review(self):
        if self._handling_pointing_review or self._handling_anchor_review:
            return
        self._reconcile_committed_pointing_reviews()
        analysis_data = self.final_state.get("analysis_data", {})
        review_request = get_pending_action(analysis_data, "pointing_review")
        if not isinstance(review_request, dict) or not review_request.get("pointing_review_required"):
            return
        if hasattr(self, "graph_worker") and self.graph_worker.isRunning():
            QTimer.singleShot(150, self._maybe_run_pointing_review)
            return

        self._handling_pointing_review = True
        try:
            queue = ReviewQueue.from_analysis_data(analysis_data)
            manifest = queue.enqueue(
                "pointing_review",
                review_request,
                metadata={"experiment_id": self.current_experiment_id},
                actor="gui",
            )
            bindings = analysis_data.setdefault("review_manifest_bindings", {})
            if not isinstance(bindings, dict):
                bindings = {}
                analysis_data["review_manifest_bindings"] = bindings
            bindings["pointing_review"] = str(manifest["id"])
            try:
                self._persist_anchor_review_session_checkpoint(f"binding pointing review {manifest['id']}")
            except Exception as exc:
                self.status_bar.showMessage(f"Could not persist pointing review {manifest['id']}: {exc}")
                QTimer.singleShot(500, self._maybe_run_pointing_review)
                return

            if manifest["status"] in {"pending", "open", "failed"}:
                edit_lease = queue.claim_edit(
                    manifest["id"],
                    expected_revision=manifest["revision"],
                    actor="gui",
                )
                if edit_lease is None:
                    self.status_bar.showMessage("Pointing review is open in another editor")
                    QTimer.singleShot(500, self._maybe_run_pointing_review)
                    return
                manifest = edit_lease.manifest
                try:
                    staging_path = (
                        queue.review_dir(manifest["id"])
                        / "artifacts"
                        / "staging"
                        / f"reviewed_{uuid.uuid4().hex}.json"
                    )
                    corrected_path = self._open_review_dialog(
                        "pointing",
                        staging_path,
                        **pointing_editor_options(review_request),
                    )
                    if corrected_path is None:
                        queue.reject(
                            manifest["id"],
                            expected_revision=manifest["revision"],
                            actor="gui",
                            reason="pointing_review_cancelled",
                        )
                        self._apply_rejected_pointing_review(analysis_data, str(manifest["id"]))
                        return

                    manifest = queue.approve(
                        manifest["id"],
                        expected_revision=manifest["revision"],
                        corrected_artifacts=[
                            {
                                "path": corrected_path,
                                "role": "reviewed_pointing_path",
                                "metadata": {},
                            }
                        ],
                        actor="gui",
                        reason="pointing_review_approved",
                    )
                except Exception as exc:
                    try:
                        current = queue.get(manifest["id"])
                        if current["status"] == "open":
                            queue.fail(
                                manifest["id"],
                                expected_revision=current["revision"],
                                error=str(exc),
                                actor="gui",
                            )
                    except ReviewQueueError:
                        pass
                    QMessageBox.critical(
                        self,
                        "Pointing Review Error",
                        f"Could not prepare the pointing review:\n{exc}",
                    )
                    self.status_bar.showMessage("Pointing review could not be prepared")
                    return
                finally:
                    edit_lease.release()

            if manifest["status"] not in {"approved", "resuming"}:
                return

            resume_lease = queue.claim_resume(
                manifest["id"],
                expected_revision=manifest["revision"],
                actor="gui",
            )
            if resume_lease is None:
                self.status_bar.showMessage("Pointing review continuation is running elsewhere")
                QTimer.singleShot(500, self._maybe_run_pointing_review)
                return
            try:
                if (
                    get_pending_action(
                        self.final_state.get("analysis_data", {}),
                        "pointing_review",
                    )
                    != review_request
                ):
                    queue.fail(
                        resume_lease.review_id,
                        expected_revision=resume_lease.manifest["revision"],
                        error="Canonical pointing review changed before apply.",
                        actor="gui",
                    )
                    return
                corrected_path = None
                for item in resume_lease.manifest.get("corrected_artifacts") or []:
                    if str(item.get("role") or "") == "reviewed_pointing_path":
                        corrected_path = item.get("path")
                from core.pointing_review import apply_pointing_review_approval

                analysis_data = self.final_state["analysis_data"]
                summary = apply_pointing_review_approval(
                    analysis_data,
                    review_request,
                    corrected_path,
                )
                clear_pending_action(analysis_data, "pointing_review")
                bindings = analysis_data.get("review_manifest_bindings")
                if isinstance(bindings, dict) and str(bindings.get("pointing_review") or "") == str(
                    resume_lease.review_id
                ):
                    bindings.pop("pointing_review", None)
                commits = analysis_data.setdefault("review_continuation_commits", {})
                if not isinstance(commits, dict):
                    commits = {}
                    analysis_data["review_continuation_commits"] = commits
                commits[str(resume_lease.review_id)] = {
                    "action_type": "pointing_review",
                    "status": "success",
                    "resolved": True,
                    "resume_revision": int(resume_lease.manifest["revision"]),
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
                try:
                    self._persist_anchor_review_session_checkpoint(
                        f"checkpointing pointing review {resume_lease.review_id}"
                    )
                except Exception as checkpoint_error:
                    commits.pop(str(resume_lease.review_id), None)
                    ensure_pending_actions(analysis_data)["pointing_review"] = copy.deepcopy(review_request)
                    restored_bindings = analysis_data.setdefault("review_manifest_bindings", {})
                    if isinstance(restored_bindings, dict):
                        restored_bindings["pointing_review"] = str(resume_lease.review_id)
                    try:
                        self._persist_anchor_review_session_checkpoint(
                            f"restoring pointing review {resume_lease.review_id}"
                        )
                    except Exception:
                        pass
                    queue.fail(
                        resume_lease.review_id,
                        expected_revision=resume_lease.manifest["revision"],
                        error=(f"Could not persist the pointing review result: {checkpoint_error}"),
                        actor="gui",
                    )
                    self.status_bar.showMessage("Could not persist the pointing review result")
                    return
                queue.mark_resumed(
                    resume_lease.review_id,
                    expected_revision=resume_lease.manifest["revision"],
                    actor="gui",
                    result={
                        "status": "applied",
                        "points_updated": summary.get("points_updated"),
                        "masks_updated": summary.get("masks_updated"),
                    },
                )
                self.status_bar.showMessage("Pointing review approved — points and masks validated")
            except Exception as exc:
                try:
                    current = queue.get(resume_lease.review_id)
                    if current.get("status") == "resuming":
                        queue.fail(
                            resume_lease.review_id,
                            expected_revision=int(current["revision"]),
                            error=str(exc),
                            actor="gui",
                        )
                except ReviewQueueError:
                    pass
                QMessageBox.critical(
                    self,
                    "Pointing Review Error",
                    f"Could not apply the pointing review:\n{exc}",
                )
                self.status_bar.showMessage("Pointing review failed")
            finally:
                resume_lease.release()
        except ReviewQueueError as exc:
            self.status_bar.showMessage(f"Pointing review changed in another process: {exc}")
            QTimer.singleShot(300, self._maybe_run_pointing_review)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Pointing Review Error",
                f"Could not run the pointing review:\n{exc}",
            )
            self.status_bar.showMessage("Pointing review failed")
        finally:
            self._handling_pointing_review = False
