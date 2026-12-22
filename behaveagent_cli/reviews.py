"""Reconcile review records with terminal jobs and handle user decisions."""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from core.review_queue import (
    ACTIVE_STATUSES,
    ReviewQueue,
    ReviewQueueError,
)
from core.state_utils import (
    clear_pending_action,
    get_pending_action,
    pending_action_requires_review,
)


class ReviewCommandsMixin:
    def _review_queue(self) -> ReviewQueue:
        state = self.session.snapshot()
        return ReviewQueue.from_analysis_data(state.get("analysis_data", {}))

    def _sync_pending_reviews(self) -> list[dict[str, Any]]:
        with self._job_lock:
            state = self.session.snapshot()
            analysis = state.get("analysis_data", {})
            pending = analysis.get("pending_actions")
            if not isinstance(pending, dict):
                pending = {}
            durable_pending = {
                str(action_type): request
                for action_type, request in pending.items()
                if (
                    isinstance(request, dict) and request and pending_action_requires_review(str(action_type))
                )
            }
            queue = ReviewQueue.from_analysis_data(analysis)
            stored_bindings = analysis.get("review_manifest_bindings")
            bindings_snapshot = dict(stored_bindings) if isinstance(stored_bindings, dict) else {}

            bound_manifests: dict[str, dict[str, Any]] = {}
            for action_type, request in durable_pending.items():
                bound_id = str(bindings_snapshot.get(action_type) or "")
                if not bound_id:
                    continue
                try:
                    bound = queue.get(bound_id)
                except ReviewQueueError:
                    continue
                if (
                    str(bound.get("action_type") or "") == action_type
                    and bound.get("request") == request
                    and bound.get("status") in (set(ACTIVE_STATUSES) | {"rejected"})
                ):
                    bound_manifests[action_type] = bound

            needs_publication = durable_pending.keys() - bound_manifests.keys()
            if needs_publication:
                # Commit canonical gates before publishing queue manifests.
                # If enqueue succeeds but binding does not, restart can recover
                # the queue identity from this durable source request.
                self._autosave(
                    guard_empty_overwrite=False,
                    required=True,
                )

            manifests: list[dict[str, Any]] = []
            handled_rejection = False
            for action_type, request in durable_pending.items():
                bound = bound_manifests.get(action_type)
                if bound is not None:
                    if bound.get("status") == "rejected":
                        # A detached editor may have rejected this while no CLI
                        # process was running. Keep the binding until its
                        # terminal decision is durably applied.
                        handled = self._handle_rejected_review(
                            bound,
                            review_queue=queue,
                            require_binding=True,
                            start_queued_prompt=False,
                        )
                        if handled:
                            self._handled_terminal_reviews.add(str(bound["id"]))
                            handled_rejection = True
                        continue
                    manifests.append(bound)
                    continue
                try:
                    manifests.append(
                        queue.enqueue(
                            action_type,
                            request,
                            actor="behaveagent-runtime",
                        )
                    )
                except (ReviewQueueError, OSError, TypeError, ValueError) as exc:
                    # The watcher calls this reconciliation repeatedly, so a
                    # transient queue failure remains retryable.
                    self.renderer.warning(f"Could not persist {action_type} review: {exc}")

            bindings_changed = False
            bindings_before: dict[str, Any] = {}
            bindings_after: dict[str, Any] = {}
            try:
                with self.session.locked_state() as live_state:
                    live_analysis = live_state.setdefault("analysis_data", {})
                    if ReviewQueue.from_analysis_data(live_analysis).root == queue.root:
                        live_pending = live_analysis.get("pending_actions")
                        if not isinstance(live_pending, dict):
                            live_pending = {}
                        bindings = live_analysis.setdefault("review_manifest_bindings", {})
                        if not isinstance(bindings, dict):
                            bindings = {}
                            live_analysis["review_manifest_bindings"] = bindings
                        bindings_before = dict(bindings)
                        for action_type in tuple(bindings):
                            if not pending_action_requires_review(str(action_type)) or not live_pending.get(
                                action_type
                            ):
                                bound_id = str(bindings.get(action_type) or "")
                                try:
                                    bound = queue.get(bound_id) if bound_id else None
                                except ReviewQueueError:
                                    bound = None
                                if not (
                                    isinstance(bound, dict)
                                    and bound.get("status") == "resuming"
                                    and str(bound.get("action_type") or "") == str(action_type)
                                ):
                                    bindings.pop(action_type, None)
                        for manifest in manifests:
                            action_type = str(manifest.get("action_type") or "")
                            if action_type and live_pending.get(action_type) == (
                                manifest.get("request") or {}
                            ):
                                bindings[action_type] = str(manifest["id"])
                        bindings_after = dict(bindings)
                        bindings_changed = bindings_after != bindings_before
            except (OSError, TypeError, ValueError):
                pass
            if bindings_changed:
                # Queue identity is provenance needed to apply detached
                # decisions. Roll it back in memory when its checkpoint fails
                # so the next watcher pass retries the full binding commit.
                try:
                    self._autosave(
                        guard_empty_overwrite=False,
                        required=True,
                    )
                except BaseException:
                    with self.session.locked_state() as live_state:
                        live_analysis = live_state.setdefault("analysis_data", {})
                        current_bindings = live_analysis.get("review_manifest_bindings")
                        if isinstance(current_bindings, dict) and current_bindings == bindings_after:
                            current_bindings.clear()
                            current_bindings.update(bindings_before)
                    raise
            if handled_rejection:
                self._start_next_queued_prompt()
            return manifests

    def _is_canonical_bound_review(
        self,
        queue: ReviewQueue,
        manifest: dict[str, Any],
    ) -> bool:
        """Return whether a queue item is the live session's bound gate."""
        snapshot = self.session.snapshot()
        analysis = snapshot.get("analysis_data", {})
        try:
            if ReviewQueue.from_analysis_data(analysis).root != queue.root:
                return False
        except (OSError, TypeError, ValueError):
            return False
        action_type = str(manifest.get("action_type") or "")
        bindings = analysis.get("review_manifest_bindings")
        return (
            bool(action_type)
            and isinstance(bindings, dict)
            and str(bindings.get(action_type) or "") == str(manifest.get("id") or "")
            and get_pending_action(analysis, action_type) == (manifest.get("request") or {})
        )

    def _is_bound_resuming_recovery(
        self,
        queue: ReviewQueue,
        manifest: dict[str, Any],
    ) -> bool:
        """Recognize the narrow crash state that needs its source gate restored."""
        if manifest.get("status") != "resuming":
            return False
        snapshot = self.session.snapshot()
        analysis = snapshot.get("analysis_data", {})
        try:
            if ReviewQueue.from_analysis_data(analysis).root != queue.root:
                return False
        except (OSError, TypeError, ValueError):
            return False
        action_type = str(manifest.get("action_type") or "")
        bindings = analysis.get("review_manifest_bindings")
        return (
            bool(action_type)
            and isinstance(bindings, dict)
            and str(bindings.get(action_type) or "") == str(manifest.get("id") or "")
            and get_pending_action(analysis, action_type) is None
        )

    def _anchor_review_blocked(self) -> bool:
        state = self.session.snapshot()
        analysis = state.get("analysis_data", {})
        if get_pending_action(analysis, "anchor_review"):
            return True
        bindings = analysis.get("review_manifest_bindings")
        review_id = str(bindings.get("anchor_review") or "") if isinstance(bindings, dict) else ""
        if not review_id:
            return False
        try:
            manifest = ReviewQueue.from_analysis_data(analysis).get(review_id)
        except (ReviewQueueError, OSError, TypeError, ValueError):
            return False
        return manifest.get("status") == "resuming"

    def _pending_tracking_model_gate(
        self,
    ) -> tuple[str, dict[str, Any]] | None:
        analysis = self.session.snapshot().get("analysis_data", {})
        for action_type in (
            "tracking_model_preview",
            "tracking_model_reuse",
            "tracking_training_required",
        ):
            request = get_pending_action(analysis, action_type)
            if isinstance(request, dict) and request:
                return action_type, request
        return None

    def _reconcile_committed_review(
        self,
        queue: ReviewQueue,
        manifest: dict[str, Any],
    ) -> bool:
        """Finalize a durable review whose result is already in the session."""
        if str(manifest.get("status") or "") not in {
            "approved",
            "resuming",
        }:
            return False
        review_id = str(manifest.get("id") or "")
        with self._job_lock:
            snapshot = self.session.snapshot()
            try:
                if ReviewQueue.from_analysis_data(snapshot.get("analysis_data", {})).root != queue.root:
                    return False
            except (OSError, TypeError, ValueError):
                return False
            commits = snapshot.get("analysis_data", {}).get("review_continuation_commits")
            record = commits.get(review_id) if isinstance(commits, dict) else None
            if not isinstance(record, dict) or not record.get("resolved"):
                return False
            if str(record.get("action_type") or "") != str(manifest.get("action_type") or ""):
                return False
            try:
                revision_matches = int(record.get("resume_revision", -1)) == int(manifest.get("revision", -2))
            except (TypeError, ValueError):
                revision_matches = False
            if not revision_matches:
                return False
            action_type = str(manifest.get("action_type") or "")
            if get_pending_action(
                snapshot.get("analysis_data", {}),
                action_type,
            ) == (manifest.get("request") or {}):
                return False
            try:
                lease = queue.claim_resume(
                    review_id,
                    expected_revision=int(manifest["revision"]),
                    actor="behaveagent-cli-recovery",
                )
            except ReviewQueueError:
                return False
            if lease is None:
                return False
            try:
                queue.mark_resumed(
                    review_id,
                    expected_revision=int(lease.manifest["revision"]),
                    actor="behaveagent-cli-recovery",
                    result={
                        "status": "recovered_after_session_commit",
                        "commit_record": dict(record),
                    },
                )
            finally:
                lease.release()
            self._sync_pending_reviews()
            self._autosave()
            return True

    def _watch_reviews(self) -> None:
        while not self._shutdown.wait(0.5):
            if self._closing.is_set():
                continue
            try:
                # The session gate is canonical. Reconcile it before scanning
                # the queue so a transient pre-publication save/enqueue failure
                # cannot leave a blocked workflow without a review.
                self._sync_pending_reviews()
                queue = self._review_queue()
                manifests = [
                    manifest
                    for manifest in queue.list_reviews()
                    if pending_action_requires_review(str(manifest.get("action_type") or ""))
                ]
            except Exception:
                continue
            for manifest in manifests:
                review_id = str(manifest["id"])
                action_type = str(manifest.get("action_type") or "")
                status = str(manifest.get("status") or "")
                if status in {
                    "approved",
                    "resuming",
                } and self._reconcile_committed_review(
                    queue,
                    manifest,
                ):
                    continue
                if status == "rejected" and review_id not in self._handled_terminal_reviews:
                    try:
                        self._handle_rejected_review(
                            manifest,
                            review_queue=queue,
                            require_binding=True,
                        )
                    except Exception as exc:
                        self.renderer.warning(f"Could not persist rejection {review_id}: {exc}")
                    else:
                        self._handled_terminal_reviews.add(review_id)
                if (
                    action_type == "anchor_review"
                    and status in {"approved", "resuming"}
                    and (
                        self._is_canonical_bound_review(queue, manifest)
                        or self._is_bound_resuming_recovery(queue, manifest)
                    )
                    and self.active_job() is None
                ):
                    try:
                        self._start_review_resume_job(queue, manifest)
                    except ReviewQueueError:
                        # Another process may have changed or claimed it between
                        # the directory scan and this attempt.
                        continue
                    except Exception as exc:
                        self.renderer.error(f"Could not resume {review_id}: {exc}")
                if (
                    action_type == "pointing_review"
                    and status in {"approved", "resuming"}
                    and self._is_canonical_bound_review(queue, manifest)
                    and self.active_job() is None
                ):
                    try:
                        message = self._continue_approved_pointing_review(queue, manifest)
                    except ReviewQueueError:
                        continue
                    except Exception as exc:
                        self.renderer.error(f"Could not apply pointing review {review_id}: {exc}")
                    else:
                        self.renderer.success(message)
                if (
                    action_type in {"anchor_review", "pointing_review"}
                    and status == "pending"
                    and self._is_canonical_bound_review(queue, manifest)
                    and bool(self.settings.get("cli/auto_open_reviews", True))
                    and review_id not in self._opened_review_ids
                ):
                    try:
                        with self._job_lock:
                            if not self._is_canonical_bound_review(queue, manifest):
                                continue
                            self._spawn_review_sidecar(
                                manifest,
                                review_queue=queue,
                            )
                            self._opened_review_ids.add(review_id)
                    except Exception as exc:
                        self.renderer.warning(f"Could not open visual review automatically: {exc}")

    def _handle_rejected_review(
        self,
        manifest: dict[str, Any],
        *,
        review_queue: ReviewQueue | None = None,
        require_binding: bool = False,
        start_queued_prompt: bool = True,
    ) -> bool:
        request = manifest.get("request") or {}
        action_type = str(manifest.get("action_type") or "")
        handled = False
        rollback: dict[str, Any] | None = None
        with self._job_lock:
            if review_queue is not None:
                try:
                    if self._review_queue().root != review_queue.root:
                        return False
                except (OSError, TypeError, ValueError):
                    return False
            with self.session.locked_state() as state:
                analysis = state.setdefault("analysis_data", {})
                pending = get_pending_action(analysis, action_type)
                bindings = analysis.get("review_manifest_bindings")
                bound_review_id = bindings.get(action_type) if isinstance(bindings, dict) else None
                if require_binding and str(bound_review_id or "") != str(manifest.get("id") or ""):
                    return False
                if bound_review_id and str(bound_review_id) != str(manifest.get("id") or ""):
                    return False
                if pending == request:
                    rollback = {
                        "request": copy.deepcopy(request),
                        "binding_present": (isinstance(bindings, dict) and action_type in bindings),
                        "binding_value": (
                            copy.deepcopy(bindings.get(action_type)) if isinstance(bindings, dict) else None
                        ),
                    }
                    clear_pending_action(analysis, action_type)
                    if isinstance(bindings, dict):
                        bindings.pop(action_type, None)
                    handled = True
                    if action_type == "anchor_review":
                        raw = str(request.get("raw_video_path") or "")
                        if raw:
                            name = Path(raw).name
                            tracking = analysis.setdefault("tracking_state", {})
                            statuses = tracking.setdefault("tracking_status", {})
                            results = tracking.setdefault("tracking_results", {})
                            cancellation_result = {"message": "Anchor review rejected by user."}
                            rollback.update(
                                {
                                    "tracking_name": name,
                                    "status_present": name in statuses,
                                    "status_value": copy.deepcopy(statuses.get(name)),
                                    "result_present": name in results,
                                    "result_value": copy.deepcopy(results.get(name)),
                                    "cancellation_result": (cancellation_result),
                                }
                            )
                            statuses[name] = "cancelled"
                            results[name] = cancellation_result
            if handled:
                try:
                    self._autosave(
                        guard_empty_overwrite=False,
                        required=True,
                    )
                except BaseException:
                    if rollback is not None:
                        with self.session.locked_state() as state:
                            analysis = state.setdefault("analysis_data", {})
                            pending_actions = analysis.setdefault("pending_actions", {})
                            if isinstance(pending_actions, dict) and action_type not in pending_actions:
                                pending_actions[action_type] = copy.deepcopy(rollback["request"])
                            current_bindings = analysis.setdefault("review_manifest_bindings", {})
                            if (
                                isinstance(current_bindings, dict)
                                and action_type not in current_bindings
                                and rollback["binding_present"]
                            ):
                                current_bindings[action_type] = copy.deepcopy(rollback["binding_value"])
                            tracking_name = rollback.get("tracking_name")
                            tracking = analysis.get("tracking_state")
                            if tracking_name and isinstance(tracking, dict):
                                statuses = tracking.get("tracking_status")
                                if isinstance(statuses, dict) and statuses.get(tracking_name) == "cancelled":
                                    if rollback["status_present"]:
                                        statuses[tracking_name] = copy.deepcopy(rollback["status_value"])
                                    else:
                                        statuses.pop(tracking_name, None)
                                results = tracking.get("tracking_results")
                                if (
                                    isinstance(results, dict)
                                    and results.get(tracking_name) == rollback["cancellation_result"]
                                ):
                                    if rollback["result_present"]:
                                        results[tracking_name] = copy.deepcopy(rollback["result_value"])
                                    else:
                                        results.pop(tracking_name, None)
                        try:
                            self._autosave(
                                guard_empty_overwrite=False,
                                required=True,
                            )
                        except Exception:
                            pass
                    raise
                self.renderer.warning(f"Review {manifest['id']} rejected; continuation cancelled.")
                if start_queued_prompt:
                    self._start_next_queued_prompt()
        return handled

    def _spawn_review_sidecar(
        self,
        manifest: dict[str, Any],
        *,
        review_queue: ReviewQueue | None = None,
    ) -> None:
        queue = review_queue or self._review_queue()
        self._spawn_sidecar(
            "review",
            "--queue-root",
            str(queue.root),
            "--review-id",
            str(manifest["id"]),
        )
        self.renderer.print(
            f"Opened review {manifest['id']} in a detached anchor editor.",
            style="cyan",
        )

    def _cmd_reviews(self, args: list[str]) -> None:
        queue = self._review_queue()
        statuses = args[0] if args else None
        manifests = [
            manifest
            for manifest in queue.list_reviews(statuses=statuses)
            if pending_action_requires_review(str(manifest.get("action_type") or ""))
        ]
        self.renderer.table(
            ["ID", "Action", "Status", "Revision", "Created"],
            [
                [
                    item["id"],
                    item["action_type"],
                    item["status"],
                    item["revision"],
                    item.get("created_at", ""),
                ]
                for item in manifests
            ],
        )

    def _resolve_review(self, value: str | None = None) -> tuple[ReviewQueue, dict[str, Any]]:
        self._sync_pending_reviews()
        queue = self._review_queue()
        if value:
            manifest = queue.get(value)
            if not pending_action_requires_review(str(manifest.get("action_type") or "")):
                raise ValueError("Tracking-model choices are answered in ordinary chat.")
            return queue, manifest
        active = [
            manifest
            for manifest in queue.list_reviews(statuses={"pending", "open", "approved", "failed"})
            if pending_action_requires_review(str(manifest.get("action_type") or ""))
        ]
        if not active:
            resuming = [
                manifest
                for manifest in queue.list_reviews(statuses="resuming")
                if pending_action_requires_review(str(manifest.get("action_type") or ""))
            ]
            if resuming:
                raise ValueError(
                    f"Review {resuming[0]['id']} is currently being resumed; "
                    "wait for that job or use an explicit review id."
                )
            raise ValueError("There is no active review.")
        canonical = [manifest for manifest in active if self._is_canonical_bound_review(queue, manifest)]
        if canonical:
            return queue, canonical[0]
        return queue, active[0]

    def _approve_review_manifest(
        self,
        queue: ReviewQueue,
        manifest: dict[str, Any],
        *,
        corrected_artifacts: list[dict[str, Any]],
        reason: str,
    ) -> dict[str, Any]:
        status = str(manifest.get("status") or "")
        if status == "approved" and not corrected_artifacts:
            return manifest
        if status in {"resuming", "resumed"}:
            raise ValueError(f"Review {manifest['id']} has already started continuation.")
        lease = queue.claim_edit(
            str(manifest["id"]),
            expected_revision=int(manifest["revision"]),
            actor="behaveagent-cli",
        )
        if lease is None:
            raise RuntimeError(f"Review {manifest['id']} is open in another editor.")
        try:
            return queue.approve(
                str(manifest["id"]),
                expected_revision=int(lease.manifest["revision"]),
                corrected_artifacts=corrected_artifacts,
                actor="behaveagent-cli",
                reason=reason,
            )
        finally:
            lease.release()

    def _continue_approved_anchor_review(
        self,
        queue: ReviewQueue,
        manifest: dict[str, Any],
    ) -> str:
        """Bind and start a CLI-approved anchor review without watcher latency."""
        review_id = str(manifest["id"])
        self._sync_pending_reviews()
        current = queue.get(review_id)
        status = str(current.get("status") or "")
        if status == "approved":
            started = self._start_review_resume_job(queue, current)
            current = queue.get(review_id)
            status = str(current.get("status") or "")
            if started:
                return "Tracking continuation started."
        if status == "resuming":
            return "Tracking continuation started."
        if status == "resumed":
            return "Tracking continuation completed."
        if status == "approved" and self.active_job() is not None:
            return "Tracking will resume after the active job."
        raise RuntimeError(
            f"Review {review_id} was approved but its continuation could not "
            "be started. The pending review was left intact for recovery."
        )

    def _continue_approved_pointing_review(
        self,
        queue: ReviewQueue,
        manifest: dict[str, Any],
    ) -> str:
        """Apply an approved pointing review onto the live session and artifacts."""
        from core.pointing_review import apply_pointing_review_approval

        review_id = str(manifest["id"])
        self._sync_pending_reviews()
        current = queue.get(review_id)
        status = str(current.get("status") or "")
        if status == "resumed":
            return "Pointing review already applied."
        if status not in {"approved", "resuming"}:
            raise RuntimeError(f"Review {review_id} is {status!r}; it cannot be applied.")
        lease = queue.claim_resume(
            review_id,
            expected_revision=int(current["revision"]),
            actor="behaveagent-cli",
        )
        if lease is None:
            return "Pointing review continuation is running elsewhere."
        applied = False
        try:
            source_request = lease.manifest.get("request") or {}
            corrected_path = None
            for item in lease.manifest.get("corrected_artifacts") or []:
                if str(item.get("role") or "") == "reviewed_pointing_path":
                    corrected_path = item.get("path")
            with self._job_lock:
                if self._review_queue().root != queue.root:
                    raise RuntimeError(
                        "The active experiment changed before the pointing review could be applied."
                    )
                with self.session.locked_state() as state:
                    analysis = state.setdefault("analysis_data", {})
                    analysis_before = copy.deepcopy(analysis)
                    try:
                        if get_pending_action(analysis, "pointing_review") == source_request:
                            apply_pointing_review_approval(
                                analysis,
                                source_request,
                                corrected_path,
                            )
                            clear_pending_action(analysis, "pointing_review")
                            bindings = analysis.get("review_manifest_bindings")
                            if (
                                isinstance(bindings, dict)
                                and str(bindings.get("pointing_review") or "") == review_id
                            ):
                                bindings.pop("pointing_review", None)
                            applied = True
                        commits = analysis.setdefault("review_continuation_commits", {})
                        if not isinstance(commits, dict):
                            commits = {}
                            analysis["review_continuation_commits"] = commits
                        commits[review_id] = {
                            "action_type": "pointing_review",
                            "status": "success",
                            "resolved": True,
                            "resume_revision": int(lease.manifest["revision"]),
                            "applied": applied,
                            "superseded": not applied,
                            "completed_at": (datetime.now().astimezone().isoformat()),
                        }
                        self._autosave(
                            guard_empty_overwrite=False,
                            required=True,
                        )
                    except BaseException:
                        state["analysis_data"] = analysis_before
                        try:
                            self._autosave(guard_empty_overwrite=False)
                        except Exception:
                            pass
                        raise
                queue.mark_resumed(
                    review_id,
                    expected_revision=int(lease.manifest["revision"]),
                    actor="behaveagent-cli",
                    result={
                        "status": "applied" if applied else "superseded",
                    },
                )
        except BaseException as exc:
            try:
                failed_current = queue.get(review_id)
                if failed_current.get("status") == "resuming":
                    queue.fail(
                        review_id,
                        expected_revision=int(failed_current["revision"]),
                        error=f"pointing review apply failed: {exc}",
                        actor="behaveagent-cli",
                    )
            except ReviewQueueError:
                pass
            raise
        finally:
            lease.release()
        if applied:
            return "Pointing outputs validated by manual review."
        return "That pointing review was no longer the active gate; the current workflow was unchanged."

    def _reject_review_manifest(
        self,
        queue: ReviewQueue,
        manifest: dict[str, Any],
        *,
        reason: str,
    ) -> dict[str, Any]:
        lease = queue.claim_edit(
            str(manifest["id"]),
            expected_revision=int(manifest["revision"]),
            actor="behaveagent-cli",
        )
        if lease is None:
            raise RuntimeError(f"Review {manifest['id']} is open in another editor.")
        try:
            return queue.reject(
                str(manifest["id"]),
                expected_revision=int(lease.manifest["revision"]),
                actor="behaveagent-cli",
                reason=reason,
            )
        finally:
            lease.release()

    def _cmd_review(self, args: list[str]) -> None:
        action = args[0].lower() if args else "status"
        review_id = args[1] if len(args) > 1 else None
        queue, manifest = self._resolve_review(review_id)
        action_type = str(manifest.get("action_type") or "")
        if action in {"status", "show"}:
            self.renderer.print(json.dumps(manifest, indent=2, default=str))
            return
        if action == "open" and action_type not in {
            "anchor_review",
            "pointing_review",
        }:
            raise ValueError(
                f"`/review open` is only valid for anchor or pointing reviews; "
                f"{manifest['id']} is {action_type or 'an unknown review type'}. "
                "Use `/approve` or the action-specific command instead."
            )
        if (
            action
            in {
                "sheet",
                "contact-sheet",
                "contact_sheet",
                "import",
            }
            and action_type != "anchor_review"
        ):
            raise ValueError(
                f"`/review {action}` is only valid for anchor reviews; "
                f"{manifest['id']} is {action_type or 'an unknown review type'}. "
                "Use `/approve` or the action-specific command instead."
            )
        if action == "open":
            self._spawn_review_sidecar(
                manifest,
                review_queue=queue,
            )
            self._opened_review_ids.add(str(manifest["id"]))
            return
        if action in {"sheet", "contact-sheet", "contact_sheet"}:
            from core.media_review import KeypointOverlay, create_contact_sheet

            request = manifest.get("request") or {}
            if manifest.get("status") in {"approved", "resuming", "resumed"}:
                request = queue.build_resume_request(str(manifest["id"]))
            outputs = []
            for index, entry in enumerate(request.get("entries") or []):
                if not isinstance(entry, dict):
                    continue
                video = entry.get("video_path") or request.get("raw_video_path")
                if not video:
                    continue
                output = queue.review_dir(manifest["id"]) / "artifacts" / f"contact_sheet_{index:03d}.jpg"
                overlay = KeypointOverlay.from_review_entry(entry)
                artifact = create_contact_sheet(
                    video,
                    entry.get("sampled_frame_indices"),
                    output,
                    overlay=overlay,
                    title=entry.get("display_name") or f"Review entry {index + 1}",
                )
                outputs.append(artifact.path)
                self._spawn_sidecar("open", artifact.path)
            if not outputs:
                raise ValueError("This review has no renderable video entries.")
            self.renderer.success("Rendered contact sheet(s):\n" + "\n".join(outputs))
            return
        if action == "import":
            if len(args) < 3:
                raise ValueError("Usage: /review import REVIEW_ID CORRECTED.npy [...]")
            corrections = [
                {
                    "path": str(Path(path).expanduser().resolve()),
                    "role": "reviewed_anchor_path",
                    "metadata": {"entry_index": index},
                    "copy": True,
                }
                for index, path in enumerate(args[2:])
            ]
            approved = self._approve_review_manifest(
                queue,
                manifest,
                corrected_artifacts=corrections,
                reason="headless_corrections_imported",
            )
            continuation = self._continue_approved_anchor_review(
                queue,
                approved,
            )
            self.renderer.success(f"Approved {manifest['id']} with imported corrections. {continuation}")
            return
        raise ValueError("Usage: /review status|open|sheet|import [REVIEW_ID]")

    def _cmd_approve(self, args: list[str]) -> None:
        review_id = args[0] if args else None
        queue, manifest = self._resolve_review(review_id)
        action_type = str(manifest.get("action_type") or "")
        correction_role = (
            "reviewed_pointing_path" if action_type == "pointing_review" else "reviewed_anchor_path"
        )
        corrections = [
            {
                "path": str(Path(path).expanduser().resolve()),
                "role": correction_role,
                "metadata": {"entry_index": index},
                "copy": True,
            }
            for index, path in enumerate(args[1:])
        ]
        approved = self._approve_review_manifest(
            queue,
            manifest,
            corrected_artifacts=corrections,
            reason="approved_from_terminal",
        )
        if action_type == "anchor_review":
            continuation = self._continue_approved_anchor_review(
                queue,
                approved,
            )
            self.renderer.success(f"Approved review {manifest['id']}. {continuation}")
        elif action_type == "pointing_review":
            continuation = self._continue_approved_pointing_review(
                queue,
                approved,
            )
            self.renderer.success(f"Approved review {manifest['id']}. {continuation}")
        else:
            self.renderer.success(f"Approved review {manifest['id']}.")

    def _cmd_reject(self, args: list[str]) -> None:
        review_id = args[0] if args else None
        queue, manifest = self._resolve_review(review_id)
        rejected = self._reject_review_manifest(
            queue,
            manifest,
            reason="rejected_from_terminal",
        )
        handled = self._handle_rejected_review(
            rejected,
            review_queue=queue,
            require_binding=True,
            start_queued_prompt=False,
        )
        self._handled_terminal_reviews.add(str(manifest["id"]))
        if handled:
            self.renderer.warning(f"Rejected review {manifest['id']}.")
        else:
            self.renderer.warning(
                f"Rejected queue record {manifest['id']}; it was not the "
                "live bound gate, so the current workflow was unchanged."
            )
        # Rejection is cancellation; it does not imply another continuation.
        self._start_next_queued_prompt()
