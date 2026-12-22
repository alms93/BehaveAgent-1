"""Durable, UI-neutral workflow review queue.

Review requests originate in canonical ``analysis_data["pending_actions"]`` but
may outlive a GUI or terminal process.  This module persists an immutable
snapshot of each request under::

    <experiment>/long_term_memory/reviews/<review_id>/review.json

Only the decision state, decision artifacts, and transition history are
mutable.  Every mutation is guarded by both a process lock and an optimistic
revision check so two front ends cannot resume the same GPU workflow.
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from core.file_store import atomic_write_json

SCHEMA_VERSION = 1
MANIFEST_FILENAME = "review.json"
ACTIVE_STATUSES = frozenset({"pending", "open", "approved", "resuming", "failed"})
TERMINAL_STATUSES = frozenset({"rejected", "resumed"})
REVIEW_STATUSES = frozenset({"pending", "open", "approved", "resuming", "rejected", "resumed", "failed"})

_TRANSITIONS = {
    "pending": frozenset({"open", "approved", "rejected", "failed"}),
    "open": frozenset({"approved", "rejected", "failed"}),
    "approved": frozenset({"resuming", "resumed", "failed"}),
    "resuming": frozenset({"resuming", "resumed", "failed"}),
    "failed": frozenset({"open"}),
    "rejected": frozenset(),
    "resumed": frozenset(),
}
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SOURCE_PATH_KEYS = (
    "raw_video_path",
    "video_path",
    "anchor_coords_path",
    "review_bundle_path",
    "object_masks_path",
    "object_boxes_path",
    "base_anchor_coords_path",
    "base_object_masks_path",
    "base_object_boxes_path",
)


class ReviewQueueError(RuntimeError):
    """Base class for durable-review errors."""


class ReviewNotFoundError(ReviewQueueError):
    """Raised when a requested review id does not exist."""


class ReviewConflictError(ReviewQueueError):
    """Raised when an optimistic revision is stale."""


class InvalidReviewTransition(ReviewQueueError):
    """Raised when a status transition is not permitted."""


class ReviewCorruptionError(ReviewQueueError):
    """Raised when an on-disk manifest has been damaged or tampered with."""


class ReviewArtifactError(ReviewQueueError):
    """Raised when source/corrected artifact provenance is invalid."""


@dataclass
class ReviewLease:
    """OS-backed lease held while a durable review is edited or resumed."""

    review_id: str
    purpose: str
    manifest: dict[str, Any]
    _handle: Any
    _released: bool = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._handle.close()

    def __enter__(self) -> "ReviewLease":
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    """Return a detached JSON-compatible value without importing NumPy."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    item_method = getattr(value, "item", None)
    if callable(item_method):
        try:
            return _json_safe(item_method())
        except (TypeError, ValueError):
            pass
    raise TypeError(f"Review data is not JSON serializable: {type(value).__name__}")


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        _json_safe(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_tree_provenance(
    root: Path,
    *,
    max_hash_bytes: int,
) -> dict[str, Any]:
    """Build a deterministic recursive directory fingerprint.

    File contents are hashed until the aggregate byte budget is exhausted;
    every remaining entry still contributes its relative path, kind, size, and
    nanosecond mtime. Symlinks contribute their link target and are not followed.
    """

    remaining = max(0, int(max_hash_bytes))
    hashed_bytes = 0
    total_file_bytes = 0
    omitted_files = 0
    entries: list[dict[str, Any]] = []

    def add_entry(child: Path) -> None:
        nonlocal remaining, hashed_bytes, total_file_bytes, omitted_files
        item_stat = child.lstat()
        mode = item_stat.st_mode
        entry: dict[str, Any] = {
            "path": child.relative_to(root).as_posix(),
            "size_bytes": int(item_stat.st_size),
            "mtime_ns": int(item_stat.st_mtime_ns),
        }
        if stat.S_ISLNK(mode):
            entry["kind"] = "symlink"
            entry["target"] = os.readlink(child)
        elif stat.S_ISDIR(mode):
            entry["kind"] = "directory"
        elif stat.S_ISREG(mode):
            entry["kind"] = "file"
            total_file_bytes += int(item_stat.st_size)
            if item_stat.st_size <= remaining:
                entry["sha256"] = _sha256_file(child)
                remaining -= int(item_stat.st_size)
                hashed_bytes += int(item_stat.st_size)
            else:
                entry["sha256"] = None
                omitted_files += 1
        else:
            entry["kind"] = "special"
            entry["mode"] = int(mode)
        entries.append(entry)

    def raise_walk_error(error: OSError) -> None:
        raise error

    for current, directory_names, file_names in os.walk(
        root,
        topdown=True,
        followlinks=False,
        onerror=raise_walk_error,
    ):
        directory_names.sort()
        file_names.sort()
        current_path = Path(current)
        for name in tuple(directory_names):
            child = current_path / name
            add_entry(child)
            if child.is_symlink():
                directory_names.remove(name)
        for name in file_names:
            add_entry(current_path / name)

    return {
        "tree_hash_version": 1,
        "tree_sha256": _sha256_bytes(_canonical_json(entries)),
        "tree_entry_count": len(entries),
        "tree_total_file_bytes": total_file_bytes,
        "tree_hashed_bytes": hashed_bytes,
        "tree_hash_omitted_files": omitted_files,
        "tree_hash_limit_bytes": int(max_hash_bytes),
    }


def _source_snapshot(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": manifest.get("id"),
        "action_type": manifest.get("action_type"),
        "request": manifest.get("request"),
        "metadata": manifest.get("metadata"),
        "created_at": manifest.get("created_at"),
        "source_artifacts": manifest.get("source_artifacts"),
        "request_fingerprint": manifest.get("request_fingerprint"),
    }


def _source_snapshot_sha256(manifest: Mapping[str, Any]) -> str:
    return _sha256_bytes(_canonical_json(_source_snapshot(manifest)))


def _request_fingerprint(action_type: str, request: Mapping[str, Any]) -> str:
    return _sha256_bytes(_canonical_json({"action_type": str(action_type), "request": request}))


def _validate_review_id(review_id: str) -> str:
    review_id = str(review_id or "")
    if not _ID_RE.fullmatch(review_id) or review_id in {".", ".."}:
        raise ValueError(
            "review_id must contain only letters, numbers, '.', '_', or '-' "
            "and must not contain path separators"
        )
    return review_id


def _safe_component(value: str, fallback: str = "artifact") -> str:
    component = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "")).strip("._")
    return component[:80] or fallback


def _open_lock(path: Path):
    """Transfer descriptor ownership to the file object exactly once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        return os.fdopen(descriptor, "a+", encoding="utf-8")
    except BaseException:
        os.close(descriptor)
        raise


@contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    with _open_lock(path) as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _try_exclusive_lock(path: Path) -> Any | None:
    handle = _open_lock(path)
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    except BaseException:
        handle.close()
        raise
    return handle


def _atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_json(path, _json_safe(payload), sort_keys=True, ensure_ascii=False, allow_nan=False)
    # A review decision must survive a restart even if the writer exits immediately.
    try:
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError:
        pass


def _normalize_artifact_input(
    value: str | os.PathLike[str] | Mapping[str, Any],
    *,
    default_role: str,
) -> dict[str, Any]:
    if isinstance(value, Mapping):
        raw = dict(value)
        path = raw.pop("path", None)
        role = raw.pop("role", default_role)
        metadata = raw.pop("metadata", {})
        copy_artifact = raw.pop("copy", True)
        if raw:
            metadata = {**dict(metadata or {}), **_json_safe(raw)}
    else:
        path = value
        role = default_role
        metadata = {}
        copy_artifact = True
    if not path:
        raise ReviewArtifactError(f"Artifact '{role}' has no path.")
    return {
        "path": os.fspath(path),
        "role": str(role or default_role),
        "metadata": _json_safe(metadata or {}),
        "copy": bool(copy_artifact),
    }


def _artifact_provenance(
    path: str | os.PathLike[str],
    *,
    role: str,
    immutable: bool,
    provenance: str,
    metadata: Mapping[str, Any] | None = None,
    max_hash_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve(strict=False)
    record: dict[str, Any] = {
        "role": str(role),
        "path": str(resolved),
        "immutable": bool(immutable),
        "provenance": str(provenance),
        "exists": resolved.exists(),
        "metadata": _json_safe(metadata or {}),
    }
    if not resolved.exists():
        record["kind"] = "missing"
        return record
    stat = resolved.stat()
    record.update(
        {
            "kind": "file" if resolved.is_file() else "directory",
            "size_bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
    )
    if resolved.is_file() and stat.st_size <= int(max_hash_bytes):
        record["sha256"] = _sha256_file(resolved)
    elif resolved.is_file():
        record["sha256"] = None
        record["hash_omitted_reason"] = "file_exceeds_hash_limit"
    elif resolved.is_dir():
        record.update(
            _directory_tree_provenance(
                resolved,
                max_hash_bytes=max_hash_bytes,
            )
        )
    return record


def _iter_request_source_paths(request: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    def emit(container: Mapping[str, Any], prefix: str) -> Iterator[dict[str, Any]]:
        for key in _SOURCE_PATH_KEYS:
            path = container.get(key)
            if path:
                yield {
                    "path": path,
                    "role": f"{prefix}{key}",
                    "metadata": {},
                    "copy": False,
                }

    yield from emit(request, "request.")
    for index, entry in enumerate(request.get("entries") or []):
        if isinstance(entry, Mapping):
            yield from emit(entry, f"entry.{index}.")


class ReviewQueue:
    """Persistent review store with revision-checked state transitions."""

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.root.is_dir():
            raise ValueError(f"Review queue root is not a directory: {self.root}")
        self._queue_lock_path = self.root / ".queue.lock"

    @classmethod
    def for_experiment(cls, experiment_root: str | os.PathLike[str]) -> "ReviewQueue":
        return cls(Path(experiment_root) / "long_term_memory" / "reviews")

    @classmethod
    def from_analysis_data(cls, analysis_data: Mapping[str, Any]) -> "ReviewQueue":
        ltm = analysis_data.get("long_term_memory_dir")
        if ltm:
            return cls(Path(str(ltm)) / "reviews")
        experiment_root = analysis_data.get("experiment_root")
        if not experiment_root:
            raise ValueError("An experiment_root or long_term_memory_dir is required for durable reviews.")
        return cls.for_experiment(str(experiment_root))

    def review_dir(self, review_id: str) -> Path:
        return self.root / _validate_review_id(review_id)

    def manifest_path(self, review_id: str) -> Path:
        return self.review_dir(review_id) / MANIFEST_FILENAME

    def _read_manifest(self, review_id: str) -> dict[str, Any]:
        path = self.manifest_path(review_id)
        if not path.is_file():
            raise ReviewNotFoundError(f"Review not found: {review_id}")
        try:
            with path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ReviewCorruptionError(f"Could not read review manifest {path}: {exc}") from exc
        try:
            self._validate_manifest(manifest, expected_id=review_id)
        except ReviewCorruptionError:
            raise
        except Exception as exc:
            raise ReviewCorruptionError(f"Review manifest {path} is malformed: {exc}") from exc
        return manifest

    @staticmethod
    def _validate_manifest(manifest: Mapping[str, Any], *, expected_id: str | None = None) -> None:
        if not isinstance(manifest, Mapping):
            raise ReviewCorruptionError("Review manifest is not a JSON object.")
        if int(manifest.get("schema_version", -1)) != SCHEMA_VERSION:
            raise ReviewCorruptionError(f"Unsupported review schema: {manifest.get('schema_version')!r}")
        review_id = str(manifest.get("id") or "")
        if expected_id is not None and review_id != str(expected_id):
            raise ReviewCorruptionError(f"Manifest id {review_id!r} does not match {expected_id!r}.")
        if manifest.get("status") not in REVIEW_STATUSES:
            raise ReviewCorruptionError(f"Invalid review status: {manifest.get('status')!r}")
        revision = manifest.get("revision")
        if not isinstance(revision, int) or revision < 0:
            raise ReviewCorruptionError(f"Invalid review revision: {revision!r}")
        expected_snapshot = _source_snapshot_sha256(manifest)
        if manifest.get("source_snapshot_sha256") != expected_snapshot:
            raise ReviewCorruptionError(
                "Immutable review request/source provenance no longer matches its recorded digest."
            )

    def get(self, review_id: str) -> dict[str, Any]:
        return copy.deepcopy(self._read_manifest(_validate_review_id(review_id)))

    def list_reviews(
        self,
        *,
        statuses: str | Iterable[str] | None = None,
        action_type: str | None = None,
    ) -> list[dict[str, Any]]:
        if statuses is None:
            status_filter = None
        elif isinstance(statuses, str):
            status_filter = {statuses}
        else:
            status_filter = {str(value) for value in statuses}
        if status_filter is not None:
            unknown = status_filter - REVIEW_STATUSES
            if unknown:
                raise ValueError(f"Unknown review statuses: {sorted(unknown)}")

        manifests: list[dict[str, Any]] = []
        for child in self.root.iterdir():
            if not child.is_dir() or not _ID_RE.fullmatch(child.name):
                continue
            try:
                manifest = self._read_manifest(child.name)
            except ReviewQueueError:
                continue
            if status_filter is not None and manifest["status"] not in status_filter:
                continue
            if action_type is not None and manifest["action_type"] != str(action_type):
                continue
            manifests.append(manifest)
        manifests.sort(
            key=lambda item: (str(item.get("created_at") or ""), str(item["id"])),
            reverse=True,
        )
        return copy.deepcopy(manifests)

    def enqueue(
        self,
        action_type: str,
        request: Mapping[str, Any],
        *,
        metadata: Mapping[str, Any] | None = None,
        source_artifacts: Sequence[str | os.PathLike[str] | Mapping[str, Any]] | None = None,
        review_id: str | None = None,
        deduplicate: bool = True,
        actor: str = "agent",
    ) -> dict[str, Any]:
        action_type = str(action_type or "").strip()
        if not action_type:
            raise ValueError("action_type is required.")
        if not isinstance(request, Mapping):
            raise TypeError("request must be a mapping.")
        detached_request = _json_safe(request)
        detached_metadata = _json_safe(metadata or {})
        fingerprint = _request_fingerprint(action_type, detached_request)

        with _exclusive_lock(self._queue_lock_path):
            if deduplicate:
                for existing in self.list_reviews(statuses=ACTIVE_STATUSES, action_type=action_type):
                    if existing.get("request_fingerprint") == fingerprint:
                        return existing

            if review_id is None:
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
                review_id = f"{timestamp}_{_safe_component(action_type, 'review')}_{uuid.uuid4().hex[:10]}"
            review_id = _validate_review_id(review_id)
            destination = self.review_dir(review_id)
            if destination.exists():
                raise ReviewConflictError(f"Review id already exists: {review_id}")

            source_inputs = list(_iter_request_source_paths(detached_request))
            for index, value in enumerate(source_artifacts or []):
                source_inputs.append(_normalize_artifact_input(value, default_role=f"source.{index}"))
            seen: set[tuple[str, str]] = set()
            sources: list[dict[str, Any]] = []
            for item in source_inputs:
                normalized = _normalize_artifact_input(item, default_role="source")
                resolved = str(Path(normalized["path"]).expanduser().resolve(strict=False))
                key = (normalized["role"], resolved)
                if key in seen:
                    continue
                seen.add(key)
                sources.append(
                    _artifact_provenance(
                        resolved,
                        role=normalized["role"],
                        immutable=True,
                        provenance="source",
                        metadata=normalized["metadata"],
                    )
                )

            created_at = _utc_now()
            manifest: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "id": review_id,
                "action_type": action_type,
                "status": "pending",
                "revision": 0,
                "created_at": created_at,
                "updated_at": created_at,
                "request_fingerprint": fingerprint,
                "request": detached_request,
                "metadata": detached_metadata,
                "source_artifacts": sources,
                "corrected_artifacts": [],
                "history": [
                    {
                        "revision": 0,
                        "from": None,
                        "to": "pending",
                        "at": created_at,
                        "actor": str(actor or "agent"),
                        "reason": "review_enqueued",
                    }
                ],
            }
            manifest["source_snapshot_sha256"] = _source_snapshot_sha256(manifest)

            temporary_dir = Path(tempfile.mkdtemp(prefix=f".{review_id}.", dir=self.root))
            try:
                _atomic_json_write(temporary_dir / MANIFEST_FILENAME, manifest)
                os.rename(temporary_dir, destination)
            except BaseException:
                shutil.rmtree(temporary_dir, ignore_errors=True)
                raise
            return copy.deepcopy(manifest)

    def _transition(
        self,
        review_id: str,
        to_status: str,
        *,
        expected_revision: int,
        actor: str,
        reason: str | None,
        corrected_artifacts: Sequence[str | os.PathLike[str] | Mapping[str, Any]] | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        review_id = _validate_review_id(review_id)
        to_status = str(to_status)
        if to_status not in REVIEW_STATUSES:
            raise ValueError(f"Unknown review status: {to_status}")
        review_dir = self.review_dir(review_id)
        if not (review_dir / MANIFEST_FILENAME).is_file():
            raise ReviewNotFoundError(f"Review not found: {review_id}")
        lock_path = review_dir / ".lock"
        with _exclusive_lock(lock_path):
            manifest = self._read_manifest(review_id)
            current_revision = int(manifest["revision"])
            if int(expected_revision) != current_revision:
                raise ReviewConflictError(
                    f"Review {review_id} is at revision {current_revision}, "
                    f"not expected revision {expected_revision}."
                )
            current_status = str(manifest["status"])
            if to_status not in _TRANSITIONS[current_status]:
                raise InvalidReviewTransition(
                    f"Review {review_id} cannot transition from {current_status!r} to {to_status!r}."
                )
            if to_status == "approved":
                mismatches = self._artifact_mismatches(manifest.get("source_artifacts") or [])
                if mismatches:
                    first = mismatches[0]
                    raise ReviewArtifactError(
                        "An immutable review source changed before approval: "
                        f"{first.get('role')} ({first.get('reason')}) at "
                        f"{first.get('path')}"
                    )

            staged: list[dict[str, Any]] | None = None
            if corrected_artifacts is not None:
                staged = self._stage_corrected_artifacts(review_id, manifest, corrected_artifacts)

            updated = copy.deepcopy(manifest)
            if staged is not None:
                updated["corrected_artifacts"] = staged
            updated["status"] = to_status
            updated["revision"] = current_revision + 1
            updated["updated_at"] = _utc_now()
            event: dict[str, Any] = {
                "revision": updated["revision"],
                "from": current_status,
                "to": to_status,
                "at": updated["updated_at"],
                "actor": str(actor or "unknown"),
                "reason": str(reason or f"review_{to_status}"),
            }
            if details:
                event["details"] = _json_safe(details)
            updated.setdefault("history", []).append(event)
            _atomic_json_write(self.manifest_path(review_id), updated)
            return copy.deepcopy(updated)

    def claim_edit(
        self,
        review_id: str,
        *,
        expected_revision: int,
        actor: str = "user",
    ) -> ReviewLease | None:
        """Claim the editor across processes, recovering an abandoned editor."""
        review_id = _validate_review_id(review_id)
        handle = _try_exclusive_lock(self.review_dir(review_id) / ".edit.lock")
        if handle is None:
            return None
        try:
            manifest = self.get(review_id)
            if int(manifest["revision"]) != int(expected_revision):
                raise ReviewConflictError(
                    f"Review {review_id} is at revision {manifest['revision']}, "
                    f"not expected revision {expected_revision}."
                )
            if manifest["status"] in {"pending", "failed"}:
                previous_status = manifest["status"]
                manifest = self._transition(
                    review_id,
                    "open",
                    expected_revision=manifest["revision"],
                    actor=actor,
                    reason=(
                        "review_edit_started" if previous_status == "pending" else "failed_review_reopened"
                    ),
                )
            elif manifest["status"] != "open":
                raise InvalidReviewTransition(
                    f"Review {review_id} cannot be edited from {manifest['status']!r}."
                )
            return ReviewLease(review_id, "edit", manifest, handle)
        except BaseException:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()
            raise

    def claim_resume(
        self,
        review_id: str,
        *,
        expected_revision: int,
        actor: str = "agent",
    ) -> ReviewLease | None:
        """Claim expensive continuation work exactly once across processes."""
        review_id = _validate_review_id(review_id)
        handle = _try_exclusive_lock(self.review_dir(review_id) / ".resume.lock")
        if handle is None:
            return None
        try:
            manifest = self.get(review_id)
            if int(manifest["revision"]) != int(expected_revision):
                raise ReviewConflictError(
                    f"Review {review_id} is at revision {manifest['revision']}, "
                    f"not expected revision {expected_revision}."
                )
            if manifest["status"] not in {"approved", "resuming"}:
                raise InvalidReviewTransition(
                    f"Review {review_id} cannot resume from {manifest['status']!r}."
                )
            previous_status = manifest["status"]
            manifest = self._transition(
                review_id,
                "resuming",
                expected_revision=manifest["revision"],
                actor=actor,
                reason=(
                    "workflow_resume_claimed"
                    if previous_status == "approved"
                    else "workflow_resume_reclaimed"
                ),
                details={"pid": os.getpid(), "claim_id": uuid.uuid4().hex},
            )
            return ReviewLease(review_id, "resume", manifest, handle)
        except BaseException:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()
            raise

    def _stage_corrected_artifacts(
        self,
        review_id: str,
        manifest: Mapping[str, Any],
        artifacts: Sequence[str | os.PathLike[str] | Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        review_dir = self.review_dir(review_id)
        source_paths = {
            str(Path(item["path"]).resolve(strict=False))
            for item in manifest.get("source_artifacts") or []
            if item.get("path")
        }
        corrected_dir = review_dir / "artifacts" / "corrected"
        corrected_dir.mkdir(parents=True, exist_ok=True)
        staged: list[dict[str, Any]] = []
        for index, value in enumerate(artifacts):
            item = _normalize_artifact_input(value, default_role=f"corrected.{index}")
            source = Path(item["path"]).expanduser().resolve(strict=False)
            if not source.is_file():
                raise ReviewArtifactError(f"Corrected artifact is not a readable file: {source}")
            if str(source) in source_paths:
                raise ReviewArtifactError(
                    f"A corrected artifact cannot overwrite or alias an immutable source artifact: {source}"
                )

            if item["copy"] and not source.is_relative_to(review_dir):
                role = _safe_component(item["role"], "corrected")
                destination = corrected_dir / (f"{index:03d}_{role}_{uuid.uuid4().hex[:8]}_{source.name}")
                descriptor, temp_name = tempfile.mkstemp(
                    prefix=f".{destination.name}.",
                    suffix=".tmp",
                    dir=corrected_dir,
                )
                os.close(descriptor)
                temporary = Path(temp_name)
                try:
                    shutil.copy2(source, temporary)
                    os.replace(temporary, destination)
                finally:
                    if temporary.exists():
                        temporary.unlink()
                durable_path = destination
            else:
                durable_path = source
            staged.append(
                _artifact_provenance(
                    durable_path,
                    role=item["role"],
                    immutable=True,
                    provenance="corrected",
                    metadata={
                        **dict(item["metadata"]),
                        "submitted_path": str(source),
                        "copied_into_review": str(durable_path) != str(source),
                    },
                )
            )
        return staged

    @staticmethod
    def _artifact_mismatches(
        artifacts: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        mismatches: list[dict[str, Any]] = []
        for artifact in artifacts:
            recorded_path = artifact.get("path")
            if not recorded_path:
                mismatches.append(
                    {
                        "role": artifact.get("role"),
                        "path": None,
                        "reason": "missing_recorded_path",
                    }
                )
                continue
            path = Path(str(recorded_path)).resolve(strict=False)
            recorded_exists = bool(artifact.get("exists"))
            if path.exists() != recorded_exists:
                mismatches.append(
                    {
                        "role": artifact.get("role"),
                        "path": str(path),
                        "reason": ("artifact_appeared" if path.exists() else "artifact_missing"),
                    }
                )
                continue
            if not path.exists():
                continue
            recorded_kind = artifact.get("kind")
            current_kind = "file" if path.is_file() else "directory"
            if current_kind != recorded_kind:
                mismatches.append(
                    {
                        "role": artifact.get("role"),
                        "path": str(path),
                        "reason": "artifact_kind_changed",
                    }
                )
                continue
            stat = path.stat()
            recorded_sha = artifact.get("sha256")
            if path.is_file() and recorded_sha:
                if _sha256_file(path) != str(recorded_sha):
                    mismatches.append(
                        {
                            "role": artifact.get("role"),
                            "path": str(path),
                            "reason": "artifact_content_changed",
                        }
                    )
                continue
            recorded_tree_sha = artifact.get("tree_sha256")
            if path.is_dir() and recorded_tree_sha:
                try:
                    current_tree = _directory_tree_provenance(
                        path,
                        max_hash_bytes=int(
                            artifact.get(
                                "tree_hash_limit_bytes",
                                64 * 1024 * 1024,
                            )
                        ),
                    )
                except (OSError, TypeError, ValueError) as exc:
                    mismatches.append(
                        {
                            "role": artifact.get("role"),
                            "path": str(path),
                            "reason": "directory_scan_failed",
                            "details": str(exc),
                        }
                    )
                    continue
                if current_tree["tree_sha256"] != str(recorded_tree_sha):
                    mismatches.append(
                        {
                            "role": artifact.get("role"),
                            "path": str(path),
                            "reason": "artifact_content_changed",
                        }
                    )
                continue
            if int(artifact.get("size_bytes", -1)) != int(stat.st_size) or int(
                artifact.get("mtime_ns", -1)
            ) != int(stat.st_mtime_ns):
                mismatches.append(
                    {
                        "role": artifact.get("role"),
                        "path": str(path),
                        "reason": "artifact_stat_changed",
                    }
                )
        return mismatches

    def verify_artifacts(
        self,
        review_id: str,
        *,
        include_corrected: bool = True,
    ) -> list[dict[str, Any]]:
        """Return provenance mismatches without mutating the review."""

        manifest = self.get(review_id)
        artifacts = list(manifest.get("source_artifacts") or [])
        if include_corrected:
            artifacts.extend(manifest.get("corrected_artifacts") or [])
        return self._artifact_mismatches(artifacts)

    def open(
        self,
        review_id: str,
        *,
        expected_revision: int,
        actor: str = "user",
        reason: str | None = None,
    ) -> dict[str, Any]:
        return self._transition(
            review_id,
            "open",
            expected_revision=expected_revision,
            actor=actor,
            reason=reason,
        )

    def approve(
        self,
        review_id: str,
        *,
        expected_revision: int,
        corrected_artifacts: Sequence[str | os.PathLike[str] | Mapping[str, Any]] | None = None,
        actor: str = "user",
        reason: str | None = None,
    ) -> dict[str, Any]:
        return self._transition(
            review_id,
            "approved",
            expected_revision=expected_revision,
            actor=actor,
            reason=reason,
            corrected_artifacts=corrected_artifacts,
        )

    def reject(
        self,
        review_id: str,
        *,
        expected_revision: int,
        actor: str = "user",
        reason: str | None = None,
    ) -> dict[str, Any]:
        return self._transition(
            review_id,
            "rejected",
            expected_revision=expected_revision,
            actor=actor,
            reason=reason,
        )

    def mark_resumed(
        self,
        review_id: str,
        *,
        expected_revision: int,
        actor: str = "agent",
        result: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._transition(
            review_id,
            "resumed",
            expected_revision=expected_revision,
            actor=actor,
            reason="workflow_resumed",
            details={"result": result or {}},
        )

    def fail(
        self,
        review_id: str,
        *,
        expected_revision: int,
        error: str,
        actor: str = "agent",
    ) -> dict[str, Any]:
        return self._transition(
            review_id,
            "failed",
            expected_revision=expected_revision,
            actor=actor,
            reason="review_failed",
            details={"error": str(error)},
        )

    def build_resume_request(self, review_id: str) -> dict[str, Any]:
        """Rebuild the pending-action payload with durable reviewed anchors.

        Correction records can identify an entry through
        ``metadata.entry_index`` and should use role ``reviewed_anchor_path``.
        A single unindexed reviewed-anchor correction is applied to the single
        entry case.
        """

        manifest = self.get(review_id)
        if manifest["status"] not in {"approved", "resuming", "resumed"}:
            raise InvalidReviewTransition(f"Review {review_id} has not been approved.")
        mismatches = self._artifact_mismatches(
            [
                *(manifest.get("source_artifacts") or []),
                *(manifest.get("corrected_artifacts") or []),
            ]
        )
        if mismatches:
            first = mismatches[0]
            raise ReviewArtifactError(
                "Review artifact provenance changed before resume: "
                f"{first.get('role')} ({first.get('reason')}) at "
                f"{first.get('path')}"
            )
        request = copy.deepcopy(manifest["request"])
        entries = request.get("entries")
        if not isinstance(entries, list):
            return request
        corrections = manifest.get("corrected_artifacts") or []
        anchor_corrections = [
            item
            for item in corrections
            if str(item.get("role") or "")
            in {
                "reviewed_anchor_path",
                "reviewed_anchors",
                "anchor_coords",
            }
            or str(item.get("role") or "").endswith(".reviewed_anchor_path")
        ]
        for item in anchor_corrections:
            metadata = item.get("metadata") or {}
            entry_index = metadata.get("entry_index")
            role_match = re.fullmatch(
                r"entry\.(\d+)\.reviewed_anchor_path",
                str(item.get("role") or ""),
            )
            if entry_index is None and role_match:
                entry_index = int(role_match.group(1))
            if entry_index is None and len(entries) == 1:
                entry_index = 0
            if isinstance(entry_index, int) and 0 <= entry_index < len(entries):
                entry = entries[entry_index]
                if isinstance(entry, dict):
                    entry["reviewed_anchor_path"] = item["path"]
        request["review_id"] = manifest["id"]
        request["review_revision"] = manifest["revision"]
        return request


__all__ = [
    "ACTIVE_STATUSES",
    "InvalidReviewTransition",
    "ReviewArtifactError",
    "ReviewConflictError",
    "ReviewCorruptionError",
    "ReviewNotFoundError",
    "ReviewLease",
    "ReviewQueue",
    "ReviewQueueError",
    "REVIEW_STATUSES",
    "SCHEMA_VERSION",
    "TERMINAL_STATUSES",
]
