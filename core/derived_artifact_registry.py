"""Generic derived artifact manifests for reusable agent-produced outputs."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Any

from core import state_store
from core.artifact_paths import derived_dir, experiment_ltm_dir
from core.experiment_data import VIDEO_SUFFIXES
from core.registry_records import json_value, normalize_notes, record_timestamp, save_record

DERIVED_ARTIFACT_REUSABLE_STATUSES = {"accepted"}
DERIVED_ARTIFACT_BLOCKING_STATUSES = {
    "blocked",
    "failed",
    "invalid",
    "superseded",
}
DERIVED_ARTIFACT_QA_IMPACTS = {
    "pass",
    "cosmetic",
    "science_critical",
    "tool_failure",
    "unknown",
}

# Workers write QA verdicts in free text ("passed", "ok", "partial"). Every
# reader compares canonical verdicts, so the words are mapped once, here.
_QA_STATUS_SYNONYMS = {
    "PASS": {"pass", "passed", "ok", "good", "valid", "accepted", "success", "successful", "clean"},
    "VALIDATED": {"validated", "verified"},
    "USABLE": {"usable"},
    "PARTIAL_USABLE": {"partial_usable", "partially_usable"},
    "PARTIAL": {"partial", "partially", "partly", "mixed", "limited"},
    "FAIL": {
        "fail",
        "failed",
        "failure",
        "invalid",
        "rejected",
        "error",
        "unusable",
        "science_critical",
        "tool_failure",
        "blocked",
        "measurement_blocked",
    },
    "UNCERTAIN": {"uncertain", "unclear", "inconclusive", "unknown", "not_assessed", "unassessed"},
}
_QA_STATUS_LOOKUP = {word: verdict for verdict, words in _QA_STATUS_SYNONYMS.items() for word in words}
DERIVED_ARTIFACT_QA_PASS_VERDICTS = {"PASS", "VALIDATED", "USABLE"}


def normalize_qa_status(value: Any) -> str:
    """Map a free-text QA verdict onto PASS, PARTIAL, FAIL, UNCERTAIN and kin.

    Text that is not a known verdict is returned upper-cased and unchanged, so
    an unfamiliar word is never silently promoted to a pass.
    """

    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not text:
        return ""
    head = re.split(r"[:;,.(]", text, maxsplit=1)[0].strip("_")
    return _QA_STATUS_LOOKUP.get(text) or _QA_STATUS_LOOKUP.get(head) or text.upper()


def derived_artifact_reuse_problems(record: dict[str, Any], *, require_qa: bool = False) -> list[str]:
    """Name each field that keeps a manifest from being reused, in plain words."""

    problems: list[str] = []
    status = normalize_derived_artifact_status(record.get("status"))
    if status not in DERIVED_ARTIFACT_REUSABLE_STATUSES:
        problems.append(
            f"status {record.get('status')!r} means {status!r}; only an accepted or complete artifact is reusable"
        )
    raw_qa = record.get("qa_status")
    qa_status = normalize_qa_status(raw_qa)
    qa_impact = str(record.get("qa_impact") or "unknown").strip().lower()
    if qa_impact not in DERIVED_ARTIFACT_QA_IMPACTS:
        qa_impact = "unknown"
    if qa_status == "FAIL":
        problems.append(f"qa_status {raw_qa!r} is a failed QA verdict")
    if qa_impact in {"science_critical", "tool_failure"}:
        problems.append(f"qa_impact {qa_impact!r} blocks reuse")
    if require_qa and qa_status != "FAIL":
        if qa_status in DERIVED_ARTIFACT_QA_PASS_VERDICTS:
            pass
        elif qa_status in {"PARTIAL", "PARTIAL_USABLE"}:
            if qa_impact != "cosmetic":
                problems.append(
                    f"qa_status {raw_qa!r} is partial; a partial QA verdict is reusable only with qa_impact 'cosmetic' (now {qa_impact!r})"
                )
        elif not qa_status:
            problems.append("qa_status is missing; this contract requires a recorded QA verdict such as PASS")
        else:
            problems.append(
                f"qa_status {raw_qa!r} is not a QA verdict that allows reuse; record PASS, VALIDATED or USABLE"
            )
    return problems


_registration_failures: ContextVar[dict | None] = ContextVar(
    "derived_artifact_registration_failures", default=None
)


@contextmanager
def capture_registration_failures(failures: dict):
    """Capture unresolved attempts within one tool execution, even if caught."""
    token = _registration_failures.set(failures)
    try:
        yield
    finally:
        _registration_failures.reset(token)


def _observe_registration(function):
    @wraps(function)
    def observed(analysis_data, artifact_id, **kwargs):
        failures = _registration_failures.get()
        reference = artifact_id
        if isinstance(reference, dict):
            reference = next(
                (reference.get(key) for key in ("id", "artifact_id", "label", "title") if reference.get(key)),
                None,
            )
        aid = _slug(reference)
        try:
            record = function(analysis_data, artifact_id, **kwargs)
        except Exception as exc:
            if failures is not None:
                failures[aid] = {
                    "artifact_id": aid,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            raise
        if failures is not None:
            failures.pop(record["id"], None)
        return record

    return observed


def normalize_derived_artifact_status(value: Any) -> str:
    """Collapse free-form worker states into the registry lifecycle enum."""

    text = str(value or "accepted").strip().lower().replace("-", "_")
    tokens = {token for token in re.split(r"[^a-z0-9]+", text) if token}
    if "superseded" in tokens:
        return "superseded"
    if "invalid" in tokens:
        return "invalid"
    if "failed" in tokens or "failure" in tokens or "error" in tokens:
        return "failed"
    if "blocked" in tokens or "blocker" in tokens:
        return "blocked"
    if text in {
        "accepted",
        "complete",
        "completed",
        "generated",
        "success",
        "successful",
        "ok",
        "ready",
        "validated",
        "usable",
    }:
        return "accepted"
    return "draft"


def derived_artifact_is_reusable(record: dict[str, Any], *, require_qa: bool = False) -> bool:
    """Return whether a manifest is admissible as a scientific input."""

    return not derived_artifact_reuse_problems(record, require_qa=require_qa)


def _slug(value: Any, default: str = "derived_artifact", *, max_len: int = 100) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9_.-]+", "_", text).strip("._-")
    if not text:
        return default
    # Bound the slug so it is always a valid filename: an over-long id (the agent
    # can pass anything) would otherwise blow past the filesystem's name limit
    # when used as `<id>.json`. Keep it readable and append a hash for uniqueness.
    if len(text) > max_len:
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
        text = text[: max_len - 9].rstrip("._-") + "_" + digest
    return text


def _path_fingerprint(path: str) -> dict[str, Any] | None:
    candidate = Path(str(path)).expanduser()
    if not candidate.is_file():
        return None
    try:
        digest = hashlib.sha256()
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        stat = candidate.stat()
    except OSError:
        return None
    return {
        "path": str(candidate.resolve()),
        "sha256": digest.hexdigest(),
        "size_bytes": int(stat.st_size),
    }


def _fingerprints(paths: list[str]) -> list[dict[str, Any]]:
    """A partial set cannot identify the evidence for a multi-image review."""
    fingerprints = []
    for path in paths:
        fingerprint = _path_fingerprint(path)
        if fingerprint is None:
            return []
        fingerprints.append(fingerprint)
    return fingerprints


def _inspection_prompt_digest(prompt: str | None) -> str | None:
    text = str(prompt or "").strip()
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None


def _normalize_paths(paths: dict[str, Any] | list[Any] | str | None) -> dict[str, str]:
    if paths is None:
        return {}
    if isinstance(paths, dict):
        normalized: dict[str, str] = {}
        for key, value in paths.items():
            if isinstance(value, (list, tuple)):
                for idx, item in enumerate(value):
                    if item:
                        normalized[f"{key}_{idx}"] = str(item)
            elif value:
                normalized[str(key)] = str(value)
        return normalized
    elif isinstance(paths, (list, tuple)):
        items = [(f"path_{idx}", value) for idx, value in enumerate(paths)]
    else:
        items = [("path", paths)]
    return {str(key): str(value) for key, value in items if value}


def _resolve_registered_paths(
    analysis_data: dict[str, Any],
    paths: dict[str, Any] | list[Any] | str | None,
) -> dict[str, str]:
    """Return absolute paths, resolving relative outputs from experiment root."""
    root = Path(
        str(analysis_data.get("experiment_root") or analysis_data.get("working_directory") or Path.cwd())
    ).expanduser()
    resolved: dict[str, str] = {}
    for key, value in _normalize_paths(paths).items():
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved[key] = str(candidate.resolve())
    return resolved


def _validate_artifact_path(path: str) -> str | None:
    candidate = Path(str(path)).expanduser()
    if candidate.is_dir():
        return "path is a directory; pass individual files or a list of files"
    if not candidate.is_file():
        return "file does not exist"
    try:
        if candidate.stat().st_size <= 0:
            return "file is empty"
    except OSError as exc:
        return f"file cannot be inspected: {exc}"

    suffix = candidate.suffix.lower()
    try:
        if suffix == ".pdf":
            from PyPDF2 import PdfReader

            if len(PdfReader(str(candidate)).pages) < 1:
                return "PDF contains zero pages"
        elif suffix in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}:
            import cv2

            if cv2.imread(str(candidate), cv2.IMREAD_UNCHANGED) is None:
                return "image cannot be decoded"
        elif suffix in VIDEO_SUFFIXES:
            import cv2

            capture = cv2.VideoCapture(str(candidate))
            try:
                ok, frame = capture.read() if capture.isOpened() else (False, None)
            finally:
                capture.release()
            if not ok or frame is None:
                return "video contains no readable frames"
        elif suffix == ".json":
            json.loads(candidate.read_text(encoding="utf-8"))
    except ImportError:
        # A missing optional validator dependency is not evidence that the
        # artifact is invalid; skip content validation rather than fail closed.
        return None
    except Exception as exc:
        return f"{suffix or 'artifact'} validation failed: {exc}"
    return None


def apply_visual_qa_to_derived_artifacts(
    analysis_data: dict[str, Any],
    *,
    inspected_paths: list[str],
    qa_status: str,
    details: dict[str, Any] | None = None,
    custom_prompt: str | None = None,
) -> dict[str, list[str]]:
    """Record the review and block failed artifacts while retaining the original files."""
    inspected = {os.path.realpath(str(path)) for path in inspected_paths if isinstance(path, str) and path}
    result = {"updated": [], "deleted": [], "blocked": []}
    if not inspected:
        return result

    registry_dir = derived_dir(analysis_data) / "registry"
    if not registry_dir.is_dir():
        return result
    verdict = normalize_qa_status(qa_status)
    if verdict in {"VALIDATED", "USABLE"}:
        verdict = "PASS"
    elif verdict == "PARTIAL_USABLE":
        verdict = "PARTIAL"
    context = state_store.memory(analysis_data)
    compact_registry = context.get("derived_artifacts")
    if not isinstance(compact_registry, dict):
        compact_registry = {}
        context["derived_artifacts"] = compact_registry

    fingerprints = None
    prompt_digest = _inspection_prompt_digest(custom_prompt)
    for record_path in sorted(registry_dir.glob("*.json")):
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(record, dict):
            continue
        record_paths = _resolve_registered_paths(analysis_data, record.get("paths"))
        if not any(os.path.realpath(path) in inspected for path in record_paths.values()):
            continue
        aid = str(record.get("id") or record_path.stem)
        record["qa_status"] = verdict or "UNCERTAIN"
        requested_impact = str((details or {}).get("qa_impact") or "").strip().lower()
        if requested_impact in DERIVED_ARTIFACT_QA_IMPACTS:
            record["qa_impact"] = requested_impact
        elif verdict == "PASS":
            record["qa_impact"] = "pass"
        elif verdict == "FAIL":
            record["qa_impact"] = "science_critical"
        elif verdict == "PARTIAL" and not record.get("qa_impact"):
            record["qa_impact"] = "unknown"
        if verdict == "FAIL":
            record["status"] = "blocked"
            result["blocked"].append(aid)
        elif verdict in {"PASS", "PARTIAL"}:
            if record.get("qa_impact") in {"science_critical", "tool_failure"}:
                record["status"] = "blocked"
                result["blocked"].append(aid)
            elif normalize_derived_artifact_status(record.get("status")) not in (
                DERIVED_ARTIFACT_BLOCKING_STATUSES - {"blocked"}
            ):
                record["status"] = "accepted"
        qa = record.get("qa")
        if not isinstance(qa, dict):
            qa = {}
        # A verdict may refer to other images by position, even when this
        # individual manifest owns only one of the inspected paths.
        if fingerprints is None:
            fingerprints = _fingerprints(inspected_paths)
        qa_record = {
            **json_value(details or {}),
            "qa_status": verdict or "UNCERTAIN",
            "artifact_fingerprints": fingerprints,
        }
        if prompt_digest:
            qa_record["custom_prompt_sha256"] = prompt_digest
        history = qa.get("history") if isinstance(qa.get("history"), list) else []
        history.append(qa_record)
        qa["history"] = history[-20:]
        qa["visual_inspection"] = qa_record
        record["qa"] = qa
        record["updated_at"] = record_timestamp()
        save_record(record_path, record)
        compact_registry[_slug(aid)] = _compact_record(record)
        result["updated"].append(aid)
    return result


def find_cached_visual_qa(
    analysis_data: dict[str, Any],
    *,
    inspected_paths: list[str],
    analysis_goal: str,
    intended_use: str | None = None,
    custom_prompt: str | None = None,
) -> dict[str, Any] | None:
    """Reuse a verdict only for the same question and ordered set of images."""

    def intent_key(value: Any) -> str:
        return " ".join(str(value or "").split()).casefold()

    current = _fingerprints(inspected_paths)
    if not current:
        return None
    evidence = [(entry["path"], entry["sha256"]) for entry in current]
    ordered_paths = [entry["path"] for entry in current]
    prompt_digest = _inspection_prompt_digest(custom_prompt)
    for record in list_derived_artifacts(analysis_data):
        qa = record.get("qa") if isinstance(record.get("qa"), dict) else {}
        history = qa.get("history") if isinstance(qa.get("history"), list) else []
        for item in reversed(history):
            if not isinstance(item, dict):
                continue
            if intent_key(item.get("analysis_goal")) != intent_key(analysis_goal):
                continue
            if intent_key(item.get("intended_use")) != intent_key(intended_use):
                continue
            if item.get("custom_prompt_sha256") != prompt_digest:
                continue
            prior = item.get("artifact_fingerprints")
            if not isinstance(prior, list) or len(prior) != len(current):
                continue
            # Older histories fingerprinted only the images owned by each record.
            paths = item.get("image_paths")
            if isinstance(paths, list) and [os.path.realpath(str(path)) for path in paths] != ordered_paths:
                continue
            prior_evidence = [
                (entry.get("path"), entry.get("sha256")) for entry in prior if isinstance(entry, dict)
            ]
            if evidence == prior_evidence:
                return {
                    "artifact_id": record.get("id"),
                    "qa_status": item.get("qa_status") or record.get("qa_status"),
                    "result_excerpt": item.get("result_excerpt"),
                    "timestamp": item.get("timestamp"),
                }
    return None


def _aggregate_qa_status(qa: Any) -> str | None:
    """Return the strictest explicit QA verdict found in a manifest."""
    values = qa.values() if isinstance(qa, dict) else qa if isinstance(qa, list) else [qa]
    verdicts: set[str] = set()
    for value in values:
        text = str(value or "").strip().upper()
        for verdict in ("FAIL", "UNCERTAIN", "PARTIAL", "PASS"):
            if text == verdict or text.startswith((f"{verdict}:", f"{verdict} ")):
                verdicts.add(verdict)
                break
    for verdict in ("FAIL", "UNCERTAIN", "PARTIAL", "PASS"):
        if verdict in verdicts:
            return verdict
    return None


def apply_qa_impact_to_derived_artifacts(
    analysis_data: dict[str, Any],
    artifact_ids: list[Any],
    qa_impact: Any,
) -> list[str]:
    """Record a worker's declared QA impact on artifacts that lack an explicit one."""
    impact = str(qa_impact or "").strip().lower()
    if impact not in DERIVED_ARTIFACT_QA_IMPACTS or impact == "unknown":
        return []
    context = state_store.memory(analysis_data)
    compact_registry = context.get("derived_artifacts")
    if not isinstance(compact_registry, dict):
        compact_registry = {}
        context["derived_artifacts"] = compact_registry
    updated: list[str] = []
    now = record_timestamp()
    requested = dict.fromkeys(str(value).strip() for value in artifact_ids or [] if str(value or "").strip())
    for artifact_id in requested:
        record = get_derived_artifact(analysis_data, artifact_id)
        if not isinstance(record, dict):
            continue
        if str(record.get("id") or "").lower() != artifact_id.lower():
            continue
        if str(record.get("qa_impact") or "unknown").strip().lower() != "unknown":
            continue
        record_path = Path(str(record.get("record_path") or ""))
        if not record_path.is_file():
            continue
        record = dict(record)
        record["qa_impact"] = impact
        record["updated_at"] = now
        if impact in {"science_critical", "tool_failure"} and (
            normalize_derived_artifact_status(record.get("status")) == "accepted"
        ):
            record["status"] = "blocked"
        save_record(record_path, record)
        compact_registry[_slug(record["id"])] = _compact_record(record)
        updated.append(str(record["id"]))
    return updated


def _compact_record(record: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "id",
        "title",
        "artifact_type",
        "status",
        "scope",
        "depends_on",
        "qa_status",
        "qa_impact",
        "summary",
        "supersedes",
        "superseded_by",
        "record_path",
        "created_at",
        "updated_at",
        "created_by",
        "revision",
    )
    return {key: json_value(record[key]) for key in keep if record.get(key) not in (None, {}, [], "")}


def infer_table_columns(paths: Any) -> list[str]:
    """Read the header of the first tabular file among the registered paths."""

    values = (
        list(paths.values())
        if isinstance(paths, dict)
        else (list(paths) if isinstance(paths, (list, tuple)) else [paths])
    )
    for value in values:
        if not value:
            continue
        path = Path(str(value))
        suffix = path.suffix.lower()
        try:
            if suffix in {".csv", ".tsv"}:
                with path.open(newline="", encoding="utf-8") as handle:
                    header = next(
                        csv.reader(handle, delimiter="\t" if suffix == ".tsv" else ","),
                        [],
                    )
                columns = [str(name).strip() for name in header if str(name).strip()]
                if columns:
                    return columns
            elif suffix == ".parquet":
                import pyarrow.parquet as parquet

                columns = [str(name) for name in parquet.read_schema(path).names]
                if columns:
                    return columns
        except Exception:
            continue
    return []


def materialize_imported_record(
    analysis_data: dict[str, Any],
    record: dict[str, Any],
    *,
    source_experiment_root: str | os.PathLike[str],
    warnings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Carry an imported manifest's files into this experiment and complete its schema."""

    import shutil

    from core.artifact_paths import experiment_root, has_experiment_root

    imported = dict(record)
    artifact_id = str(imported.get("id") or "")
    paths = imported.get("paths") if isinstance(imported.get("paths"), dict) else {}
    target_root = experiment_root(analysis_data) if has_experiment_root(analysis_data) else None
    source_root = Path(source_experiment_root).expanduser().resolve()
    resolved: dict[str, str] = {}
    for key, value in paths.items():
        source = Path(str(value)).expanduser()
        if not source.is_file():
            if warnings is not None:
                warnings.append(
                    {
                        "artifact_id": artifact_id,
                        "path_key": str(key),
                        "issue": "source_file_missing",
                        "path": str(source),
                    }
                )
            continue
        try:
            relative = source.resolve().relative_to(source_root)
        except ValueError:
            relative = None
        if relative is None or target_root is None:
            resolved[str(key)] = str(source)
            continue
        target = Path(target_root) / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, target)
            except OSError:
                try:
                    shutil.copy2(source, target)
                except OSError as exc:
                    if warnings is not None:
                        warnings.append(
                            {
                                "artifact_id": artifact_id,
                                "path_key": str(key),
                                "issue": "copy_failed",
                                "path": str(source),
                                "error": str(exc),
                            }
                        )
                    resolved[str(key)] = str(source)
                    continue
        resolved[str(key)] = str(target)
    imported["paths"] = resolved
    if not [column for column in imported.get("columns") or [] if str(column)]:
        imported["columns"] = infer_table_columns(resolved)
    return imported


def artifact_extra_metadata(record: dict[str, Any]) -> dict[str, Any]:
    """Read canonical metadata and the historical ``extra.extra`` wrapper.

    Reject conflicting declarations instead of silently choosing provenance.
    """
    current = record.get("extra")
    merged: dict[str, Any] = {}
    for _ in range(16):
        if not isinstance(current, dict):
            break
        for key, value in current.items():
            if key == "extra":
                continue
            if key in merged and merged[key] != value:
                raise ValueError(f"Conflicting artifact metadata for {key}")
            merged[key] = value
        current = current.get("extra")
    else:
        raise ValueError("Artifact metadata nesting exceeds 16 levels")
    return merged


@_observe_registration
def register_derived_artifact(
    analysis_data: dict[str, Any],
    artifact_id: str | dict[str, Any],
    *,
    title: str | None = None,
    artifact_type: str | None = None,
    scope: dict[str, Any] | None = None,
    paths: dict[str, Any] | list[Any] | str | None = None,
    depends_on: dict[str, Any] | list[Any] | None = None,
    parameters: dict[str, Any] | None = None,
    columns: list[Any] | None = None,
    status: str | None = None,
    qa_status: str | None = None,
    qa_impact: str | None = None,
    qa: dict[str, Any] | list[Any] | str | None = None,
    summary: dict[str, Any] | None = None,
    notes: str | list[Any] | None = None,
    created_by: str | None = None,
    supersedes: str | list[Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Persist a reusable derived artifact manifest and compact context pointer."""
    if isinstance(artifact_id, dict):
        manifest = dict(artifact_id)
        manifest_primary_id = manifest.pop("id", None)
        manifest_alias_id = manifest.pop("artifact_id", None)
        manifest_label = manifest.pop("label", None)
        manifest_title = manifest.pop("title", None)
        manifest_id = manifest_primary_id or manifest_alias_id or manifest_label or manifest_title
        if not str(manifest_id or "").strip():
            raise ValueError("Derived artifact manifests require `id`, `artifact_id`, `label`, or `title`.")
        artifact_id = str(manifest_id)
        title = title or manifest_title or manifest_label
        artifact_type = artifact_type or manifest.pop("artifact_type", None)
        scope = scope if scope is not None else manifest.pop("scope", None)
        paths = paths if paths is not None else manifest.pop("paths", None)
        depends_on = depends_on if depends_on is not None else manifest.pop("depends_on", None)
        parameters = parameters if parameters is not None else manifest.pop("parameters", None)
        columns = columns if columns is not None else manifest.pop("columns", None)
        status = status or manifest.pop("status", None)
        qa_status = qa_status or manifest.pop("qa_status", None)
        qa_impact = qa_impact or manifest.pop("qa_impact", None)
        qa = qa if qa is not None else manifest.pop("qa", None)
        summary = summary if summary is not None else manifest.pop("summary", None)
        notes = notes if notes is not None else manifest.pop("notes", None)
        created_by = created_by or manifest.pop("created_by", None)
        supersedes = supersedes if supersedes is not None else manifest.pop("supersedes", None)
        extra = {**manifest, **extra}
    elif not isinstance(artifact_id, str):
        raise TypeError("artifact_id must be a non-empty string or a manifest dictionary")

    if not artifact_id.strip():
        raise ValueError("artifact_id must be a non-empty string")

    extra = artifact_extra_metadata({"extra": extra})
    hashes = {str(source.get("definition_hash") or "").strip() for source in (parameters or {}, extra)} - {""}
    if len(hashes) > 1:
        raise ValueError("Conflicting definition_hash declarations in artifact metadata")
    aid = _slug(artifact_id)
    now = record_timestamp()
    # The worker's own QA word is stored unchanged; every reader maps it
    # through normalize_qa_status, so "passed" and "PASS" mean the same.
    resolved_qa_status = qa_status or _aggregate_qa_status(qa)
    resolved_paths = _resolve_registered_paths(analysis_data, paths)
    errors = {
        key: error
        for key, value in resolved_paths.items()
        if (error := _validate_artifact_path(value)) is not None
    }
    if errors:
        detail = "; ".join(f"{key}: {message}" for key, message in errors.items())
        raise ValueError(
            "Derived artifact registration rejected invalid output(s) without "
            "deleting caller-owned files: " + detail
        )
    if str(resolved_qa_status or "").strip().upper() == "FAIL":
        raise ValueError(
            "Derived artifact registration rejected QA_STATUS=FAIL without deleting caller-owned files."
        )
    record_path = derived_dir(analysis_data) / "registry" / f"{aid}.json"
    record_path.parent.mkdir(parents=True, exist_ok=True)
    # Inherit revision/provenance only from the exact same artifact id; a
    # fuzzy match here would graft another artifact's history onto a new id.
    current = next(
        (
            record
            for record in list_derived_artifacts(analysis_data)
            if str(record.get("id") or "") == str(aid)
        ),
        {},
    )
    created_at = current.get("created_at") or now
    revision = int(current.get("revision") or 0) + 1
    raw_status = str(status or "accepted")
    normalized_qa_impact = str(qa_impact or "").strip().lower()
    if not normalized_qa_impact:
        normalized_qa_impact = (
            "pass"
            if normalize_qa_status(resolved_qa_status) in DERIVED_ARTIFACT_QA_PASS_VERDICTS
            else "unknown"
        )
    if normalized_qa_impact not in DERIVED_ARTIFACT_QA_IMPACTS:
        normalized_qa_impact = "unknown"
    explicit_supersedes = (
        [str(value) for value in supersedes if str(value).strip()]
        if isinstance(supersedes, (list, tuple, set))
        else [str(supersedes)]
        if str(supersedes or "").strip()
        else []
    )
    version_match = re.fullmatch(r"(.+)_v(\d+)", aid)
    if version_match:
        family, version_text = version_match.groups()
        version = int(version_text)
        for prior in list_derived_artifacts(analysis_data):
            prior_match = re.fullmatch(rf"{re.escape(family)}_v(\d+)", str(prior.get("id") or ""))
            if prior_match and int(prior_match.group(1)) < version:
                explicit_supersedes.append(str(prior["id"]))
    explicit_supersedes = list(dict.fromkeys(explicit_supersedes))
    record = {
        "id": aid,
        "title": str(title or aid),
        "artifact_type": str(artifact_type or "derived_artifact"),
        # Preserve the public producer status for compatibility. Reuse gates
        # interpret it through normalize_derived_artifact_status(), which also
        # catches composite blocker states such as complete_blocked_input.
        "status": raw_status,
        "scope": json_value(scope or {}),
        "paths": resolved_paths,
        "depends_on": json_value(depends_on or {}),
        "parameters": json_value(parameters or {}),
        "columns": ([str(column) for column in (columns or [])] or infer_table_columns(resolved_paths)),
        "qa_status": str(resolved_qa_status) if resolved_qa_status else None,
        "qa_impact": normalized_qa_impact,
        "qa": json_value(qa or {}),
        "summary": json_value(summary or {}),
        "notes": normalize_notes(notes),
        "created_by": str(created_by or current.get("created_by") or "python_repl_tool"),
        "revision": revision,
        "supersedes": explicit_supersedes,
        "record_path": str(record_path),
        "created_at": created_at,
        "updated_at": now,
    }
    if extra:
        record["extra"] = json_value(extra)

    save_record(record_path, record)
    context = state_store.memory(analysis_data)
    registry = context.setdefault("derived_artifacts", {})
    if not isinstance(registry, dict):
        registry = {}
        context["derived_artifacts"] = registry
    registry[aid] = _compact_record(record)
    for prior_id in explicit_supersedes:
        prior = get_derived_artifact(analysis_data, prior_id)
        if not isinstance(prior, dict) or str(prior.get("id") or "") == aid:
            continue
        prior_path = Path(str(prior.get("record_path") or ""))
        if not prior_path.is_file():
            continue
        prior = dict(prior)
        prior["status"] = "superseded"
        prior["superseded_by"] = aid
        prior["updated_at"] = now
        save_record(prior_path, prior)
        registry[_slug(prior_id)] = _compact_record(prior)
    return dict(record)


def _load_full_record(
    analysis_data: dict[str, Any],
    value: dict[str, Any],
) -> dict[str, Any]:
    record_path = value.get("record_path")
    if record_path:
        try:
            loaded = json.loads(Path(str(record_path)).read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                loaded["paths"] = _resolve_registered_paths(
                    analysis_data,
                    loaded.get("paths"),
                )
                return loaded
        except (OSError, TypeError, ValueError):
            pass
    return dict(value)


def list_derived_artifacts(analysis_data: dict[str, Any] | None) -> list[dict[str, Any]]:
    data = analysis_data if isinstance(analysis_data, dict) else {}
    context = state_store.read_memory(data)
    registry = context.get("derived_artifacts") if isinstance(context, dict) else {}
    values = list(registry.values()) if isinstance(registry, dict) else []
    known_ids = {str(value.get("id")) for value in values if isinstance(value, dict) and value.get("id")}
    try:
        registry_dir = experiment_ltm_dir(data) / "derived" / "registry"
    except ValueError:
        registry_dir = None
    if registry_dir is not None and registry_dir.is_dir():
        for record_path in sorted(registry_dir.glob("*.json")):
            if record_path.stem not in known_ids:
                values.append({"id": record_path.stem, "record_path": str(record_path)})
    records = [_load_full_record(data, value) for value in values if isinstance(value, dict)]
    return sorted(records, key=lambda item: str(item.get("id") or ""))


def _matches_ref(record: dict[str, Any], ref: str) -> bool:
    query = str(ref or "").strip().lower()
    if not query:
        return True
    for value in (record.get("id"), record.get("title")):
        text = str(value or "").lower()
        if text and (query == text or query in text):
            return True
    return False


def get_derived_artifact(
    analysis_data: dict[str, Any] | None, ref: str | None = None
) -> dict[str, Any] | None:
    records = list_derived_artifacts(analysis_data)
    if not records:
        return None

    def newest(items: list[dict[str, Any]]) -> dict[str, Any]:
        return max(
            items,
            key=lambda item: str(item.get("updated_at") or item.get("created_at") or ""),
        )

    if not ref:
        return newest(records)
    matches = [record for record in records if _matches_ref(record, ref)]
    if not matches:
        return None
    exact = [record for record in matches if str(record.get("id") or "").lower() == str(ref).strip().lower()]
    if exact:
        return exact[0]
    return newest(matches)


def _canonical_match_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _canonical_match_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_match_value(item) for item in value]
    return json_value(value)


def find_compatible_derived_artifact(
    analysis_data: dict[str, Any] | None,
    *,
    artifact_type: str,
    scope: dict[str, Any] | None = None,
    depends_on: dict[str, Any] | list[Any] | None = None,
    parameters: dict[str, Any] | None = None,
    require_qa: bool = False,
) -> dict[str, Any] | None:
    """Return the newest exact compatible reusable artifact, if one exists."""
    expected_scope = _canonical_match_value(scope or {})
    expected_dependencies = _canonical_match_value(depends_on or {})
    expected_parameters = _canonical_match_value(parameters or {})
    candidates: list[dict[str, Any]] = []
    for record in list_derived_artifacts(analysis_data):
        if str(record.get("artifact_type") or "") != str(artifact_type or ""):
            continue
        if not derived_artifact_is_reusable(record, require_qa=require_qa):
            continue
        if _canonical_match_value(record.get("scope") or {}) != expected_scope:
            continue
        record_dependencies = _canonical_match_value(record.get("depends_on") or {})
        if isinstance(expected_dependencies, dict) and isinstance(record_dependencies, dict):
            # Subset match: the record may carry extra provenance keys the
            # caller cannot know about (auto-registration injects e.g.
            # published_result); every requested dependency must still match.
            if any(record_dependencies.get(key) != value for key, value in expected_dependencies.items()):
                continue
        elif record_dependencies != expected_dependencies:
            continue
        if _canonical_match_value(record.get("parameters") or {}) != expected_parameters:
            continue
        paths = record.get("paths") if isinstance(record.get("paths"), dict) else {}
        if not paths or any(_validate_artifact_path(path) is not None for path in paths.values()):
            continue
        candidates.append(record)
    if not candidates:
        return None
    candidates.sort(key=lambda item: str(item.get("updated_at") or item.get("created_at") or ""))
    return candidates[-1]


def declared_output_validation_issues(
    analysis_data: dict[str, Any],
    paths: set[str],
) -> list[str]:
    """Validate explicitly emitted outputs even when no manifest was registered."""
    root = Path(analysis_data.get("experiment_root") or analysis_data.get("working_directory") or Path.cwd())

    def resolve(path: str) -> str:
        value = Path(path).expanduser()
        return str((value if value.is_absolute() else root / value).resolve())

    known_ids = {str(record.get("id") or "").lower() for record in list_derived_artifacts(analysis_data)}
    known_ids |= {
        str(item.get("id") or "").lower()
        for item in state_store.read_memory(analysis_data).get("python_repl_results") or []
        if isinstance(item, dict)
    }
    covered = {
        resolve(str(path))
        for record in list_derived_artifacts(analysis_data)
        if derived_artifact_is_reusable(record)
        for path in (record.get("paths") or {}).values()
    }
    issues = []
    for path in sorted(paths):
        # A result may name a registered artifact by its ID instead of a file.
        if path.lower() in known_ids:
            continue
        resolved = resolve(path)
        # A word without a folder or file ending is a label, not a missing file.
        if not Path(path).suffix and not re.search(r"[\\/]", path) and not os.path.exists(resolved):
            continue
        if error := _validate_artifact_path(resolved):
            issues.append(f"declared output {path}: {error}")
        elif resolved not in covered:
            issues.append(
                f"declared output {path}: not registered; publish its path with "
                "`publish_result(..., artifacts=...)` or `register_derived_artifact(...)`"
            )
    return issues


def derived_artifact_validation_issues(
    analysis_data: dict[str, Any] | None,
    *,
    artifact_ids: set[str] | list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Return actionable integrity issues for reusable manifests."""
    data = analysis_data if isinstance(analysis_data, dict) else {}
    context = state_store.read_memory(data)
    tracking_ids = {
        str(item.get("id") or "")
        for item in (context.get("accepted_tracking_datasets") or {}).values()
        if isinstance(item, dict)
    }
    geometry_ids = {
        str(item.get("id") or "")
        for item in (context.get("accepted_geometries") or {}).values()
        if isinstance(item, dict)
    }
    published_ids = {
        str(item.get("id") or "")
        for item in context.get("python_repl_results") or []
        if isinstance(item, dict)
    }
    records = list_derived_artifacts(data)
    requested_ids = {str(item) for item in artifact_ids if str(item)} if artifact_ids is not None else None
    all_artifact_ids = {str(item.get("id") or "") for item in records}
    issues: list[dict[str, Any]] = []

    def refs(value: Any) -> list[str]:
        if isinstance(value, dict):
            direct = value.get("id") or value.get("artifact_id")
            if direct:
                return [str(direct)]
            return [ref for nested in value.values() for ref in refs(nested)]
        if isinstance(value, (list, tuple, set)):
            return [ref for item in value for ref in refs(item)]
        return [str(value)] if value not in (None, "", {}, []) else []

    for record in records:
        artifact_id = str(record.get("id") or "derived_artifact")
        if requested_ids is not None and artifact_id not in requested_ids:
            continue
        if not derived_artifact_is_reusable(record):
            continue
        paths = record.get("paths") if isinstance(record.get("paths"), dict) else {}
        if not paths:
            issues.append(
                {
                    "artifact_id": artifact_id,
                    "type": "missing_paths",
                    "message": "the manifest lists no files, so no input contract can resolve it",
                }
            )
        for key, path in paths.items():
            if error := _validate_artifact_path(str(path)):
                issues.append(
                    {
                        "artifact_id": artifact_id,
                        "type": "invalid_path",
                        "path_key": str(key),
                        "message": error,
                    }
                )
        dependencies = record.get("depends_on")
        if not isinstance(dependencies, dict):
            continue
        known_dependencies = {
            "tracking": tracking_ids,
            "geometry": geometry_ids,
            "published_result": published_ids,
            "derived_artifact": all_artifact_ids,
            "derived_artifacts": all_artifact_ids,
        }
        for key, known in known_dependencies.items():
            for ref in refs(dependencies.get(key)):
                if ref not in known:
                    issues.append(
                        {
                            "artifact_id": artifact_id,
                            "type": "missing_dependency",
                            "dependency_type": key,
                            "dependency": ref,
                            "message": f"{key} dependency {ref!r} is not registered",
                        }
                    )
    return issues
