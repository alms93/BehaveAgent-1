"""Result handling for python_repl_tool.

Turns a raw execution result into the compact, durable artifacts the agent and
UI consume: a structured REPL_RESULT_MEMORY / REPL_ERROR_SUMMARY payload, a full
on-disk log, and a trimmed record in analysis_context.
"""

import ast
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from core import state_store
from core.artifact_paths import repl_log_dir
from core.context_budget import (
    MAX_REPL_JSON_BLOCKS,
    MAX_REPL_STDOUT_FACTS,
    SMALL_STDOUT_VERBATIM_LIMIT,
    VERBATIM_CODE_STDOUT_LIMIT,
)
from core.context_budget import (
    MAX_REPL_RECORDS as MAX_REPL_LOG_RECORDS,  # noqa: F401 - public compatibility alias
)
from core.context_budget import (
    MAX_REPL_RECORDS as MAX_REPL_RESULT_RECORDS,  # noqa: F401 - public compatibility alias
)
from core.repl_diagnostics import _classify_repl_error, _short_error_line

logger = logging.getLogger(__name__)


def _write_repl_log(
    analysis_data: dict,
    *,
    query: str,
    status: str,
    stdout: str = "",
    error_text: str = "",
) -> str | None:
    body_parts = [
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"status: {status}",
        "",
        "code:",
        "```python",
        str(query or "").rstrip(),
        "```",
    ]
    if stdout:
        body_parts.extend(["", "stdout:", str(stdout).rstrip()])
    if error_text:
        body_parts.extend(["", "error:", str(error_text).rstrip()])
    body = "\n".join(body_parts).rstrip() + "\n"
    try:
        log_dir = str(repl_log_dir(analysis_data))
        filename = f"python_repl_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{status}.log"
        path = os.path.join(log_dir, filename)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(body)
        state_store.append_record(
            analysis_data,
            "python_repl_logs",
            {
                "path": path,
                "status": status,
                "chars": len(body),
                "created_at": datetime.now().isoformat(timespec="seconds"),
            },
        )
        return path
    except Exception as exc:
        logger.warning("Could not write python_repl_tool log: %s", exc)
        return None


def _json_safe(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except Exception:
        if isinstance(value, dict):
            return {str(key): _json_safe(child) for key, child in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [_json_safe(child) for child in value]
        return str(value)


def _extract_json_blocks(stdout: str) -> list[Any]:
    """Extract line-delimited or pretty-printed JSON values from stdout."""
    blocks: list[Any] = []
    seen: set[str] = set()

    def add(value: Any) -> None:
        safe = _json_safe(value)
        try:
            fingerprint = json.dumps(safe, sort_keys=True, default=str)
        except Exception:
            fingerprint = repr(safe)
        if fingerprint in seen:
            return
        seen.add(fingerprint)
        blocks.append(safe)

    text = str(stdout or "")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for prefix in ("REPL_RESULT_JSON:", "RESULT_JSON:", "PUBLISH_JSON:"):
            if line.startswith(prefix):
                line = line[len(prefix) :].strip()
                break
        if not line.startswith(("{", "[")):
            continue
        try:
            parsed = json.loads(line)
        except Exception:
            continue
        add(parsed)
        if len(blocks) >= MAX_REPL_JSON_BLOCKS:
            return blocks

    decoder = json.JSONDecoder()
    index = 0
    while index < len(text) and len(blocks) < MAX_REPL_JSON_BLOCKS:
        starts = [position for position in (text.find("{", index), text.find("[", index)) if position >= 0]
        if not starts:
            break
        start = min(starts)
        try:
            parsed, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            index = start + 1
            continue
        add(parsed)
        index = start + max(end, 1)
    return blocks


def _is_substantive_json_result(value: Any) -> bool:
    """Whether a printed JSON value is analysis output worth durable promotion."""
    if isinstance(value, list):
        return len(value) >= 5 and all(isinstance(item, dict) for item in value[:5])
    if not isinstance(value, dict):
        return False
    result_keys = {
        "results",
        "summary",
        "summary_metrics",
        "metrics",
        "bouts",
        "rows",
        "table",
        "artifacts",
        "qa_counts",
    }
    return bool(result_keys.intersection(value))


def _published_artifact_paths(record: Any) -> dict[str, str]:
    """Extract paths the analysis explicitly identified as result artifacts."""
    if not isinstance(record, dict):
        return {}
    paths: dict[str, str] = {}

    def add(label: str, value: Any) -> None:
        if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
            return
        base = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(label or "artifact")).strip("._-")
        key = base or "artifact"
        candidate = key
        suffix = 2
        while candidate in paths and paths[candidate] != str(value):
            candidate = f"{key}_{suffix}"
            suffix += 1
        paths[candidate] = str(value)

    def flatten(value: Any, prefix: str = "artifact") -> None:
        if isinstance(value, dict):
            # A whole artifact record: its files are under "paths"; the rest is text about them.
            if value.get("id") and isinstance(value.get("paths"), (dict, list, tuple)):
                flatten(value["paths"], prefix)
                return
            direct_path = value.get("path")
            if isinstance(direct_path, (str, os.PathLike)):
                add(str(value.get("label") or value.get("id") or prefix), direct_path)
                return
            for key, child in value.items():
                if key in {"type", "count"}:
                    continue
                flatten(child, f"{prefix}_{key}" if prefix else str(key))
            return
        if isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                flatten(child, f"{prefix}_{index}")
            return
        add(prefix, value)

    flatten(record.get("artifacts"), "artifacts")

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                normalized = str(key).strip().lower()
                if normalized in {"artifact_paths", "artifacts", "output_paths"}:
                    flatten(value, "")
                elif isinstance(value, (dict, list, tuple)):
                    visit(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                visit(value)

    for field in ("data", "facts", "metrics", "extra"):
        visit(record.get(field))
    return paths


def _extract_artifact_paths(stdout: str, plot_paths: list[str] | None = None) -> list[str]:
    """Collect display references, not declarations of analysis deliverables."""
    paths: list[str] = []
    seen: set[str] = set()
    candidates = list(plot_paths or [])
    candidates.extend(
        match.group(0).rstrip(".,);]`'\"")
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.\\/-])/[^\s`'\"<>]+(?:\.png|\.jpg|\.jpeg|\.pdf|\.csv|\.tsv|\.json|\.npy|\.npz|\.h5d|\.hdf5|\.mp4|\.avi|\.mov|\.mkv|\.log)",
            str(stdout or ""),
            flags=re.IGNORECASE,
        )
    )
    for path in candidates:
        text = str(path or "").strip()
        if text and text not in seen:
            seen.add(text)
            paths.append(text)
    return paths[:30]


def _compact_stdout_mapping_fact(line: str) -> str | None:
    if not line.startswith("{") or not line.endswith("}"):
        return None
    try:
        value = json.loads(line)
    except (ValueError, RecursionError):
        # A plain print(dict) uses Python syntax, unlike JSON exported by tools.
        try:
            value = ast.literal_eval(line)
        except (ValueError, SyntaxError, RecursionError, OverflowError):
            return None
    if not isinstance(value, dict):
        return None

    kind = str(value.get("kind") or "")
    is_tracking_schema = kind in {"tracking_coordinates", "tracking_aux"} or (
        value.get("video_name") and (value.get("coordinate_key") or value.get("key")) and value.get("shape")
    )
    if not is_tracking_schema:
        return None

    label = kind or "tracking_dataset"
    parts = [label]
    video = value.get("video_name") or value.get("label")
    if video:
        parts.append(f"video={video}")
    key = value.get("coordinate_key") or value.get("key")
    if key:
        parts.append(f"key={key}")
    if value.get("shape") is not None:
        parts.append(f"shape={value.get('shape')}")
    if value.get("dtype") is not None:
        parts.append(f"dtype={value.get('dtype')}")
    if value.get("fps") is not None:
        parts.append(f"fps={value.get('fps')}")
    if value.get("labels") is not None:
        parts.append(f"labels={value.get('labels')}")
    path = value.get("path")
    if path:
        parts.append(f"path={Path(str(path)).name}")
    return " ".join(parts)


def _extract_stdout_facts(stdout: str) -> list[str]:
    facts: list[str] = []
    patterns = (
        r"\bshape\b",
        r"\bdtype\b",
        r"\bkeys?\b",
        r"\blabels?\b",
        r"\bcolumns?\b",
        r"\bfps\b",
        r"\bframes?\b",
        r"\bpath\b",
        r"\bsaved\b",
        r"\bmean\b",
        r"\bmedian\b",
        r"\bcount\b",
        r"\bnan\b",
        r"\bmissing\b",
    )
    combined = re.compile("|".join(patterns), flags=re.IGNORECASE)
    for raw_line in str(stdout or "").splitlines():
        line = " ".join(raw_line.strip().split())
        if not line:
            continue
        compact_fact = _compact_stdout_mapping_fact(line)
        if compact_fact:
            facts.append(compact_fact)
            if len(facts) >= MAX_REPL_STDOUT_FACTS:
                break
            continue
        if len(line) > 500:
            continue
        if combined.search(line):
            facts.append(line)
        if len(facts) >= MAX_REPL_STDOUT_FACTS:
            break
    return facts


def _new_repl_results(analysis_data: dict, start_index: int) -> list[dict[str, Any]]:
    context = state_store.read_memory(analysis_data)
    records = context.get("python_repl_results") or []
    if not isinstance(records, list):
        return []
    if start_index < 0:
        start_index = 0
    return [item for item in records[start_index:] if isinstance(item, dict)]


def _record_repl_result(
    analysis_data: dict,
    *,
    status: str,
    log_path: str | None,
    stdout: str = "",
    error_type: str | None = None,
) -> dict[str, Any]:
    record = {
        "id": f"repl_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "title": "Python REPL execution",
        "status": status,
        "stdout_chars": len(str(stdout or "")),
        "full_log": log_path,
    }
    if error_type:
        record["error_type"] = error_type

    # Execution bookkeeping annotates the log entry that _write_repl_log already
    # created for this call, rather than living in a parallel registry keyed on
    # the same log path.  publish_result() payloads stay in python_repl_results.
    if not log_path:
        return record
    logs = state_store.read_memory(analysis_data).get("python_repl_logs")
    if isinstance(logs, list):
        for entry in reversed(logs):
            if isinstance(entry, dict) and entry.get("path") == log_path:
                entry.update({key: value for key, value in record.items() if key != "full_log"})
                return entry
    state_store.append_record(analysis_data, "python_repl_logs", {**record, "path": log_path})
    return record


def _stdout_tail(stdout: str, *, max_lines: int = 8, max_line_chars: int = 300) -> list[str]:
    """Final printed lines — results usually live at the end of stdout."""
    lines = [line.strip() for line in str(stdout or "").splitlines() if line.strip()]
    return [line[:max_line_chars] for line in lines[-max_lines:]]


def _compact_repl_success(
    stdout: str,
    plot_paths: list[str],
    log_path: str | None,
    published_results: list[dict[str, Any]] | None = None,
    derived_artifact_ids: list[str] | None = None,
    registration_failures: list[dict[str, str]] | None = None,
    verbatim_reason: str = "",
) -> str:
    stdout = str(stdout or "")
    payload = {
        "status": "success",
        "stdout_chars": len(stdout),
        "full_log": log_path,
        "generated_plot_count": len(plot_paths or []),
        "artifacts": _extract_artifact_paths(stdout, plot_paths),
        "stdout_facts": _extract_stdout_facts(stdout),
        "stdout_tail": (_stdout_tail(stdout) if len(stdout) > SMALL_STDOUT_VERBATIM_LIMIT else []),
        "json_results": _extract_json_blocks(stdout),
        "published_results": _json_safe(published_results or []),
        "derived_artifact_ids": [str(item) for item in (derived_artifact_ids or [])],
        "note": "Reuse published values or registered artifacts. If context_complete is false, retrieve missing details from this log (resolve its log_name with list_artifacts/resolve_artifact) instead of recomputing.",
    }
    if stdout and len(stdout) <= SMALL_STDOUT_VERBATIM_LIMIT:
        payload["stdout"] = stdout
        payload["note"] = "Short stdout is kept verbatim below; longer output is summarized to facts/results."
    elif stdout and verbatim_reason and len(stdout) <= VERBATIM_CODE_STDOUT_LIMIT:
        # Code the agent asked to read (a saved method's source) is kept in full.
        payload["stdout"] = stdout
        payload["stdout_verbatim_reason"] = verbatim_reason
        payload["note"] = "This output shows saved code and is kept verbatim below."
    if registration_failures:
        payload["status"] = "partial"
        payload["registration_failures"] = registration_failures
        payload["next_action"] = (
            "Python completed, but artifact registration failed. Repair registration "
            "using the saved files; do not recompute successful analysis."
        )
    return "REPL_RESULT_MEMORY\n" + json.dumps(payload, indent=2, default=str)


def _compact_repl_error(
    error_text: str,
    analysis_data: dict,
    log_path: str | None,
    stdout: str | None = None,
    *,
    query: str | None = None,
) -> str:
    parts = [
        _classify_repl_error(error_text, analysis_data),
        f"Error: {_short_error_line(error_text)}",
    ]
    # The tool already owns the source. Return the last generated-code frame,
    # rather than making the model recover a full traceback to locate its bug.
    frames = list(
        re.finditer(
            r'File "<(?:string|python_repl_tool|unknown)>", line (\d+)(?:, in ([^\n]+))?',
            error_text,
        )
    )
    if frames:
        frame = frames[-1]
        line_number = int(frame.group(1))
        lines = (query or "").splitlines()
        expression = lines[line_number - 1].strip() if 0 < line_number <= len(lines) else ""
        if not expression:
            following = error_text[frame.end() :].splitlines()
            if len(following) > 1 and following[1].startswith("    "):
                expression = following[1].strip()
        location = f"Generated code: line {line_number}"
        if frame.group(2):
            location += f" in {frame.group(2)[:120]}"
        parts.append(location)
        if expression:
            parts.append(f"Expression: {expression[:400]}")
    stdout_facts = _extract_stdout_facts(stdout or "")
    if stdout_facts:
        parts.append("stdout_facts_before_error:")
        parts.extend(f"- {fact}" for fact in stdout_facts[:12])
    tail = _stdout_tail(stdout or "")
    if tail:
        parts.append("stdout_tail_before_error:")
        parts.extend(f"- {line}" for line in tail)
    if log_path:
        parts.append(f"Full traceback/log: {log_path}")
    return "\n".join(parts)
