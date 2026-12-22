"""Mistake memory: errors the agent made and the change that fixed them.

When a REPL call fails and one of the next calls succeeds with a small change
to the failing line, the error signature and that change are stored in a
shared lesson library. When the same error happens again, in this or a later
experiment, the stored fix is shown with the error, and the most frequent
lessons from earlier experiments are listed in the agent context so the error
can be avoided altogether. Lessons are about code and tool usage, not about
scientific conclusions.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

from core.file_store import atomic_write_json
from core.lab_memory import _record, experiment_key, setting, settings_bool

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LESSON_LIBRARY_DIR = "lesson_library"
REGISTRY_FILENAME = "lessons.json"
PENDING_KEY = "lesson_pending"
MAX_PENDING = 3
FIX_WINDOW_CALLS = 3
MAX_CHANGED_LINES = 12
MAX_CONTEXT_LESSONS = 5
DATA_SPECIFIC_ERRORS = frozenset({"KeyError", "IndexError", "FileNotFoundError"})
# Only API-usage errors that name an identifier are learned; the stored fix
# must add, remove or rename that identifier.
LEARNABLE_ERRORS = frozenset(
    {
        "TypeError",
        "AttributeError",
        "NameError",
        "ImportError",
        "ModuleNotFoundError",
        "UnboundLocalError",
    }
)
_IDENTIFIER_PATTERNS = (
    re.compile(r"unexpected keyword argument '([A-Za-z_]\w*)'"),
    re.compile(r"has no attribute '([A-Za-z_]\w*)'"),
    re.compile(r"name '([A-Za-z_]\w*)' is not defined"),
    re.compile(r"No module named '([\w.]+)'"),
    re.compile(r"cannot import name '([A-Za-z_]\w*)'"),
    re.compile(r"missing \d+ required (?:positional |keyword-only )?arguments?: '([A-Za-z_]\w*)'"),
    re.compile(r"local variable '([A-Za-z_]\w*)' referenced before assignment"),
    re.compile(r"cannot access local variable '([A-Za-z_]\w*)'"),
    re.compile(r"([A-Za-z_]\w*)\(\) got multiple values for argument"),
    re.compile(r"([A-Za-z_]\w*)\(\) takes \d+ positional argument"),
)
_LOCK = threading.RLock()

_EXCEPTION_LINE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning)):\s*(.*)$")
_CODE_FRAME = re.compile(r'File "<(?:string|python_repl_tool)>", line (\d+)')


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def lessons_enabled(analysis_data: dict | None) -> bool:
    return settings_bool(setting(analysis_data, "learning/lessons_enabled", True), True)


def _lessons_root(analysis_data: dict | None) -> Path:
    raw = (
        setting(analysis_data, "paths/lessons", None)
        or (analysis_data or {}).get("lesson_library_dir")
        or DEFAULT_LESSON_LIBRARY_DIR
    )
    path = Path(str(raw)).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def resolve_lessons_dir(analysis_data: dict | None = None) -> Path:
    """The shared lesson library folder (created when something is written)."""
    path = _lessons_root(analysis_data)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _registry_path(analysis_data: dict | None) -> Path:
    return _lessons_root(analysis_data) / REGISTRY_FILENAME


def load_lessons(analysis_data: dict | None = None) -> list[dict]:
    path = _registry_path(analysis_data)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    items = data.get("lessons") if isinstance(data, dict) else None
    return [item for item in items or [] if isinstance(item, dict)]


def _save_lessons(lessons: list[dict], analysis_data: dict | None) -> None:
    path = resolve_lessons_dir(analysis_data) / REGISTRY_FILENAME
    atomic_write_json(path, {"version": 1, "lessons": lessons}, sort_keys=True, sync=False)


def _normalize_message(message: str) -> str:
    text = str(message or "")
    text = re.sub(r"(?:[A-Za-z]:)?(?:[\\/][\w.\-]+){2,}", "<path>", text)
    text = re.sub(r"'[^']{41,}'|\"[^\"]{41,}\"", "<str>", text)
    text = re.sub(r"0x[0-9a-fA-F]+", "<addr>", text)
    text = re.sub(r"(?<![\w'])\d+(?:\.\d+)?(?![\w'])", "<n>", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:200]


def error_signature(error_text: str) -> dict | None:
    """``{"type", "message", "signature", "key"}`` for the final exception of a traceback."""
    last: tuple[str, str] | None = None
    for line in str(error_text or "").splitlines():
        match = _EXCEPTION_LINE.match(line.strip())
        if match:
            last = (match.group(1).split(".")[-1], match.group(2))
    if last is None:
        return None
    error_type, message = last
    if error_type == "Exception" and message.startswith("Error executing code:"):
        inner = error_signature(message.split(":", 1)[1])
        if inner:
            return inner
    normalized = _normalize_message(message)
    signature = f"{error_type}: {normalized}"
    return {
        "type": error_type,
        "message": message[:300],
        "signature": signature,
        "key": hashlib.sha1(signature.encode()).hexdigest()[:16],
    }


def error_identifier(error_type: str, message: str) -> str:
    """The name an API-usage error is about (keyword, attribute, name or module), or ""."""
    if error_type not in LEARNABLE_ERRORS:
        return ""
    for pattern in _IDENTIFIER_PATTERNS:
        match = pattern.search(str(message or ""))
        if match:
            return match.group(1)
    return ""


# Attribute errors on these values are wrong assumptions about data (a value's
# type or a table's columns), not lessons about an API.
DATA_VALUE_TYPES = frozenset(
    {
        "NoneType",
        "list",
        "dict",
        "tuple",
        "set",
        "str",
        "bytes",
        "int",
        "float",
        "bool",
        "NpzFile",
        "Index",
    }
)
TABLE_TYPES = frozenset({"DataFrame", "Series", "DataFrameGroupBy", "SeriesGroupBy"})
_OBJECT_TYPE = re.compile(r"'([A-Za-z_][\w.]*)' object has no attribute")
_COLUMN_ACCESS = re.compile(r"\[\s*\[?\s*['\"]")


def universal_lesson(error_type: str, message: str, identifier: str, fix: dict | None) -> bool:
    """True when the error and its fix teach something that holds beyond this data.

    Rejected: attribute errors on built-in values or None (the value had another
    type), table attributes fixed by column indexing (a column name), and a
    NameError fixed by defining or renaming a variable (not an API name).
    """
    if not identifier or not fix_touches_identifier(
        fix, identifier, attribute=error_type == "AttributeError"
    ):
        return False
    after = " ".join((fix or {}).get("after") or [])
    if error_type == "AttributeError":
        match = _OBJECT_TYPE.search(str(message or ""))
        object_type = match.group(1).split(".")[-1] if match else ""
        if object_type in DATA_VALUE_TYPES:
            return False
        if object_type in TABLE_TYPES and _COLUMN_ACCESS.search(after):
            return False
    if error_type in {"NameError", "UnboundLocalError"}:
        defines = re.compile(
            rf"(^|[;\s,(])(\*?\w+\s*,\s*)*{re.escape(identifier)}\s*(,\s*\*?\w+\s*)*(=(?!=)|\bin\b)"
        )
        imports = re.compile(rf"\bimport\b[^;]*\b{re.escape(identifier)}\b")
        if imports.search(after):
            return True
        if any(defines.search(line) for line in (fix or {}).get("after") or []):
            return False
        # Only a name used as a function (an API call) is a lesson; a renamed
        # local variable is not.
        called = re.compile(rf"(?<![\w.]){re.escape(identifier)}\s*\(")
        if not called.search(" ".join((fix or {}).get("before") or [])):
            return False
    return True


def fix_touches_identifier(fix: dict | None, identifier: str, *, attribute: bool = False) -> bool:
    """True when the change adds, removes or renames ``identifier``.

    With ``attribute=True`` only attribute access (``.name``) is counted, so
    ``np.float`` -> ``float`` counts as a change.
    """
    if not fix or not identifier:
        return False
    if attribute:
        word = re.compile(rf"\.\s*{re.escape(identifier)}(?!\w)")
    else:
        word = re.compile(rf"(?<!\w){re.escape(identifier)}(?!\w)")
    before = len(word.findall(" ".join(fix.get("before") or [])))
    after = len(word.findall(" ".join(fix.get("after") or [])))
    return before != after


def _failing_line(code: str, error_text: str) -> str:
    lines = str(code or "").splitlines()
    numbers = [int(value) for value in _CODE_FRAME.findall(str(error_text or ""))]
    for number in reversed(numbers):
        if 1 <= number <= len(lines) and lines[number - 1].strip():
            return lines[number - 1].strip()
    return ""


def _meaningful(lines: list[str]) -> list[str]:
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


def extract_fix(failing_code: str, fixed_code: str, failing_line: str = "") -> dict | None:
    """The small change between a failing and a succeeding call, if there is one."""
    before_lines = _meaningful(str(failing_code or "").splitlines())
    after_lines = _meaningful(str(fixed_code or "").splitlines())
    if not before_lines or not after_lines:
        return None
    if failing_line:
        if failing_line in after_lines:
            # The failing line survived unchanged; the fix happened elsewhere.
            failing_line = ""
        else:
            close = difflib.get_close_matches(failing_line, after_lines, n=1, cutoff=0.45)
            if close:
                return {"before": [failing_line[:240]], "after": [close[0][:240]]}
    matcher = difflib.SequenceMatcher(a=before_lines, b=after_lines, autojunk=False)
    if matcher.ratio() < 0.3:
        return None
    removed: list[str] = []
    added: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "delete"):
            removed.extend(before_lines[i1:i2])
        if tag in ("replace", "insert"):
            added.extend(after_lines[j1:j2])
    if not removed and not added:
        return None
    if len(removed) + len(added) > MAX_CHANGED_LINES:
        return None
    return {"before": [line[:240] for line in removed[:4]], "after": [line[:240] for line in added[:4]]}


def _fix_summary(fix: dict) -> str:
    before = "; ".join(fix.get("before") or [])
    after = "; ".join(fix.get("after") or [])
    if before and after:
        return f"instead of `{before[:160]}` write `{after[:160]}`"
    if after:
        return f"add `{after[:200]}`"
    return f"remove `{before[:200]}`"


# Lookups


def find_lesson(analysis_data: dict | None, signature_key: str) -> dict | None:
    for item in load_lessons(analysis_data):
        if item.get("key") == signature_key:
            return item
    return None


def _store_lesson(analysis_data: dict, sig: dict, fix: dict, example_error: str) -> tuple[dict, bool]:
    experiment = experiment_key(analysis_data)
    now = _now_iso()
    with _LOCK:
        lessons = load_lessons(analysis_data)
        existing = next((item for item in lessons if item.get("key") == sig["key"]), None)
        if existing is None:
            lesson = {
                "key": sig["key"],
                "signature": sig["signature"],
                "error_type": sig["type"],
                "example_error": example_error[:300],
                "fix": fix,
                "summary": _fix_summary(fix),
                "identifier": sig.get("identifier") or "",
                "count": 1,
                "experiments": [experiment] if experiment else [],
                "first_seen": now,
                "last_seen": now,
                "hint_shown": 0,
            }
            lessons.append(lesson)
            created = True
        else:
            existing["count"] = int(existing.get("count") or 0) + 1
            existing["last_seen"] = now
            if experiment and experiment not in existing.setdefault("experiments", []):
                existing["experiments"] = (existing["experiments"] + [experiment])[-20:]
            existing["fix"] = fix
            existing["identifier"] = sig.get("identifier") or existing.get("identifier") or ""
            existing["summary"] = _fix_summary(fix)
            lesson = existing
            created = False
        _save_lessons(lessons, analysis_data)
    return lesson, created


def _mark_hint_shown(analysis_data: dict, signature_key: str) -> None:
    with _LOCK:
        lessons = load_lessons(analysis_data)
        for item in lessons:
            if item.get("key") == signature_key:
                item["hint_shown"] = int(item.get("hint_shown") or 0) + 1
                _save_lessons(lessons, analysis_data)
                return


# REPL hooks


def note_repl_error(analysis_data: dict, code: str, error_text: str) -> str:
    """Remember a failing call; return a hint when a stored lesson matches."""
    if not isinstance(analysis_data, dict) or not lessons_enabled(analysis_data):
        return ""
    sig = error_signature(error_text)
    if sig is None:
        return ""
    sig["identifier"] = error_identifier(sig["type"], sig["message"])
    if not sig["identifier"]:
        return ""
    pending = analysis_data.get(PENDING_KEY)
    if not isinstance(pending, list):
        pending = []
    pending.append(
        {
            "signature": sig,
            "code": str(code or "")[:20000],
            "failing_line": _failing_line(code, error_text),
            "calls_since": 0,
        }
    )
    analysis_data[PENDING_KEY] = pending[-MAX_PENDING:]
    lesson = find_lesson(analysis_data, sig["key"])
    if not lesson or not universal_lesson(sig["type"], sig["message"], sig["identifier"], lesson.get("fix")):
        return ""
    _mark_hint_shown(analysis_data, sig["key"])
    seen_elsewhere = [
        item for item in lesson.get("experiments") or [] if item != experiment_key(analysis_data)
    ]
    _record(
        analysis_data,
        "lesson_hint_shown",
        lesson_key=sig["key"],
        signature=sig["signature"],
        earlier_experiments=len(seen_elsewhere),
    )
    return (
        "LESSON_FROM_EARLIER_RUNS\n"
        f"This error was fixed before ({int(lesson.get('count') or 1)} time(s)"
        + (f", in {len(seen_elsewhere)} earlier experiment(s)" if seen_elsewhere else "")
        + f"): {lesson.get('summary')}."
    )


def note_repl_success(analysis_data: dict, code: str) -> list[dict]:
    """Turn pending errors fixed by this call into lessons."""
    if not isinstance(analysis_data, dict) or not lessons_enabled(analysis_data):
        return []
    pending = analysis_data.get(PENDING_KEY)
    if not isinstance(pending, list) or not pending:
        return []
    learned: list[dict] = []
    remaining: list[dict] = []
    for item in pending:
        if not isinstance(item, dict):
            continue
        sig = item.get("signature") or {}
        fix = extract_fix(item.get("code") or "", code, item.get("failing_line") or "")
        if fix and universal_lesson(
            str(sig.get("type") or ""), str(sig.get("message") or ""), str(sig.get("identifier") or ""), fix
        ):
            lesson, created = _store_lesson(analysis_data, sig, fix, str(sig.get("message") or ""))
            _record(
                analysis_data,
                "lesson_learned" if created else "lesson_reinforced",
                lesson_key=sig.get("key"),
                signature=sig.get("signature"),
                summary=lesson.get("summary"),
                count=lesson.get("count"),
            )
            learned.append(lesson)
            continue
        item["calls_since"] = int(item.get("calls_since") or 0) + 1
        if item["calls_since"] < FIX_WINDOW_CALLS:
            remaining.append(item)
    analysis_data[PENDING_KEY] = remaining
    return learned


def lesson_context_lines(analysis_data: dict | None, *, limit: int = MAX_CONTEXT_LESSONS) -> list[str]:
    """Most frequent lessons learned in earlier experiments."""
    if not lessons_enabled(analysis_data):
        return []
    here = experiment_key(analysis_data)
    lessons = [
        item
        for item in load_lessons(analysis_data)
        if any(experiment != here for experiment in item.get("experiments") or [])
        # Missing keys, indices and files depend on one experiment's data; they
        # are shown as hints when the same error recurs, not listed up front.
        and str(item.get("error_type") or "") not in DATA_SPECIFIC_ERRORS
        and universal_lesson(
            str(item.get("error_type") or ""),
            str(item.get("example_error") or ""),
            str(item.get("identifier") or ""),
            item.get("fix"),
        )
    ]
    if not lessons:
        return []
    lessons.sort(
        key=lambda item: (-int(item.get("count") or 0), str(item.get("last_seen") or "")), reverse=False
    )
    rendered = [
        f"`{str(item.get('signature') or '')[:110]}` -> {str(item.get('summary') or '')[:200]}"
        for item in lessons[:limit]
    ]
    return [
        "- Lessons from earlier experiments (errors and the change that fixed them): " + " | ".join(rendered)
    ]


__all__ = [
    "error_signature",
    "extract_fix",
    "find_lesson",
    "lesson_context_lines",
    "load_lessons",
    "note_repl_error",
    "note_repl_success",
    "resolve_lessons_dir",
]
