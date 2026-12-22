"""Shared library of curated analysis methods.

A method is one clean Python function that produced reported numbers in an
earlier experiment, saved with a card: what it computes, which inputs it needs,
which operational definitions (and versions) it implements, the setup it was
made for, and where it has been validated. Methods are versioned; an
experiment pins the version it used, so later versions never change earlier
results. Only a few candidates are offered at a time, and a loaded method must
be checked on the new data before its output is trusted.

REPL cells are never shared; only methods published deliberately are.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from core.file_store import atomic_write_json
from core.lab_memory import (
    _record,
    _tokens,
    declined_ids,
    experiment_key,
    fit_warnings,
    pin_item,
    pinned_items,
    pinned_version,
    reuse_enabled,
    setting,
    setup_fingerprint,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METHOD_LIBRARY_DIR = "method_library"
REGISTRY_FILENAME = "registry.json"
MAX_CANDIDATES = 3
_LOCK = threading.RLock()
_LOCAL_PATH_MARKERS = ("/home/", "/users/", "/tmp/", "/var/", "/mnt/", "c:\\", "conversation_histories/")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _slug(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(value or "").strip().lower()).strip("-")


def _methods_root(analysis_data: dict | None) -> Path:
    raw = (
        setting(analysis_data, "paths/methods", None)
        or (analysis_data or {}).get("method_library_dir")
        or DEFAULT_METHOD_LIBRARY_DIR
    )
    path = Path(str(raw)).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def resolve_methods_dir(analysis_data: dict | None = None) -> Path:
    """The shared method library folder (created when something is written)."""
    path = _methods_root(analysis_data)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _registry_path(analysis_data: dict | None) -> Path:
    return _methods_root(analysis_data) / REGISTRY_FILENAME


def load_registry(analysis_data: dict | None = None) -> dict:
    path = _registry_path(analysis_data)
    if not path.exists():
        return {"version": 1, "methods": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Method registry %s is unreadable (%s).", path, exc)
        return {"version": 1, "methods": []}
    if not isinstance(data, dict) or not isinstance(data.get("methods"), list):
        return {"version": 1, "methods": []}
    return data


def _save_registry(registry: dict, analysis_data: dict | None) -> None:
    path = resolve_methods_dir(analysis_data) / REGISTRY_FILENAME
    atomic_write_json(path, registry, sort_keys=True, default=str, sync=False)


def _find(registry: dict, method_id: str) -> dict | None:
    for item in registry.get("methods") or []:
        if isinstance(item, dict) and item.get("id") == method_id:
            return item
    return None


def list_methods(analysis_data: dict | None = None) -> list[dict]:
    return [
        copy.deepcopy(item)
        for item in load_registry(analysis_data).get("methods") or []
        if isinstance(item, dict)
    ]


def get_method(analysis_data: dict | None, method_id: str) -> dict | None:
    item = _find(load_registry(analysis_data), str(method_id or "").strip())
    return copy.deepcopy(item) if item else None


# Checks


def source_from_cell(code: str, entry_point: str) -> str:
    """Imports, upper-case constants, classes and functions of one REPL call.

    The statements that ran the analysis on this experiment's files are left
    out, so the method is the reusable code only.
    """
    tree = ast.parse(str(code or ""))
    lines = str(code or "").splitlines()
    parts: list[str] = []
    for node in tree.body:
        keep = isinstance(
            node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        )
        if isinstance(node, ast.Assign) and all(
            isinstance(target, ast.Name) and target.id.isupper() for target in node.targets
        ):
            keep = True
        if not keep:
            continue
        decorators = getattr(node, "decorator_list", None) or []
        start = min([node.lineno, *[item.lineno for item in decorators]])
        parts.append("\n".join(lines[start - 1 : node.end_lineno]))
    if not any(isinstance(node, ast.FunctionDef) and node.name == entry_point for node in tree.body):
        raise ValueError(
            f"`{entry_point}` is not defined at the top level of this REPL call. Define the function in "
            "the same call that publishes it, or pass source='...'."
        )
    return "\n\n".join(parts).strip() + "\n"


def main_function(source: str | None) -> str:
    """The function a published source is called by: ``analyze``, or its only public function."""
    try:
        tree = ast.parse(str(source or ""))
    except SyntaxError:
        return "analyze"
    names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    public = [name for name in names if not name.startswith("_")]
    if "analyze" in names or not public:
        return "analyze"
    if len(public) > 1:
        raise ValueError(
            f"The source defines several functions ({', '.join(public[:8])}). Name the one to call with "
            f"entry_point={public[-1]!r}."
        )
    return public[0]


def check_method_source(source: str, entry_point: str) -> None:
    """Raise ``ValueError`` unless the source is a safe, self-contained method."""
    from core.repl import python_repl

    tree = python_repl._validate_code(source)
    if not any(isinstance(node, ast.FunctionDef) and node.name == entry_point for node in tree.body):
        raise ValueError(f"The method must define a top-level function `{entry_point}`.")
    lowered = source.lower()
    for marker in _LOCAL_PATH_MARKERS:
        if marker in lowered:
            raise ValueError(
                "The method contains a local file path. Pass paths and experiment-specific values as "
                "arguments so the method works in other experiments."
            )


# Calls allowed in module-level constants: they build values and read nothing.
_PURE_CONSTANT_CALLS = frozenset(
    {
        "dict",
        "list",
        "tuple",
        "set",
        "frozenset",
        "range",
        "float",
        "int",
        "str",
        "bool",
        "sorted",
        "len",
        "min",
        "max",
        "abs",
        "round",
        "np.array",
        "np.asarray",
        "numpy.array",
        "numpy.asarray",
        "np.float32",
        "np.float64",
        "np.int32",
        "np.int64",
        "re.compile",
        "Path",
        "pathlib.Path",
        "math.radians",
        "np.deg2rad",
        "math.sqrt",
        "np.sqrt",
    }
)


def _dotted(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else ""
    return ""


def standalone_problems(source: str, entry_point: str = "analyze") -> list[str]:
    """Why ``source`` would not run outside the REPL call it came from (empty when it would).

    A method may only rely on its own imports, functions, classes and constants,
    the BehaveAgent REPL helpers and Python built-ins. Module-level code must not
    read data or call anything else when the method is loaded.
    """
    import builtins
    import symtable

    from core import repl as repl_module
    from core.repl import python_repl

    # Names every REPL call provides (helpers are bound at run time, so take the declared sets too).
    available = set(python_repl.globals) | set(dir(builtins))
    for name in (
        "BASE_REPL_NAMES",
        "SDK_REPL_HELPER_NAMES",
        "REPL_CONTROL_NAMES",
        "REPL_RUNTIME_BINDING_NAMES",
    ):
        available |= set(getattr(repl_module, name, ()) or ())
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    lines = source.splitlines()
    problems: list[str] = []
    defined: set[str] = set()

    def snippet(node) -> str:
        return " ".join(lines[node.lineno - 1 : node.end_lineno])[:120].strip()

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                defined.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Call) and _dotted(sub.func) not in _PURE_CONSTANT_CALLS:
                    problems.append(
                        f"line {node.lineno} `{snippet(node)}` calls `{_dotted(sub.func) or 'a function'}` when the "
                        "method is loaded; compute it inside the function or pass it as an argument"
                    )
                    break
                if (
                    isinstance(sub, ast.Name)
                    and isinstance(sub.ctx, ast.Load)
                    and sub.id not in defined | available
                ):
                    problems.append(
                        f"line {node.lineno} `{snippet(node)}` uses `{sub.id}`, which the method does not define; "
                        "define it in the method or pass it as an argument"
                    )
                    break
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name):
                        defined.add(sub.id)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # docstring
        else:
            problems.append(
                f"line {node.lineno} `{snippet(node)}` runs when the method is loaded; move it into the function"
            )

    def visit(table) -> None:
        for child in table.get_children():
            if child.get_type() == "function":
                for symbol in child.get_symbols():
                    name = symbol.get_name()
                    if symbol.is_referenced() and symbol.is_global() and name not in defined | available:
                        problems.append(
                            f"function `{child.get_name()}` uses `{name}`, which the method does not define; "
                            "pass it as an argument or define it in the method"
                        )
            visit(child)

    try:
        visit(symtable.symtable(source, "<method>", "exec"))
    except SyntaxError as exc:
        problems.append(f"syntax error: {exc}")
    if not problems:
        namespace = dict(python_repl.globals)
        namespace["__name__"] = "lab_method_check"
        try:
            exec(compile(source, "<method check>", "exec"), namespace)
        except Exception as exc:  # noqa: BLE001 - reported to the agent
            problems.append(f"loading the method fails: {type(exc).__name__}: {exc}")
        else:
            if not callable(namespace.get(entry_point)):
                problems.append(f"`{entry_point}` is not callable after loading")
    return list(dict.fromkeys(problems))


def _withdraw(analysis_data: dict, method_key: str, version: int, reason: str) -> None:
    """Take a method that cannot run out of suggestions until a working version is published."""
    with _LOCK:
        registry = load_registry(analysis_data)
        card = _find(registry, method_key)
        if card is None:
            return
        card["withdrawn"] = {
            "version": int(version),
            "reason": reason[:400],
            "at": _now_iso(),
            "experiment": experiment_key(analysis_data),
        }
        _save_registry(registry, analysis_data)
    _record(
        analysis_data, "method_withdrawn", method_id=method_key, version=int(version), reason=reason[:300]
    )


def _definition_refs(analysis_data: dict, definition_ids: Any) -> list[dict]:
    """Definitions the method implements, at the versions this experiment uses."""
    from core.lab_memory import get_override
    from core.operational_definitions import get_definition

    if definition_ids is None:
        ids = list(pinned_items(analysis_data, "definition"))
    elif isinstance(definition_ids, str):
        ids = [part.strip() for part in definition_ids.split(",") if part.strip()]
    else:
        ids = [str(part).strip() for part in definition_ids if str(part).strip()]
    refs: list[dict] = []
    for definition_id in ids:
        override = get_override(analysis_data, definition_id)
        if override:
            refs.append(
                {
                    "id": definition_id,
                    "version": override.get("version"),
                    "term": override.get("term"),
                    "experiment_only": True,
                }
            )
            continue
        item = get_definition(definition_id, analysis_data=analysis_data)
        version = pinned_version(analysis_data, "definition", definition_id) or (item or {}).get("version")
        refs.append(
            {
                "id": definition_id,
                "version": version,
                "term": (item or {}).get("term") or "",
                **({"missing": True} if item is None else {}),
            }
        )
    return refs


# Publish


def publish_method(
    analysis_data: dict,
    method_id: str,
    source: str,
    *,
    title: str,
    computes: str,
    inputs: str,
    entry_point: str = "analyze",
    outputs: str = "",
    parameters: dict | None = None,
    definition_ids: Any = None,
    adapted_from: str = "",
    change_reason: str = "",
    allow_similar: bool = False,
) -> dict:
    """Save a curated method (or a new version of it) to the shared library.

    A new id whose description matches an existing method is not created
    silently: the reply names the similar method so it can be loaded and
    validated, versioned (same id, ``change_reason``) or adapted
    (``adapted_from``). ``allow_similar=True`` creates it anyway.
    """
    method_key = _slug(method_id)
    if not method_key:
        raise ValueError("method_id is required")
    for label, value in (("title", title), ("computes", computes), ("inputs", inputs)):
        if not str(value or "").strip():
            raise ValueError(f"`{label}` is required so later experiments can judge whether the method fits.")
    source_text = str(source or "").strip() + "\n"
    check_method_source(source_text, entry_point)
    problems = standalone_problems(source_text, entry_point)
    if problems:
        raise ValueError(
            "The method would not run in another experiment: "
            + "; ".join(problems[:4])
            + ". A published method may only use its own imports, functions and constants, the REPL helpers "
            "and Python built-ins; data and experiment values are arguments."
        )
    digest = hashlib.sha256(source_text.encode()).hexdigest()
    fingerprint = setup_fingerprint(analysis_data)
    definitions = _definition_refs(analysis_data, definition_ids)
    reason = " ".join(str(change_reason or "").split())
    now = _now_iso()
    with _LOCK:
        registry = load_registry(analysis_data)
        existing = _find(registry, method_key)
        if existing is None and not str(adapted_from or "").strip() and not allow_similar:
            similar = similar_methods(registry, title=title, computes=computes, inputs=inputs)
            if similar:
                return {
                    "outcome": "similar_exists",
                    "similar": [_compact(card) for card in similar],
                    "error": (
                        f"The library already has a method that computes the same thing: "
                        f"{', '.join('`' + str(card.get('id')) + '`' for card in similar)}. "
                        "If it fits, load it with load_method(id), check one output and record validate_method(...). "
                        "If you changed it, publish under that id with change_reason (a new version) or pass "
                        "adapted_from=<id>. Use allow_similar=True only for a genuinely different method."
                    ),
                }
        auto_adapted = ""
        if existing is None and not str(adapted_from or "").strip():
            # Provenance: a new method that overlaps a method loaded in this
            # experiment is recorded as adapted from it (also when split in parts).
            auto_adapted = derived_from_loaded(
                registry,
                analysis_data,
                title=title,
                computes=computes,
            )
            adapted_from = auto_adapted or adapted_from
        if existing and existing.get("source_sha256") == digest:
            card = copy.deepcopy(existing)
            outcome = "unchanged"
        else:
            if existing and not reason:
                return {
                    "outcome": "needs_change_reason",
                    "method": _compact(existing),
                    "error": (
                        f"`{method_key}` already exists (v{existing.get('version')}). Publishing different code "
                        "creates a new version: repeat with change_reason saying what changed and why. "
                        "Experiments that used the earlier version keep it."
                    ),
                }
            version = int(existing.get("version") or 1) + 1 if existing else 1
            source_dir = resolve_methods_dir(analysis_data) / "sources" / method_key
            source_dir.mkdir(parents=True, exist_ok=True)
            source_path = source_dir / f"v{version}.py"
            source_path.write_text(source_text, encoding="utf-8")
            adapted = str(adapted_from or "").strip()
            adapted_ref = None
            if adapted:
                base = _find(registry, _slug(adapted))
                adapted_ref = {
                    "id": _slug(adapted),
                    "version": pinned_version(analysis_data, "method", _slug(adapted))
                    or (base or {}).get("version"),
                }
            card = {
                "id": method_key,
                "title": " ".join(str(title).split()),
                "computes": " ".join(str(computes).split()),
                "inputs": " ".join(str(inputs).split()),
                "outputs": " ".join(str(outputs or "").split()),
                "entry_point": entry_point,
                "parameters": dict(parameters or {}),
                "definitions": definitions,
                "setup": {
                    key: value
                    for key, value in fingerprint.items()
                    if key in ("paradigm", "paradigm_family", "frame_size", "fps")
                },
                "version": version,
                "source_path": str(source_path.relative_to(resolve_methods_dir(analysis_data))),
                "source_sha256": digest,
                "created_at": (existing or {}).get("created_at") or now,
                "updated_at": now,
                "provenance": {"experiment": experiment_key(analysis_data)},
                "adapted_from": adapted_ref or (existing or {}).get("adapted_from"),
                "adapted_from_recorded_automatically": bool(auto_adapted),
                "change_reason": reason,
                "validations": list((existing or {}).get("validations") or []),
                "history": list((existing or {}).get("history") or []),
                "uses": int((existing or {}).get("uses") or 0),
            }
            if existing:
                card["history"].append(
                    {
                        key: existing.get(key)
                        for key in (
                            "version",
                            "source_path",
                            "source_sha256",
                            "updated_at",
                            "change_reason",
                            "definitions",
                            "provenance",
                        )
                    }
                )
            registry["methods"] = [
                item for item in registry.get("methods") or [] if item.get("id") != method_key
            ] + [card]
            registry["methods"].sort(key=lambda item: str(item.get("id") or ""))
            _save_registry(registry, analysis_data)
            outcome = "new_version" if existing else "created"
    pin_item(
        analysis_data, "method", method_key, card.get("version"), title=card.get("title"), published_here=True
    )
    _record(
        analysis_data,
        "method_published",
        method_id=method_key,
        version=card.get("version"),
        outcome=outcome,
        adapted_from=card.get("adapted_from"),
        adapted_from_auto=bool(auto_adapted),
        definitions=card.get("definitions"),
        change_reason=reason,
    )
    reply = {"outcome": outcome, "method": _compact(card)}
    if auto_adapted:
        reply["note"] = (
            f"Recorded as adapted from `{auto_adapted}`, which was loaded in this experiment and covers "
            "the same computation. Pass adapted_from explicitly to name a different origin."
        )
    return reply


SIMILAR_METHOD_MIN_JACCARD = 0.5


def similar_methods(registry: dict, *, title: str, computes: str, inputs: str = "") -> list[dict]:
    """Existing methods whose title and description overlap the new one (Jaccard on content words)."""
    new_tokens = _tokens(title, computes)
    if len(new_tokens) < 3:
        return []
    scored = []
    for card in registry.get("methods") or []:
        if card.get("withdrawn"):
            continue
        tokens = _tokens(card.get("title"), card.get("computes"))
        if not tokens:
            continue
        jaccard = len(new_tokens & tokens) / len(new_tokens | tokens)
        if jaccard >= SIMILAR_METHOD_MIN_JACCARD:
            scored.append((jaccard, card))
    scored.sort(key=lambda pair: -pair[0])
    return [card for _, card in scored[:MAX_CANDIDATES]]


LOADED_METHOD_MIN_OVERLAP = 0.5


def derived_from_loaded(registry: dict, analysis_data: dict, *, title: str, computes: str) -> str:
    """Id of a method loaded in this experiment that the new method most likely derives from.

    Uses the overlap coefficient of content words (shared words / words of the
    smaller description), so a part split off a loaded method still counts.
    """
    loaded = {
        method_id
        for method_id, entry in pinned_items(analysis_data, "method").items()
        if isinstance(entry, dict) and not entry.get("published_here")
    }
    new_tokens = _tokens(title, computes)
    if not loaded or len(new_tokens) < 3:
        return ""
    best, best_score = "", 0.0
    for card in registry.get("methods") or []:
        if card.get("id") not in loaded:
            continue
        tokens = _tokens(card.get("title"), card.get("computes"))
        if not tokens:
            continue
        score = len(new_tokens & tokens) / min(len(new_tokens), len(tokens))
        if score >= LOADED_METHOD_MIN_OVERLAP and score > best_score:
            best, best_score = str(card.get("id")), score
    return best


# Find, load, validate


def _compact(card: dict, *, fingerprint: dict | None = None, analysis_data: dict | None = None) -> dict:
    validations = [item for item in card.get("validations") or [] if isinstance(item, dict)]
    passed = [item for item in validations if item.get("passed")]
    compact = {
        "id": card.get("id"),
        "version": card.get("version"),
        "title": card.get("title"),
        "computes": card.get("computes"),
        "inputs": card.get("inputs"),
        "outputs": card.get("outputs") or "",
        "entry_point": card.get("entry_point") or "analyze",
        "parameters": card.get("parameters") or {},
        "definitions": card.get("definitions") or [],
        "setup": card.get("setup") or {},
        "validated_in": len({item.get("experiment") for item in passed}),
        "failed_validations": len(validations) - len(passed),
    }
    if card.get("adapted_from"):
        compact["adapted_from"] = card["adapted_from"]
    if fingerprint is not None:
        warnings = fit_warnings({"scope": card.get("setup") or {}}, fingerprint)
        if analysis_data is not None:
            in_use = pinned_items(analysis_data, "definition")
            for ref in card.get("definitions") or []:
                ref_id = str(ref.get("id") or "")
                if ref_id and in_use and ref_id not in in_use:
                    warnings.append(
                        f"implements `{ref_id}` v{ref.get('version')}, which this experiment does not use"
                    )
                elif ref_id in in_use and in_use[ref_id].get("version") not in (None, ref.get("version")):
                    warnings.append(
                        f"implements `{ref_id}` v{ref.get('version')}; this experiment uses v{in_use[ref_id].get('version')}"
                    )
        if warnings:
            compact["fit_warnings"] = warnings
    return compact


def find_methods(
    analysis_data: dict,
    query: str = "",
    *,
    limit: int = MAX_CANDIDATES,
    record: bool = True,
) -> list[dict]:
    """At most ``limit`` (3) method cards that may fit this study, best first."""
    if not reuse_enabled(analysis_data):
        return []
    declined = declined_ids(analysis_data, "method")
    methods = [
        item
        for item in list_methods(analysis_data)
        if item.get("id") not in declined and not item.get("withdrawn")
    ]
    if not methods:
        return []
    fingerprint = setup_fingerprint(analysis_data)
    query_tokens = _tokens(query, fingerprint.get("paradigm"), fingerprint.get("paradigm_family"))
    scored: list[tuple[float, dict]] = []
    for card in methods:
        card_tokens = _tokens(
            card.get("title"),
            card.get("computes"),
            card.get("inputs"),
            (card.get("setup") or {}).get("paradigm"),
        )
        overlap = len(query_tokens & card_tokens) if query_tokens else 0
        if query_tokens and overlap == 0:
            continue
        passed = sum(
            1 for item in card.get("validations") or [] if isinstance(item, dict) and item.get("passed")
        )
        failed = sum(
            1 for item in card.get("validations") or [] if isinstance(item, dict) and not item.get("passed")
        )
        scored.append((overlap + 0.5 * passed - 0.75 * failed, card))
    scored.sort(key=lambda pair: (-pair[0], str(pair[1].get("id"))))
    limit = max(1, min(int(limit or MAX_CANDIDATES), MAX_CANDIDATES))
    cards = [
        _compact(card, fingerprint=fingerprint, analysis_data=analysis_data) for _, card in scored[:limit]
    ]
    if record:
        _record(
            analysis_data,
            "method_search",
            query=str(query or "")[:200],
            match_ids=[card["id"] for card in cards],
        )
    return cards


class LoadedMethod:
    """A library method made callable in the REPL; call it like its entry function.

    It also reads like its card: ``m["source"]``, ``m.get("entry_point")``,
    ``m.computes`` and ``dict(m)`` all work.
    """

    def __init__(self, card: dict, source: str, function: Callable[..., Any]):
        self.card = card
        self.source = source
        self.function = function
        self.id = card.get("id")
        self.version = card.get("version")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.function(*args, **kwargs)

    def _fields(self) -> dict:
        return {**self.card, "source": self.source, "function": self.function}

    def __getitem__(self, key: str) -> Any:
        return self._fields()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._fields().get(key, default)

    def keys(self):
        return self._fields().keys()

    def items(self):
        return self._fields().items()

    def __iter__(self):
        return iter(self._fields())

    def __contains__(self, key: object) -> bool:
        return key in self._fields()

    def __len__(self) -> int:
        return len(self._fields())

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name in {"card", "source", "function"}:
            raise AttributeError(name)
        card = self.__dict__.get("card") or {}
        if name in card:
            return card[name]
        raise AttributeError(f"Method `{card.get('id')}` has no field `{name}`; fields: {sorted(card)}")

    def __repr__(self) -> str:
        return f"<method {self.id} v{self.version}: {self.card.get('computes')}>"


def _source_for_version(analysis_data: dict, card: dict, version: int) -> tuple[dict, str]:
    root = _methods_root(analysis_data)
    if int(card.get("version") or 1) == version:
        return card, (root / str(card.get("source_path"))).read_text(encoding="utf-8")
    for old in card.get("history") or []:
        if int(old.get("version") or 0) == version:
            merged = {**card, **{key: value for key, value in old.items() if value is not None}}
            return merged, (root / str(old.get("source_path"))).read_text(encoding="utf-8")
    raise ValueError(f"Method `{card.get('id')}` has no version {version}.")


def load_method(analysis_data: dict, method_id: str, version: Any = None) -> LoadedMethod:
    """Load a library method for use in this experiment and pin its version."""
    if not reuse_enabled(analysis_data):
        raise ValueError(
            "Library reuse is off for this experiment; write the analysis here instead of loading a library method."
        )
    method_key = _slug(method_id)
    card = get_method(analysis_data, method_key)
    if card is None:
        raise ValueError(
            f"No library method `{method_id}`. Use find_methods() to list candidates. For code saved in this "
            "experiment, use load_saved_code(path_or_artifact_id)."
        )
    if card.get("withdrawn"):
        raise ValueError(
            f"Library method `{method_key}` is withdrawn: {card['withdrawn'].get('reason')}. Write the analysis "
            "in this experiment; publish a self-contained version if it should be reused."
        )
    if str(version or "").strip().lower() == "latest":
        wanted = int(card.get("version") or 1)
    elif version not in (None, ""):
        wanted = int(version)
    else:
        wanted = pinned_version(analysis_data, "method", method_key) or int(card.get("version") or 1)
    resolved, source = _source_for_version(analysis_data, card, wanted)
    entry_point = str(resolved.get("entry_point") or "analyze")
    check_method_source(source, entry_point)
    from core.repl import python_repl

    problems = standalone_problems(source, entry_point)
    if problems:
        reason = "; ".join(problems[:3])
        _withdraw(analysis_data, method_key, wanted, reason)
        raise ValueError(
            f"Library method `{method_key}` v{wanted} cannot run on its own ({reason}). It is withdrawn from "
            "suggestions; write the analysis in this experiment."
        )
    namespace = dict(python_repl.globals)
    namespace["__name__"] = f"lab_method_{method_key.replace('-', '_')}"
    filename = f"<method {method_key} v{wanted}>"
    # inspect.getsource() then works on the loaded function and its helpers.
    import linecache

    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    exec(compile(source, filename, "exec"), namespace)
    function = namespace.get(entry_point)
    if not callable(function):
        raise ValueError(f"Method `{method_key}` does not define `{entry_point}`.")
    previously = pinned_version(analysis_data, "method", method_key)
    pin_item(
        analysis_data,
        "method",
        method_key,
        wanted,
        title=resolved.get("title"),
        validated="not yet validated here",
    )
    with _LOCK:
        registry = load_registry(analysis_data)
        stored = _find(registry, method_key)
        if stored is not None:
            stored["uses"] = int(stored.get("uses") or 0) + 1
            _save_registry(registry, analysis_data)
    _record(
        analysis_data,
        "method_loaded",
        method_id=method_key,
        version=wanted,
        latest_version=card.get("version"),
        previously_pinned=previously,
        fit_warnings=_compact(
            resolved, fingerprint=setup_fingerprint(analysis_data), analysis_data=analysis_data
        ).get("fit_warnings")
        or [],
    )
    compact = _compact(resolved)
    return LoadedMethod(compact, source, function)


def validate_method(analysis_data: dict, method_id: str, passed: bool, evidence: str) -> dict:
    """Record whether a loaded method gave trustworthy output on this study's data."""
    method_key = _slug(method_id)
    evidence_text = " ".join(str(evidence or "").split())
    if not evidence_text:
        raise ValueError("evidence is required: say what you checked and what you saw.")
    version = pinned_version(analysis_data, "method", method_key)
    if version is None:
        raise ValueError(f"Load `{method_key}` with load_method() before validating it.")
    record = {
        "experiment": experiment_key(analysis_data),
        "version": version,
        "passed": bool(passed),
        "evidence": evidence_text[:500],
        "at": _now_iso(),
    }
    with _LOCK:
        registry = load_registry(analysis_data)
        card = _find(registry, method_key)
        if card is None:
            raise ValueError(f"No library method `{method_id}`.")
        card.setdefault("validations", []).append(record)
        _save_registry(registry, analysis_data)
    pin_item(
        analysis_data,
        "method",
        method_key,
        version,
        title=card.get("title"),
        validated="validated here" if passed else "failed validation here",
    )
    _record(
        analysis_data,
        "method_validated",
        method_id=method_key,
        version=version,
        passed=bool(passed),
        evidence=evidence_text[:300],
    )
    return record


def printed_method_source(analysis_data: dict | None, stdout: str) -> str:
    """Id of a saved method whose source the output prints (at least 5 of its code lines), or ''.

    Such output is kept verbatim in the agent's context instead of being
    shortened to facts, so code the agent asked to read reaches it in full.
    """
    printed = {" ".join(line.split()) for line in str(stdout or "").splitlines() if len(line.strip()) >= 20}
    if len(printed) < 5:
        return ""
    for method_key, entry in pinned_items(analysis_data, "method").items():
        card = get_method(analysis_data, method_key)
        if not card:
            continue
        try:
            _resolved, source = _source_for_version(
                analysis_data, card, int((entry or {}).get("version") or card.get("version") or 1)
            )
        except Exception:
            continue
        code = {" ".join(line.split()) for line in source.splitlines() if len(line.strip()) >= 20}
        if code and len(code & printed) >= min(5, len(code)):
            return str(method_key)
    return ""


def method_context_lines(analysis_data: dict, study_text: str = "") -> list[str]:
    """Candidate methods, and loaded methods still waiting for validation (suggest mode only)."""
    if not reuse_enabled(analysis_data):
        return []
    in_use = pinned_items(analysis_data, "method")
    lines: list[str] = []
    unvalidated = [
        f"`{key}` v{entry.get('version')}"
        for key, entry in in_use.items()
        if isinstance(entry, dict) and entry.get("validated") == "not yet validated here"
    ]
    if unvalidated:
        lines.append(
            "- Loaded methods not yet validated on this data: "
            + ", ".join(unvalidated)
            + ". Check one output against an independent computation, then call "
            "`validate_method(id, passed=..., evidence=...)` before reporting numbers from it."
        )
    cards = [
        card for card in find_methods(analysis_data, study_text, record=False) if card.get("id") not in in_use
    ]
    if not cards:
        return lines
    rendered = []
    for card in cards:
        text = f"`{card['id']}` v{card['version']}: {str(card.get('computes') or '')[:140]}"
        if card.get("validated_in"):
            text += f"; validated in {card['validated_in']} earlier stud{'y' if card['validated_in'] == 1 else 'ies'}"
        if card.get("fit_warnings"):
            text += f"; fit: {card['fit_warnings'][0][:120]}"
        rendered.append(text)
    lines.append(
        "- Method candidates from earlier studies: "
        + " | ".join(rendered)
        + ". To use one: `m = load_method(id)`, run it on one video, check the output, then "
        "`validate_method(id, passed=..., evidence=...)`. If it does not fit, decline it or publish your "
        "adaptation with `publish_method(..., adapted_from=id)`."
    )
    return lines


__all__ = [
    "LoadedMethod",
    "find_methods",
    "get_method",
    "list_methods",
    "load_method",
    "method_context_lines",
    "publish_method",
    "resolve_methods_dir",
    "validate_method",
]
