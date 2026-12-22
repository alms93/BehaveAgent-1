"""Global operational definition library for reusable behavior rules."""

from __future__ import annotations

import copy
import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.file_store import atomic_write_json

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OPERATIONAL_DEFINITION_LIBRARY_DIR = "operational_definition_library"
REGISTRY_FILENAME = "registry.json"
ACCEPTED_STATUSES = {"accepted", "draft", "superseded", "disabled"}
# Fields that are not part of a definition's comparable content and must survive re-saves.
_PRESERVED_FIELDS = (
    "provenance",
    "history",
    "similar_to",
    "distinct_reason",
    "change_reason",
    "variant_of",
    "variant_of_version",
    "variants",
)
USER_PROVIDERS = {"user", "lab", "researcher"}

# Words that qualify a term without naming a different behavior; used only to
# detect near-duplicate terms ("distance travelled (arena widths)" vs "distance travelled").
_TERM_STOPWORDS = {
    "a",
    "an",
    "and",
    "the",
    "of",
    "in",
    "on",
    "for",
    "per",
    "with",
    "by",
    "from",
    "to",
    "open",
    "field",
    "openfield",
    "top",
    "view",
    "topview",
    "arena",
    "widths",
    "width",
    "aw",
    "unit",
    "units",
    "normalised",
    "normalized",
    "proxy",
    "lab",
    "protocol",
    "defined",
    "definition",
    "rule",
    "mouse",
    "mice",
    "animal",
    "video",
    "session",
    "based",
    "using",
    "silhouette",
    "keypoint",
    "keypoints",
    "revised",
    "version",
    "v1",
    "v2",
    "v3",
    "v4",
    "measure",
    "metric",
    "total",
    "mean",
}
_TERM_SYNONYMS = {
    "center": "centre",
    "central": "centre",
    "traveled": "travelled",
    "behavior": "behaviour",
    "behaviors": "behaviour",
    "behaviours": "behaviour",
    "rears": "rearing",
    "rear": "rearing",
    "grooms": "grooming",
    "groom": "grooming",
}

# Serializes read-modify-write of the shared registry file across the worker
# thread (operational_definition_library tool) and the GUI thread (skills dialog).
_REGISTRY_LOCK = threading.RLock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _settings_value(analysis_data: dict | None, key: str, default: Any = None) -> Any:
    data = analysis_data or {}
    settings = data.get("_settings")
    if settings is not None and hasattr(settings, "get"):
        try:
            return settings.get(key, default)
        except Exception:
            pass
    skills_settings = data.get("skills_settings")
    if isinstance(skills_settings, dict) and key in skills_settings:
        return skills_settings.get(key, default)
    return data.get(key.replace("/", "_"), default)


def resolve_library_dir(
    analysis_data: dict | None = None,
    library_dir: str | Path | None = None,
) -> Path:
    """Resolve the shared operational definition library outside experiments."""
    raw = (
        library_dir
        or _settings_value(analysis_data, "paths/operational_definitions")
        or (analysis_data or {}).get("operational_definition_library_dir")
        or DEFAULT_OPERATIONAL_DEFINITION_LIBRARY_DIR
    )
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def registry_path(
    analysis_data: dict | None = None,
    library_dir: str | Path | None = None,
) -> Path:
    return resolve_library_dir(analysis_data, library_dir) / REGISTRY_FILENAME


def _quarantine_corrupt_registry(path: Path) -> None:
    """Rename an unreadable registry aside so a later save cannot erase it.

    Without this, a corrupt registry read returns an empty set and the next save
    overwrites the file, permanently losing every recoverable definition.
    """
    for index in range(1, 1000):
        candidate = path.with_name(f"{path.name}.corrupt-{index}")
        if not candidate.exists():
            try:
                path.rename(candidate)
            except Exception as exc:
                logger.warning("Could not quarantine corrupt registry %s: %s", path, exc)
            return


def load_registry(
    analysis_data: dict | None = None,
    library_dir: str | Path | None = None,
) -> dict[str, Any]:
    path = registry_path(analysis_data, library_dir)
    if not path.exists():
        return {"version": 1, "definitions": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(
            "Operational definition registry %s is unreadable (%s); quarantining and starting fresh.",
            path,
            exc,
        )
        _quarantine_corrupt_registry(path)
        return {"version": 1, "definitions": []}
    if not isinstance(data, dict):
        logger.warning("Operational definition registry %s is not an object; quarantining.", path)
        _quarantine_corrupt_registry(path)
        return {"version": 1, "definitions": []}
    if not isinstance(data.get("definitions"), list):
        data["definitions"] = []
    data.setdefault("version", 1)
    return data


def save_registry(
    registry: dict[str, Any],
    analysis_data: dict | None = None,
    library_dir: str | Path | None = None,
) -> Path:
    data = {
        "version": int(registry.get("version") or 1),
        "definitions": [item for item in registry.get("definitions", []) if isinstance(item, dict)],
    }
    path = registry_path(analysis_data, library_dir)
    atomic_write_json(path, data, sort_keys=True)
    return path


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", str(value or "").strip().lower()).strip("-")
    return slug or "operational-definition"


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        pieces = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        pieces = list(value)
    else:
        pieces = [value]
    return [str(item).strip() for item in pieces if str(item).strip()]


def _normalize_scope(scope: Any) -> dict[str, Any]:
    if scope is None or scope == "":
        return {}
    if isinstance(scope, str):
        try:
            parsed = json.loads(scope)
        except Exception:
            return {"notes": scope.strip()} if scope.strip() else {}
        scope = parsed
    if not isinstance(scope, dict):
        return {}
    cleaned: dict[str, Any] = {}
    for key, value in scope.items():
        key_text = str(key).strip()
        if not key_text:
            continue
        if isinstance(value, (list, tuple, set)):
            cleaned[key_text] = [str(item).strip() for item in value if str(item).strip()]
        elif isinstance(value, dict):
            cleaned[key_text] = value
        elif value is not None and str(value).strip():
            cleaned[key_text] = str(value).strip()
    return cleaned


def _normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).lower()


def _scope_key(scope: dict[str, Any]) -> str:
    return json.dumps(scope or {}, sort_keys=True, separators=(",", ":"))


def _definition_index(definitions: list[dict[str, Any]], definition_id: str) -> int | None:
    for index, item in enumerate(definitions):
        if str(item.get("id") or "") == definition_id:
            return index
    return None


def _next_available_id(definitions: list[dict[str, Any]], base_id: str) -> str:
    existing = {str(item.get("id") or "") for item in definitions}
    if base_id not in existing:
        return base_id
    counter = 2
    while f"{base_id}-{counter}" in existing:
        counter += 1
    return f"{base_id}-{counter}"


def _find_existing_for_term(
    definitions: list[dict[str, Any]],
    term: str,
    scope: dict[str, Any],
) -> dict[str, Any] | None:
    normalized_term = _normalize_text(term)
    normalized_scope = _scope_key(scope)
    for item in definitions:
        if _normalize_text(item.get("term")) != normalized_term:
            continue
        item_scope = _scope_key(_normalize_scope(item.get("scope")))
        if item_scope == normalized_scope:
            return item
    return None


def _upsert_definition(
    registry: dict[str, Any],
    *,
    term: str,
    definition: str,
    definition_id: str | None = None,
    aliases: Any = None,
    scope: Any = None,
    status: str = "accepted",
    notes: str = "",
    increment_identical: bool,
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Apply one definition to an in-memory registry.

    Fields outside the comparable content (``provenance``, ``history`` and
    anything passed in ``extra``) are carried over from the existing entry so a
    plain re-save never drops who provided a definition or its earlier versions.
    """
    term_text = re.sub(r"\s+", " ", str(term or "").strip())
    definition_text = re.sub(r"\s+", " ", str(definition or "").strip())
    if not term_text:
        raise ValueError("Operational definition term is required.")
    if not definition_text:
        raise ValueError("Operational definition text is required.")

    normalized_scope = _normalize_scope(scope)
    normalized_status = str(status or "accepted").strip().lower()
    if normalized_status not in ACCEPTED_STATUSES:
        normalized_status = "accepted"
    requested_id = _slugify(definition_id) if definition_id else ""

    definitions = registry.setdefault("definitions", [])

    existing_index = _definition_index(definitions, requested_id) if requested_id else None
    existing = definitions[existing_index] if existing_index is not None else None
    if existing is None and not requested_id:
        existing = _find_existing_for_term(definitions, term_text, normalized_scope)
        if existing is not None:
            existing_index = _definition_index(definitions, str(existing.get("id") or ""))

    now = _now_iso()
    if existing is not None:
        entry_id = str(existing.get("id") or requested_id or _slugify(term_text))
        created_at = str(existing.get("created_at") or now)
    else:
        base_id = requested_id or _slugify(term_text)
        entry_id = _next_available_id(definitions, base_id)
        created_at = now

    content = {
        "id": entry_id,
        "term": term_text,
        "aliases": _as_list(aliases),
        "scope": normalized_scope,
        "definition": definition_text,
        "status": normalized_status,
    }
    normalized_notes = str(notes or "").strip()
    if normalized_notes:
        content["notes"] = normalized_notes

    if existing is not None and not increment_identical:
        comparable_keys = {
            "id",
            "term",
            "aliases",
            "scope",
            "definition",
            "status",
            "notes",
        }
        if all(
            existing.get(key, "" if key == "notes" else None)
            == content.get(key, "" if key == "notes" else None)
            for key in comparable_keys
        ):
            return dict(existing), False

    version = int(existing.get("version") or 1) + 1 if existing is not None else 1
    preserved = {key: existing[key] for key in _PRESERVED_FIELDS if existing is not None and key in existing}
    entry = {
        **content,
        "version": version,
        "created_at": created_at,
        "updated_at": now,
        **preserved,
        **(extra or {}),
    }

    if existing_index is None:
        definitions.append(entry)
    else:
        definitions[existing_index] = entry
    definitions.sort(key=lambda item: _normalize_text(item.get("term")))
    return entry, True


def save_definition(
    *,
    term: str,
    definition: str,
    definition_id: str | None = None,
    aliases: Any = None,
    scope: Any = None,
    status: str = "accepted",
    notes: str = "",
    analysis_data: dict | None = None,
    library_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Create or update one operational definition entry."""
    with _REGISTRY_LOCK:
        registry = load_registry(analysis_data, library_dir)
        entry, _changed = _upsert_definition(
            registry,
            term=term,
            definition=definition,
            definition_id=definition_id,
            aliases=aliases,
            scope=scope,
            status=status,
            notes=notes,
            increment_identical=True,
        )
        save_registry(registry, analysis_data, library_dir)
    return entry


class DefinitionRegistryTransaction:
    """Rollback-capable batch update for multi-store review commits."""

    def __init__(
        self,
        *,
        analysis_data: dict | None = None,
        library_dir: str | Path | None = None,
    ):
        self.analysis_data = analysis_data
        self.library_dir = library_dir
        self._original: dict[str, Any] | None = None
        self._working: dict[str, Any] | None = None
        self._dirty = False
        self._written = False
        self._committed = False

    def __enter__(self) -> "DefinitionRegistryTransaction":
        _REGISTRY_LOCK.acquire()
        try:
            self._original = load_registry(self.analysis_data, self.library_dir)
            self._working = copy.deepcopy(self._original)
            return self
        except BaseException:
            _REGISTRY_LOCK.release()
            raise

    def save_definition(self, **values: Any) -> dict[str, Any]:
        if self._working is None:
            raise RuntimeError("Definition transaction is not active.")
        entry, changed = _upsert_definition(
            self._working,
            term=values.get("term", ""),
            definition=values.get("definition", ""),
            definition_id=values.get("definition_id"),
            aliases=values.get("aliases"),
            scope=values.get("scope"),
            status=values.get("status", "accepted"),
            notes=values.get("notes", ""),
            increment_identical=False,
        )
        self._dirty = self._dirty or changed
        return entry

    def write(self) -> None:
        if self._working is None:
            raise RuntimeError("Definition transaction is not active.")
        if self._dirty and not self._written:
            save_registry(
                self._working,
                self.analysis_data,
                self.library_dir,
            )
            self._written = True

    def commit(self) -> None:
        self.write()
        self._committed = True

    def __exit__(self, exc_type, _exc, _traceback) -> None:
        try:
            if self._written and not self._committed:
                if self._original is None:
                    raise RuntimeError("Definition transaction has no rollback snapshot.")
                save_registry(
                    self._original,
                    self.analysis_data,
                    self.library_dir,
                )
        finally:
            self._working = None
            _REGISTRY_LOCK.release()


def definition_registry_transaction(
    *,
    analysis_data: dict | None = None,
    library_dir: str | Path | None = None,
) -> DefinitionRegistryTransaction:
    """Create a rollback-capable operational-definition transaction."""
    return DefinitionRegistryTransaction(
        analysis_data=analysis_data,
        library_dir=library_dir,
    )


def list_definitions(
    *,
    analysis_data: dict | None = None,
    library_dir: str | Path | None = None,
    include_nonaccepted: bool = True,
) -> list[dict[str, Any]]:
    definitions = load_registry(analysis_data, library_dir).get("definitions") or []
    items = [dict(item) for item in definitions if isinstance(item, dict)]
    if not include_nonaccepted:
        items = [item for item in items if item.get("status") == "accepted"]
    return sorted(items, key=lambda item: _normalize_text(item.get("term")))


def get_definition(
    definition_id: str,
    *,
    analysis_data: dict | None = None,
    library_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    wanted = str(definition_id or "").strip()
    for item in list_definitions(analysis_data=analysis_data, library_dir=library_dir):
        if str(item.get("id") or "") == wanted:
            return item
    return None


def delete_definition(
    definition_id: str,
    *,
    analysis_data: dict | None = None,
    library_dir: str | Path | None = None,
) -> bool:
    wanted = str(definition_id or "").strip()
    if not wanted:
        return False
    with _REGISTRY_LOCK:
        registry = load_registry(analysis_data, library_dir)
        definitions = registry.setdefault("definitions", [])
        before = len(definitions)
        registry["definitions"] = [
            item for item in definitions if str(item.get("id") or "").strip() != wanted
        ]
        if len(registry["definitions"]) == before:
            return False
        save_registry(registry, analysis_data, library_dir)
    return True


def _score_definition(query: str, item: dict[str, Any]) -> int:
    normalized_query = _normalize_text(query)
    if not normalized_query:
        return 1
    term = _normalize_text(item.get("term"))
    aliases = [_normalize_text(alias) for alias in item.get("aliases") or []]
    definition = _normalize_text(item.get("definition"))
    haystack = " ".join([term, definition, *aliases])
    if normalized_query == term:
        return 100
    if normalized_query in aliases:
        return 95
    if normalized_query in term:
        return 85
    if any(normalized_query in alias for alias in aliases):
        return 80
    if normalized_query in definition:
        return 60
    query_tokens = set(normalized_query.split())
    hay_tokens = set(haystack.split())
    if not query_tokens:
        return 0
    overlap = len(query_tokens & hay_tokens)
    return int((overlap / len(query_tokens)) * 50)


def search_definitions(
    query: str,
    *,
    analysis_data: dict | None = None,
    library_dir: str | Path | None = None,
    limit: int = 8,
    include_nonaccepted: bool = False,
) -> list[dict[str, Any]]:
    scored: list[tuple[int, dict[str, Any]]] = []
    for item in list_definitions(
        analysis_data=analysis_data,
        library_dir=library_dir,
        include_nonaccepted=include_nonaccepted,
    ):
        score = _score_definition(query, item)
        if score > 0:
            if is_binding(item):
                score += 5
            candidate = dict(item)
            candidate["match_score"] = score
            scored.append((score, candidate))
    # A researcher's rule ranks above every agent rule for the same behavior.
    for index, (score, candidate) in enumerate(scored):
        if not is_binding(candidate):
            continue
        agent_rules = [other for _, other in scored if not is_binding(other)]
        rivals = find_similar_definitions(
            str(candidate.get("term") or ""), agent_rules, aliases=candidate.get("aliases")
        )
        rival_ids = {str(item.get("id") or "") for item in rivals}
        rival_scores = [s for s, other in scored if str(other.get("id") or "") in rival_ids]
        if rival_scores and score <= max(rival_scores):
            score = max(rival_scores) + 1
            candidate["match_score"] = score
            scored[index] = (score, candidate)
    scored.sort(key=lambda pair: (-pair[0], _normalize_text(pair[1].get("term"))))
    return [item for _, item in scored[: max(1, int(limit or 8))]]


def compact_definition(item: dict[str, Any]) -> dict[str, Any]:
    compact = {
        "id": item.get("id"),
        "term": item.get("term"),
        "aliases": item.get("aliases") or [],
        "definition": item.get("definition"),
        "scope": item.get("scope") or {},
        "status": item.get("status") or "accepted",
        "version": item.get("version") or 1,
        "provided_by": definition_provider(item),
    }
    if item.get("variant_of"):
        compact["variant_of"] = item.get("variant_of")
        compact["variant_of_version"] = item.get("variant_of_version")
    if item.get("superseded_by_version"):
        compact["superseded_by_version"] = item.get("superseded_by_version")
    if is_binding(item):
        compact["binding"] = True
        compact["binding_note"] = BINDING_NOTE
    return compact


BINDING_NOTE = (
    "Provided by the researcher: apply every stated step exactly (same keypoints, measures, "
    "thresholds, smoothing windows, units and bout rules). Where it is silent on uncertain or "
    "missing keypoints, follow the keypoint rules in the python_repl_tool description. If a "
    "measurement it needs is unreliable, improve the tracking (re-track, fine-tune, fix points "
    "shown to be wrong); never drop frames by confidence. The primary result applies the rule to "
    "all tracked frames; any other removal of frames, animals or time periods is a separate "
    "sensitivity result. Publish the complete code from tracked keypoints to the reported values "
    "with publish_method; it is checked against this rule. Do not replace it with your own rule."
)


_FUTURE_USE = re.compile(
    r"\b(future|later|subsequent|upcoming|following|next)\s+(?:[\w-]+\s+){0,3}"
    r"(stud(?:y|ies)|experiments?|sessions?|analys[ie]s|cohorts?|recordings?|projects?)\b"
    r"|\bfrom now on\b|\bgoing forward\b|\bin all (?:our )?(?:other )?(?:stud(?:y|ies)|experiments?)\b",
    re.IGNORECASE,
)
_THIS_EXPERIMENT_ONLY = re.compile(
    r"\b(?:this|the current) (?:study|experiment|analysis|session) only\b"
    r"|\bonly (?:for|in) (?:this|the current) (?:study|experiment|analysis|session)\b"
    r"|\bnot (?:for|in) (?:future|later|other) (?:stud(?:y|ies)|experiments?)\b",
    re.IGNORECASE,
)


def researcher_wants_future_use(*texts: Any) -> bool:
    """True when the researcher's words say a rule is for later studies too, and nothing limits it to this one."""
    joined = " \n".join(str(text or "") for text in texts)
    return bool(_FUTURE_USE.search(joined)) and not _THIS_EXPERIMENT_ONLY.search(joined)


def definition_provider(item: dict[str, Any] | None) -> str:
    provenance = (item or {}).get("provenance") or {}
    value = str(provenance.get("provided_by") or "agent").strip().lower()
    return "user" if value in USER_PROVIDERS else "agent"


def is_binding(item: dict[str, Any] | None) -> bool:
    provenance = (item or {}).get("provenance") or {}
    return definition_provider(item) == "user" and bool(provenance.get("binding", True))


def _core_term_tokens(*texts: Any) -> frozenset[str]:
    tokens: set[str] = set()
    for text in texts:
        for raw in re.findall(r"[a-z0-9]+", str(text or "").lower()):
            word = _TERM_SYNONYMS.get(raw, raw)
            if len(word) > 4 and word.endswith("ies"):
                word = word[:-3] + "y"
            elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
                word = word[:-1]
            word = _TERM_SYNONYMS.get(word, word)
            if word.isdigit() or word in _TERM_STOPWORDS:
                continue
            tokens.add(word)
    return frozenset(tokens)


def _terms_similar(left: frozenset[str], right: frozenset[str]) -> bool:
    if not left or not right:
        return False
    if left == right:
        return True
    small, large = (left, right) if len(left) <= len(right) else (right, left)
    if len(small) >= 2 and small <= large:
        return True
    return len(left & right) / len(left | right) >= 0.75


def find_similar_definitions(
    term: str,
    definitions: list[dict[str, Any]],
    *,
    aliases: Any = None,
    exclude_id: str = "",
) -> list[dict[str, Any]]:
    """Accepted definitions whose term names the same behavior or measure."""
    candidate_sets = [_core_term_tokens(term)] + [_core_term_tokens(alias) for alias in _as_list(aliases)]
    similar: list[dict[str, Any]] = []
    for item in definitions:
        if not isinstance(item, dict) or str(item.get("status") or "accepted") != "accepted":
            continue
        if exclude_id and str(item.get("id") or "") == exclude_id:
            continue
        item_sets = [_core_term_tokens(item.get("term"))] + [
            _core_term_tokens(alias) for alias in item.get("aliases") or []
        ]
        if any(_terms_similar(a, b) for a in candidate_sets for b in item_sets):
            similar.append(item)
    return similar


def binding_definitions_for(
    item: dict[str, Any] | None,
    definitions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Researcher (binding) definitions that name the same behavior as ``item``."""
    if not isinstance(item, dict):
        return []
    item_id = str(item.get("id") or "")
    binding = [
        other
        for other in definitions
        if isinstance(other, dict) and is_binding(other) and str(other.get("id") or "") != item_id
    ]
    similar = find_similar_definitions(str(item.get("term") or ""), binding, aliases=item.get("aliases"))
    term = _normalize_text(item.get("term"))

    def newest_first(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            rows,
            key=lambda other: str((other.get("provenance") or {}).get("recorded_at") or ""),
            reverse=True,
        )

    # Rules with exactly the same term first, then the newest researcher rule.
    exact = [other for other in similar if _normalize_text(other.get("term")) == term]
    rest = [other for other in similar if _normalize_text(other.get("term")) != term]
    return newest_first(exact) + newest_first(rest)


CHANGE_TYPES = ("new", "correction", "setup_variant", "override")
_CHANGE_TYPE_ALIASES = {
    "": "",
    "new": "new",
    "create": "new",
    "correction": "correction",
    "correct": "correction",
    "fix": "correction",
    "revision": "correction",
    "revise": "correction",
    "setup_variant": "setup_variant",
    "variant": "setup_variant",
    "setup": "setup_variant",
    "override": "override",
    "experiment_override": "override",
    "experiment_only": "override",
}


def normalize_change_type(value: Any) -> str:
    """Map a change type to new, correction, setup_variant, override, "" or invalid."""
    key = re.sub(r"[\s\-]+", "_", str(value or "").strip().lower())
    return _CHANGE_TYPE_ALIASES.get(key, "invalid")


def definition_at_version(item: dict[str, Any] | None, version: Any = None) -> dict[str, Any] | None:
    """The stored entry as it was at ``version`` (the current entry when omitted)."""
    if not isinstance(item, dict):
        return None
    current = int(item.get("version") or 1)
    if version in (None, ""):
        return dict(item)
    try:
        wanted = int(version)
    except (TypeError, ValueError):
        return None
    if wanted == current:
        return dict(item)
    for snapshot in item.get("history") or []:
        if isinstance(snapshot, dict) and int(snapshot.get("version") or 1) == wanted:
            older = dict(snapshot)
            older["superseded_by_version"] = current
            return older
    return None


def _variant_id(definitions: list[dict[str, Any]], base_id: str, scope: dict[str, Any]) -> str:
    label = str(scope.get("setup") or scope.get("variant") or "").strip()
    if not label:
        label = "-".join(
            str(scope[key]) for key in sorted(scope) if key != "notes" and isinstance(scope[key], str)
        )
    slug = _slugify(label)[:48] if label else "variant"
    return _next_available_id(definitions, _slugify(f"{base_id}-for-{slug}"))


def _experiment_of(analysis_data: dict | None) -> str:
    data = analysis_data if isinstance(analysis_data, dict) else {}
    return str(data.get("experiment_id") or data.get("experiment_root") or "").strip()


def accept_definition(
    *,
    term: str,
    definition: str,
    definition_id: str | None = None,
    aliases: Any = None,
    scope: Any = None,
    status: str = "accepted",
    notes: str = "",
    provided_by: str = "agent",
    change_reason: str = "",
    change_type: str = "",
    allow_similar: bool = False,
    unattended: bool | None = None,
    analysis_data: dict | None = None,
    library_dir: str | Path | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Store a definition while keeping one versioned entry per behavior.

    ``change_type`` says what a change to the library means:
    ``new`` a behavior the library does not cover yet; ``correction`` a new
    version of a stored entry for every experiment (experiments that used an
    earlier version keep it pinned); ``setup_variant`` a separate entry for one
    setup, linked to the original through ``variant_of``, which leaves the
    original unchanged. Experiment-only overrides are kept in the experiment
    (``core.lab_memory.store_override``), never in the library. Without a
    ``change_type`` a change with a ``change_reason`` is a correction.

    Returns ``(entry, outcome, info)``. Outcomes:
    ``created`` new entry; ``revised`` a correction (previous version kept in
    ``history``); ``variant`` a setup variant; ``unchanged`` identical to the
    stored entry (a reuse); ``deviation`` an agent rule next to a binding
    researcher definition (allowed only with ``change_reason``). Refusals:
    ``blocked_similar`` a similar accepted definition exists and no
    ``change_reason`` explains why a separate entry is needed;
    ``blocked_revision`` a change without ``change_reason``;
    ``blocked_binding`` an agent tried to rewrite a researcher definition;
    ``blocked_correction_unattended`` an unattended run tried to correct a
    shared definition made in another experiment (only a person may);
    ``blocked_variant`` a setup variant without the original's id, a scope that
    differs from it, or a ``change_reason``; ``blocked_change_type`` an unknown
    change type, or an override sent to the library.
    """
    kind = normalize_change_type(change_type)
    if kind in {"invalid", "override"}:
        return {}, "blocked_change_type", {"change_type": str(change_type or "")}
    provider = "user" if str(provided_by or "").strip().lower() in USER_PROVIDERS else "agent"
    reason = re.sub(r"\s+", " ", str(change_reason or "").strip())
    normalized_scope = _normalize_scope(scope)
    term_text = re.sub(r"\s+", " ", str(term or "").strip())
    if unattended is None:
        try:
            from core.learning_ledger import review_policy

            unattended = review_policy(analysis_data) == "autonomous"
        except Exception:
            unattended = False
    experiment = _experiment_of(analysis_data)
    with _REGISTRY_LOCK:
        registry = load_registry(analysis_data, library_dir)
        definitions = registry.setdefault("definitions", [])
        requested_id = _slugify(definition_id) if definition_id else ""
        target = None
        if requested_id:
            index = _definition_index(definitions, requested_id)
            target = definitions[index] if index is not None else None
        elif kind != "setup_variant":
            target = _find_existing_for_term(definitions, term_text, normalized_scope)

        now = _now_iso()
        provenance = (
            {"provided_by": "user", "binding": True, "recorded_at": now}
            if provider == "user"
            else {"provided_by": "agent"}
        )
        if experiment:
            provenance["experiment"] = experiment

        fallback_note = ""
        if kind == "setup_variant" and target is None:
            # A variant needs an original. When the library holds nothing similar, the agent is storing the
            # first rule of its kind (agents label it a variant of an earlier study's rule that was never
            # stored): keep it as a new definition and say so. When similar entries exist, refuse and list
            # them, so the original can be named.
            candidates = find_similar_definitions(term_text, definitions, aliases=aliases)
            if not candidates:
                kind = "new"
                fallback_note = (
                    "Nothing in the library to vary, so this was stored as a new definition "
                    "(change_type 'setup_variant' is only for a variant of a stored definition)."
                )
            else:
                return (
                    {},
                    "blocked_variant",
                    {
                        "definition_id": requested_id,
                        "problem": "definition_id must name the stored definition this is a variant of "
                        "(similar stored definitions are listed under 'existing'). If none of them is "
                        "the original, this is a separate behavior: store it with change_type='new' "
                        "and a change_reason saying how it differs from the listed definitions",
                        "similar": [compact_definition(item) for item in candidates],
                        "similar_ids": [str(item.get("id") or "") for item in candidates],
                    },
                )

        if kind == "setup_variant":
            base_id = str(target.get("id") or "")
            if not reason:
                return (
                    dict(target),
                    "blocked_variant",
                    {
                        "definition_id": base_id,
                        "problem": "change_reason must say why the original does not hold for this setup",
                    },
                )
            base_scope = _normalize_scope(target.get("scope"))
            if not normalized_scope or _scope_key(normalized_scope) == _scope_key(base_scope):
                return (
                    dict(target),
                    "blocked_variant",
                    {
                        "definition_id": base_id,
                        "problem": "scope must describe this setup and differ from the original's scope",
                    },
                )
            same_scope = next(
                (
                    item
                    for item in definitions
                    if item.get("variant_of") == base_id
                    and _scope_key(_normalize_scope(item.get("scope"))) == _scope_key(normalized_scope)
                ),
                None,
            )
            if same_scope is not None:
                same_id = str(same_scope.get("id") or "")
                if _normalize_text(same_scope.get("definition")) == _normalize_text(definition):
                    return dict(same_scope), "unchanged", {"definition_id": same_id}
                return (
                    dict(same_scope),
                    "blocked_variant",
                    {
                        "definition_id": same_id,
                        "problem": "a variant for this setup already exists; use it, or decline it and say why",
                    },
                )
            variant_id = _variant_id(definitions, base_id, normalized_scope)
            base_version = int(target.get("version") or 1)
            entry, _changed = _upsert_definition(
                registry,
                term=term_text or str(target.get("term") or ""),
                definition=definition,
                definition_id=variant_id,
                aliases=aliases if aliases is not None else target.get("aliases"),
                scope=normalized_scope,
                status=status,
                notes=notes,
                increment_identical=True,
                extra={
                    "provenance": provenance,
                    "variant_of": base_id,
                    "variant_of_version": base_version,
                    "change_reason": reason,
                },
            )
            variants = [str(item) for item in target.get("variants") or []]
            if entry.get("id") not in variants:
                target["variants"] = variants + [str(entry.get("id"))]
            save_registry(registry, analysis_data, library_dir)
            info = {"variant_of": base_id, "variant_of_version": base_version}
            if is_binding(target) and provider != "user":
                return dict(entry), "deviation", {**info, "binding_ids": [base_id]}
            if provider != "user":
                # A variant of the agent's own rule is still a deviation when the
                # researcher has given a rule for the same behavior.
                binding_rivals = [
                    item
                    for item in binding_definitions_for(entry, definitions)
                    if str(item.get("id") or "") not in {base_id, str(entry.get("id") or "")}
                ]
                if binding_rivals:
                    return (
                        dict(entry),
                        "deviation",
                        {
                            **info,
                            "binding_ids": [str(item.get("id") or "") for item in binding_rivals],
                        },
                    )
            return dict(entry), "variant", info

        if target is not None:
            target_id = str(target.get("id") or "")
            if is_binding(target) and provider != "user":
                return dict(target), "blocked_binding", {"binding_id": target_id}
            same_content = _normalize_text(target.get("definition")) == _normalize_text(
                definition
            ) and _normalize_text(target.get("term")) == _normalize_text(term_text)
            if not same_content:
                if not reason or kind == "new":
                    return dict(target), "blocked_revision", {"definition_id": target_id}
                created_here = (
                    bool(experiment)
                    and str((target.get("provenance") or {}).get("experiment") or "") == experiment
                )
                if unattended and provider != "user" and not created_here:
                    return dict(target), "blocked_correction_unattended", {"definition_id": target_id}
            snapshot = {key: value for key, value in target.items() if key != "history"}
            extra: dict[str, Any] = {}
            if provider == "user" or "provenance" not in target:
                extra["provenance"] = provenance
            entry, changed = _upsert_definition(
                registry,
                term=term_text,
                definition=definition,
                definition_id=target_id,
                aliases=aliases if aliases is not None else target.get("aliases"),
                scope=scope if scope not in (None, "") else target.get("scope"),
                status=status,
                notes=notes,
                increment_identical=False,
                extra=extra,
            )
            if not changed:
                return entry, "unchanged", {"definition_id": target_id}
            entry["history"] = list(target.get("history") or []) + [snapshot]
            entry["change_reason"] = reason
            save_registry(registry, analysis_data, library_dir)
            return (
                dict(entry),
                "revised",
                {
                    "definition_id": target_id,
                    "from_version": snapshot.get("version") or 1,
                    "to_version": entry.get("version"),
                },
            )

        similar = find_similar_definitions(term_text, definitions, aliases=aliases, exclude_id=requested_id)
        binding_similar = [item for item in similar if is_binding(item)]
        info: dict[str, Any] = {"similar_ids": [str(item.get("id") or "") for item in similar]}
        if similar and provider != "user" and not reason and not allow_similar:
            info["similar"] = [compact_definition(item) for item in similar]
            return {}, "blocked_similar", info
        extra = {"provenance": provenance}
        if similar:
            extra["similar_to"] = info["similar_ids"]
            distinct = reason or (
                "made while library reuse was off for this experiment" if allow_similar else ""
            )
            if distinct:
                extra["distinct_reason"] = distinct
        entry, _changed = _upsert_definition(
            registry,
            term=term_text,
            definition=definition,
            definition_id=requested_id or None,
            aliases=aliases,
            scope=normalized_scope,
            status=status,
            notes=notes,
            increment_identical=True,
            extra=extra,
        )
        save_registry(registry, analysis_data, library_dir)
    if fallback_note:
        info["note"] = fallback_note
        info["requested_change_type"] = "setup_variant"
    if binding_similar and provider != "user" and not allow_similar:
        info["binding_ids"] = [str(item.get("id") or "") for item in binding_similar]
        return dict(entry), "deviation", info
    return dict(entry), "created", info


def format_definition_preview(item: dict[str, Any] | None) -> str:
    if not item:
        return ""
    lines = [
        f"ID: {item.get('id', '')}",
        f"Term: {item.get('term', '')}",
        f"Status: {item.get('status', 'accepted')}",
        f"Version: {item.get('version', 1)}",
    ]
    aliases = item.get("aliases") or []
    if aliases:
        lines.append("Aliases: " + ", ".join(str(alias) for alias in aliases))
    scope = item.get("scope") or {}
    if scope:
        lines.append("Scope: " + json.dumps(scope, sort_keys=True))
    lines.extend(["", str(item.get("definition") or "")])
    notes = str(item.get("notes") or "").strip()
    if notes:
        lines.extend(["", "Notes:", notes])
    return "\n".join(lines).strip()
