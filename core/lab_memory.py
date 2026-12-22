"""Per-experiment use of the shared lab libraries.

Pose models, operational definitions, playbooks (protocols), analysis methods
and lessons are shared by every experiment. This module decides, per
experiment, whether the agent may draw on them (the reuse mode), records which
version of each library item the experiment used (pins), and records items
that were considered and declined. Nothing is applied silently: in ``suggest``
mode library items are offered with a fit check; in ``off`` mode the
definition, playbook and method libraries are hidden for the experiment while
new items can still be saved for later experiments.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.runtime_settings import settings_bool

logger = logging.getLogger(__name__)

STATE_KEY = "lab_memory"
REUSE_MODES = ("suggest", "off")
DEFAULT_REUSE_MODE = "suggest"
ITEM_KINDS = ("definition", "playbook", "method")
PLAYBOOK_MIN_OVERLAP = 3
MAX_PLAYBOOK_PROMPT_CHARS = 6000
MAX_INDEXED_DEFINITIONS = 12

_PIXEL_RE = re.compile(r"\b(px|pixels?)\b|\d\s*px\b", re.IGNORECASE)
_MATCH_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "also",
        "analyse",
        "analysis",
        "analyze",
        "and",
        "animal",
        "animals",
        "any",
        "are",
        "based",
        "before",
        "behaviour",
        "behavior",
        "between",
        "but",
        "can",
        "data",
        "does",
        "each",
        "end",
        "every",
        "file",
        "for",
        "from",
        "group",
        "groups",
        "has",
        "have",
        "into",
        "its",
        "mice",
        "mouse",
        "must",
        "nobody",
        "not",
        "one",
        "only",
        "other",
        "per",
        "result",
        "results",
        "run",
        "session",
        "sessions",
        "should",
        "study",
        "studies",
        "such",
        "table",
        "than",
        "that",
        "the",
        "their",
        "then",
        "these",
        "this",
        "time",
        "use",
        "used",
        "using",
        "video",
        "videos",
        "when",
        "where",
        "which",
        "while",
        "with",
        "within",
        "without",
        "your",
        "auto",
        "drafted",
        "candidate",
        "protocol",
        "possible",
        "overlap",
        "workflow",
    }
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def setting(analysis_data: dict | None, key: str, default: Any = None) -> Any:
    """Read a runtime setting from the live analysis payload."""
    data = analysis_data if isinstance(analysis_data, dict) else {}
    settings = data.get("_settings")
    if settings is not None and hasattr(settings, "get"):
        try:
            value = settings.get(key, None)
        except Exception:
            value = None
        if value not in (None, ""):
            return value
    skills_settings = data.get("skills_settings")
    if isinstance(skills_settings, dict) and skills_settings.get(key) not in (None, ""):
        return skills_settings.get(key)
    value = data.get(key.replace("/", "_"))
    return default if value in (None, "") else value


def experiment_key(analysis_data: dict | None) -> str:
    data = analysis_data if isinstance(analysis_data, dict) else {}
    return str(data.get("experiment_id") or data.get("experiment_root") or "").strip()


# State


def read_lab_state(analysis_data: dict | None) -> dict:
    """Read-only view of this experiment's lab-memory state."""
    data = analysis_data if isinstance(analysis_data, dict) else {}
    state = data.get(STATE_KEY)
    return state if isinstance(state, dict) else {}


def lab_state(analysis_data: dict | None) -> dict:
    """Writable lab-memory state of the experiment (created on first use)."""
    if not isinstance(analysis_data, dict):
        return {}
    state = analysis_data.get(STATE_KEY)
    if not isinstance(state, dict):
        state = {}
        analysis_data[STATE_KEY] = state
    pins = state.get("pins")
    if not isinstance(pins, dict):
        pins = {}
        state["pins"] = pins
    for kind in ITEM_KINDS:
        if not isinstance(pins.get(kind), dict):
            pins[kind] = {}
    if not isinstance(state.get("declined"), list):
        state["declined"] = []
    if not isinstance(state.get("overrides"), dict):
        state["overrides"] = {}
    return state


def default_reuse_mode(analysis_data: dict | None) -> str:
    value = str(setting(analysis_data, "learning/reuse_default", DEFAULT_REUSE_MODE) or "").strip().lower()
    return value if value in REUSE_MODES else DEFAULT_REUSE_MODE


def reuse_mode(analysis_data: dict | None) -> str:
    """``suggest`` (default) or ``off`` for the active experiment."""
    mode = str(read_lab_state(analysis_data).get("mode") or "").strip().lower()
    return mode if mode in REUSE_MODES else default_reuse_mode(analysis_data)


def reuse_enabled(analysis_data: dict | None) -> bool:
    return reuse_mode(analysis_data) == "suggest"


def _record(analysis_data: dict | None, event: str, **fields: Any) -> None:
    try:
        from core.learning_ledger import record_learning_event

        record_learning_event(analysis_data, event, **fields)
    except Exception as exc:  # pragma: no cover - ledger is best effort
        logger.debug("lab-memory ledger write failed: %s", exc)


def set_reuse_mode(
    analysis_data: dict,
    mode: str,
    *,
    reason: str = "",
    set_by: str = "user",
) -> dict:
    normalized = str(mode or "").strip().lower()
    if normalized not in REUSE_MODES:
        raise ValueError("mode must be 'suggest' or 'off'")
    previous = reuse_mode(analysis_data)
    state = lab_state(analysis_data)
    state.update(
        {
            "mode": normalized,
            "mode_reason": " ".join(str(reason or "").split()),
            "mode_set_by": str(set_by or "user"),
            "mode_set_at": _now_iso(),
        }
    )
    if normalized == "off":
        _deactivate_suggested_playbooks(analysis_data)
    _record(
        analysis_data,
        "library_reuse_mode",
        mode=normalized,
        previous=previous,
        reason=state["mode_reason"],
        set_by=state["mode_set_by"],
    )
    return {"mode": normalized, "previous": previous, "reason": state["mode_reason"]}


# Pins


def pin_item(analysis_data: dict, kind: str, item_id: str, version: Any = 1, **info: Any) -> dict:
    """Record that this experiment uses ``item_id`` at ``version``."""
    if kind not in ITEM_KINDS:
        raise ValueError(f"unknown library item kind: {kind}")
    item_id = str(item_id or "").strip()
    if not item_id:
        raise ValueError("item id is required")
    try:
        version_number = int(version or 1)
    except (TypeError, ValueError):
        version_number = 1
    state = lab_state(analysis_data)
    entry = {
        "id": item_id,
        "version": version_number,
        "pinned_at": _now_iso(),
        **{key: value for key, value in info.items() if value not in (None, "", [], {})},
    }
    state["pins"][kind][item_id] = entry
    if kind == "definition":
        legacy = analysis_data.setdefault("operational_definitions_in_use", [])
        if isinstance(legacy, list) and item_id not in legacy:
            legacy.append(item_id)
    return entry


def unpin_item(analysis_data: dict, kind: str, item_id: str) -> None:
    state = lab_state(analysis_data)
    state["pins"].get(kind, {}).pop(str(item_id or ""), None)
    if kind == "definition":
        legacy = analysis_data.get("operational_definitions_in_use")
        if isinstance(legacy, list) and item_id in legacy:
            legacy.remove(item_id)


def pinned_items(analysis_data: dict | None, kind: str) -> dict[str, dict]:
    pins = read_lab_state(analysis_data).get("pins")
    items = pins.get(kind) if isinstance(pins, dict) else None
    return dict(items) if isinstance(items, dict) else {}


def pinned_version(analysis_data: dict | None, kind: str, item_id: str) -> int | None:
    entry = pinned_items(analysis_data, kind).get(str(item_id or ""))
    if not isinstance(entry, dict):
        return None
    try:
        return int(entry.get("version") or 1)
    except (TypeError, ValueError):
        return None


# Declines


def decline_item(
    analysis_data: dict,
    kind: str,
    item_id: str,
    reason: str,
    *,
    version: Any = None,
    decided_by: str = "agent",
    fit_warnings: list[str] | None = None,
) -> dict:
    """Record that a library item does not fit this experiment."""
    if kind not in ITEM_KINDS:
        raise ValueError("kind must be 'definition', 'playbook' or 'method'")
    item_id = str(item_id or "").strip()
    reason_text = " ".join(str(reason or "").split())
    if not item_id:
        raise ValueError("item_id is required")
    if not reason_text:
        raise ValueError("a reason is required: say why this item does not fit the study")
    state = lab_state(analysis_data)
    record = {
        "kind": kind,
        "id": item_id,
        "reason": reason_text,
        "decided_by": decided_by,
        "at": _now_iso(),
    }
    if version not in (None, ""):
        record["version"] = version
    state["declined"] = [
        item
        for item in state["declined"]
        if not (isinstance(item, dict) and item.get("kind") == kind and item.get("id") == item_id)
    ] + [record]
    unpin_item(analysis_data, kind, item_id)
    if kind == "playbook":
        _deactivate_suggested_playbooks(analysis_data, only_id=item_id)
    _record(
        analysis_data,
        "library_item_declined",
        kind=kind,
        item_id=item_id,
        version=version,
        reason=reason_text,
        decided_by=decided_by,
        fit_warnings=list(fit_warnings or []),
    )
    return record


def clear_decline(analysis_data: dict, kind: str, item_id: str) -> None:
    state = lab_state(analysis_data)
    state["declined"] = [
        item
        for item in state["declined"]
        if not (isinstance(item, dict) and item.get("kind") == kind and item.get("id") == item_id)
    ]


def declined_ids(analysis_data: dict | None, kind: str) -> set[str]:
    return {
        str(item.get("id") or "")
        for item in read_lab_state(analysis_data).get("declined") or []
        if isinstance(item, dict) and item.get("kind") == kind
    }


# Setup fingerprint and fit check


def _active_video_path(analysis_data: dict | None) -> str | None:
    data = analysis_data if isinstance(analysis_data, dict) else {}
    for key in ("active_video_path", "video_path"):
        value = data.get(key)
        if value and Path(str(value)).expanduser().is_file():
            return str(Path(str(value)).expanduser())
    videos = (
        (data.get("video_metadata") or {}).get("videos")
        if isinstance(data.get("video_metadata"), dict)
        else None
    )
    if isinstance(videos, dict):
        for entry in videos.values():
            path = entry.get("path") if isinstance(entry, dict) else None
            if path and Path(str(path)).expanduser().is_file():
                return str(Path(str(path)).expanduser())
    return None


def _probe_video(path: str) -> dict:
    try:
        import cv2

        capture = cv2.VideoCapture(path)
        try:
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        finally:
            capture.release()
    except Exception:
        return {}
    probe: dict[str, Any] = {}
    if width > 0 and height > 0:
        probe["frame_size"] = f"{width}x{height}"
    if fps > 0:
        probe["fps"] = round(fps, 2)
    return probe


def _paradigm(analysis_data: dict | None) -> dict:
    try:
        from core import state_store

        context = state_store.read_memory(analysis_data)
    except Exception:
        context = {}
    paradigm = context.get("paradigm") if isinstance(context, dict) else None
    if not isinstance(paradigm, dict):
        return {}
    return {
        key: value
        for key, value in {
            "paradigm": paradigm.get("label") or paradigm.get("paradigm_label"),
            "paradigm_family": paradigm.get("family") or paradigm.get("paradigm_family"),
        }.items()
        if value
    }


def setup_fingerprint(analysis_data: dict | None) -> dict:
    """Paradigm and camera properties of this experiment's videos."""
    video = _active_video_path(analysis_data)
    cache = read_lab_state(analysis_data).get("setup")
    if isinstance(cache, dict) and cache.get("_source") == video:
        probe = {key: value for key, value in cache.items() if key != "_source"}
    else:
        probe = _probe_video(video) if video else {}
        if video and isinstance(analysis_data, dict):
            lab_state(analysis_data)["setup"] = {**probe, "_source": video}
    return {**_paradigm(analysis_data), **probe}


def uses_pixel_units(text: Any) -> bool:
    return bool(_PIXEL_RE.search(str(text or "")))


def complete_scope(scope: dict | None, fingerprint: dict, *, text: str = "", force: bool = False) -> dict:
    """Add the camera frame size (and paradigm) to a scope that needs them.

    A rule stated in pixels only holds at the camera scale it was made for, so
    its scope records that scale; ``force`` adds it for setup variants too.
    """
    completed = dict(scope or {})
    if force or uses_pixel_units(text):
        if fingerprint.get("frame_size") and "frame_size" not in completed:
            completed["frame_size"] = fingerprint["frame_size"]
    if force and fingerprint.get("paradigm") and not (completed.get("paradigm") or completed.get("assay")):
        completed["paradigm"] = fingerprint["paradigm"]
    return completed


def _tokens(*texts: Any) -> set[str]:
    words: set[str] = set()
    for text in texts:
        if isinstance(text, (list, tuple, set)):
            words |= _tokens(*text)
            continue
        for raw in re.findall(r"[a-z0-9]+", str(text or "").lower()):
            word = raw[:-1] if len(raw) > 4 and raw.endswith("s") and not raw.endswith("ss") else raw
            if len(word) >= 3 and not word.isdigit() and word not in _MATCH_STOPWORDS:
                words.add(word)
    return words


def fit_warnings(item: dict | None, fingerprint: dict | None, *, text: str = "") -> list[str]:
    """Reasons a stored item may not fit this study (empty when none are known)."""
    item = item if isinstance(item, dict) else {}
    fingerprint = fingerprint if isinstance(fingerprint, dict) else {}
    scope = item.get("scope") if isinstance(item.get("scope"), dict) else {}
    warnings: list[str] = []
    scope_size = str(scope.get("frame_size") or "").strip()
    here_size = str(fingerprint.get("frame_size") or "").strip()
    if scope_size and here_size and scope_size != here_size:
        warnings.append(f"stored for frame size {scope_size}; this study's video is {here_size}")
    body = text or item.get("definition") or ""
    if uses_pixel_units(body) and (not scope_size or scope_size != here_size):
        where = "without a recorded camera scale" if not scope_size else f"made at {scope_size}"
        warnings.append(
            f"uses pixel thresholds {where}; check them on this video or store a setup variant "
            "in arena or body-length units"
        )
    scope_paradigm = scope.get("paradigm") or scope.get("assay")
    here_paradigm = fingerprint.get("paradigm")
    if scope_paradigm and here_paradigm and not (_tokens(scope_paradigm) & _tokens(here_paradigm)):
        warnings.append(f"scoped to '{scope_paradigm}'; this study is '{here_paradigm}'")
    return warnings


# Experiment-only overrides


def store_override(
    analysis_data: dict,
    *,
    term: str,
    definition: str,
    scope: dict | None = None,
    replaces: str = "",
    reason: str = "",
) -> dict:
    """Store the researcher's own definition for this experiment only."""
    term_text = " ".join(str(term or "").split())
    definition_text = " ".join(str(definition or "").split())
    if not term_text or not definition_text:
        raise ValueError("term and definition are required for an override")
    key = re.sub(r"[^a-z0-9]+", "-", term_text.lower()).strip("-") or "definition"
    state = lab_state(analysis_data)
    overrides = state["overrides"].setdefault("definition", {})
    previous = overrides.get(key) if isinstance(overrides.get(key), dict) else None
    entry = {
        "id": f"override--{key}",
        "term": term_text,
        "definition": definition_text,
        "scope": dict(scope or {}),
        "version": int(previous.get("version") or 1) + 1 if previous else 1,
        "status": "accepted",
        "provided_by": "user",
        "binding": True,
        "experiment_only": True,
        "replaces": str(replaces or "").strip(),
        "change_reason": " ".join(str(reason or "").split()),
        "recorded_at": _now_iso(),
    }
    overrides[key] = entry
    if entry["replaces"]:
        unpin_item(analysis_data, "definition", entry["replaces"])
    pin_item(analysis_data, "definition", entry["id"], entry["version"], term=term_text, override=True)
    _record(
        analysis_data,
        "definition_override",
        definition_id=entry["id"],
        term=term_text,
        replaces=entry["replaces"],
        version=entry["version"],
        change_reason=entry["change_reason"],
    )
    return entry


def overrides(analysis_data: dict | None) -> list[dict]:
    stored = read_lab_state(analysis_data).get("overrides")
    items = stored.get("definition") if isinstance(stored, dict) else None
    return [dict(item) for item in (items or {}).values() if isinstance(item, dict)]


def get_override(analysis_data: dict | None, definition_id: str) -> dict | None:
    wanted = str(definition_id or "").strip()
    for item in overrides(analysis_data):
        if item.get("id") == wanted:
            return item
    return None


# Playbooks


def _study_text(analysis_data: dict | None, query_text: str = "") -> str:
    """The study request that playbook and method matching is based on.

    The first substantial user request of the experiment is kept, so later
    short messages ("continue") do not change what the study is about.
    """
    stored = str(read_lab_state(analysis_data).get("study_request") or "")
    text = " ".join(str(query_text or "").split())
    if not stored and len(text) >= 40 and isinstance(analysis_data, dict):
        lab_state(analysis_data)["study_request"] = text[:1500]
        stored = text[:1500]
    return stored or text


def _deactivate_suggested_playbooks(analysis_data: dict, only_id: str | None = None) -> None:
    active = analysis_data.get("active_skills")
    if not isinstance(active, list):
        return
    analysis_data["active_skills"] = [
        item
        for item in active
        if not (
            isinstance(item, dict)
            and (item.get("id") == only_id if only_id else item.get("loaded_by") == "lab_memory")
        )
    ]


def _load_pinned_playbook(analysis_data: dict, entry: dict) -> dict | None:
    from core.skill_library import load_skill, protocol_version_path

    path = str(entry.get("file_path") or "")
    if not path:
        return None
    try:
        current = load_skill(path)
    except Exception:
        return None
    version = int(entry.get("version") or 1)
    if int(current.get("version") or 1) == version:
        return current
    archived = protocol_version_path(path, version)
    if archived and Path(archived).exists():
        try:
            loaded = load_skill(archived)
            loaded["id"] = current.get("id")
            loaded["newer_version"] = current.get("version")
            return loaded
        except Exception:
            return None
    return current


def suggested_playbook(
    analysis_data: dict | None,
    query_text: str = "",
    *,
    record: bool = True,
) -> dict | None:
    """Best-matching enabled playbook for this study, pinned on first suggestion."""
    if not isinstance(analysis_data, dict) or not reuse_enabled(analysis_data):
        return None
    if not settings_bool(setting(analysis_data, "learning/playbook_autosuggest", True), True):
        return None
    declined = declined_ids(analysis_data, "playbook")
    for item_id, entry in pinned_items(analysis_data, "playbook").items():
        if item_id in declined or not entry.get("suggested"):
            continue
        loaded = _load_pinned_playbook(analysis_data, entry)
        if loaded:
            return {**loaded, "version": entry.get("version"), "match_terms": entry.get("match_terms") or []}
    try:
        from core.skill_library import is_skill_draft, list_skills, resolve_protocols_dir

        protocols_dir = setting(analysis_data, "paths/protocols", None)
        candidates = [
            skill
            for skill in list_skills(str(resolve_protocols_dir(protocols_dir)), seed_defaults=False)
            if skill.get("enabled", True) and not is_skill_draft(skill) and skill.get("id") not in declined
        ]
    except Exception as exc:
        logger.debug("playbook listing failed: %s", exc)
        return None
    if not candidates:
        return None
    fingerprint = _paradigm(analysis_data)
    study_tokens = _tokens(
        _study_text(analysis_data, query_text),
        fingerprint.get("paradigm"),
        fingerprint.get("paradigm_family"),
    )
    if not study_tokens:
        return None
    # A variant (a sub-design such as dose-response) must match the study
    # better than the general playbook to be offered instead of it.
    best: tuple[int, int, float, dict, list[str]] | None = None
    for skill in candidates:
        skill_tokens = _tokens(
            skill.get("title"),
            skill.get("when_to_use"),
            skill.get("tags"),
            skill.get("paradigm"),
            skill.get("description"),
        )
        overlap = sorted(study_tokens & skill_tokens)
        rank = (
            len(overlap),
            0 if skill.get("variant_of") else 1,
            float(skill.get("modified_at") or 0),
            skill,
            overlap,
        )
        if best is None or rank[:3] > best[:3]:
            best = rank
    if best is None or best[0] < PLAYBOOK_MIN_OVERLAP:
        return None
    skill, overlap = best[3], best[4]
    if record:
        pin_item(
            analysis_data,
            "playbook",
            str(skill.get("id") or ""),
            skill.get("version") or 1,
            title=skill.get("title"),
            file_path=skill.get("file_path"),
            suggested=True,
            match_terms=overlap[:12],
        )
        _record(
            analysis_data,
            "playbook_suggested",
            playbook_id=str(skill.get("id") or ""),
            version=skill.get("version") or 1,
            title=skill.get("title"),
            variant_of=skill.get("variant_of") or "",
            match_terms=overlap[:12],
        )
    return {**skill, "match_terms": overlap[:12]}


def playbook_message_text(playbook: dict) -> str:
    playbook_id = str(playbook.get("id") or "")
    version = playbook.get("version") or 1
    content = str(playbook.get("content") or "").strip()
    if len(content) > MAX_PLAYBOOK_PROMPT_CHARS:
        content = content[:MAX_PLAYBOOK_PROMPT_CHARS].rstrip() + "\n... [playbook truncated] ..."
    lines = [
        "## Suggested Playbook (lab memory)",
        f"`{playbook_id}` v{version}: {playbook.get('title') or playbook_id}.",
        "It was written from earlier studies and is offered because it matches this study"
        + (f" ({', '.join(playbook.get('match_terms') or [])})." if playbook.get("match_terms") else "."),
        "It is guidance, not an instruction. Check each step against this study's design, skip "
        "steps that do not apply and say so in the report. If it does not fit this study at all, call "
        f"`lab_memory(action='decline', kind='playbook', item_id='{playbook_id}', reason=...)`.",
    ]
    if playbook.get("newer_version"):
        lines.append(
            f"This experiment is pinned to v{version}; the library now has v{playbook['newer_version']}."
        )
    if playbook.get("when_to_use"):
        lines.append(f"Use when: {playbook['when_to_use']}")
    lines.extend(["", content])
    return "\n".join(lines).strip()


# Context


def _definition_index_line(analysis_data: dict, study_text: str = "") -> str:
    """Stored definitions grouped by term, the terms closest to this study first."""
    try:
        from core.operational_definitions import list_definitions

        items = list_definitions(analysis_data=analysis_data, include_nonaccepted=False)
    except Exception:
        return ""
    declined = declined_ids(analysis_data, "definition")
    items = [item for item in items if str(item.get("id") or "") not in declined]
    if not items:
        return "- Definition library: empty."
    groups: dict[str, list[dict]] = {}
    for item in items:
        key = " ".join(sorted(_tokens(item.get("term")))) or str(item.get("term") or "").lower()
        groups.setdefault(key, []).append(item)
    study_tokens = _tokens(study_text)

    def rank(group: list[dict]) -> tuple[int, str]:
        overlap = max(len(study_tokens & _tokens(item.get("term"), item.get("aliases"))) for item in group)
        return (-overlap, str(group[0].get("term") or "").lower())

    ordered = sorted(groups.values(), key=rank)
    shown = []
    for group in ordered[:MAX_INDEXED_DEFINITIONS]:
        first = sorted(group, key=lambda item: str(item.get("created_at") or ""))[0]
        researcher = any(
            str((item.get("provenance") or {}).get("provided_by") or "") in {"user", "lab", "researcher"}
            for item in group
        )
        text = f"{first.get('term')} (`{first.get('id')}` v{first.get('version') or 1}"
        if researcher:
            text += ", researcher's"
        if len(group) > 1:
            text += f", +{len(group) - 1} alternative{'s' if len(group) > 2 else ''} or variant{'s' if len(group) > 2 else ''}"
        shown.append(text + ")")
    more = len(ordered) - len(shown)
    return (
        f"- Definition library ({len(items)} entries, {len(ordered)} terms): "
        + "; ".join(shown)
        + (f"; and {more} more terms (search the library)" if more > 0 else "")
        + ". Search before defining; results carry fit warnings for this study."
    )


RESEARCHER_RULE_CONTEXT_CHARS = 1500


def _rule_check_status(analysis_data: dict, definition_id: str) -> str:
    try:
        from core.rule_check import latest_checks

        rec = latest_checks(analysis_data).get(definition_id)
    except Exception:
        return ""
    if rec is None:
        return " Rule check: no published code yet."
    if rec.get("verdict") == "fail":
        return (
            " Rule check: latest published code FAILS ("
            + "; ".join((rec.get("problems") or [])[:2])[:300]
            + ")."
        )
    return f" Rule check: {str(rec.get('verdict') or '').upper()} (method `{rec.get('method_id')}` v{rec.get('method_version')})."


def _researcher_rule_lines(analysis_data: dict) -> list[str]:
    """Full text of every researcher (binding) definition in use, each turn, so it is never lost."""
    try:
        from core.rule_check import researcher_definitions_in_use

        items = researcher_definitions_in_use(analysis_data)
    except Exception as exc:  # pragma: no cover - context is best effort
        logger.debug("researcher rule context failed: %s", exc)
        return []
    lines: list[str] = []
    for item in items[:4]:
        text = " ".join(str(item.get("definition") or "").split())
        if not text:
            continue
        scope = "this experiment only" if item.get("experiment_only") else "binding"
        lines.append(
            f"- Researcher's rule ({scope}) `{item.get('id')}` v{item.get('version') or 1}, "
            f"{item.get('term')}: {text[:RESEARCHER_RULE_CONTEXT_CHARS]}"
            + _rule_check_status(analysis_data, str(item.get("id") or ""))
        )
    return lines


def _unpinned_researcher_rule_lines(analysis_data: dict, study_text: str) -> list[str]:
    """Researcher rules in the library for behaviours this study names, shown in full until pinned."""
    try:
        from core.operational_definitions import is_binding, list_definitions

        items = list_definitions(analysis_data=analysis_data, include_nonaccepted=False)
    except Exception:
        return []
    pinned = set(pinned_items(analysis_data, "definition"))
    declined = declined_ids(analysis_data, "definition")
    study_tokens = _tokens(study_text)
    lines: list[str] = []
    for item in items:
        item_id = str(item.get("id") or "")
        if not is_binding(item) or item_id in pinned or item_id in declined:
            continue
        term_tokens = _tokens(item.get("term"), item.get("aliases"))
        if not term_tokens or not (term_tokens & study_tokens):
            continue
        text = " ".join(str(item.get("definition") or "").split())
        lines.append(
            f"- Researcher's rule in the library for {item.get('term')} (`{item_id}` v{item.get('version') or 1}): "
            f"{text[:RESEARCHER_RULE_CONTEXT_CHARS]} It is binding wherever it fits: pin it with "
            f"operational_definition_library(action='use', definition_id='{item_id}') before scoring this "
            "behaviour, or decline it with the reason if this study's setup does not fit."
        )
        if len(lines) >= 3:
            break
    return lines


def _pin_lines(analysis_data: dict) -> list[str]:
    lines: list[str] = []
    definitions = pinned_items(analysis_data, "definition")
    if definitions:
        rendered = ", ".join(
            f"`{item_id}` v{entry.get('version') or 1}"
            + (" (override, this experiment only)" if entry.get("override") else "")
            for item_id, entry in list(definitions.items())[:12]
        )
        lines.append(f"- Definitions in use here (pinned versions, cite them in the report): {rendered}")
    lines.extend(_researcher_rule_lines(analysis_data))
    methods = pinned_items(analysis_data, "method")
    if methods:
        rendered = ", ".join(
            f"`{item_id}` v{entry.get('version') or 1}"
            + (f" ({entry.get('validated')})" if entry.get("validated") else "")
            for item_id, entry in list(methods.items())[:6]
        )
        lines.append(f"- Methods in use here: {rendered}")
    declined = [
        item for item in read_lab_state(analysis_data).get("declined") or [] if isinstance(item, dict)
    ]
    if declined:
        rendered = "; ".join(
            f"{item.get('kind')} `{item.get('id')}`: {str(item.get('reason') or '')[:90]}"
            for item in declined[-6:]
        )
        lines.append(f"- Declined here (do not apply): {rendered}")
    return lines


def context_lines(analysis_data: dict | None, *, query_text: str = "") -> list[str]:
    """Compact lab-memory lines for the agent context."""
    if not isinstance(analysis_data, dict):
        return []
    mode = reuse_mode(analysis_data)
    state = read_lab_state(analysis_data)
    lines: list[str] = []
    if mode == "off":
        reason = str(state.get("mode_reason") or "").strip()
        lines.append(
            "- Reuse mode: `off`"
            + (f" ({reason[:120]})" if reason else "")
            + ". The definition, playbook and method libraries are hidden for this experiment: define what "
            "this study needs here. New definitions and methods can still be saved for later experiments. "
            "Saved pose models keep their own preview-and-choose step."
        )
    else:
        lines.append(
            "- Reuse mode: `suggest`. Library items are offers, not instructions: check that an item fits "
            "this study before using it (versions you use are pinned), and decline what does not fit with "
            "the reason (`lab_memory(action='decline', ...)`). If the user asks not to reuse earlier "
            "definitions, playbooks or methods, call `lab_memory(action='set_mode', mode='off', reason=...)`."
        )
    lines.extend(_pin_lines(analysis_data))
    # Overrides (researcher rules for this experiment only) are shown in full by
    # _researcher_rule_lines above.
    study_text = _study_text(analysis_data, query_text)
    if mode == "suggest":
        index_line = _definition_index_line(analysis_data, study_text)
        if index_line:
            lines.append(index_line)
        lines.extend(_unpinned_researcher_rule_lines(analysis_data, study_text))
        playbook = suggested_playbook(analysis_data, study_text)
        if playbook:
            lines.append(
                f"- Playbook: `{playbook.get('id')}` v{playbook.get('version') or 1} is suggested below "
                "(Suggested Playbook)."
            )
        try:
            from core.method_library import method_context_lines

            lines.extend(method_context_lines(analysis_data, study_text))
        except Exception as exc:
            logger.debug("method context failed: %s", exc)
    try:
        from core.lessons import lesson_context_lines

        lines.extend(lesson_context_lines(analysis_data))
    except Exception as exc:
        logger.debug("lesson context failed: %s", exc)
    return lines


def status_payload(analysis_data: dict) -> dict:
    state = read_lab_state(analysis_data)
    return {
        "reuse_mode": reuse_mode(analysis_data),
        "mode_reason": state.get("mode_reason") or "",
        "pins": {kind: pinned_items(analysis_data, kind) for kind in ITEM_KINDS},
        "overrides": overrides(analysis_data),
        "declined": [item for item in state.get("declined") or [] if isinstance(item, dict)],
        "setup": setup_fingerprint(analysis_data),
    }


__all__ = [
    "REUSE_MODES",
    "clear_decline",
    "complete_scope",
    "context_lines",
    "decline_item",
    "declined_ids",
    "experiment_key",
    "fit_warnings",
    "get_override",
    "lab_state",
    "overrides",
    "pin_item",
    "pinned_items",
    "pinned_version",
    "playbook_message_text",
    "read_lab_state",
    "reuse_enabled",
    "reuse_mode",
    "set_reuse_mode",
    "setup_fingerprint",
    "status_payload",
    "store_override",
    "suggested_playbook",
    "unpin_item",
    "uses_pixel_units",
]
