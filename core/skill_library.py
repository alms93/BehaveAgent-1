"""Store, search and version Markdown skills and experiment protocols."""

from __future__ import annotations

import os
import re
import stat
from contextlib import suppress
from difflib import SequenceMatcher
from itertools import count
from pathlib import Path
from typing import Any

from core.artifact_paths import REPO_ROOT
from core.file_store import atomic_text_writer

DEFAULT_SKILLS_DIR = "skills"
DEFAULT_PROTOCOLS_DIR = "protocols"
SEED_MARKER_FILENAME = ".seeded"
DEFAULT_SKILL_TEMPLATES = [
    {
        "title": "Create Agent Skill",
        "description": "Help the user draft a reusable markdown skill for the agent.",
        "when_to_use": "Use when the user wants to create, structure, improve, or save a reusable skill.",
        "tags": ["skill", "skills", "create", "prompting", "workflow"],
        "enabled": True,
        "content": (
            "Help the user turn their repeated workflow into a reusable skill.\n\n"
            "Ask for the minimum details needed to make the skill useful.\n"
            "Draft the skill as short, practical instructions with a clear purpose, trigger conditions, and concrete steps.\n"
            "Prefer structured markdown that is easy to scan and edit later.\n"
            "When the user is happy with the draft, tell them it should be saved as a markdown skill in the skills library."
        ),
    }
]


def _library_dir(configured_path: str | None, default: str) -> Path:
    path = Path((configured_path or default).strip()).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_skills_dir(skills_dir: str | None = None) -> Path:
    """Resolve the configured skills directory and ensure it exists."""
    return _library_dir(skills_dir, DEFAULT_SKILLS_DIR)


def resolve_protocols_dir(protocols_dir: str | None = None) -> Path:
    """Resolve the library for full experiment protocols."""
    return _library_dir(protocols_dir, DEFAULT_PROTOCOLS_DIR)


def _slugify(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    return value or "skill"


def _parse_bool(value: str, default: bool = True) -> bool:
    normalized = (value or "").strip().lower()
    if not normalized:
        return default
    return normalized in {"1", "true", "yes", "on"}


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    if not text.startswith("---\n"):
        return {}, text

    end_marker = text.find("\n---\n", 4)
    if end_marker == -1:
        return {}, text

    raw_meta = text[4:end_marker]
    body = text[end_marker + 5 :].lstrip("\n")
    metadata: dict[str, Any] = {}

    for line in raw_meta.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        metadata[key.strip()] = value.strip()

    return metadata, body


def _fm_value(value: Any) -> str:
    """Collapse a metadata value to a single safe line.

    The frontmatter reader is line-based and splits on the first colon, so an
    embedded newline (or a lone ``---`` line) in a value would truncate or
    corrupt the skill on the next load. Metadata fields are single-line by
    design, so collapse whitespace to keep the round-trip lossless.
    """
    return " ".join(str(value or "").split())


def _serialize_frontmatter(metadata: dict[str, Any]) -> str:
    tags = metadata.get("tags", [])
    if isinstance(tags, list):
        tags_value = ", ".join(_fm_value(tag) for tag in tags if str(tag).strip())
    else:
        tags_value = _fm_value(tags)

    lines = [
        "---",
        f"title: {_fm_value(metadata.get('title', ''))}",
        f"description: {_fm_value(metadata.get('description', ''))}",
        f"when_to_use: {_fm_value(metadata.get('when_to_use', ''))}",
        f"tags: {tags_value}",
        f"enabled: {'true' if metadata.get('enabled', True) else 'false'}",
    ]
    skill_type = _fm_value(metadata.get("type"))
    if skill_type and skill_type != "skill":
        lines.append(f"type: {skill_type}")
    revises = _fm_value(metadata.get("revises"))
    if revises:
        lines.append(f"revises: {revises}")
    version = _parse_version(metadata.get("version"))
    if version > 1:
        lines.append(f"version: {version}")
    for key in ("paradigm", "variant_of"):
        value = _fm_value(metadata.get(key))
        if value:
            lines.append(f"{key}: {value}")
    lines.extend(["---", ""])
    return "\n".join(lines)


def _parse_version(value: Any) -> int:
    try:
        return max(1, int(str(value or 1).strip()))
    except (TypeError, ValueError):
        return 1


def _normalize_skill(metadata: dict[str, Any], content: str, file_path: Path) -> dict[str, Any]:
    tags_value = metadata.get("tags", [])
    if isinstance(tags_value, str):
        tags = [tag.strip() for tag in tags_value.split(",") if tag.strip()]
    elif isinstance(tags_value, list):
        tags = [str(tag).strip() for tag in tags_value if str(tag).strip()]
    else:
        tags = []

    title = str(metadata.get("title") or file_path.stem.replace("-", " ").title()).strip()
    description = str(metadata.get("description") or "").strip()
    when_to_use = str(metadata.get("when_to_use") or "").strip()
    enabled = metadata.get("enabled", True)
    if isinstance(enabled, str):
        enabled = _parse_bool(enabled, default=True)

    skill_type = str(metadata.get("type") or "skill").strip() or "skill"
    revises = str(metadata.get("revises") or "").strip()
    return {
        "id": file_path.stem,
        "title": title,
        "description": description,
        "when_to_use": when_to_use,
        "tags": tags,
        "enabled": bool(enabled),
        "type": skill_type,
        "revises": revises,
        "version": _parse_version(metadata.get("version")),
        "paradigm": str(metadata.get("paradigm") or "").strip(),
        "variant_of": str(metadata.get("variant_of") or "").strip(),
        "content": content.strip(),
        "file_path": str(file_path),
        "filename": file_path.name,
        "modified_at": file_path.stat().st_mtime if file_path.exists() else 0,
    }


def _skill_markdown(metadata: dict[str, Any], content: str) -> str:
    return _serialize_frontmatter(metadata) + content.strip() + "\n"


def _create_skill_file(path: Path, text: str) -> bool:
    """Claim a new filename without overwriting another client's draft."""
    try:
        stream = path.open("x", encoding="utf-8")
    except FileExistsError:
        return False
    try:
        with stream:
            stream.write(text)
    except BaseException:
        with suppress(OSError):
            path.unlink()
        raise
    return True


def _replace_skill_file(path: Path, text: str) -> None:
    # Keep user-managed symlinks and sharing permissions when publishing an edit.
    target = path.resolve()
    with atomic_text_writer(target) as stream:
        if target.exists():
            os.fchmod(stream.fileno(), stat.S_IMODE(target.stat().st_mode))
        stream.write(text)


def ensure_default_skills(skills_dir: str | None = None) -> None:
    """Seed only a new library. Deleting the last skill must leave it empty."""
    directory = resolve_skills_dir(skills_dir)
    marker = directory / SEED_MARKER_FILENAME
    if marker.exists():
        return

    if not any(directory.glob("*.md")):
        for template in DEFAULT_SKILL_TEMPLATES:
            path = directory / f"{_slugify(template['title'])}.md"
            _create_skill_file(path, _skill_markdown(template, template["content"]))
        if directory == REPO_ROOT / DEFAULT_SKILLS_DIR:
            templates = Path(__file__).resolve().parent / "resources" / "starter_skills"
            for source in templates.glob("*.md"):
                _create_skill_file(directory / source.name, source.read_text(encoding="utf-8"))

    with suppress(OSError):
        marker.touch()


def list_skills(skills_dir: str | None = None, *, seed_defaults: bool = True) -> list[dict[str, Any]]:
    """Return all valid markdown skills in the configured directory.

    ``seed_defaults`` seeds the starter skill into an empty library. It must be
    False for the protocols directory, which should never get skill templates.
    """
    directory = resolve_skills_dir(skills_dir)
    if seed_defaults:
        ensure_default_skills(str(directory))
    skills: list[dict[str, Any]] = []

    for file_path in sorted(directory.glob("*.md")):
        try:
            skills.append(load_skill(file_path))
        except Exception:
            continue

    skills.sort(key=lambda skill: skill["title"].lower())
    return skills


def load_skill(file_path: str | Path) -> dict[str, Any]:
    """Load a skill markdown file."""
    path = Path(file_path)
    text = path.read_text(encoding="utf-8")
    metadata, content = _parse_frontmatter(text)
    return _normalize_skill(metadata, content, path)


def save_skill(
    *,
    skills_dir: str | None = None,
    title: str,
    description: str = "",
    when_to_use: str = "",
    tags: list[str] | None = None,
    content: str = "",
    enabled: bool = True,
    existing_path: str | None = None,
    skill_type: str = "skill",
    revises: str | None = None,
    version: int | None = None,
    paradigm: str | None = None,
    variant_of: str | None = None,
) -> dict[str, Any]:
    """Write a skill to disk and return the normalized representation.

    ``version``, ``paradigm`` and ``variant_of`` default to the values already
    stored in ``existing_path``, so editing a playbook never resets them.
    """
    directory = resolve_skills_dir(skills_dir)
    stored: dict[str, Any] = {}
    if existing_path and Path(existing_path).exists():
        try:
            stored = load_skill(existing_path)
        except Exception:
            stored = {}

    metadata = {
        "title": title.strip(),
        "description": description.strip(),
        "when_to_use": when_to_use.strip(),
        "tags": [tag.strip() for tag in (tags or []) if tag.strip()],
        "enabled": bool(enabled),
        "type": (skill_type or "skill").strip() or "skill",
        "revises": (revises or "").strip(),
        "version": version if version is not None else stored.get("version", 1),
        "paradigm": (paradigm if paradigm is not None else stored.get("paradigm", "")) or "",
        "variant_of": (variant_of if variant_of is not None else stored.get("variant_of", "")) or "",
    }
    text = _skill_markdown(metadata, content)
    if existing_path:
        path = Path(existing_path)
        _replace_skill_file(path, text)
    else:
        slug = _slugify(title)
        for index in count(1):
            path = directory / (f"{slug}.md" if index == 1 else f"{slug}-{index}.md")
            if _create_skill_file(path, text):
                break
    return load_skill(path)


VERSIONS_DIRNAME = ".versions"


def protocol_version_path(file_path: str | Path, version: Any) -> str:
    """Where version ``version`` of a skill or playbook file is archived."""
    path = Path(file_path)
    return str(path.parent / VERSIONS_DIRNAME / path.stem / f"v{_parse_version(version)}.md")


def archive_skill_version(file_path: str | Path, version: Any) -> str:
    """Keep a copy of a skill or playbook before it is replaced by a newer version."""
    source = Path(file_path)
    target = Path(protocol_version_path(source, version))
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        _create_skill_file(target, source.read_text(encoding="utf-8"))
    return str(target)


def delete_skill(file_path: str | Path) -> None:
    """Delete a skill file if it exists."""
    path = Path(file_path)
    if path.exists():
        path.unlink()


def _one_line(value: str, limit: int = 220) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "..."


def _skill_summary(skill: dict[str, Any]) -> str:
    summary = str(skill.get("description") or "").strip()
    if not summary:
        summary = str(skill.get("when_to_use") or "").strip()
    if not summary:
        content_lines = [
            line.strip() for line in str(skill.get("content") or "").splitlines() if line.strip()
        ]
        summary = content_lines[0] if content_lines else ""
    return _one_line(summary)


def list_enabled_skill_index(skills_dir: str | None = None) -> list[dict[str, Any]]:
    """Return compact metadata for enabled skills."""
    indexed: list[dict[str, Any]] = []
    for skill in list_skills(skills_dir):
        if not skill.get("enabled", True):
            continue
        if is_skill_draft(skill):
            continue
        indexed.append(
            {
                "id": skill.get("id"),
                "title": skill.get("title"),
                "summary": _skill_summary(skill),
                "when_to_use": _one_line(skill.get("when_to_use", ""), limit=240),
                "tags": list(skill.get("tags") or []),
                "file_path": skill.get("file_path"),
            }
        )
    return indexed


def format_skill_index_system_prompt(skills: list[dict[str, Any]], max_chars: int = 6000) -> str:
    """Render compact skill summaries for LLM-driven selection."""
    if not skills:
        return ""

    blocks = [
        "## Available Skills",
        "These are enabled reusable skills. Decide semantically whether any skill helps the current request.",
        "If a skill clearly applies, call `load_agent_skill` with its id to activate its system-context instructions. If none apply, continue without loading a skill.",
        "Load at most one skill unless the user explicitly asks for another. Do not call `load_agent_skill` again for a skill that is already active.",
        "If the user asks to check or use relevant skills, choose from this index; do not load skill-creation/skill-management procedures unless the user is actually creating or editing a skill.",
    ]

    for index, skill in enumerate(skills, start=1):
        skill_id = skill.get("id") or f"skill-{index}"
        title = skill.get("title") or skill_id
        summary = skill.get("summary", "").strip()
        when_to_use = skill.get("when_to_use", "").strip()
        tags = ", ".join(skill.get("tags", []))
        line = f"- `{skill_id}` — {title}"
        if summary:
            line += f": {summary}"
        blocks.append(line)
        if when_to_use:
            blocks.append(f"  Use when: {when_to_use}")
        if tags:
            blocks.append(f"  Tags: {tags}")

    text = "\n".join(blocks).strip()
    if len(text) <= max_chars:
        return text
    return (
        text[: max(0, max_chars - 120)].rstrip()
        + "\n... [skill index truncated; use the Skills manager to reduce enabled skills] ..."
    )


DRAFT_SKILL_TAGS = frozenset({"auto-drafted", "candidate", "draft"})
_SKILL_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "this",
        "to",
        "use",
        "when",
        "with",
        "your",
    }
)


def skill_title_key(value: str) -> str:
    return " ".join(str(value or "").strip().lower().split())


def skill_match_text(skill: dict[str, Any]) -> str:
    tags = [
        str(tag).strip()
        for tag in (skill.get("tags") or [])
        if str(tag).strip() and str(tag).strip().lower() not in DRAFT_SKILL_TAGS
    ]
    parts = [
        str(skill.get("title") or "").strip(),
        str(skill.get("description") or "").strip(),
        str(skill.get("when_to_use") or "").strip(),
        " ".join(tags),
    ]
    return " ".join(part for part in parts if part)


def _skill_tokens(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(value or "").lower())
        if len(token) > 2 and token not in _SKILL_STOPWORDS
    }


def _token_jaccard(left: str, right: str) -> float:
    left_tokens = _skill_tokens(left)
    right_tokens = _skill_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def skill_similarity(candidate: dict[str, Any], existing: dict[str, Any]) -> float:
    """Estimate how closely two skills overlap on title, metadata, and tags."""
    candidate_title = str(candidate.get("title") or "").strip()
    existing_title = str(existing.get("title") or "").strip()
    if candidate_title and existing_title:
        if skill_title_key(candidate_title) == skill_title_key(existing_title):
            return 1.0

    candidate_slug = _slugify(candidate_title) if candidate_title else ""
    existing_id = str(existing.get("id") or "").strip()
    if candidate_slug and existing_id and candidate_slug == existing_id:
        return 1.0

    scores: list[float] = []
    for key in ("title", "description", "when_to_use"):
        left = str(candidate.get(key) or "").strip()
        right = str(existing.get(key) or "").strip()
        if left and right:
            scores.append(SequenceMatcher(None, left.lower(), right.lower()).ratio())

    left_tags = {str(tag).strip().lower() for tag in (candidate.get("tags") or []) if str(tag).strip()}
    right_tags = {
        str(tag).strip().lower()
        for tag in (existing.get("tags") or [])
        if str(tag).strip() and str(tag).strip().lower() not in DRAFT_SKILL_TAGS
    }
    if left_tags and right_tags:
        scores.append(len(left_tags & right_tags) / len(left_tags | right_tags))

    scores.append(_token_jaccard(skill_match_text(candidate), skill_match_text(existing)))
    return max(scores) if scores else 0.0


def find_similar_skill(
    candidate: dict[str, Any],
    skills_dir: str | None = None,
    *,
    threshold: float = 0.68,
    skills: list[dict[str, Any]] | None = None,
    seed_defaults: bool = True,
) -> tuple[dict[str, Any] | None, float]:
    """Return the closest saved skill when the candidate is likely a duplicate."""
    pool = skills if skills is not None else list_skills(skills_dir, seed_defaults=seed_defaults)
    best_skill: dict[str, Any] | None = None
    best_score = 0.0
    for existing in pool:
        score = skill_similarity(candidate, existing)
        if score > best_score:
            best_score = score
            best_skill = existing
    if best_skill is not None and best_score >= threshold:
        return best_skill, best_score
    return None, best_score


def format_existing_skills_for_draft_review(
    skills_dir: str | None = None,
    *,
    max_chars: int = 4500,
    seed_defaults: bool = True,
) -> str:
    """Render a compact catalog of saved skills for auto-draft deduplication."""
    skills = list_skills(skills_dir, seed_defaults=seed_defaults)
    if not skills:
        return "No saved skills yet."

    lines = ["Existing saved skills (library and pending drafts):"]
    for skill in skills:
        skill_id = str(skill.get("id") or "").strip() or "unknown"
        title = str(skill.get("title") or skill_id).strip()
        summary = _skill_summary(skill)
        status = (
            "draft" if is_skill_draft(skill) else ("enabled" if skill.get("enabled", True) else "disabled")
        )
        line = f"- `{skill_id}` — {title} [{status}]"
        if summary:
            line += f": {summary}"
        when_to_use = _one_line(str(skill.get("when_to_use") or ""), limit=180)
        if when_to_use:
            line += f" | Use when: {when_to_use}"
        lines.append(line)

    text = "\n".join(lines).strip()
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 120)].rstrip() + "\n... [skill catalog truncated] ..."


def is_skill_draft(skill: dict[str, Any]) -> bool:
    """Return True when a skill was auto-drafted and is still awaiting review."""
    tags = {str(tag).strip().lower() for tag in (skill.get("tags") or []) if str(tag).strip()}
    return bool(tags & DRAFT_SKILL_TAGS)


def partition_skills(skills: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split skills into library entries and pending draft candidates."""
    library: list[dict[str, Any]] = []
    drafts: list[dict[str, Any]] = []
    for skill in skills:
        if is_skill_draft(skill):
            drafts.append(skill)
        else:
            library.append(skill)
    return library, drafts


def list_library_skills(skills_dir: str | None = None, *, seed_defaults: bool = True) -> list[dict[str, Any]]:
    """Return saved skills excluding auto-drafted candidates."""
    library, _ = partition_skills(list_skills(skills_dir, seed_defaults=seed_defaults))
    return library


def list_draft_skills(skills_dir: str | None = None, *, seed_defaults: bool = True) -> list[dict[str, Any]]:
    """Return auto-drafted skill candidates awaiting review."""
    _, drafts = partition_skills(list_skills(skills_dir, seed_defaults=seed_defaults))
    drafts.sort(key=lambda skill: float(skill.get("modified_at") or 0), reverse=True)
    return drafts


def accept_skill_draft(skill: dict[str, Any], skills_dir: str | None = None) -> dict[str, Any]:
    """Enable a draft skill and remove draft-only tags.

    If the draft is a *revision* (``revises: <id>``), it becomes the next
    version of the original: the original is archived under
    ``.versions/<id>/v<N>.md`` (and backed up to ``<file>.bak``), the file is
    replaced by the revision with ``version: N+1``, and the revision draft file
    is removed. Experiments that used an earlier version keep it pinned, and
    the library improves in place instead of accumulating near-duplicates.
    """
    tags = [
        tag.strip()
        for tag in (skill.get("tags") or [])
        if tag.strip() and tag.strip().lower() not in DRAFT_SKILL_TAGS
    ]
    skill_type = str(skill.get("type") or "skill").strip() or "skill"
    revises = str(skill.get("revises") or "").strip()
    draft_path = skill.get("file_path")

    if revises and draft_path:
        draft_dir = str(Path(draft_path).parent)
        target = find_skill(revises, skills_dir=draft_dir, include_disabled=True)
        target_path = target.get("file_path") if target else None
        if target_path and Path(target_path).exists():
            original = Path(target_path)
            backup = original.with_name(original.name + ".bak")
            _replace_skill_file(backup, original.read_text(encoding="utf-8"))
            previous_version = _parse_version(target.get("version"))
            archive_skill_version(original, previous_version)
            updated = save_skill(
                skills_dir=draft_dir,
                title=str(skill.get("title") or target.get("title") or "").strip(),
                description=str(skill.get("description") or target.get("description") or "").strip(),
                when_to_use=str(skill.get("when_to_use") or target.get("when_to_use") or "").strip(),
                tags=tags,
                content=str(skill.get("content") or "").strip(),
                enabled=True,
                existing_path=target_path,
                skill_type=str(target.get("type") or skill_type),
                version=previous_version + 1,
                paradigm=str(skill.get("paradigm") or target.get("paradigm") or ""),
                variant_of=str(target.get("variant_of") or ""),
            )
            if str(Path(draft_path)) != str(original):
                delete_skill(draft_path)
            return updated

    return save_skill(
        skills_dir=skills_dir,
        title=str(skill.get("title") or "").strip(),
        description=str(skill.get("description") or "").strip(),
        when_to_use=str(skill.get("when_to_use") or "").strip(),
        tags=tags,
        content=str(skill.get("content") or "").strip(),
        enabled=True,
        existing_path=draft_path,
        skill_type=skill_type,
    )


def format_skill_preview(skill: dict[str, Any]) -> str:
    """Render a readable preview for the skills manager UI."""
    title = skill.get("title") or "Untitled Skill"
    preview_parts = [f"# {title}", ""]
    if is_skill_draft(skill):
        preview_parts.append("Status: Draft candidate (awaiting review)")
    else:
        preview_parts.append(f"Enabled: {'Yes' if skill.get('enabled', True) else 'No'}")
    if skill.get("description"):
        preview_parts.extend(["", "## Description", skill["description"]])
    if skill.get("when_to_use"):
        preview_parts.extend(["", "## When To Use", skill["when_to_use"]])
    if skill.get("tags"):
        preview_parts.extend(["", "## Tags", ", ".join(skill["tags"])])
    if skill.get("content"):
        preview_parts.extend(["", "## Instructions", skill["content"]])
    return "\n".join(preview_parts)


def find_skill(
    skill_id_or_title: str,
    skills_dir: str | None = None,
    *,
    seed_defaults: bool = True,
    include_disabled: bool = False,
) -> dict[str, Any] | None:
    """Find a skill by id, title, filename, or path.

    Only enabled skills match by default (used for activation); pass
    ``include_disabled=True`` when resolving a revision target, which may be a
    skill the user has disabled.
    """
    query = str(skill_id_or_title or "").strip()
    if not query:
        return None
    query_lower = query.lower()
    query_path = Path(query).expanduser()
    query_name = query_path.name.lower() if query_path.name else ""
    query_stem = query_path.stem.lower() if query_path.stem else ""
    for skill in list_skills(skills_dir, seed_defaults=seed_defaults):
        if not include_disabled and not skill.get("enabled", True):
            continue
        file_path = Path(str(skill.get("file_path") or ""))
        candidates = {
            str(skill.get("id") or "").lower(),
            str(skill.get("title") or "").lower(),
            str(skill.get("filename") or "").lower(),
            str(skill.get("file_path") or "").lower(),
            file_path.name.lower(),
            file_path.stem.lower(),
        }
        if (
            query_lower in candidates
            or (query_name and query_name in candidates)
            or (query_stem and query_stem in candidates)
        ):
            return skill
    return None
