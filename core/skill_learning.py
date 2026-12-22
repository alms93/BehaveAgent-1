"""Review-safe skill candidate drafting.

This module keeps automatic skill learning out of the graph orchestration. It
only drafts disabled candidates for user review; it never enables skills.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from core.codex_runtime import CODEX_RUNTIME, runtime_kind
from core.llm import create_llm
from core.message_utils import (
    extract_json_object,
    extract_usage_from_ai_message,
    raw_message_text,
)
from core.runtime_inference import create_runtime_llm
from core.runtime_settings import settings_bool

logger = logging.getLogger(__name__)


def query_requests_skill_creation(query: str | None) -> bool:
    text = (query or "").lower()
    return any(
        phrase in text
        for phrase in (
            "create a skill",
            "create skill",
            "draft a skill",
            "make a skill",
            "new skill",
            "save as skill",
            "save a skill",
            "edit skill",
            "improve skill",
        )
    )


# A near-exact match is treated as a real duplicate and skipped; a looser match
# is still drafted but flagged as overlapping so the user can merge during review.
SKILL_DUPLICATE_THRESHOLD = 0.9
SKILL_OVERLAP_THRESHOLD = 0.68


def _record_skill_draft_skip(
    analysis_data: dict,
    reason: str,
    *,
    similar_skill: dict | None = None,
    similarity: float | None = None,
) -> None:
    learning = analysis_data.setdefault("skill_learning", {})
    record: dict[str, Any] = {"reason": reason}
    if similar_skill:
        record["similar_skill_id"] = similar_skill.get("id")
        record["similar_skill_title"] = similar_skill.get("title")
    if similarity is not None:
        record["similarity"] = round(float(similarity), 3)
    learning["latest_skip"] = record
    # The skip is the most recent decision; drop any stale "drafted" note.
    learning.pop("latest_candidate", None)


def describe_latest_skill_outcome(analysis_data: dict | None) -> str | None:
    """Return a short user-facing note about the most recent drafting decision.

    Makes the mechanism transparent: the user sees both when a candidate was
    drafted AND when one was skipped (and why), instead of silent inaction.
    """
    learning = (analysis_data or {}).get("skill_learning")
    if not isinstance(learning, dict):
        return None
    candidate = learning.get("latest_candidate")
    if isinstance(candidate, dict) and candidate.get("title"):
        kind = str(candidate.get("kind") or "skill").strip().lower()
        label = "protocol" if kind == "protocol" else "skill"
        review_target = "Protocols tab" if label == "protocol" else "Skills library"
        note = f"Drafted a {label} candidate for review: '{candidate['title']}'."
        overlap = candidate.get("possible_overlap")
        if isinstance(overlap, dict) and overlap.get("title"):
            note += f" It may overlap '{overlap['title']}' — review/merge in the {review_target}."
        else:
            note += f" Enable it in the {review_target} if useful."
        return note
    skip = learning.get("latest_skip")
    if isinstance(skip, dict):
        reason = str(skip.get("reason") or "")
        title = skip.get("similar_skill_title")
        if reason in {"duplicate_existing_skill", "similar_existing_skill", "duplicate_title"}:
            if title:
                return f"Skipped drafting a skill — it duplicates an existing one ('{title}')."
            return "Skipped drafting a skill — it duplicates an existing one."
        return None
    return None


def _resolve_duplicate_threshold(skills_settings: dict) -> float:
    """Duplicate-suppression cutoff from settings, clamped to a sane range."""
    try:
        value = float(skills_settings.get("skills/duplicate_threshold", SKILL_DUPLICATE_THRESHOLD))
    except (TypeError, ValueError):
        value = SKILL_DUPLICATE_THRESHOLD
    return max(0.5, min(1.0, value))


def _classify_candidate_overlap(
    candidate: dict,
    skills_dir: str | None,
    *,
    seed_defaults: bool = True,
    duplicate_threshold: float = SKILL_DUPLICATE_THRESHOLD,
):
    """Classify a candidate against the library.

    Returns ``(status, similar_skill, score)`` where status is one of
    ``"duplicate"`` (>= duplicate cutoff, should skip), ``"overlap"`` (related,
    draft but flag for merge), or ``"unique"``.
    """
    from core.skill_library import find_similar_skill

    overlap_threshold = min(SKILL_OVERLAP_THRESHOLD, duplicate_threshold)
    similar, score = find_similar_skill(
        candidate,
        skills_dir=skills_dir,
        threshold=overlap_threshold,
        seed_defaults=seed_defaults,
    )
    if similar is None:
        return "unique", None, score
    if score >= duplicate_threshold:
        return "duplicate", similar, score
    return "overlap", similar, score


def _target_dir_for_kind(kind: str, skills_settings: dict) -> str:
    """Return the directory a draft of the given kind should be written to."""
    from core.skill_library import resolve_protocols_dir

    if kind == "protocol":
        return str(resolve_protocols_dir(skills_settings.get("paths/protocols")))
    return skills_settings.get("paths/skills")


def _write_draft(
    candidate: dict,
    analysis_data: dict,
    *,
    target_dir: str | None,
    kind: str,
    overlap: dict | None,
    revises: str | None,
    variant_of: str | None = None,
) -> dict | None:
    from core.skill_library import save_skill

    title = str(candidate.get("title") or "").strip()
    content = str(candidate.get("content") or "").strip()

    tags = candidate.get("tags", [])
    if isinstance(tags, str):
        tags = [tag.strip() for tag in tags.split(",") if tag.strip()]
    elif not isinstance(tags, list):
        tags = []
    extra_tags = ["auto-drafted", "candidate"]
    if overlap or revises:
        extra_tags.append("possible-overlap")
    if kind == "protocol":
        extra_tags.append("protocol")
    if variant_of:
        extra_tags.append("variant")
    normalized_tags = []
    for tag in [*tags, *extra_tags]:
        text = str(tag).strip()
        if text and text not in normalized_tags:
            normalized_tags.append(text)

    saved = save_skill(
        skills_dir=target_dir,
        title=title,
        description=str(candidate.get("description") or "").strip(),
        when_to_use=str(candidate.get("when_to_use") or "").strip(),
        tags=normalized_tags,
        content=content,
        enabled=False,
        skill_type=kind,
        revises=revises,
        paradigm=str(candidate.get("paradigm") or "").strip() or None,
        variant_of=variant_of or None,
    )
    learning = analysis_data.setdefault("skill_learning", {})
    candidates = learning.setdefault("candidates", [])
    if not isinstance(candidates, list):
        candidates = []
        learning["candidates"] = candidates
    record = {
        "id": saved.get("id"),
        "title": saved.get("title"),
        "file_path": saved.get("file_path"),
        "enabled": False,
        "status": "draft_candidate",
        "kind": kind,
        "reason": str(candidate.get("reason") or "").strip(),
    }
    if overlap:
        record["possible_overlap"] = overlap
    if revises:
        record["revises"] = revises
        record["refines_existing_id"] = revises
    if variant_of:
        record["variant_of"] = variant_of
    from core.learning_ledger import record_learning_event, review_policy

    skills_settings = analysis_data.get("skills_settings") or {}
    if review_policy(analysis_data) == "autonomous" and bool(
        skills_settings.get("skills/auto_enable_drafts", False)
    ):
        from core.skill_library import accept_skill_draft

        try:
            saved = accept_skill_draft(saved, skills_dir=target_dir)
            record["enabled"] = True
            record["status"] = "enabled_by_policy"
            record["file_path"] = saved.get("file_path")
            record["id"] = saved.get("id")
            record["version"] = saved.get("version")
        except Exception as exc:
            logger.warning("Auto-enabling drafted skill failed: %s", exc)
    record_learning_event(
        analysis_data,
        "skill_drafted",
        skill_id=str(record.get("id") or ""),
        title=str(record.get("title") or ""),
        kind=kind,
        revises=revises,
        variant_of=variant_of or "",
        version=saved.get("version") if isinstance(saved, dict) else None,
        enabled=bool(record.get("enabled")),
        authority="policy" if record.get("enabled") else "pending_user_review",
        reason=record.get("reason"),
    )
    candidates.append(record)
    del candidates[:-20]
    learning["latest_candidate"] = record
    learning.pop("latest_skip", None)
    return saved


def _save_skill_candidate(candidate: dict, analysis_data: dict) -> dict | None:
    from core.skill_library import find_skill, list_skills, skill_title_key

    skills_settings = analysis_data.get("skills_settings") or {}
    title = str(candidate.get("title") or "").strip()
    content = str(candidate.get("content") or "").strip()
    if not title or not content:
        return None

    kind = str(candidate.get("kind") or "skill").strip().lower()
    if kind not in ("skill", "protocol"):
        kind = "skill"
    target_dir = _target_dir_for_kind(kind, skills_settings)
    seed = kind != "protocol"  # never seed the starter skill into protocols/

    # Refinement path: the run improves an existing item -> draft a revision that
    # will supersede it on accept (rather than a near-duplicate new file).
    refines_existing_id = str(candidate.get("refines_existing_id") or "").strip()
    if refines_existing_id:
        target = find_skill(
            refines_existing_id, skills_dir=target_dir, seed_defaults=seed, include_disabled=True
        )
        if target:
            return _write_draft(
                candidate,
                analysis_data,
                target_dir=target_dir,
                kind=kind,
                overlap=None,
                revises=refines_existing_id,
            )

    # Variant path: a protocol for a sub-design or setup of an existing
    # protocol's paradigm is drafted as its own item linked to the general one,
    # so the general protocol stays usable for the other designs.
    variant_of = str(candidate.get("variant_of") or "").strip()
    if variant_of and kind == "protocol":
        base = find_skill(variant_of, skills_dir=target_dir, seed_defaults=seed, include_disabled=True)
        if base:
            titles = {
                skill_title_key(skill.get("title", ""))
                for skill in list_skills(skills_dir=target_dir, seed_defaults=seed)
            }
            if skill_title_key(title) in titles:
                _record_skill_draft_skip(analysis_data, "duplicate_title")
                return None
            return _write_draft(
                candidate,
                analysis_data,
                target_dir=target_dir,
                kind=kind,
                overlap=None,
                revises=None,
                variant_of=str(base.get("id") or variant_of),
            )

    # New-item path: near-exact match -> skip; looser overlap -> draft but flag.
    duplicate_threshold = _resolve_duplicate_threshold(skills_settings)
    status, similar, score = _classify_candidate_overlap(
        candidate, target_dir, seed_defaults=seed, duplicate_threshold=duplicate_threshold
    )
    if status == "duplicate":
        _record_skill_draft_skip(
            analysis_data, "duplicate_existing_skill", similar_skill=similar, similarity=score
        )
        return None
    overlap = None
    if status == "overlap" and similar:
        overlap = {
            "id": similar.get("id"),
            "title": similar.get("title"),
            "similarity": round(float(score), 3),
        }

    existing_titles = {
        skill_title_key(skill.get("title", ""))
        for skill in list_skills(skills_dir=target_dir, seed_defaults=seed)
    }
    if skill_title_key(title) in existing_titles:
        _record_skill_draft_skip(analysis_data, "duplicate_title")
        return None

    return _write_draft(
        candidate,
        analysis_data,
        target_dir=target_dir,
        kind=kind,
        overlap=overlap,
        revises=None,
    )


def _contains_specific_local_artifacts(candidate: dict) -> bool:
    """Reject only truly machine/session-specific content.

    Generic file types (``.npy``, ``.mp4``) and directory names appear in
    legitimate, reusable guidance, so we no longer reject on those — only on
    absolute local paths and per-session locations.
    """
    text = json.dumps(candidate, default=str).lower()
    return any(
        marker in text
        for marker in (
            "/home/",
            "/users/",
            "/tmp/",
            "/var/",
            "conversation_histories/",
            "autosave.json",
        )
    )


DEFAULT_REFLECTION_CADENCE = 5
REFLECTION_DIGEST_WINDOW = 6


def maybe_autodraft_skill_candidate(
    state: dict,
    messages: list[Any],
    response: AIMessage,
    model_name: str,
) -> dict | None:
    """Record this run, and every Nth run reflect over recent runs to propose
    a skill or protocol (or defer if the analysis looks unfinished)."""
    from core.run_digest import build_run_digest, recent_run_digests, record_run_digest, same_run

    analysis_data = state.get("analysis_data", {})
    skills_settings = analysis_data.get("skills_settings") or {}
    if not settings_bool(skills_settings.get("skills/auto_draft_candidates"), False):
        return None
    if not settings_bool(skills_settings.get("skills/auto_enabled", True), True):
        return None

    # 1. Record a compact digest of this run, unless record_run_history() already
    #    logged it — in which case reuse that one, since it carries the summary.
    digest = build_run_digest(state, messages, response)
    recorded = recent_run_digests(analysis_data, 1)
    if recorded and same_run(recorded[-1], digest):
        digest = recorded[-1]
    else:
        record_run_digest(analysis_data, digest)

    # 2. Skip explicit skill-creation requests (handled by the dedicated flow).
    if query_requests_skill_creation(digest.get("request")):
        return None

    # 3. Cadence gate: only reflect every Nth run.
    learning = analysis_data.setdefault("skill_learning", {})
    run_count = int(learning.get("run_count", 0)) + 1
    learning["run_count"] = run_count
    try:
        cadence = int(skills_settings.get("skills/reflection_cadence", DEFAULT_REFLECTION_CADENCE))
    except (TypeError, ValueError):
        cadence = DEFAULT_REFLECTION_CADENCE
    cadence = max(1, cadence)
    if run_count % cadence != 0:
        return None

    # 4. Reflect over the recent window only if it contains reusable work.
    digests = recent_run_digests(analysis_data, max(cadence, REFLECTION_DIGEST_WINDOW))
    if not any(
        d.get("outcome") in ("success", "recovered") and int(d.get("n_steps", 0)) >= 1 for d in digests
    ):
        _record_skill_draft_skip(analysis_data, "no_reusable_work")
        return None
    return _reflect_over_digests(analysis_data, digests, model_name)


def maybe_autodraft_skill_batch(
    analysis_data: dict,
    run_ids: list[str],
    model_name: str,
    *,
    before_save: Any = None,
) -> dict | None:
    """Advance optional skill reflection for a completed memory batch.

    Runtime callers use this background-only entry point.  It preserves the
    configured run cadence while avoiding any inference on the foreground turn
    path.
    """
    from core.run_digest import recent_run_digests

    skills_settings = analysis_data.get("skills_settings") or {}
    if not settings_bool(
        skills_settings.get("skills/auto_draft_candidates"),
        False,
    ):
        return None
    if not settings_bool(
        skills_settings.get("skills/auto_enabled", True),
        True,
    ):
        return None

    selected = {str(run_id or "").strip() for run_id in run_ids}
    completed = [
        digest
        for digest in recent_run_digests(analysis_data, 40)
        if str(digest.get("run_id") or "").strip() in selected
    ]
    if not completed:
        return None

    learning = analysis_data.setdefault("skill_learning", {})
    previous_count = int(learning.get("run_count", 0))
    run_count = previous_count + len(completed)
    learning["run_count"] = run_count
    try:
        cadence = int(
            skills_settings.get(
                "skills/reflection_cadence",
                DEFAULT_REFLECTION_CADENCE,
            )
        )
    except (TypeError, ValueError):
        cadence = DEFAULT_REFLECTION_CADENCE
    cadence = max(1, cadence)
    if previous_count // cadence == run_count // cadence:
        return None

    digests = [
        digest
        for digest in recent_run_digests(
            analysis_data,
            max(cadence, REFLECTION_DIGEST_WINDOW),
        )
        if not query_requests_skill_creation(digest.get("request"))
    ]
    if not any(
        digest.get("outcome") in ("success", "recovered")
        and int(digest.get("n_steps", 0)) >= 1
        and digest.get("summary_status") != "not_needed"
        for digest in digests
    ):
        _record_skill_draft_skip(analysis_data, "no_reusable_work")
        return None
    return _reflect_over_digests(
        analysis_data,
        digests,
        model_name,
        before_save=before_save,
    )


def _reflect_over_digests(
    analysis_data: dict,
    digests: list[dict],
    model_name: str,
    *,
    before_save: Any = None,
) -> dict | None:
    from core.run_digest import format_run_digests
    from core.skill_library import (
        format_existing_skills_for_draft_review,
        resolve_protocols_dir,
    )

    skills_settings = analysis_data.get("skills_settings") or {}
    skills_dir = skills_settings.get("paths/skills")
    protocols_dir = str(resolve_protocols_dir(skills_settings.get("paths/protocols")))
    existing_skills_text = format_existing_skills_for_draft_review(skills_dir)
    existing_protocols_text = format_existing_skills_for_draft_review(protocols_dir, seed_defaults=False)

    system = """You review several recent BehaveAgent runs and decide whether to capture a reusable SKILL or PROTOCOL for human review. Drafts are saved DISABLED and the user approves them, so favor proposing something useful over staying silent — but only when the evidence across runs supports it.

Two kinds:
- "skill": a small, general technique that transfers across experiments (e.g. how to define arena zones from grounded landmarks, how to calibrate an interaction threshold).
- "protocol": an end-to-end workflow for analyzing a whole experiment/assay (e.g. full NORT analysis from video to metrics), which makes future analyses reproducible.

Draft (should_draft=true) when the runs show EITHER a reusable workflow not yet captured, OR a meaningful refinement of an existing skill/protocol (better ordering, an added QA step, a corrected pitfall). Prefer a protocol when a multi-step assay analysis recurs or completes; prefer a skill for an atomic, transferable technique.

If the runs look like an analysis still IN PROGRESS (the user has not reached a complete, reportable result), set defer=true and propose nothing yet.

When the candidate improves an existing item for every study it applies to, set "refines_existing_id" to that item's id; on accept it becomes the next version of that item (earlier versions are kept, and experiments that used them stay pinned to them). When the runs show a protocol that only applies to a sub-design or setup of an existing protocol's paradigm (for example a dose-response design, repeated sessions, another apparatus or camera), do not refine the general protocol: set "variant_of" to its id and draft the specialised protocol, so the general one stays usable for the other designs. Set should_draft=false only for repository coding, one-off fixes, dependency installs, or runs with nothing reusable.

Keep it lean: a trigger plus the non-obvious procedure and pitfalls — not a tutorial of things the model already knows.

Output one JSON object only:
{
  "defer": true/false,
  "should_draft": true/false,
  "kind": "skill" or "protocol",
  "reason": "short reason",
  "refines_existing_id": "id this refines, or empty",
  "variant_of": "id of the general protocol this specialises, or empty",
  "paradigm": "the assay or paradigm it applies to, e.g. open field",
  "title": "concise reusable title",
  "description": "one sentence",
  "when_to_use": "trigger conditions",
  "tags": ["short", "tags"],
  "content": "concise markdown: steps, pitfalls, validation"
}
It must be generic: no local paths, exact filenames, session ids, or raw data payloads."""
    user = (
        f"Existing skills:\n{existing_skills_text}\n\n"
        f"Existing protocols:\n{existing_protocols_text}\n\n"
        f"{format_run_digests(digests)}\n\n"
        "Decide: defer if the analysis is unfinished; otherwise draft a skill or protocol if these runs add or improve a reusable workflow."
    )
    try:
        runtime_settings = analysis_data.get("_settings", {})
        llm = (
            create_runtime_llm(
                model_name,
                analysis_data=analysis_data,
                temperature=0,
            )
            if runtime_kind(runtime_settings) == CODEX_RUNTIME
            else create_llm(model_name, temperature=0)
        )
        result = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        usage = extract_usage_from_ai_message(result)
        if usage:
            analysis_data.setdefault("skill_learning", {})["latest_reflection_token_usage"] = usage
        parsed = extract_json_object(raw_message_text(result, stringify_other=True))
        if not isinstance(parsed, dict):
            return None
        if parsed.get("defer"):
            _record_skill_draft_skip(analysis_data, "analysis_in_progress")
            return None
        if not parsed.get("should_draft"):
            return None
        if _contains_specific_local_artifacts(parsed):
            return None
        if callable(before_save) and not bool(before_save()):
            return None
        return _save_skill_candidate(parsed, analysis_data)
    except Exception:
        logger.warning("Skill candidate auto-draft failed.", exc_info=True)
        return None
