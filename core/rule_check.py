"""Check published analysis code against the researcher's operational definitions.

A researcher's definition (``provided_by='user'``) is binding. When code that
reports results is published with ``publish_method``, every researcher
definition the method is linked to is checked by a separate model call that
sees only the definition, the keypoint rules and the code. The check lists each
step of the definition with the code that implements it, and every removal of
frames, keypoints, time or animals that the definition does not state.

In unattended runs the analysis is not reported as complete until the latest
published code for each researcher definition in use passes the check.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

STATE_KEY = "rule_checks"
PENDING_KEY = "_pending_rule_checks"
MAX_SOURCE_CHARS = 60_000
MAX_DEFINITION_CHARS = 6_000

# Shown to the agent in the python_repl_tool description and used by the check.
KEYPOINT_RULES = (
    "Uncertain and missing keypoints (every analysis):\n"
    "- Confidence is the tracker's own score, not accuracy. Unusual postures (rearing, grooming, "
    "curling) lower it even when the point is right, and they are often the behaviour being scored. "
    "Low confidence alone is never a reason to remove, mask or down-weight a point; use it to choose "
    "frames to check.\n"
    "- Remove a point only with evidence from this video that it is wrong: a visual check shows it is "
    "not on the body part (including when the part is hidden), or it is physically impossible: it "
    "moves more than one body length between consecutive frames, or lies more than one body length "
    "from a neighbouring keypoint of the same animal. Never judge a point by where it lies in the "
    "arena (a rearing nose is legitimately over the wall).\n"
    "- Explicit instructions on missing values or unchanged coordinates take precedence over these "
    "defaults. If a required point is missing and the frame must fail qualification, apply that rule "
    "before grouping events. Joining events does not authorize filling coordinates.\n"
    "- Only when instructions are silent, linearly interpolate bounded gaps of up to 0.2 s in removed "
    "or untracked points. Leave other gaps missing and affected frames unscored. Report coverage per "
    "animal and per group.\n"
    "- Any other rule that removes points or frames (for example a confidence threshold): report the "
    "percent of each scored behaviour's frames it removes, per group. If it removes more than 5% of a "
    "behaviour, visually check a sample of the removed frames and use it only if most checked points "
    "are wrong."
)

REVIEW_SYSTEM = (
    "You audit analysis code against a researcher's operational definition. You do not judge whether "
    "the definition is good; you check whether the code does exactly what it states. Be literal and "
    "precise. Answer with one JSON object only."
)

REVIEW_TEMPLATE = """Researcher's definition ({term}):
<<<
{definition}
>>>

Keypoint rules the analysis must follow where the definition is silent:
<<<
{keypoint_rules}
>>>

Code (published function `{entry_point}` with its helpers):
<<<
{source}
>>>

Parameter values recorded with the published code (use them for arguments without a visible value):
{parameters}

Do this:
1. Does this code compute the behaviour this definition defines? If it does not compute it at all, set "implements_behaviour" to false and leave both lists empty.
2. Split the definition into its computable steps: each body measure or distance, the coordinate mapping and units, each threshold and comparison, each smoothing window, each instruction on missing or unchanged coordinates, and each merge or minimum-duration rule. Skip steps about how the video is tracked (which keypoints to track) and about what to report. The keypoint rules are not steps of the definition; use them only in point 3. The code may take tracked keypoint coordinates, the frame rate, the arena corners and parameter values as inputs, but everything derived from the coordinates must be computed in this code. A value passed as an argument is exact when its default, the recorded parameter value or the value in a call shown in the code matches the definition. For every step find the code that implements it and quote it. Trace every variable back to the keypoint it was computed from, whatever the variable is called.
   - "exact": same keypoints, same measure, same threshold values, same units and the same operation (a running median is not a mean). A window written as a frame count is exact when it equals the stated duration at a usual video frame rate (25 or 30 frames per second); say which in the note. Handling of array ends, the first frame, window edges or rare cases such as a point beyond two edges at a corner does not matter. When the definition can reasonably be read more than one way, any reasonable reading is exact; say which reading in the note.
   - "differs": a different keypoint, measure, threshold value, unit, window length or operation. Mark forbidden interpolation as "differs" even for a single frame. A rule joining bouts applies after frame qualification.
   - "missing": not computed in this code, including a value passed in already computed.
3. List every operation the definition does not state that changes which frames, keypoints, time periods or animals are scored for this behaviour, or that changes the values its steps use. Ignore code that only affects other measures. Classify each:
   - "allowed": follows the keypoint rules where the definition is silent (default interpolation of bounded gaps only when permitted, removing points that move more than one body length between consecutive frames or lie more than one body length from a neighbouring keypoint).
   - "note": handling of missing data consistent with the definition that removes nothing the tracker provided, for example leaving frames with a missing keypoint unscored, not bridging short gaps, or guarding against missing values.
   - "added": removes, masks or down-weights points or frames the tracker did provide, or whole time periods or animals, for example a confidence threshold, a start or end time cut, a shape, area or silhouette filter, or an outlier rule on values.

Reply with this JSON only:
{{"implements_behaviour": true, "steps": [{{"step": "...", "status": "exact", "code": "...", "note": ""}}], "removals": [{{"operation": "...", "code": "...", "class": "added", "note": ""}}]}}"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _record_event(analysis_data: dict, event: str, **fields: Any) -> None:
    try:
        from core.learning_ledger import record_learning_event

        record_learning_event(analysis_data, event, **fields)
    except Exception as exc:  # pragma: no cover - ledger is best effort
        logger.debug("rule-check ledger write failed: %s", exc)


# Researcher definitions


def researcher_definition(analysis_data: dict | None, definition_id: str) -> dict | None:
    """The binding researcher definition with this id, or None."""
    from core.lab_memory import get_override
    from core.operational_definitions import get_definition, is_binding

    wanted = str(definition_id or "").strip()
    if not wanted:
        return None
    override = get_override(analysis_data, wanted)
    if isinstance(override, dict):
        return {**override, "id": wanted, "experiment_only": True}
    item = get_definition(wanted, analysis_data=analysis_data)
    if isinstance(item, dict) and is_binding(item):
        return item
    return None


def researcher_definitions_in_use(analysis_data: dict | None) -> list[dict]:
    """Researcher definitions pinned in this experiment, plus experiment overrides."""
    from core.lab_memory import overrides, pinned_items

    found: dict[str, dict] = {}
    for definition_id in pinned_items(analysis_data, "definition"):
        item = researcher_definition(analysis_data, definition_id)
        if item:
            found[str(definition_id)] = item
    for item in overrides(analysis_data):
        if isinstance(item, dict) and item.get("id") and str(item["id"]) not in found:
            found[str(item["id"])] = {**item, "experiment_only": True}
    return list(found.values())


# Queue (filled by publish_method, emptied after the REPL call)


def queue_checks(analysis_data: dict, *, card: dict, source: str) -> int:
    """Queue a check of published code for every researcher definition it is linked to."""
    if not isinstance(analysis_data, dict) or not isinstance(card, dict):
        return 0
    queued = 0
    pending = analysis_data.setdefault(PENDING_KEY, [])
    for ref in card.get("definitions") or []:
        if not isinstance(ref, dict) or not ref.get("id"):
            continue
        definition = researcher_definition(analysis_data, str(ref["id"]))
        if not definition:
            continue
        pending.append(
            {
                "definition_id": str(ref["id"]),
                "definition_version": ref.get("version") or definition.get("version") or 1,
                "term": str(definition.get("term") or ref.get("term") or ""),
                "definition": str(definition.get("definition") or ""),
                "method_id": str(card.get("id") or ""),
                "method_version": card.get("version"),
                "entry_point": str(card.get("entry_point") or "analyze"),
                "source": str(source or ""),
                "parameters": card.get("parameters") or {},
                "source_sha256": hashlib.sha256(
                    (
                        str(source or "")
                        + json.dumps(card.get("parameters") or {}, sort_keys=True, default=str)
                    ).encode()
                ).hexdigest(),
            }
        )
        queued += 1
    return queued


def _parse_review(text: str) -> dict | None:
    from core.message_utils import extract_json_object

    parsed = extract_json_object(text or "")
    if not isinstance(parsed, dict) or "implements_behaviour" not in parsed:
        return None
    steps = [item for item in parsed.get("steps") or [] if isinstance(item, dict)]
    removals = [item for item in parsed.get("removals") or [] if isinstance(item, dict)]
    return {
        "implements_behaviour": bool(parsed.get("implements_behaviour")),
        "steps": steps,
        "removals": removals,
    }


def verdict_of(review: dict | None) -> tuple[str, list[str]]:
    """(verdict, problems) from a parsed review: pass, fail, not_applicable or error."""
    if not isinstance(review, dict):
        return "error", ["the check returned no readable result"]
    if not review.get("implements_behaviour"):
        return "not_applicable", []
    problems: list[str] = []
    for step in review.get("steps") or []:
        status = str(step.get("status") or "").strip().lower()
        if status != "exact":
            note = str(step.get("note") or "").strip()
            code = " ".join(str(step.get("code") or "").split())[:160]
            problems.append(
                f"{str(step.get('step') or 'step').strip()}: {status or 'unclear'}"
                + (f" ({note})" if note else "")
                + (f" [code: {code}]" if code else "")
            )
    for removal in review.get("removals") or []:
        if str(removal.get("class") or "").strip().lower() in ("allowed", "note"):
            continue
        note = str(removal.get("note") or "").strip()
        code = " ".join(str(removal.get("code") or "").split())[:160]
        problems.append(
            f"added removal: {str(removal.get('operation') or 'operation').strip()}"
            + (f" ({note})" if note else "")
            + (f" [code: {code}]" if code else "")
        )
    if not review.get("steps"):
        problems.append("the check found no steps of the definition in the code")
    return ("fail" if problems else "pass"), problems


def notes_of(review: dict | None) -> list[str]:
    """Non-blocking findings: missing-data handling that removes nothing the tracker provided."""
    notes: list[str] = []
    for removal in (review or {}).get("removals") or []:
        if str(removal.get("class") or "").strip().lower() == "note":
            note = str(removal.get("note") or "").strip()
            notes.append(
                str(removal.get("operation") or "operation").strip() + (f" ({note})" if note else "")
            )
    return notes


def _invoke_reviewer(analysis_data: dict, system: str, user: str) -> tuple[str, dict | None, float, str]:
    """One reviewer call with the agent's own model and runtime: (text, usage, latency, model)."""
    from langchain_core.messages import HumanMessage, SystemMessage

    from core.message_utils import extract_usage_from_ai_message, message_content_text
    from core.runtime_inference import create_runtime_llm

    model_name = str(analysis_data.get("model_option") or "")
    llm = create_runtime_llm(
        model_name or None,
        analysis_data=analysis_data,
        temperature=0,
        reasoning_effort=analysis_data.get("reasoning_effort"),
    )
    start = time.perf_counter()
    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    latency = time.perf_counter() - start
    usage = extract_usage_from_ai_message(response)
    try:
        from core.run_metrics import record_llm_call

        record_llm_call(analysis_data, model=model_name or None, latency_s=latency, usage=usage)
    except Exception:  # pragma: no cover - metrics are best effort
        logger.debug("rule-check metrics failed", exc_info=True)
    return message_content_text(getattr(response, "content", "")), usage, latency, model_name


def run_check(analysis_data: dict, item: dict, *, reviewer=None) -> dict:
    """Check one queued (definition, published code) pair and store the record."""
    user = REVIEW_TEMPLATE.format(
        term=item.get("term") or item.get("definition_id"),
        definition=str(item.get("definition") or "")[:MAX_DEFINITION_CHARS],
        keypoint_rules=KEYPOINT_RULES,
        entry_point=item.get("entry_point") or "analyze",
        source=str(item.get("source") or "")[:MAX_SOURCE_CHARS],
        parameters=json.dumps(item.get("parameters") or {}, default=str)[:4000] or "{}",
    )
    call = reviewer or _invoke_reviewer
    review, usage, latency, model, error = None, None, 0.0, "", ""
    for _attempt in range(2):
        try:
            text, usage, latency, model = call(analysis_data, REVIEW_SYSTEM, user)
            review = _parse_review(text)
            if review is not None:
                break
            error = "unreadable reply"
        except Exception as exc:  # the check must never break the analysis call
            error = f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("rule check failed: %s", error)
    verdict, problems = verdict_of(review)
    record = {
        "definition_id": item.get("definition_id"),
        "definition_version": item.get("definition_version"),
        "term": item.get("term"),
        "method_id": item.get("method_id"),
        "method_version": item.get("method_version"),
        "source_sha256": item.get("source_sha256"),
        "verdict": verdict,
        "problems": problems,
        "notes": notes_of(review),
        "review": review,
        "error": error if verdict == "error" else "",
        "model": model,
        "usage": usage,
        "latency_s": round(float(latency or 0.0), 2),
        "checked_at": _now_iso(),
    }
    analysis_data.setdefault(STATE_KEY, []).append(record)
    _record_event(
        analysis_data,
        "rule_check",
        definition_id=record["definition_id"],
        definition_version=record["definition_version"],
        method_id=record["method_id"],
        method_version=record["method_version"],
        verdict=verdict,
        problems=problems[:12],
        model=model,
    )
    return record


def process_pending(analysis_data: dict, *, reviewer=None) -> list[dict]:
    """Run every queued check (same code and definition are checked once)."""
    if not isinstance(analysis_data, dict):
        return []
    pending = analysis_data.pop(PENDING_KEY, None) or []
    done: list[dict] = []
    previous = {
        (rec.get("definition_id"), rec.get("source_sha256")): rec
        for rec in analysis_data.get(STATE_KEY) or []
        if isinstance(rec, dict) and rec.get("verdict") != "error"
    }
    for item in pending:
        if not isinstance(item, dict):
            continue
        key = (item.get("definition_id"), item.get("source_sha256"))
        if key in previous:
            # Unchanged code: the earlier result stands; record it as the latest.
            record = {
                **previous[key],
                "method_id": item.get("method_id"),
                "method_version": item.get("method_version"),
                "checked_at": _now_iso(),
                "reused": True,
            }
            analysis_data.setdefault(STATE_KEY, []).append(record)
            done.append(record)
            continue
        record = run_check(analysis_data, item, reviewer=reviewer)
        previous[key] = record
        done.append(record)
    return done


def render_results(records: list[dict]) -> str:
    """Tool-output text for the agent (empty when nothing applicable was checked)."""
    blocks: list[str] = []
    for rec in records:
        verdict = rec.get("verdict")
        if verdict == "not_applicable":
            continue
        head = (
            f"RULE_CHECK researcher's rule `{rec.get('definition_id')}` ({rec.get('term')}) "
            f"vs published method `{rec.get('method_id')}` v{rec.get('method_version')}: {str(verdict).upper()}"
        )
        notes = rec.get("notes") or []
        note_text = (
            (
                "\nNotes (not blocking; mention in the report if relevant):\n"
                + "\n".join(f"- {note}" for note in notes[:6])
            )
            if notes
            else ""
        )
        if verdict == "pass":
            blocks.append(head + ". Report the primary result from this code." + note_text)
        elif verdict == "fail":
            lines = "\n".join(f"- {problem}" for problem in (rec.get("problems") or [])[:10])
            blocks.append(
                head + "\n" + lines + "\n"
                "Make every stated step exact and remove the added removals from the primary result "
                "(keep them only as a separate sensitivity result). Rerun so the reported numbers come "
                "from the corrected code, then publish it again (same id with change_reason); it is "
                "checked again automatically." + note_text
            )
        else:
            blocks.append(
                head + f" (the check could not run: {rec.get('error') or 'unknown error'}). "
                "Say in the report that the rule check could not run."
            )
    return "\n\n".join(blocks)


def latest_checks(analysis_data: dict | None) -> dict[str, dict]:
    """Latest applicable check per definition id (by time of check)."""
    latest: dict[str, dict] = {}
    for rec in (analysis_data or {}).get(STATE_KEY) or []:
        if isinstance(rec, dict) and rec.get("verdict") != "not_applicable" and rec.get("definition_id"):
            latest[str(rec["definition_id"])] = rec
    return latest


def finalization_issues(analysis_data: dict | None) -> list[str]:
    """Blocking issues before an analysis may be reported as complete.

    Unattended runs must have published, passing code for every researcher
    definition in use. Interactive runs only block on a check that failed.
    """
    if not isinstance(analysis_data, dict):
        return []
    from core.learning_ledger import review_policy

    autonomous = review_policy(analysis_data) == "autonomous"
    latest = latest_checks(analysis_data)
    issues: list[str] = []
    for definition in researcher_definitions_in_use(analysis_data):
        definition_id = str(definition.get("id") or "")
        term = str(definition.get("term") or definition_id)
        rec = latest.get(definition_id)
        if rec is None:
            if autonomous:
                issues.append(
                    f"No published code implements the researcher's rule `{definition_id}` ({term}). Publish the "
                    "complete code from tracked keypoints to the reported values with publish_method(...), "
                    "and report the numbers from that code; it is checked against the rule."
                )
            continue
        if rec.get("verdict") == "fail":
            shown = "; ".join((rec.get("problems") or [])[:4])
            issues.append(
                f"The latest published code for the researcher's rule `{definition_id}` ({term}) does not follow "
                f"it: {shown}"
            )
    return issues


def unresolved_note(issues: list[str]) -> str:
    lines = "\n".join(f"- {issue}" for issue in issues[:6])
    return "\n\nResearcher rule check not passed (BehaveAgent):\n" + lines


__all__ = [
    "KEYPOINT_RULES",
    "PENDING_KEY",
    "STATE_KEY",
    "finalization_issues",
    "latest_checks",
    "notes_of",
    "process_pending",
    "queue_checks",
    "render_results",
    "researcher_definition",
    "researcher_definitions_in_use",
    "run_check",
    "unresolved_note",
    "verdict_of",
]
