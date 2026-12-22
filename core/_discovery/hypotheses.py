"""Construct linked hypotheses, research themes, branches and literature queries."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from core._discovery.closure import _hypothesis_closure_status
from core._discovery.config import (
    DISCOVERY_BRANCH_HYPOTHESIS_MAX,
    DISCOVERY_CONFIDENCE_LEVELS,
    DISCOVERY_EVIDENCE_NOTE_MAX_CHARS,
    DISCOVERY_HYPOTHESIS_CLOSURE_STATUSES,
    DISCOVERY_HYPOTHESIS_VERDICTS,
    DISCOVERY_INTERACTION_GOAL_MARKERS,
    DISCOVERY_LITERATURE_ABSTRACT_MAX_CHARS,
    DISCOVERY_LITERATURE_AUTHORS_MAX,
    DISCOVERY_LITERATURE_HEDGE_TOKENS,
    DISCOVERY_LITERATURE_QUERY_WORDS,
    DISCOVERY_TERMINAL_HYPOTHESIS_VERDICTS,
)
from core._discovery.evidence import _normalize_evidence_entries
from core._discovery.values import _clamp_int, _clean_text, _list_of_dicts


def _hypothesis_novelty(hypothesis: dict[str, Any]) -> int:
    return _clamp_int(hypothesis.get("novelty"), 2, minimum=1, maximum=5)


def _stable_science_id(prefix: str, text: Any) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", _clean_text(text).casefold()).strip("_")
    return f"{prefix}_{slug[:56] or 'unnamed'}"


def _normalize_research_themes(
    themes: list[dict[str, Any]],
    *,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    existing_ids = {
        _clean_text(item.get("id")).casefold()
        for item in existing or []
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    normalized: list[dict[str, Any]] = []
    seen = set(existing_ids)
    for index, item in enumerate(themes, start=1):
        entry = dict(item)
        question = _clean_text(entry.get("question"))
        theme_id = _clean_text(entry.get("id")) or _stable_science_id("theme", question or f"{index}")
        key = theme_id.casefold()
        if key in seen:
            continue
        seen.add(key)
        entry["id"] = theme_id
        entry["question"] = question
        entry["biological_scope"] = _clean_text(entry.get("biological_scope"))
        entry["rationale"] = _clean_text(entry.get("rationale"))
        entry["observation_ids"] = list(
            dict.fromkeys(
                _clean_text(value) for value in entry.get("observation_ids") or [] if _clean_text(value)
            )
        )
        priority = _clean_text(entry.get("priority")).lower()
        entry["priority"] = priority if priority in {"high", "medium", "low"} else "medium"
        normalized.append(entry)
    return normalized


def _branch_request_key(item: dict[str, Any]) -> str:
    return "|".join(
        (
            _clean_text(item.get("source_hypothesis_id")).casefold(),
            _clean_text(item.get("action")).casefold(),
            _clean_text(item.get("scientific_question")).casefold(),
        )
    )


_MATCH_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "than",
    "were",
    "was",
    "are",
    "but",
    "not",
    "nor",
    "its",
    "their",
    "across",
    "within",
    "between",
    "remains",
    "result",
    "results",
    "unresolved",
    "unexplained",
    "interval",
    "mice",
    "mouse",
    "eight",
}


def _match_tokens(text: Any) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", _clean_text(text).casefold())
        if len(token) >= 3 and token not in _MATCH_STOPWORDS
    }


def _closest_hypothesis_id(text: Any, hypotheses: list[dict[str, Any]]) -> str:
    """Pick the hypothesis an unexplained-result sentence is about.

    An explicit id in the sentence wins; otherwise the hypothesis whose claim
    and latest evidence note share the most words with it.
    """

    candidates = [item for item in hypotheses if isinstance(item, dict) and _clean_text(item.get("id"))]
    if not candidates:
        return ""
    by_key = {_clean_text(item.get("id")).casefold(): item for item in candidates}
    for value in re.findall(r"\bH\d+\b", _clean_text(text)):
        if value.casefold() in by_key:
            return _clean_text(by_key[value.casefold()].get("id"))
    words = _match_tokens(text)

    def overlap(item: dict[str, Any]) -> int:
        notes = " ".join(
            _clean_text(entry.get("note")) for entry in item.get("evidence") or [] if isinstance(entry, dict)
        )
        return len(words & _match_tokens(f"{item.get('claim')} {notes}"))

    best = max(candidates, key=overlap)
    return _clean_text(best.get("id")) if overlap(best) else ""


def _exploration_branch_candidates(
    state: dict[str, Any], *, limit: int = DISCOVERY_BRANCH_HYPOTHESIS_MAX
) -> list[dict[str, Any]]:
    """Branch requests for the exploration checkpoint, grounded in this run's results.

    Sources, taken in turn so one kind cannot crowd out the others: a
    contradicted prediction (rival), a result the director reported as
    unexplained (child), an untested discriminating prediction of a competing
    account (rival), and partially supported evidence (decompose). Inconclusive
    results are not branched: more noise does not make a better question.
    """

    hypotheses = [
        item
        for item in state.get("hypotheses") or []
        if isinstance(item, dict) and _clean_text(item.get("id"))
    ]
    by_id = {_clean_text(item.get("id")).casefold(): item for item in hypotheses}

    def canonical(text: Any) -> str:
        return " ".join(_clean_text(text).casefold().split())

    def clip(text: Any, limit_chars: int) -> str:
        value = _clean_text(text)
        return value if len(value) <= limit_chars else value[: limit_chars - 3].rstrip() + "..."

    def latest_note(hypothesis: dict[str, Any]) -> str:
        notes = [
            _clean_text(entry.get("note"))
            for entry in hypothesis.get("evidence") or []
            if isinstance(entry, dict) and _clean_text(entry.get("note"))
        ]
        return notes[-1] if notes else ""

    seen = {canonical(item.get("claim")) for item in hypotheses}
    seen.update(
        canonical(item.get("scientific_question"))
        for item in state.get("branch_requests") or []
        if isinstance(item, dict)
    )
    pools: dict[str, list[dict[str, Any]]] = {
        "contradicted": [],
        "unexplained": [],
        "blocked": [],
        "model": [],
        "mixed": [],
    }
    for hypothesis in hypotheses:
        hypothesis_id = _clean_text(hypothesis.get("id"))
        verdict = _clean_text(hypothesis.get("verdict")).lower()
        claim = clip(hypothesis.get("claim"), 240)
        if verdict == "contradicted":
            pools["contradicted"].append(
                {
                    "source_hypothesis_id": hypothesis_id,
                    "action": "rival",
                    "priority": "high",
                    "scientific_question": (
                        f"Which process accounts for the result that contradicted {hypothesis_id}: {claim}"
                    ),
                    "reason": clip(f"{hypothesis_id} was contradicted. {latest_note(hypothesis)}", 600),
                }
            )
        elif verdict in {"", "untested"} and _hypothesis_closure_status(hypothesis) == "closed_design":
            pools["blocked"].append(
                {
                    "source_hypothesis_id": hypothesis_id,
                    "action": "child",
                    "priority": "medium",
                    "scientific_question": (
                        f"A version of {hypothesis_id} that this dataset can test with the measurements, "
                        f"time resolution and declared design facts it has: {claim}"
                    ),
                    "reason": clip(
                        f"{hypothesis_id} was never tested because: "
                        f"{hypothesis.get('closure_reason') or 'its design was judged insufficient'}",
                        600,
                    ),
                }
            )
        elif verdict == "partially_supported":
            pools["mixed"].append(
                {
                    "source_hypothesis_id": hypothesis_id,
                    "action": "decompose",
                    "priority": "medium",
                    "scientific_question": (
                        f"Which component or condition carries the partial support for {hypothesis_id}: {claim}"
                    ),
                    "reason": clip(
                        f"{hypothesis_id} was partially supported. {latest_note(hypothesis)}", 600
                    ),
                }
            )
    for record in reversed(
        [item for item in state.get("rounds") or [] if isinstance(item, dict) and not item.get("kind")]
    ):
        updated = [
            _clean_text(update.get("hypothesis_id"))
            for update in record.get("evidence_updates") or []
            if isinstance(update, dict) and _clean_text(update.get("hypothesis_id")).casefold() in by_id
        ]
        if not updated:
            continue
        for text in record.get("unexplained_results") or []:
            if _clean_text(text):
                pools["unexplained"].append(
                    {
                        "source_hypothesis_id": _closest_hypothesis_id(
                            text, [by_id[value.casefold()] for value in updated]
                        )
                        or updated[0],
                        "action": "child",
                        "priority": "medium",
                        "scientific_question": f"What explains this result: {clip(text, 300)}",
                        "reason": (
                            f"The director reported this result as unexplained in round {record.get('round')}."
                        ),
                    }
                )
    decided = {"supported", "partially_supported", "not_supported", "contradicted"}
    for model in state.get("model_board") or []:
        if not isinstance(model, dict) or _clean_text(model.get("status")).lower() == "retired":
            continue
        sources = [
            _clean_text(value)
            for value in model.get("explains") or []
            if _clean_text((by_id.get(_clean_text(value).casefold()) or {}).get("verdict")).lower() in decided
        ]
        if not sources:
            continue
        for prediction in model.get("discriminating_predictions") or []:
            if not isinstance(prediction, dict):
                continue
            question = _clean_text(prediction.get("prediction"))
            this_account = _clean_text(prediction.get("if_this_account"))
            rival = _clean_text(prediction.get("if_rival"))
            if (
                prediction.get("hypothesis_id")
                or not prediction.get("testable_now")
                or not question
                or not this_account
                or not rival
                or canonical(this_account) == canonical(rival)
            ):
                continue
            pools["model"].append(
                {
                    "source_hypothesis_id": sources[0],
                    "action": "rival",
                    "priority": "medium",
                    "scientific_question": clip(question, 400),
                    "reason": clip(
                        f"Discriminating test from account {model.get('id')}: if this account, "
                        f"{this_account}; if its rival, {rival}.",
                        600,
                    ),
                }
            )
    selected: list[dict[str, Any]] = []
    order = ("contradicted", "unexplained", "blocked", "model", "mixed")
    while len(selected) < limit and any(pools[kind] for kind in order):
        for kind in order:
            while pools[kind] and len(selected) < limit:
                item = pools[kind].pop(0)
                key = canonical(item["scientific_question"])
                if key in seen:
                    continue
                seen.add(key)
                item["origin"] = "exploration_checkpoint"
                selected.append(item)
                break
    return selected


def _merge_branch_requests(
    existing: list[dict[str, Any]], incoming: list[dict[str, Any]], round_index: int
) -> list[dict[str, Any]]:
    merged = [dict(item) for item in existing if isinstance(item, dict)]
    known = {_branch_request_key(item) for item in merged}
    for raw in incoming:
        if not isinstance(raw, dict):
            continue
        entry = dict(raw)
        source = _clean_text(entry.get("source_hypothesis_id"))
        question = _clean_text(entry.get("scientific_question"))
        action = _clean_text(entry.get("action")).lower()
        if (
            not source
            or not question
            or action not in {"decompose", "child", "rival", "boundary", "generalize", "defer", "stop"}
        ):
            continue
        entry["source_hypothesis_id"] = source
        entry["action"] = action
        entry["scientific_question"] = question
        entry["reason"] = _clean_text(entry.get("reason"))
        entry["id"] = _clean_text(entry.get("id")) or (
            "branch_" + hashlib.sha256(_branch_request_key(entry).encode("utf-8")).hexdigest()[:12]
        )
        priority = _clean_text(entry.get("priority")).lower()
        entry["priority"] = priority if priority in {"high", "medium", "low"} else "medium"
        entry["status"] = "closed" if action in {"defer", "stop"} else "pending"
        entry["created_round"] = round_index
        key = _branch_request_key(entry)
        if key in known:
            continue
        known.add(key)
        merged.append(entry)
    return merged


def _ensure_hypothesis_theme_links(
    themes: list[dict[str, Any]],
    proposed: list[dict[str, Any]],
    *,
    existing_hypotheses: list[dict[str, Any]],
    pending_branches: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    theme_by_id = {
        _clean_text(item.get("id")).casefold(): item
        for item in themes
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    hypotheses_by_id = {
        _clean_text(item.get("id")).casefold(): item
        for item in [*existing_hypotheses, *proposed]
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    sole_source = (
        _clean_text(pending_branches[0].get("source_hypothesis_id")) if len(pending_branches) == 1 else ""
    )
    sole_branch_id = _clean_text(pending_branches[0].get("id")) if len(pending_branches) == 1 else ""
    branches_by_id = {
        _clean_text(item.get("id")).casefold(): item
        for item in pending_branches
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    for item in proposed:
        if not _clean_text(item.get("parent_id")) and sole_source:
            item["parent_id"] = sole_source
        if not _clean_text(item.get("origin_branch_id")) and sole_branch_id:
            item["origin_branch_id"] = sole_branch_id
        origin_branch = branches_by_id.get(_clean_text(item.get("origin_branch_id")).casefold())
        if origin_branch is not None:
            source_id = _clean_text(origin_branch.get("source_hypothesis_id"))
            if source_id:
                item["parent_id"] = source_id
                if _clean_text(origin_branch.get("action")).lower() == "rival" and not _clean_text(
                    item.get("competes_with")
                ):
                    item["competes_with"] = source_id
        parent = hypotheses_by_id.get(_clean_text(item.get("parent_id")).casefold())
        if origin_branch is not None:
            priority_rank = {"low": 0, "medium": 1, "high": 2}
            ranked_priorities = [
                _clean_text(item.get("priority")).lower(),
                "medium",
                _clean_text(origin_branch.get("priority")).lower(),
                _clean_text((parent or {}).get("priority")).lower(),
            ]
            item["priority"] = max(
                (value for value in ranked_priorities if value in priority_rank),
                key=priority_rank.get,
            )
        theme_id = _clean_text(item.get("theme_id"))
        if not theme_id and parent is not None:
            theme_id = _clean_text(parent.get("theme_id"))
        if not theme_id:
            scope = item.get("biological_process") or item.get("domain") or item.get("claim")
            theme_id = _stable_science_id("theme", scope)
        if theme_id.casefold() not in theme_by_id:
            theme = {
                "id": theme_id,
                "question": f"What biological organization underlies {_clean_text(item.get('biological_process') or item.get('claim'))}?",
                "biological_scope": _clean_text(item.get("biological_process") or item.get("domain")),
                "rationale": "Created to organize an evidence-ready atomic hypothesis.",
                "observation_ids": list(item.get("origin_observation_ids") or []),
                "priority": _clean_text(item.get("priority")).lower() or "medium",
            }
            themes.append(theme)
            theme_by_id[theme_id.casefold()] = theme
        item["theme_id"] = theme_id
    return themes, proposed


def _derive_scientific_direction_graph(state: dict[str, Any]) -> dict[str, Any]:
    """Derive visualization relations from canonical scientific ledgers."""

    nodes: dict[str, dict[str, str]] = {}
    edges: set[tuple[str, str, str]] = set()

    def node(identifier: Any, kind: str, label: Any) -> str:
        key = _clean_text(identifier)
        if key:
            nodes[key] = {"id": key, "type": kind, "label": _clean_text(label) or key}
        return key

    for item in state.get("research_themes") or []:
        node(item.get("id"), "research_theme", item.get("question"))
    for item in state.get("observations") or []:
        node(item.get("id"), "observation", item.get("observation"))
    for item in state.get("definitions") or []:
        term = _clean_text(item.get("term"))
        if term:
            node(f"definition:{term}", "operational_definition", term)
    for item in state.get("hypotheses") or []:
        hypothesis_id = node(item.get("id"), "hypothesis", item.get("claim"))
        theme_id = _clean_text(item.get("theme_id"))
        parent_id = _clean_text(item.get("parent_id"))
        rival_id = _clean_text(item.get("competes_with"))
        if hypothesis_id and theme_id:
            edges.add((theme_id, hypothesis_id, "contains"))
        if hypothesis_id and parent_id:
            edges.add((parent_id, hypothesis_id, "branches_to"))
        if hypothesis_id and rival_id:
            edges.add((hypothesis_id, rival_id, "competes_with"))
        for upstream_id in item.get("depends_on_hypotheses") or []:
            if hypothesis_id and _clean_text(upstream_id):
                edges.add((hypothesis_id, _clean_text(upstream_id), "depends_on"))
        for observation_id in item.get("origin_observation_ids") or []:
            if hypothesis_id and _clean_text(observation_id):
                edges.add((_clean_text(observation_id), hypothesis_id, "motivates"))
    for item in state.get("analysis_tasks") or []:
        task_id = node(item.get("id"), "analysis_task", item.get("question"))
        for hypothesis_id in item.get("hypothesis_ids") or []:
            if task_id and _clean_text(hypothesis_id):
                edges.add((_clean_text(hypothesis_id), task_id, "tested_by"))
        for term in item.get("definition_terms") or []:
            definition_id = f"definition:{_clean_text(term)}"
            if task_id and _clean_text(term):
                edges.add((definition_id, task_id, "used_by"))
    for item in state.get("model_board") or []:
        model_id = node(item.get("id"), "scientific_model", item.get("account"))
        for hypothesis_id in item.get("explains") or []:
            if model_id and _clean_text(hypothesis_id):
                edges.add((model_id, _clean_text(hypothesis_id), "explains"))
        for hypothesis_id in item.get("depends_on_hypotheses") or []:
            if model_id and _clean_text(hypothesis_id):
                edges.add((model_id, _clean_text(hypothesis_id), "requires"))
    return {
        "nodes": list(nodes.values()),
        "edges": [
            {"source": source, "target": target, "type": kind}
            for source, target, kind in sorted(edges)
            if source in nodes and target in nodes
        ],
    }


def _normalize_hypotheses(hypotheses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ids = {
        _clean_text(item.get("id")).lower()
        for item in hypotheses
        if isinstance(item, dict) and _clean_text(item.get("id"))
    }
    normalized: list[dict[str, Any]] = []
    for item in hypotheses:
        entry = dict(item)
        # Executable work belongs exclusively to the analysis-planning role.
        # Do not retain legacy monolithic prompts in live hypothesis state.
        entry.pop("analysis_prompt", None)
        legacy_grounding = _clean_text(entry.pop("grounded_in", ""))
        legacy_importance = entry.pop("importance", None)
        legacy_testability = entry.pop("testability", None)
        entry.pop("prior_driven", None)
        entry["novelty"] = _hypothesis_novelty(entry)
        entry["scientific_importance"] = _clamp_int(
            entry.get("scientific_importance", legacy_importance),
            3,
            minimum=1,
            maximum=5,
        )
        entry["explanatory_scope"] = _clamp_int(entry.get("explanatory_scope"), 3, minimum=1, maximum=5)
        entry["discriminating_power"] = _clamp_int(entry.get("discriminating_power"), 3, minimum=1, maximum=5)
        entry["feasibility"] = _clamp_int(
            entry.get("feasibility", legacy_testability), 3, minimum=1, maximum=5
        )
        entry["assay"] = _clean_text(entry.get("assay"))
        entry["domain"] = _clean_text(entry.get("domain"))
        entry["contrasted_factors"] = list(
            dict.fromkeys(
                _clean_text(value) for value in entry.get("contrasted_factors") or [] if _clean_text(value)
            )
        )
        alignment = _clean_text(entry.get("goal_alignment")).lower()
        entry["goal_alignment"] = alignment if alignment in {"primary", "context"} else ""
        level = _clean_text(entry.get("level")).lower()
        if level == "descriptive":
            # Saved-state migration only. New role output cannot emit the old
            # metric-led descriptive level.
            level = "primary"
        entry["level"] = (
            level
            if level in {"primary", "integrative", "mechanistic", "creative", "technical"}
            else "primary"
        )
        entry["biological_process"] = _clean_text(entry.get("biological_process") or entry.get("domain"))
        entry["scientific_rationale"] = _clean_text(entry.get("scientific_rationale") or legacy_grounding)
        allowed_sources = {
            "experiment_design",
            "assay_knowledge",
            "literature",
            "data_observation",
            "general_biology",
            "common_reasoning",
            "creative_synthesis",
        }
        entry["source_basis"] = list(
            dict.fromkeys(
                source
                for source in (_clean_text(value).lower() for value in entry.get("source_basis") or [])
                if source in allowed_sources
            )
        )
        if not entry["source_basis"] and legacy_grounding:
            entry["source_basis"] = ["data_observation"]
        for field in (
            "theory_basis",
            "literature_connections",
            "alternative_explanations",
            "required_modalities",
        ):
            entry[field] = list(
                dict.fromkeys(_clean_text(value) for value in entry.get(field) or [] if _clean_text(value))
            )
        entry["data_motivation"] = _clean_text(entry.get("data_motivation") or legacy_grounding)
        entry["falsifying_result"] = _clean_text(entry.get("falsifying_result"))
        entry["interpretation_limits"] = _clean_text(entry.get("interpretation_limits"))
        predictions: list[dict[str, Any]] = []
        for prediction in _list_of_dicts(entry.get("predictions")):
            prediction_text = _clean_text(prediction.get("prediction"))
            if not prediction_text:
                continue
            predictions.append(
                {
                    "prediction": prediction_text,
                    "expected_pattern": _clean_text(prediction.get("expected_pattern")),
                    "falsifying_pattern": _clean_text(prediction.get("falsifying_pattern")),
                    "modalities": list(
                        dict.fromkeys(
                            _clean_text(modality)
                            for modality in prediction.get("modalities") or []
                            if _clean_text(modality)
                        )
                    ),
                }
            )
        # Saved compound hypotheses are migrated to their first declared
        # primary prediction. New structured role output is rejected unless it
        # is atomic, so compound behavior cannot re-enter live runs.
        entry["predictions"] = predictions[:1]
        entry["theme_id"] = _clean_text(entry.get("theme_id"))
        entry["parent_id"] = _clean_text(entry.get("parent_id"))
        origin = _clean_text(entry.get("origin")).lower()
        entry["origin"] = (
            origin
            if origin
            in {
                "a_priori",
                "landscape_generated",
                "round_generated",
                "literature_generated",
            }
            else "landscape_generated"
        )
        entry["origin_observation_ids"] = list(
            dict.fromkeys(
                _clean_text(value)
                for value in entry.get("origin_observation_ids") or []
                if _clean_text(value)
            )
        )
        entry["origin_branch_id"] = _clean_text(entry.get("origin_branch_id"))
        entry["analysis_count"] = _clamp_int(entry.get("analysis_count"), 0, minimum=0)
        entry["decisive_evidence_count"] = _clamp_int(entry.get("decisive_evidence_count"), 0, minimum=0)
        estimand_type = _clean_text(entry.get("estimand_type")).lower()
        entry["estimand_type"] = (
            estimand_type
            if estimand_type
            in {
                "main_effect",
                "interaction",
                "condition_stratified",
                "within_condition",
                "descriptive",
                "technical",
            }
            else ("technical" if entry["level"] == "technical" else "within_condition")
        )
        verdict = _clean_text(entry.get("verdict")).lower()
        legacy_verdicts = {"undecided": "untested", "refuted": "contradicted"}
        verdict = legacy_verdicts.get(verdict, verdict)
        entry["verdict"] = verdict if verdict in DISCOVERY_HYPOTHESIS_VERDICTS else "untested"
        closure_status = _clean_text(entry.get("closure_status")).lower()
        entry["closure_status"] = (
            closure_status
            if closure_status in DISCOVERY_HYPOTHESIS_CLOSURE_STATUSES
            else ("closed_evidence" if entry["verdict"] in DISCOVERY_TERMINAL_HYPOTHESIS_VERDICTS else "open")
        )
        entry["closure_reason"] = _clean_text(entry.get("closure_reason"))
        confidence = _clean_text(entry.get("confidence")).lower()
        entry["confidence"] = confidence if confidence in DISCOVERY_CONFIDENCE_LEVELS else "low"
        entry["evidence"] = _normalize_evidence_entries(entry.get("evidence"))
        competes_with = _clean_text(entry.get("competes_with"))
        own_id = _clean_text(entry.get("id")).lower()
        if competes_with.lower() not in ids or competes_with.lower() == own_id:
            competes_with = ""
        entry["competes_with"] = competes_with
        raw_dependencies = entry.get("depends_on_hypotheses")
        if isinstance(raw_dependencies, str):
            raw_dependencies = [raw_dependencies]
        entry["depends_on_hypotheses"] = list(
            dict.fromkeys(_clean_text(value) for value in raw_dependencies or [] if _clean_text(value))
        )
        entry["discriminating_prediction"] = _clean_text(entry.get("discriminating_prediction"))
        entry["literature_query"] = " ".join(
            _clean_text(entry.get("literature_query")).split()[:DISCOVERY_LITERATURE_QUERY_WORDS]
        )
        normalized.append(entry)
    return normalized


def _hypothesis_goal_coverage_issues(goal: str, hypotheses: list[dict[str, Any]]) -> list[str]:
    """Require estimands explicitly demanded by a general-vs-specific goal."""

    normalized_goal = _clean_text(goal).casefold()
    asks_general_vs_specific = (
        "general" in normalized_goal
        and any(
            token in normalized_goal
            for token in ("condition", "context", "cohort", "environment", "session", "task")
        )
        and any(
            token in normalized_goal for token in ("distinguish", "separate", "specific", "versus", " vs ")
        )
    )
    asks_interaction = any(token in normalized_goal for token in DISCOVERY_INTERACTION_GOAL_MARKERS)
    if not (asks_general_vs_specific or asks_interaction):
        return []
    estimands = {
        _clean_text(item.get("estimand_type")).lower() for item in hypotheses if isinstance(item, dict)
    }
    issues: list[str] = []
    if "main_effect" not in estimands:
        issues.append("missing_main_effect_hypothesis")
    if "interaction" not in estimands:
        issues.append("missing_interaction_hypothesis")
    return issues


_GOAL_FACTOR_GENERIC_WORDS = {
    "animal",
    "animals",
    "absent",
    "baseline",
    "behavior",
    "behaviour",
    "condition",
    "control",
    "group",
    "level",
    "mouse",
    "mice",
    "phase",
    "present",
    "session",
    "trial",
    "video",
}


def _factor_tokens(value: Any) -> str:
    return " ".join(_clean_text(value).casefold().replace("_", " ").replace("-", " ").split())


def _literature_result_record(item: dict[str, Any]) -> dict[str, Any]:
    """Keep useful provenance and abstracts while bounding role payload size."""
    abstract = _clean_text(item.get("abstract"))
    record: dict[str, Any] = {
        "title": _clean_text(item.get("title")),
        "year": item.get("year"),
        "snippet": _clean_text(item.get("snippet"))[:DISCOVERY_EVIDENCE_NOTE_MAX_CHARS],
        "authors": [_clean_text(author) for author in item.get("authors") or [] if _clean_text(author)][
            :DISCOVERY_LITERATURE_AUTHORS_MAX
        ],
        "journal_info": _clean_text(item.get("journal_info")),
        "doi": _clean_text(item.get("doi")),
        "doi_link": _clean_text(item.get("doi_link")),
        "pmid": _clean_text(item.get("pmid")),
        "pmcid": _clean_text(item.get("pmcid")),
        "link": _clean_text(item.get("link")),
        "pdf_link": _clean_text(item.get("pdf_link")),
        "cited_by_count": _clamp_int(item.get("cited_by_count"), 0, minimum=0),
        "cited_by_link": _clean_text(item.get("cited_by_link")),
        "publication_type": _clean_text(item.get("publication_type")),
        "metadata_source": _clean_text(item.get("metadata_source")) or "google_scholar",
        "abstract": abstract[:DISCOVERY_LITERATURE_ABSTRACT_MAX_CHARS],
        "abstract_source": _clean_text(item.get("abstract_source")),
        "abstract_truncated": len(abstract) > DISCOVERY_LITERATURE_ABSTRACT_MAX_CHARS,
    }
    return record


def _literature_query(hypothesis: dict[str, Any]) -> str:
    explicit = _clean_text(hypothesis.get("literature_query"))
    if explicit:
        return " ".join(explicit.split()[:DISCOVERY_LITERATURE_QUERY_WORDS])
    words = _clean_text(hypothesis.get("claim")).split()
    while words:
        token = words[0].strip(".,;:!?\"'()[]-—–").lower()
        if token and token not in DISCOVERY_LITERATURE_HEDGE_TOKENS:
            break
        words.pop(0)
    return " ".join(words[:DISCOVERY_LITERATURE_QUERY_WORDS])


def _scope_literature_queries(scope_map: dict[str, Any]) -> list[str]:
    candidates: list[str] = []
    candidates.extend(_clean_text(item) for item in scope_map.get("literature_queries") or [])
    for assay in _list_of_dicts(scope_map.get("assays")):
        for domain in _list_of_dicts(assay.get("domains")):
            candidates.append(_clean_text(domain.get("literature_query")))
    return list(
        dict.fromkeys(
            " ".join(query.split()[:DISCOVERY_LITERATURE_QUERY_WORDS]) for query in candidates if query
        )
    )


def _select_hypotheses_for_literature_check(
    hypotheses: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    priority_rank = {"high": 0, "medium": 1, "low": 2}
    candidates = []
    for item in hypotheses:
        if not isinstance(item, dict) or not _clean_text(item.get("claim")):
            continue
        if isinstance(item.get("literature_check"), dict):
            continue
        verdict = _clean_text(item.get("verdict")).lower() or "untested"
        if verdict not in {"supported", "partially_supported", "untested"}:
            continue
        candidates.append(item)

    def rank(item: dict[str, Any]) -> tuple[int, ...]:
        verdict = _clean_text(item.get("verdict")).lower()
        priority = priority_rank.get(_clean_text(item.get("priority")).lower(), 1)
        return (
            0 if verdict in {"supported", "partially_supported"} else 1,
            priority,
            -_clamp_int(item.get("scientific_importance"), 3, minimum=1, maximum=5),
            -_clamp_int(item.get("explanatory_scope"), 3, minimum=1, maximum=5),
            -_clamp_int(item.get("discriminating_power"), 3, minimum=1, maximum=5),
            -_clamp_int(item.get("feasibility"), 3, minimum=1, maximum=5),
            -_hypothesis_novelty(item),
        )

    candidates.sort(key=rank)
    return candidates[:limit]
