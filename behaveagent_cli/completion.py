"""Runtime-aware slash-command completion inventories."""

from __future__ import annotations

import os
import shlex
from typing import Any, Callable, Sequence

from behaveagent_cli.commands import CompletionCandidate
from core.llm import OPENAI_SELECTABLE_MODELS
from core.runtime_settings import setting_specs


def mention_completion_candidates(
    text_before_cursor: str,
    inventory: dict[str, str],
) -> list[CompletionCandidate]:
    """Complete the active ``@`` reference in a normal chat prompt."""
    text = str(text_before_cursor or "")
    if not text or text.startswith("/"):
        return []
    at_index = text.rfind("@")
    if at_index < 0 or (at_index > 0 and not text[at_index - 1].isspace()):
        return []
    fragment = text[at_index + 1 :]
    if fragment.startswith('"'):
        query = fragment[1:]
        if '"' in query:
            return []
    else:
        if any(char.isspace() for char in fragment):
            return []
        query = fragment
    query_key = query.casefold()
    candidates: list[CompletionCandidate] = []
    for name, description in sorted(
        inventory.items(),
        key=lambda item: item[0].casefold(),
    ):
        if query_key and query_key not in name.casefold():
            continue
        mention = f'@"{name}"' if any(char.isspace() for char in name) else f"@{name}"
        candidates.append(
            CompletionCandidate(
                text=f"{mention} ",
                start_position=at_index - len(text),
                description=str(description or "experiment path"),
            )
        )
    return candidates


def path_completion_fragment(text_before_cursor: str) -> str | None:
    """Return the active filesystem argument fragment, when applicable."""
    text = str(text_before_cursor or "")
    if not text.startswith("/") or text.startswith("//"):
        return None
    body = text[1:]
    tokens = body.split()
    if not tokens:
        return None
    ended_with_space = bool(body) and body[-1].isspace()
    if len(tokens) == 1 and not ended_with_space:
        return None
    argument_index = len(tokens) - 1 if ended_with_space else max(0, len(tokens) - 2)
    command = tokens[0].lower()
    is_path = (
        (command in {"add", "load", "save", "video", "open", "frame"} and argument_index == 0)
        or (
            command == "review" and len(tokens) >= 2 and tokens[1].lower() == "import" and argument_index >= 2
        )
        or (command == "approve" and argument_index >= 1)
    )
    if not is_path:
        return None
    return "" if ended_with_space else tokens[-1]


def build_runtime_completion_options(
    text_before_cursor: str,
    *,
    settings: Any,
    experiment_manager: Any,
    analysis_data: dict[str, Any],
    review_loader: Callable[[], list[dict[str, Any]]],
    last_artifacts: Sequence[dict[str, Any]],
    resolved_codex_model: str = "",
    codex_models: dict[str, str] | None = None,
) -> dict[tuple[str, ...], dict[str, str]]:
    """Return finite choices from the active runtime and experiment."""
    options: dict[tuple[str, ...], dict[str, str]] = {}
    body = str(text_before_cursor or "")[1:].lstrip()
    requested_command = body.split(None, 1)[0].lower() if body else ""

    def add(
        paths: tuple[tuple[str, ...], ...],
        values: dict[str, str],
    ) -> None:
        if not values:
            return
        for path in paths:
            if requested_command and path[0] != requested_command:
                continue
            options.setdefault(path, {}).update(values)

    settings_values = settings.as_dict()
    provider_models: dict[str, dict[str, str]] = {
        "openai": {model_id: "Current OpenAI model" for model_id in OPENAI_SELECTABLE_MODELS},
        "anthropic": {},
        "google": {},
    }
    configured_models: dict[str, str] = dict(provider_models["openai"])
    for key, provider, label in (
        ("model/current", "", "Current Direct API model"),
        ("model/openai", "openai", "Configured OpenAI model"),
        ("model/anthropic", "anthropic", "Configured Anthropic model"),
        ("model/google", "google", "Configured Google model"),
    ):
        model_id = str(settings_values.get(key) or "").strip()
        if model_id:
            configured_models[model_id] = label
            if provider:
                provider_models[provider][model_id] = label
    add((("model",), ("model", "use")), configured_models)
    for provider in ("openai", "anthropic", "google"):
        add((("model", "default", provider),), provider_models[provider])
    add(
        (("model", "default", "seed-vl"),),
        {
            value: "Configured SEED-VL model"
            for value in [str(os.getenv("SEED_VL_VERSION") or "").strip()]
            if value
        },
    )
    add(
        (("model", "default", "image"),),
        {
            value: "Configured PaintPoint image model"
            for value in [str(os.getenv("GEMINI_IMAGE_MODEL") or "").strip()]
            if value
        },
    )
    available_codex_models = {model_id: "Current OpenAI model" for model_id in OPENAI_SELECTABLE_MODELS}
    available_codex_models.update(codex_models or {})
    configured_codex = str(settings_values.get("codex/model") or "").strip()
    resolved_codex = str(resolved_codex_model or "").strip()
    if configured_codex:
        available_codex_models.setdefault(
            configured_codex,
            "Configured Codex model",
        )
    if resolved_codex:
        available_codex_models.setdefault(
            resolved_codex,
            "Resolved Codex model",
        )
    add((("runtime", "model"),), available_codex_models)

    if requested_command in {"", "experiment"}:
        try:
            add(
                (("experiment", "use"),),
                {
                    str(item["id"]): str(item.get("name") or item["id"])
                    for item in experiment_manager.list_experiments()
                },
            )
        except Exception:
            pass

    specs = setting_specs()
    add(
        (
            ("settings", "get"),
            ("settings", "set"),
            ("settings", "reset"),
        ),
        {key: spec.description for key, spec in specs.items()},
    )
    add(
        (("settings", "reset"),),
        {spec.category: f"Reset all {spec.category} settings" for spec in specs.values()},
    )
    for key, spec in specs.items():
        choices = tuple(spec.choices or ())
        if not choices and spec.value_type is bool:
            choices = (True, False)
        add(
            (("settings", "set", key.lower()),),
            {
                (str(value).lower() if isinstance(value, bool) else str(value)): f"Set {key}"
                for value in choices
            },
        )

    if requested_command in {"", "tools"}:
        try:
            from tools.tool_catalog import TOOL_CATALOG

            tools = {str(item["key"]): str(item.get("description") or "") for item in TOOL_CATALOG}
            add((("tools", "enable"), ("tools", "disable")), tools)
        except Exception:
            pass

    if requested_command in {"", "video", "frame"}:
        videos: dict[str, str] = {}
        for name, item in ((analysis_data.get("video_metadata") or {}).get("videos") or {}).items():
            if not isinstance(item, dict):
                continue
            path = str(item.get("path") or "").strip()
            if path:
                videos[shlex.quote(path)] = f"Registered video: {name}"
        add((("video",), ("frame",)), videos)

    if requested_command in {"", "review", "approve", "reject"}:
        try:
            reviews = {
                str(item["id"]): (f"{item.get('action_type', 'review')} · {item.get('status', '')}")
                for item in review_loader()
            }
            add(
                (
                    ("review", "status"),
                    ("review", "open"),
                    ("review", "sheet"),
                    ("review", "import"),
                    ("approve",),
                    ("reject",),
                ),
                reviews,
            )
        except Exception:
            pass

    if requested_command in {"", "skills", "protocols"}:
        try:
            from core.skill_library import list_skills

            for command, setting_key, seed_defaults in (
                ("skills", "paths/skills", True),
                ("protocols", "paths/protocols", False),
            ):
                if requested_command and requested_command != command:
                    continue
                items = list_skills(
                    settings.get(setting_key),
                    seed_defaults=seed_defaults,
                )
                values = {
                    str(item.get("id") or ""): str(item.get("title") or "")
                    for item in items
                    if str(item.get("id") or "").strip()
                }
                add(
                    tuple(
                        (command, action)
                        for action in (
                            "show",
                            "set",
                            "enable",
                            "disable",
                            "accept",
                            "reject",
                            "delete",
                        )
                    ),
                    values,
                )
        except Exception:
            pass

    if requested_command in {"", "definitions"}:
        try:
            from core.operational_definitions import list_definitions

            definitions = {
                str(item.get("id") or ""): str(item.get("term") or "")
                for item in list_definitions(
                    analysis_data=analysis_data,
                    library_dir=settings.get("paths/operational_definitions"),
                    include_nonaccepted=True,
                )
                if str(item.get("id") or "").strip()
            }
            add(
                tuple(("definitions", action) for action in ("show", "set", "status", "delete")),
                definitions,
            )
        except Exception:
            pass

    if requested_command in {"", "tracking-models"}:
        try:
            from tools.interactive.tracking_model_library import (
                list_model_cards,
            )

            tracking_models = {
                str(item.get("id") or ""): str(
                    item.get("display_name") or item.get("title") or item.get("description") or ""
                )
                for item in list_model_cards(analysis_data)
                if str(item.get("id") or "").strip()
            }
            add(
                tuple(
                    ("tracking-models", action)
                    for action in (
                        "show",
                        "set",
                        "enable",
                        "disable",
                        "delete",
                    )
                ),
                tracking_models,
            )
        except Exception:
            pass

    if requested_command in {"", "artifacts"}:
        try:
            from core.artifact_registry import build_artifact_registry

            artifacts = build_artifact_registry(analysis_data)
            add(
                (("artifacts",),),
                {
                    str(item.get("kind") or ""): "Artifact kind"
                    for item in artifacts
                    if str(item.get("kind") or "").strip()
                },
            )
        except Exception:
            pass
    add(
        (("open",),),
        {
            str(index): str(item.get("label") or item.get("path") or "")
            for index, item in enumerate(last_artifacts, start=1)
        },
    )
    return options


__all__ = [
    "build_runtime_completion_options",
    "mention_completion_candidates",
    "path_completion_fragment",
]
