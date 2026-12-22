"""Slash-command parsing and discoverable command metadata."""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from difflib import get_close_matches
from typing import Mapping

from core._discovery.config import DISCOVERY_PROFILES, discovery_profile_summary

COMMAND_HELP = {
    "help": "Show commands, or `/help <command>` for details.",
    "model": ("Show/select the session LLM or set provider defaults and reasoning."),
    "runtime": ("Choose Direct API or Codex Subscription; manage ChatGPT sign-in."),
    "reasoning": "Set reasoning effort: `/reasoning low|medium|high|xhigh`.",
    "settings": "List/get/search/set/reset every runtime setting.",
    "tools": "List, enable, or disable optional agent tools.",
    "experiment": "List, create, switch, or show experiments.",
    "save": "Save the current conversation: `/save [PATH]`.",
    "load": "Load a saved conversation: `/load PATH`.",
    "resume": "Reload this experiment's autosave.",
    "add": "Copy and register a video or data file: `/add PATH`.",
    "files": "List registered experiment videos and data files.",
    "video": "Show/set/open the active video: `/video [PATH]`.",
    "frame": "Extract and open a frame: `/frame [VIDEO] [FRAME_INDEX]`.",
    "artifacts": "List generated artifacts: `/artifacts [KIND]`.",
    "open": "Open a numbered artifact or path in a detached viewer.",
    "reviews": "List persistent pending/finished review jobs.",
    "review": "Inspect/open/contact-sheet/import an anchor or pointing review.",
    "approve": "Approve a review, unchanged unless correction paths are supplied.",
    "reject": "Reject a review and cancel that pending continuation.",
    "discovery": (
        "Start bounded Discovery Mode: "
        "`/discovery [medium|high|max|ultimate] [--parallel 1..6|--serial] "
        "[--dataset-memory|--fresh] [--resume RUN_DIR] "
        "[--confirm-goal-change] [GOAL]`."
    ),
    "skills": "List/show/create/edit/enable/review/delete reusable skills.",
    "protocols": ("List/show/create/edit/enable/review/delete reusable protocols."),
    "definitions": "List/search/create/edit/status/delete operational definitions.",
    "tracking-models": ("List/show/edit/enable/disable/delete saved BehaveAgent tracking models."),
    "jobs": "Show the active job and queued prompts.",
    "status": "Show experiment, model, active video, gate, and job status.",
    "cancel": "Cooperatively cancel the active agent/GPU job.",
    "skip": "Request that tracking skip the current video.",
    "history": "Show compact conversation history.",
    "clear": "Clear terminal output; `/clear conversation` clears chat state.",
    "quit": "Save and exit. Alias: `/exit`.",
}

# Order and headings of the `/help` overview.
COMMAND_GROUPS: dict[str, tuple[str, ...]] = {
    "Experiment and files": ("experiment", "add", "files", "video", "frame", "artifacts", "open"),
    "Analysis": ("discovery", "status", "jobs", "cancel", "skip", "history"),
    "Reviews": ("reviews", "review", "approve", "reject"),
    "Libraries": ("definitions", "tracking-models", "skills", "protocols"),
    "Model and settings": ("model", "runtime", "reasoning", "tools", "settings"),
    "Session": ("save", "load", "resume", "clear", "help", "quit"),
}

# One-line texts for the overview, where the full help text is too long.
COMMAND_SUMMARIES: dict[str, str] = {
    "discovery": "Explore a question across several analyses.",
    "model": "Show or choose the language model.",
    "runtime": "Choose Direct API or Codex, and sign in to Codex.",
    "reasoning": "Show or set the reasoning effort.",
    "settings": "Find, show, change or reset settings.",
    "tools": "Turn agent tools on or off.",
    "reviews": "List reviews that wait for you, and past ones.",
    "review": "Open, print or import one review.",
    "approve": "Approve a review.",
    "reject": "Reject a review and cancel its continuation.",
    "video": "Show, choose or open the active video.",
    "frame": "Extract and open one frame.",
    "artifacts": "List plots, tables and other outputs.",
    "open": "Open an output by number or path.",
    "add": "Add a video or data file.",
    "files": "List the videos and data files.",
    "save": "Save the conversation.",
    "load": "Load a saved conversation.",
    "skills": "Manage reusable skills.",
    "protocols": "Manage reusable protocols.",
    "definitions": "Manage operational definitions.",
    "tracking-models": "Manage saved tracking models.",
    "cancel": "Stop the running job (also Ctrl-C).",
    "skip": "Skip the video being tracked.",
    "status": "Show experiment, model and running job.",
    "history": "Show the conversation in short form.",
    "clear": "Clear the screen or the conversation.",
    "help": "Show this list, or details for one command.",
}

COMMAND_EXAMPLES: dict[str, tuple[str, ...]] = {
    "add": ('/add "/data/session 01.mp4"',),
    "approve": ("/approve", "/approve REVIEW_ID"),
    "definitions": ("/definitions list", "/definitions search rearing"),
    "discovery": (
        '/discovery medium "How does center occupancy change across sessions?"',
        "/discovery --resume RUN_DIR",
    ),
    "experiment": ("/experiment list", "/experiment new open_field", "/experiment use open_field"),
    "frame": ("/frame 1500", '/frame "session 01.mp4" 1500'),
    "model": ("/model list", "/model use MODEL_ID"),
    "review": ("/review open REVIEW_ID", "/review sheet REVIEW_ID"),
    "runtime": ("/runtime status", "/runtime codex"),
    "settings": ("/settings search tracking", "/settings set review/policy autonomous"),
    "tools": ("/tools", "/tools disable google_scholar_search"),
    "tracking-models": ("/tracking-models list", "/tracking-models show MODEL_ID"),
    "video": ("/video", '/video "session 01.mp4"'),
}

_DISCOVERY_RUN_OPTIONS = {
    "--parallel": "Override concurrent analyses for this run (1–6).",
    "--serial": "Run analyses one at a time for this run.",
    "--dataset-memory": "Continue from prior Discovery runs on this dataset.",
    "--fresh": "Run independently without prior-run directions or findings.",
    "--resume": "Resume the durable state in a Discovery run directory.",
    "--confirm-goal-change": "Explicitly approve replacing a resumed run's goal.",
}
_DISCOVERY_PARALLEL_VALUES = {
    "1": "Serial execution.",
    "2": "Run up to two analyses concurrently.",
    "3": "Run up to three analyses concurrently (default).",
    "4": "Run up to four analyses concurrently.",
    "5": "Run up to five analyses concurrently.",
    "6": "Run up to six analyses concurrently.",
}

COMMAND_ARGUMENT_OPTIONS: dict[tuple[str, ...], dict[str, str]] = {
    ("help",): {name: description for name, description in COMMAND_HELP.items()},
    ("model",): {
        "list": "Show the active model and provider defaults.",
        "use": "Select the primary model for this session.",
        "default": "Set a provider's default model.",
        "reasoning": "Show or change reasoning effort.",
    },
    ("runtime",): {
        "status": "Show the selected runtime and Codex account status.",
        "direct": "Use provider APIs with per-use billing.",
        "codex": "Use the connected ChatGPT/Codex subscription.",
        "login": "Connect a ChatGPT account for Codex Subscription.",
        "logout": "Sign the Codex CLI out of its current account.",
        "models": "List models available to the Codex subscription.",
        "model": "Set the Codex subscription model id.",
    },
    ("runtime", "model"): {
        "default": "Use the default model selected by Codex.",
    },
    ("model", "default"): {
        "openai": "Set the OpenAI default.",
        "anthropic": "Set the Anthropic default.",
        "google": "Set the Google default.",
        "seed-vl": "Set the SEED-VL grounding model.",
        "image": "Set the PaintPoint image model.",
    },
    ("model", "reasoning"): {
        "low": "Low reasoning effort.",
        "medium": "Medium reasoning effort.",
        "high": "High reasoning effort.",
        "xhigh": "Extra-high reasoning effort.",
    },
    ("reasoning",): {
        "low": "Low reasoning effort.",
        "medium": "Medium reasoning effort.",
        "high": "High reasoning effort.",
        "xhigh": "Extra-high reasoning effort.",
    },
    ("settings",): {
        "list": "List adjustable settings.",
        "search": "Search setting keys and descriptions.",
        "get": "Show one setting and its source.",
        "set": "Set a session or global value.",
        "reset": "Reset a key, category, or all settings.",
        "secrets": "Show provider-secret status.",
        "secret": "Set or clear a provider secret.",
    },
    ("settings", "secret"): {
        "set": "Securely set a provider secret.",
        "clear": "Clear a provider secret.",
    },
    ("settings", "secret", "set"): {
        "openai": "Set the OpenAI API secret.",
        "anthropic": "Set the Anthropic API secret.",
        "google": "Set the Google API secret.",
        "seed-vl": "Set the SEED-VL API secret.",
        "serp": "Set the search API secret.",
    },
    ("settings", "secret", "clear"): {
        "openai": "Clear the OpenAI API secret.",
        "anthropic": "Clear the Anthropic API secret.",
        "google": "Clear the Google API secret.",
        "seed-vl": "Clear the SEED-VL API secret.",
        "serp": "Clear the search API secret.",
    },
    ("settings", "reset"): {
        "all": "Reset all settings in the selected scope.",
    },
    ("settings", "reset", "*"): {
        "--global": "Reset the global value.",
    },
    ("settings", "set", "*", "*"): {
        "--global": "Save this value globally.",
    },
    ("tools",): {
        "list": "List available agent tools.",
        "enable": "Enable a tool or all tools.",
        "disable": "Disable a tool or all tools.",
    },
    ("tools", "enable"): {"all": "Enable every optional tool."},
    ("tools", "disable"): {"all": "Disable every optional tool."},
    ("tools", "enable", "*"): {
        "--global": "Enable globally.",
    },
    ("tools", "disable", "*"): {
        "--global": "Disable globally.",
    },
    ("experiment",): {
        "show": "Show the active experiment.",
        "list": "List experiments.",
        "new": "Create and enter an experiment.",
        "use": "Switch to an experiment.",
    },
    ("discovery",): {
        **{name: f"Profile: {discovery_profile_summary(name)}." for name in DISCOVERY_PROFILES},
        **_DISCOVERY_RUN_OPTIONS,
    },
    ("discovery", "--parallel"): _DISCOVERY_PARALLEL_VALUES,
    **{
        ("discovery", profile): dict(_DISCOVERY_RUN_OPTIONS)
        for profile in ("medium", "high", "max", "ultimate")
    },
    **{
        ("discovery", profile, "--parallel"): dict(_DISCOVERY_PARALLEL_VALUES)
        for profile in ("medium", "high", "max", "ultimate")
    },
    ("reviews",): {
        "pending": "Show pending reviews.",
        "open": "Show open reviews.",
        "approved": "Show approved reviews.",
        "resuming": "Show reviews being resumed.",
        "resumed": "Show completed reviews.",
        "rejected": "Show rejected reviews.",
        "failed": "Show recoverable failed reviews.",
    },
    ("review",): {
        "status": "Inspect a review manifest.",
        "open": "Open an anchor review.",
        "sheet": "Render and open a contact sheet.",
        "import": "Import corrected anchor coordinates.",
    },
    ("skills",): {
        "list": "List reusable skills.",
        "drafts": "List skill drafts.",
        "show": "Show one skill.",
        "create": "Create a skill.",
        "set": "Edit a skill field.",
        "enable": "Enable a skill.",
        "disable": "Disable a skill.",
        "accept": "Accept a draft.",
        "reject": "Reject a draft.",
        "delete": "Delete a skill.",
    },
    ("protocols",): {
        "list": "List reusable protocols.",
        "drafts": "List protocol drafts.",
        "show": "Show one protocol.",
        "create": "Create a protocol.",
        "set": "Edit a protocol field.",
        "enable": "Enable a protocol.",
        "disable": "Disable a protocol.",
        "accept": "Accept a draft.",
        "reject": "Reject a draft.",
        "delete": "Delete a protocol.",
    },
    ("definitions",): {
        "list": "List operational definitions.",
        "search": "Search operational definitions.",
        "show": "Show one definition.",
        "create": "Create a definition.",
        "set": "Edit a definition field.",
        "status": "Change a definition's status.",
        "delete": "Delete a definition.",
    },
    ("definitions", "set", "*"): {
        "term": "Edit the canonical term.",
        "definition": "Edit the operational definition.",
        "aliases": "Edit comma-separated aliases.",
        "scope": "Edit the definition scope.",
        "notes": "Edit notes.",
    },
    ("definitions", "status", "*"): {
        "accepted": "Mark the definition accepted.",
        "draft": "Mark the definition a draft.",
        "superseded": "Mark the definition superseded.",
        "disabled": "Disable the definition.",
    },
    ("definitions", "delete", "*"): {
        "--confirm": "Confirm permanent deletion.",
    },
    ("tracking-models",): {
        "list": "List saved tracking models.",
        "show": "Show one tracking model.",
        "set": "Edit tracking-model metadata.",
        "enable": "Enable a tracking model for reuse.",
        "disable": "Disable a tracking model.",
        "delete": "Delete a tracking model.",
    },
    ("tracking-models", "set", "*"): {
        "name": "Edit the display name.",
        "title": "Edit the title.",
        "description": "Edit the description.",
        "when-to-use": "Edit reuse guidance.",
        "notes": "Edit reuse notes.",
    },
    ("tracking-models", "delete", "*"): {
        "--confirm": "Confirm permanent deletion.",
    },
    ("skills", "set", "*"): {
        "title": "Edit the title.",
        "description": "Edit the description.",
        "when-to-use": "Edit usage guidance.",
        "tags": "Edit comma-separated tags.",
        "content": "Edit the skill content.",
    },
    ("skills", "reject", "*"): {
        "--confirm": "Confirm draft rejection.",
    },
    ("skills", "delete", "*"): {
        "--confirm": "Confirm permanent deletion.",
    },
    ("protocols", "set", "*"): {
        "title": "Edit the title.",
        "description": "Edit the description.",
        "when-to-use": "Edit usage guidance.",
        "tags": "Edit comma-separated tags.",
        "content": "Edit the protocol content.",
    },
    ("protocols", "reject", "*"): {
        "--confirm": "Confirm draft rejection.",
    },
    ("protocols", "delete", "*"): {
        "--confirm": "Confirm permanent deletion.",
    },
    ("clear",): {
        "conversation": "Clear chat messages while retaining experiment data.",
    },
}


@dataclass(frozen=True)
class ParsedCommand:
    name: str
    args: tuple[str, ...]
    raw: str


@dataclass(frozen=True)
class CompletionCandidate:
    """One terminal completion independent of the input library."""

    text: str
    start_position: int
    description: str = ""


def parse_command(line: str) -> ParsedCommand | None:
    """Parse a slash command; ``//text`` escapes a literal leading slash."""
    text = str(line or "").strip()
    if not text.startswith("/") or text.startswith("//"):
        return None
    try:
        tokens = shlex.split(text[1:])
    except ValueError as exc:
        raise ValueError(f"Could not parse command: {exc}") from exc
    if not tokens:
        return ParsedCommand("help", (), text)
    return ParsedCommand(tokens[0].lower(), tuple(tokens[1:]), text)


def literal_prompt(line: str) -> str:
    text = str(line or "")
    return text[1:] if text.startswith("//") else text


def parse_discovery_arguments(
    args: list[str],
) -> tuple[str, int | None, bool | None, str, str, bool]:
    """Parse Discovery profile, execution overrides, and free-text goal."""
    profiles = {"medium", "high", "max", "ultimate"}
    profile = ""
    parallel: int | None = None
    dataset_memory: bool | None = None
    goal_parts: list[str] = []
    resume_run_dir = ""
    confirm_goal_change = False
    index = 0
    while index < len(args):
        token = str(args[index])
        lowered = token.lower()
        if lowered == "--serial":
            if parallel is not None:
                raise ValueError("Use only one of --serial or --parallel.")
            parallel = 1
        elif lowered == "--confirm-goal-change":
            confirm_goal_change = True
        elif lowered == "--resume" or lowered.startswith("--resume="):
            if resume_run_dir:
                raise ValueError("Specify a Discovery resume directory only once.")
            if lowered == "--resume":
                index += 1
                if index >= len(args):
                    raise ValueError("--resume requires a run directory.")
                resume_run_dir = str(args[index])
            else:
                resume_run_dir = token.split("=", 1)[1]
        elif lowered in {"--dataset-memory", "--fresh"}:
            if dataset_memory is not None:
                raise ValueError("Use only one of --dataset-memory or --fresh.")
            dataset_memory = lowered == "--dataset-memory"
        elif lowered == "--parallel" or lowered.startswith("--parallel="):
            if parallel is not None:
                raise ValueError("Specify Discovery parallelism only once.")
            if lowered == "--parallel":
                index += 1
                if index >= len(args):
                    raise ValueError("--parallel requires a value from 1 to 6.")
                value = args[index]
            else:
                value = token.split("=", 1)[1]
            try:
                parallel = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("--parallel requires a value from 1 to 6.") from exc
            if not 1 <= parallel <= 6:
                raise ValueError("--parallel must be between 1 and 6.")
        elif lowered.startswith("--"):
            raise ValueError(f"Unknown Discovery option: {token}")
        elif not goal_parts and not profile and lowered in profiles:
            profile = lowered
        else:
            goal_parts.append(token)
        index += 1
    return (
        profile,
        parallel,
        dataset_memory,
        " ".join(goal_parts).strip(),
        resume_run_dir,
        confirm_goal_change,
    )


def normalize_setting_key(key: str) -> str:
    """Accept both `tracking/key` and terminal-friendly `tracking.key`."""
    value = str(key or "").strip()
    if "/" not in value and "." in value:
        category, remainder = value.split(".", 1)
        value = f"{category}/{remainder.replace('.', '_')}"
    return value


def _completion_options_for_path(
    path: tuple[str, ...],
    dynamic_options: Mapping[
        tuple[str, ...],
        Mapping[str, str],
    ]
    | None,
    *,
    allow_wildcards: bool = True,
) -> dict[str, str]:
    options: dict[str, str] = {}
    for source in (COMMAND_ARGUMENT_OPTIONS, dynamic_options or {}):
        for option_path, values in source.items():
            if len(option_path) != len(path):
                continue
            if all(
                expected == actual or (allow_wildcards and expected == "*")
                for expected, actual in zip(option_path, path)
            ):
                options.update(values)
    return options


def command_completion_candidates(
    text_before_cursor: str,
    *,
    dynamic_options: Mapping[
        tuple[str, ...],
        Mapping[str, str],
    ]
    | None = None,
) -> list[CompletionCandidate]:
    """Return command and nested-option completions for the current input."""
    text = str(text_before_cursor or "")
    if not text.startswith("/") or text.startswith("//"):
        return []

    body = text[1:]
    if not any(character.isspace() for character in body):
        fragment = body.lower()
        names = [name for name in COMMAND_HELP if not fragment or name.startswith(fragment)]
        if not names and len(fragment) >= 2:
            names = get_close_matches(
                fragment,
                list(COMMAND_HELP),
                n=5,
                cutoff=0.55,
            )
        candidates = [
            CompletionCandidate(
                text=f"/{name}",
                start_position=-len(text),
                description=COMMAND_HELP[name],
            )
            for name in names
        ]
        nested = COMMAND_ARGUMENT_OPTIONS.get((fragment,))
        if nested:
            candidates.extend(
                CompletionCandidate(
                    text=f"/{fragment} {value}",
                    start_position=-len(text),
                    description=description,
                )
                for value, description in nested.items()
            )
        return candidates

    ended_with_space = bool(body) and body[-1].isspace()
    tokens = body.split()
    if not tokens:
        return []
    command = tokens[0].lower()
    if command not in COMMAND_HELP:
        return []
    if ended_with_space:
        completed_arguments = [token.lower() for token in tokens[1:]]
        fragment = ""
    else:
        completed_arguments = [token.lower() for token in tokens[1:-1]]
        fragment = tokens[-1].lower() if len(tokens) > 1 else ""

    path = (command, *completed_arguments)
    options = _completion_options_for_path(path, dynamic_options)
    candidates = [
        CompletionCandidate(
            text=value,
            start_position=-len(fragment),
            description=description,
        )
        for value, description in options.items()
        if not fragment or value.lower().startswith(fragment)
    ]
    nested = _completion_options_for_path(
        (*path, fragment),
        dynamic_options,
        allow_wildcards=False,
    )
    if fragment and nested:
        candidates.extend(
            CompletionCandidate(
                text=f"{fragment} {value}",
                start_position=-len(fragment),
                description=description,
            )
            for value, description in nested.items()
        )
    return candidates
