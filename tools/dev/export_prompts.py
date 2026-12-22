"""Export BehaveAgent prompt definitions and templates for inspection.

Entries include source locations, character counts and a SHA-256 fingerprint.
The runtime substitutes installed library versions into the base prompt.
Run the check after editing instructions or tool descriptions.

Usage::

    python -m tools.dev.export_prompts                          # write prompt_export/
    python -m tools.dev.export_prompts --out FOLDER             # write another folder
    python -m tools.dev.export_prompts --check --out FOLDER     # compare a saved export with this code
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_OUT = REPO_ROOT / "prompt_export"


# Provenance


def _rel(path: Any) -> str:
    try:
        return str(Path(str(path)).resolve().relative_to(REPO_ROOT))
    except Exception:
        return str(path)


def _sha(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]


def _location(obj: Any) -> dict[str, Any]:
    try:
        source_file = _rel(inspect.getsourcefile(obj))
        _, line_start = inspect.getsourcelines(obj)
        source = inspect.getsource(obj)
        return {
            "source_file": source_file,
            "line_start": line_start,
            "line_end": line_start + source.count("\n"),
        }
    except Exception:
        return {"source_file": None, "line_start": None, "line_end": None}


def _entry(
    prompt_id: str,
    kind: str,
    *,
    text: str | None = None,
    source: str | None = None,
    location: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    body = text if text is not None else (source or "")
    record: dict[str, Any] = {
        "id": prompt_id,
        "kind": kind,
        "char_count": len(body),
        "sha256": _sha(body),
    }
    record.update(location or {})
    if text is not None:
        record["text"] = text
    if source is not None:
        record["source"] = source
    record.update(extra)
    return record


def _constant(prompt_id: str, module: Any, attribute: str, **extra: Any) -> dict[str, Any]:
    """A module-level prompt string, with the module as its provenance."""
    text = str(getattr(module, attribute))
    location = _location(module)
    line_start = None
    try:
        module_source = inspect.getsource(module).splitlines()
        for index, line in enumerate(module_source, start=1):
            if line.startswith(f"{attribute} ="):
                line_start = index
                break
    except Exception:
        pass
    return _entry(
        prompt_id,
        "static",
        text=text,
        location={"source_file": location.get("source_file"), "line_start": line_start, "line_end": None},
        symbol=attribute,
        **extra,
    )


def _template(prompt_id: str, func: Callable, **extra: Any) -> dict[str, Any]:
    """A prompt assembled at runtime; the function body is the honest export."""
    try:
        source = inspect.getsource(func)
    except Exception:
        source = ""
    return _entry(
        prompt_id,
        "template_function",
        source=source,
        location=_location(func),
        symbol=getattr(func, "__qualname__", str(func)),
        docstring=inspect.getdoc(func) or "",
        **extra,
    )


def prompt_set_id(hashes: dict[str, str]) -> str:
    """Fingerprint of all prompts, so an export can be cited without a repository revision."""
    listing = "\n".join(f"{prompt_id} {digest}" for prompt_id, digest in sorted(hashes.items()))
    return hashlib.sha256(listing.encode("utf-8")).hexdigest()[:16]


# Collectors


def collect_system_prompt() -> dict[str, Any]:
    """The static prefix: persona and operating principles."""
    import prompt as prompt_module

    return {
        "module_docstring": inspect.getdoc(prompt_module) or "",
        "composition_order": [
            "BASE_SYSTEM_PROMPT or DISCOVERY_ANALYSIS_SYSTEM_PROMPT according to runtime profile",
            "+ relevant OPTIONAL_TOOL_PROMPT_SECTIONS (see tool_specific_policies.json)",
        ],
        "note": (
            "The runtime replaces {REPL_ENVIRONMENT} with the installed library versions. "
            "prompt.get_system_prompt() builds the prefix. graph.py appends the state "
            "for each turn in a separate message so that the prefix can be cached."
        ),
        "get_system_prompt": _template("system_prompt.get_system_prompt", prompt_module.get_system_prompt),
        "base_system_prompt": _constant("system_prompt.base", prompt_module, "BASE_SYSTEM_PROMPT_TEMPLATE"),
        "discovery_analysis_system_prompt": _constant(
            "system_prompt.discovery_analysis_worker",
            prompt_module,
            "DISCOVERY_ANALYSIS_SYSTEM_PROMPT",
        ),
    }


def collect_tool_policies() -> dict[str, Any]:
    """Conditionally-loaded per-tool policy sections, and the gate that selects them."""
    import prompt as prompt_module

    # OPTIONAL_TOOL_PROMPT_SECTIONS maps tool name -> section text; recover the
    # constant each section came from so the export cites a real symbol.
    constant_by_text = {
        str(value): name
        for name, value in vars(prompt_module).items()
        if name.isupper() and isinstance(value, str)
    }
    sections: dict[str, Any] = {}
    tool_to_section: dict[str, str] = {}
    for tool, text in sorted(prompt_module.OPTIONAL_TOOL_PROMPT_SECTIONS.items()):
        constant = constant_by_text.get(str(text), f"<inline section for {tool}>")
        tool_to_section[tool] = constant
        if constant in vars(prompt_module):
            sections[constant] = _constant(f"tool_policy.{constant}", prompt_module, constant)
        else:
            sections[constant] = _entry(
                f"tool_policy.{tool}",
                "static",
                text=str(text),
                location={"source_file": "prompt.py"},
            )
    return {
        "note": (
            "These sections are loaded per turn only when judged relevant to the "
            "current request, so a data-inspection step does not carry every tool's "
            "manual. This selective loading is itself a prompt parametrization: see "
            "_relevant_optional_tool_keys below for the exact trigger terms, and "
            "toggle it by forcing that function to return all enabled keys."
        ),
        "sections": sections,
        "tool_to_section": tool_to_section,
        "selection_gate": _template("tool_policy.selection_gate", prompt_module._relevant_optional_tool_keys),
        "assembler": _template("tool_policy.assembler", prompt_module._optional_tool_prompt),
    }


def collect_tool_docstrings() -> dict[str, Any]:
    """Tool descriptions. These are bound into each provider's tool schema."""
    from tools.registry import get_all_tools
    from tools.tool_catalog import TOOL_NAME_TO_SETTING_KEY

    tools = []
    for tool in get_all_tools():
        name = getattr(tool, "name", "?")
        func = getattr(tool, "func", None) or getattr(tool, "coroutine", None)
        location = _location(func) if func is not None else {}
        tools.append(
            _entry(
                f"tool.{name}",
                "tool_description",
                text=str(getattr(tool, "description", "") or ""),
                location=location,
                runtime_tool_name=name,
                python_name=getattr(func, "__name__", None),
                user_toggleable=name in TOOL_NAME_TO_SETTING_KEY,
                settings_key=TOOL_NAME_TO_SETTING_KEY.get(name),
            )
        )
    tools.sort(key=lambda item: item["runtime_tool_name"])
    return {
        "note": (
            "A tool's description is a prompt: it is serialized into the provider's "
            "tool-calling schema and is what the model reads when choosing a tool. "
            "Several are written mostly as negative instructions (which tool NOT to "
            "use) because the pointing/inspection/tracking boundary is the one most "
            "often confused."
        ),
        "tool_count": len(tools),
        "user_toggleable_count": sum(1 for item in tools if item["user_toggleable"]),
        "tools": tools,
    }


def collect_dynamic_context() -> dict[str, Any]:
    """The per-turn state block, rebuilt from analysis_data on every agent step."""
    from core import agent_context

    example = ""
    try:
        example = agent_context.build_agent_context_prompt(
            {
                "experiment_id": "EXAMPLE_EXPERIMENT",
                "analysis_context": {},
                "conversation_memory": {
                    "run_log": [
                        {
                            "run_id": "run_example",
                            "request": "track the mouse and plot speed",
                            "summary": "Trained a model on reviewed anchors and wrote coordinates.",
                            "summary_status": "summarized",
                            "outcome": "success",
                            "n_steps": 3,
                        }
                    ]
                },
            },
            messages=[],
        )
    except Exception as exc:  # pragma: no cover - example rendering is best-effort
        example = f"<could not render example: {exc}>"

    return {
        "module_docstring": inspect.getdoc(agent_context) or "",
        "note": (
            "Appended as a trailing SystemMessage each turn rather than folded into "
            "the static prefix, so the cacheable prefix stays byte-stable and the "
            "freshest state is the most salient thing before the model acts."
        ),
        "entry_points": {
            "build_agent_context_prompt": _template(
                "dynamic_context.build", agent_context.build_agent_context_prompt
            ),
            "build_discovery_context_prompt": _template(
                "dynamic_context.discovery", agent_context.build_discovery_context_prompt
            ),
            "build_runtime_context_prompt": _template(
                "dynamic_context.runtime_router", agent_context.build_runtime_context_prompt
            ),
            "infer_agent_intent": _template("dynamic_context.intent", agent_context.infer_agent_intent),
        },
        "rendered_example": example,
    }


def _auxiliary_specs() -> list[tuple[str, str, str, str]]:
    """(id, import path, attribute, role) for prompts sent to models by sub-steps."""
    return [
        (
            "paradigm_identification",
            "tools.interactive.paradigm_identification",
            "SYSTEM_PROMPT",
            "Identifies the experimental paradigm from sampled frames.",
        ),
        (
            "visual_inspect.qa_contract",
            "tools.interactive.visual_inspect",
            "QA_RESPONSE_CONTRACT",
            "Response contract appended to every vision-model prompt; yields the parsed QA verdict.",
        ),
        (
            "background_memory_batch",
            "core.background_maintenance",
            "MEMORY_BATCH_SYSTEM_PROMPT",
            "Semantically reviews completed turns, extracts durable facts, and advances the rolling checkpoint.",
        ),
    ]


def _auxiliary_template_specs() -> list[tuple[str, str, str, str]]:
    return [
        (
            "visual_inspect.generate_analysis_prompt",
            "tools.interactive.visual_inspect",
            "generate_analysis_prompt",
            "Builds the open-ended visual-inspection prompt.",
        ),
        (
            "visual_inspect.apply_stage_rubric",
            "tools.interactive.visual_inspect",
            "_apply_stage_rubric",
            "Prepends a stage QA rubric and the intended downstream use.",
        ),
        (
            "discovery.role_system_prompt",
            "core.discovery",
            "_role_system_prompt",
            "Per-role system prompt for autonomous Discovery Mode.",
        ),
        (
            "discovery.analysis_worker_message",
            "core.agent_runtime",
            "_discovery_analysis_worker_message",
            "Canonical task and resource envelope shared by serial and parallel Discovery analysis workers.",
        ),
        (
            "skills.index_system_prompt",
            "core.skill_library",
            "format_skill_index_system_prompt",
            "Renders the available-skills index.",
        ),
        (
            "skills.compact_index",
            "graph",
            "_compact_skill_index_prompt",
            "One-line-per-skill index used once a skill is already active.",
        ),
        (
            "skills.active_skill_messages",
            "graph",
            "_active_skill_messages",
            "Injects active skill bodies as system context each turn.",
        ),
        (
            "skills.draft_from_conversation",
            "graph",
            "draft_skill_from_conversation",
            "Drafts a reusable skill from recent conversation.",
        ),
        (
            "grounding.build_prompt",
            "tools.interactive.grounding_tool",
            "GroundingTracking._build_prompt",
            "Builds the VLM grounding prompt for anchor frames.",
        ),
        (
            "grounding.iterative_refinement",
            "tools.interactive.grounding_tool",
            "GroundingTracking._build_iterative_refinement_prompt",
            "Requests extra anchors on hard frames during iterative refinement.",
        ),
        (
            "segmentation.seed_prompt",
            "tools.interactive.video_segment_tool",
            "VideoSegmenter._seed_vl_build_prompt",
            "Places NeuroSAM seed points via a VLM.",
        ),
        (
            "pointing.visual_qa_prompt",
            "tools.interactive.pointing_presentation",
            "_pointing_visual_qa_prompt",
            "QA prompt for pointing/mask overlays.",
        ),
    ]


def _resolve(path: str, attribute: str) -> Any:
    module = __import__(path, fromlist=["_"])
    target: Any = module
    for part in attribute.split("."):
        target = getattr(target, part)
    return target


def collect_auxiliary_prompts() -> dict[str, Any]:
    """Prompts sent by individual pipeline steps, not by the main agent loop."""
    static: dict[str, Any] = {}
    templates: dict[str, Any] = {}
    errors: dict[str, str] = {}

    for prompt_id, path, attribute, role in _auxiliary_specs():
        try:
            module = __import__(path, fromlist=["_"])
            static[prompt_id] = _constant(prompt_id, module, attribute, role=role)
        except Exception as exc:
            errors[prompt_id] = f"{type(exc).__name__}: {exc}"

    for prompt_id, path, attribute, role in _auxiliary_template_specs():
        try:
            templates[prompt_id] = _template(prompt_id, _resolve(path, attribute), role=role)
        except Exception as exc:
            errors[prompt_id] = f"{type(exc).__name__}: {exc}"

    rubrics = {}
    try:
        from tools.interactive.visual_inspect import QA_RUBRICS

        for name, text in sorted(QA_RUBRICS.items()):
            rubrics[name] = _entry(
                f"visual_inspect.rubric.{name}",
                "static",
                text=text,
                location={"source_file": "tools/interactive/visual_inspect.py"},
                role="Per-stage visual QA rubric.",
            )
    except Exception as exc:
        errors["visual_inspect.rubrics"] = f"{type(exc).__name__}: {exc}"

    return {
        "note": (
            "Each of these is a separate model call with its own prompt. They are part "
            "of the method, not implementation detail: paradigm identification, visual "
            "QA, grounding, seed-point placement and skill reflection all depend on them."
        ),
        "static_prompts": static,
        "template_functions": templates,
        "visual_qa_rubrics": rubrics,
        "errors": errors,
    }


def collect_backend_adaptation() -> dict[str, Any]:
    """How prompts and tool calls are adapted to each provider."""
    from core import llm

    return {
        "note": (
            "The same prompts run against three provider families. These are the only "
            "places behaviour is varied by backend."
        ),
        "provider_router": _template("backend.detect_provider", llm._detect_provider),
        "tool_binding": _template("backend.create_llm_with_tools", llm.create_llm_with_tools),
        "reasoning_effort_gate": _template(
            "backend.supports_reasoning_effort", llm.supports_reasoning_effort
        ),
        "temperature_gate": _template("backend.supports_temperature", llm._supports_temperature),
    }


# Assembly

SECTIONS: dict[str, Callable[[], dict[str, Any]]] = {
    "system_prompt": collect_system_prompt,
    "tool_specific_policies": collect_tool_policies,
    "tool_docstrings": collect_tool_docstrings,
    "dynamic_context": collect_dynamic_context,
    "auxiliary_prompts": collect_auxiliary_prompts,
    "backend_adaptation": collect_backend_adaptation,
}


def _walk_entries(node: Any, found: dict[str, str]) -> None:
    if isinstance(node, dict):
        if "id" in node and "sha256" in node:
            found[str(node["id"])] = str(node["sha256"])
        for value in node.values():
            _walk_entries(value, found)
    elif isinstance(node, list):
        for value in node:
            _walk_entries(value, found)


def build_export() -> tuple[dict[str, dict], dict[str, Any]]:
    sections = {name: collect() for name, collect in SECTIONS.items()}
    hashes: dict[str, str] = {}
    _walk_entries(sections, hashes)
    manifest = {
        "generated_by": "tools/dev/export_prompts.py",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt_set": prompt_set_id(hashes),
        "python": sys.version.split()[0],
        "prompt_count": len(hashes),
        "total_chars": sum(entry.get("char_count", 0) for entry in _all_entries(sections)),
        "prompt_hashes": dict(sorted(hashes.items())),
    }
    return sections, manifest


def _all_entries(node: Any) -> list[dict]:
    out: list[dict] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if "id" in value and "sha256" in value:
                out.append(value)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(node)
    return out


def render_markdown(sections: dict[str, dict], manifest: dict[str, Any]) -> str:
    lines = [
        "# BehaveAgent prompts",
        "",
        "Generated from the live source by `tools/dev/export_prompts.py`. Every prompt below "
        "comes from a source definition or template. The runtime fills in "
        "{REPL_ENVIRONMENT} with local library versions. Run `--check` to detect changed prompts.",
        "",
        f"- Prompt set: `{manifest.get('prompt_set')}` (fingerprint of the hashes in `manifest.json`)",
        f"- Generated: {manifest.get('generated_at')}",
        f"- Prompts exported: {manifest.get('prompt_count')} ({manifest.get('total_chars'):,} characters)",
        "",
        "## Contents",
        "",
        "1. Static system prompt: persona and operating principles",
        "2. Tool-specific policies: conditionally loaded, with the selection gate",
        "3. Tool descriptions: bound into each provider's tool-calling schema",
        "4. Dynamic context: the per-turn state block",
        "5. Auxiliary prompts: paradigm ID, visual QA, grounding, skills, summarization",
        "6. Backend adaptation: what varies across providers",
        "",
    ]

    def block(text: str) -> list[str]:
        return ["```text", str(text).strip(), "```", ""]

    system = sections["system_prompt"]
    lines += ["## 1. Static system prompt", "", system.get("note", ""), ""]
    base = system["base_system_prompt"]
    lines += [
        f"`{base['source_file']}:{base['line_start']}`, {base['char_count']} chars, "
        f"sha256 `{base['sha256']}`",
        "",
    ] + block(base["text"])

    policies = sections["tool_specific_policies"]
    lines += ["## 2. Tool-specific policies", "", policies.get("note", ""), ""]
    for tool, section_name in sorted(policies["tool_to_section"].items()):
        entry = policies["sections"].get(section_name)
        if not entry:
            continue
        lines += [
            f"### `{tool}` → `{section_name}`",
            "",
            f"`{entry['source_file']}:{entry['line_start']}`, {entry['char_count']} chars, "
            f"sha256 `{entry['sha256']}`",
            "",
        ] + block(entry["text"])
    gate = policies["selection_gate"]
    lines += [
        "### Selection gate",
        "",
        f"`{gate['source_file']}:{gate['line_start']}-{gate['line_end']}`",
        "",
        "```python",
        gate["source"].rstrip(),
        "```",
        "",
    ]

    tools = sections["tool_docstrings"]
    lines += [
        "## 3. Tool descriptions",
        "",
        tools.get("note", ""),
        "",
        f"{tools['tool_count']} tools, {tools['user_toggleable_count']} user-toggleable.",
        "",
        "| Tool | Toggleable | Chars | sha256 | Source |",
        "|---|---|---:|---|---|",
    ]
    for tool in tools["tools"]:
        lines.append(
            f"| `{tool['runtime_tool_name']}` | {'yes' if tool['user_toggleable'] else 'no'} "
            f"| {tool['char_count']} | `{tool['sha256']}` "
            f"| `{tool['source_file']}:{tool['line_start']}` |"
        )
    lines.append("")
    for tool in tools["tools"]:
        lines += [f"### `{tool['runtime_tool_name']}`", ""] + block(tool["text"])

    dynamic = sections["dynamic_context"]
    lines += [
        "## 4. Dynamic context",
        "",
        dynamic.get("note", ""),
        "",
        "Rendered example:",
        "",
    ] + block(dynamic.get("rendered_example", ""))

    auxiliary = sections["auxiliary_prompts"]
    lines += ["## 5. Auxiliary prompts", "", auxiliary.get("note", ""), ""]
    for prompt_id, entry in sorted(auxiliary["static_prompts"].items()):
        lines += [
            f"### `{prompt_id}`",
            "",
            f"{entry.get('role', '')}\n\n`{entry['source_file']}:{entry['line_start']}`, "
            f"sha256 `{entry['sha256']}`",
            "",
        ] + block(entry["text"])
    if auxiliary["visual_qa_rubrics"]:
        lines += ["### Visual QA rubrics", ""]
        for name, entry in sorted(auxiliary["visual_qa_rubrics"].items()):
            lines += [f"**`{name}`**", ""] + block(entry["text"])
    lines += ["### Runtime-assembled prompts", "", "| Prompt | Role | Source |", "|---|---|---|"]
    for prompt_id, entry in sorted(auxiliary["template_functions"].items()):
        lines.append(
            f"| `{prompt_id}` | {entry.get('role', '')} "
            f"| `{entry['source_file']}:{entry['line_start']}-{entry['line_end']}` |"
        )
    lines.append("")
    if auxiliary.get("errors"):
        lines += ["> Not exported: " + ", ".join(sorted(auxiliary["errors"])), ""]

    backend = sections["backend_adaptation"]
    lines += ["## 6. Backend adaptation", "", backend.get("note", ""), ""]
    for _, entry in sorted(backend.items()):
        if not isinstance(entry, dict) or "source" not in entry:
            continue
        lines += [
            f"### `{entry['symbol']}`",
            "",
            f"`{entry['source_file']}:{entry['line_start']}-{entry['line_end']}`",
            "",
            "```python",
            entry["source"].rstrip(),
            "```",
            "",
        ]

    return "\n".join(lines).rstrip() + "\n"


def write_export(out_dir: Path) -> dict[str, Any]:
    sections, manifest = build_export()
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in sections.items():
        (out_dir / f"{name}.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "Prompts.md").write_text(render_markdown(sections, manifest), encoding="utf-8")
    return manifest


def check_export(out_dir: Path) -> tuple[bool, list[str]]:
    """Compare the prompts of this code with a saved export. Timestamps ignored."""
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        return False, [f"No export at {_rel(manifest_path)}. Run without --check to write one."]
    saved = json.loads(manifest_path.read_text(encoding="utf-8")).get("prompt_hashes", {})
    _, live_manifest = build_export()
    live = live_manifest["prompt_hashes"]

    problems = []
    for prompt_id in sorted(set(saved) | set(live)):
        old, new = saved.get(prompt_id), live.get(prompt_id)
        if old is None:
            problems.append(f"NEW prompt not in the export: {prompt_id}")
        elif new is None:
            problems.append(f"REMOVED prompt still in the export: {prompt_id}")
        elif old != new:
            problems.append(f"CHANGED since export: {prompt_id} ({old} -> {new})")
    return not problems, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output directory")
    parser.add_argument("--check", action="store_true", help="fail if the export is stale")
    args = parser.parse_args(argv)
    out_dir = Path(args.out)

    if args.check:
        ok, problems = check_export(out_dir)
        if ok:
            print(f"Prompt export at {_rel(out_dir)} is current.")
            return 0
        print(f"Prompt export at {_rel(out_dir)} is STALE:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        print(
            f"\nRegenerate with:  python -m tools.dev.export_prompts --out {args.out!r}",
            file=sys.stderr,
        )
        return 1

    manifest = write_export(out_dir)
    print(
        f"Exported {manifest['prompt_count']} prompts ({manifest['total_chars']:,} chars) to {_rel(out_dir)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
