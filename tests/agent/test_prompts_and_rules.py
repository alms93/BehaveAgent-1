"""Exported prompts, tracking instructions and checks of researcher rules."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage

from prompt import BASE_SYSTEM_PROMPT, TRACKING_TOOL_PROMPT
from tools.dev.export_prompts import build_export, check_export, render_markdown, write_export

# Prompt export


def test_export_covers_every_registered_tool():
    from tools.registry import get_all_tools

    sections, _ = build_export()
    exported = {tool["runtime_tool_name"] for tool in sections["tool_docstrings"]["tools"]}

    assert exported == {tool.name for tool in get_all_tools()}


def test_export_resolves_every_auxiliary_prompt():
    sections, _ = build_export()
    auxiliary = sections["auxiliary_prompts"]

    assert auxiliary["errors"] == {}, f"unresolved prompts: {auxiliary['errors']}"
    assert auxiliary["static_prompts"]
    assert auxiliary["template_functions"]
    assert auxiliary["visual_qa_rubrics"]


def test_every_exported_prompt_has_provenance_and_a_hash():
    sections, manifest = build_export()

    def walk(node):
        if isinstance(node, dict):
            if "id" in node and "sha256" in node:
                yield node
            for value in node.values():
                yield from walk(value)
        elif isinstance(node, list):
            for value in node:
                yield from walk(value)

    entries = list(walk(sections))
    assert len(entries) == manifest["prompt_count"]
    for entry in entries:
        assert entry["sha256"], entry["id"]
        assert entry["char_count"] > 0, entry["id"]
        assert entry.get("text") or entry.get("source"), entry["id"]


def test_export_is_deterministic():
    first, _ = build_export()
    second, _ = build_export()

    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_check_detects_a_changed_prompt(tmp_path):
    write_export(tmp_path)
    assert check_export(tmp_path)[0]

    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["prompt_hashes"]["system_prompt.base"] = "0" * 16
    manifest_path.write_text(json.dumps(manifest))

    ok, problems = check_export(tmp_path)
    assert not ok
    assert any("CHANGED" in problem and "system_prompt.base" in problem for problem in problems)


def test_check_detects_added_and_removed_prompts(tmp_path):
    write_export(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    hashes = manifest["prompt_hashes"]
    removed_id = next(iter(sorted(hashes)))
    hashes.pop(removed_id)
    hashes["prompt.that.no.longer.exists"] = "0" * 16
    manifest_path.write_text(json.dumps(manifest))

    ok, problems = check_export(tmp_path)
    assert not ok
    assert any("NEW prompt" in problem and removed_id in problem for problem in problems)
    assert any("REMOVED prompt" in problem for problem in problems)


def test_check_reports_a_missing_export(tmp_path):
    ok, problems = check_export(tmp_path / "nothing_here")

    assert not ok
    assert "No export" in problems[0]


def test_markdown_reports_provenance_and_embeds_the_prompts():
    sections, manifest = build_export()

    markdown = render_markdown(sections, manifest)

    assert manifest["prompt_set"] in markdown
    assert "You are BehaveAgent" in markdown
    assert "Selection gate" in markdown
    for tool in ("tracking_and_pose_estimation", "NEUROSAM", "pointing_tool", "python_repl_tool"):
        assert f"`{tool}`" in markdown


@pytest.mark.parametrize(
    "prompt_id",
    [
        "system_prompt.base",
        "system_prompt.discovery_analysis_worker",
        "discovery.analysis_worker_message",
        "tool.tracking_and_pose_estimation",
        "paradigm_identification",
        "visual_inspect.qa_contract",
        "background_memory_batch",
    ],
)
def test_key_prompts_are_present(prompt_id):
    _, manifest = build_export()

    assert prompt_id in manifest["prompt_hashes"]


def test_static_export_keeps_machine_independent_environment_slot():
    import prompt
    from tools.dev.export_prompts import collect_system_prompt

    template = collect_system_prompt()["base_system_prompt"]["text"]
    assert template.count("{REPL_ENVIRONMENT}") == 1
    assert (
        template.replace("{REPL_ENVIRONMENT}", prompt._repl_environment_line()) == prompt.BASE_SYSTEM_PROMPT
    )


# Tracking instructions


def test_tracking_prompt_allows_manual_example_generic_points():
    lower = TRACKING_TOOL_PROMPT.lower()

    assert "normal text-guided tracking" in lower
    assert "paintpoint manual examples" in lower
    assert "generic" in lower
    assert "point1" in lower
    assert "reviewed dots define" in lower
    assert "point count is missing" in lower


def test_tracking_tool_contract_allows_manual_example_generic_points():
    from tools.registry import get_tools

    tracking = next(tool for tool in get_tools() if tool.name == "tracking_and_pose_estimation")
    description = " ".join(tracking.description.split())

    assert "ask if keypoints" in description
    assert "normal text-guided tracking" in description
    assert "PaintPoint/manual-example" in description
    assert "point1" in description
    assert "reviewed dots define" in description


def test_units_section_treats_missing_scale_as_caveat_not_blocker():
    units_section = BASE_SYSTEM_PROMPT.split("## Units And Time")[1].split("## ")[0]

    assert "arena-normalized" in units_section
    assert "never a confirmation blocker" in units_section
    assert "arena-widths/s" in units_section
    assert "proceed with the relative analysis regardless" in units_section


# Researcher rules
# Researcher rules: keypoint rules, binding note, rule check of published code, finalization gate.


PASS_REVIEW = {
    "implements_behaviour": True,
    "steps": [
        {"step": "neck-to-tail-base < 0.75 BL", "status": "exact", "code": "kt < 0.75 * bl", "note": ""}
    ],
    "removals": [{"operation": "bridge gaps <= 0.2 s", "code": "interp", "class": "allowed", "note": ""}],
}


FAIL_REVIEW = {
    "implements_behaviour": True,
    "steps": [
        {
            "step": "neck-to-tail-base < 0.75 BL",
            "status": "differs",
            "code": "d = norm(nose - tail)",
            "note": "uses the nose, not the neck",
        }
    ],
    "removals": [{"operation": "confidence >= 0.5", "code": "conf >= 0.5", "class": "added", "note": ""}],
}


def _norm(text):
    return " ".join(str(text).split())


def test_keypoint_rules_reach_the_agent_and_confidence_is_not_a_filter():
    from core.rule_check import KEYPOINT_RULES
    from tools.registry import python_repl_tool

    description = _norm(python_repl_tool.description)
    assert "Use these fields for confidence filtering" not in description
    for bullet in KEYPOINT_RULES.split("\n- ")[1:]:
        assert _norm(bullet) in description


def test_binding_note_says_exact_steps_and_no_confidence_drops():
    from core.operational_definitions import BINDING_NOTE

    assert "apply every stated step exactly" in BINDING_NOTE
    assert "never drop frames by confidence" in BINDING_NOTE
    assert "sensitivity result" in BINDING_NOTE


def test_missing_coordinate_rule_precedes_the_default_in_both_prompts():
    from core.rule_check import run_check
    from tools.registry import python_repl_tool

    definition = "Use supplied coordinates unchanged. Missing nose fails qualification. Merge one-frame gaps."
    prompts = []

    def review(data, system, user):
        prompts.append(user)
        return (
            json.dumps(
                {
                    "implements_behaviour": True,
                    "steps": [{"step": "missing nose fails", "status": "differs", "code": "interp(x)"}],
                    "removals": [],
                }
            ),
            {},
            0.0,
            "offline",
        )

    record = run_check(
        {}, {"definition": definition, "source": "def analyze(x): return interp(x)"}, reviewer=review
    )
    assert record["verdict"] == "fail"
    assert definition in prompts[0]
    assert "forbidden interpolation" in prompts[0]
    for text in (prompts[0], python_repl_tool.description):
        prompt = _norm(text)
        assert "Explicit instructions on missing values or unchanged coordinates take precedence" in prompt
        assert "Joining events does not authorize filling coordinates" in prompt
        assert "Only when instructions are silent, linearly interpolate bounded gaps of up to 0.2 s" in prompt


def test_verdicts():
    from core.rule_check import verdict_of

    assert verdict_of(PASS_REVIEW) == ("pass", [])
    verdict, problems = verdict_of(FAIL_REVIEW)
    assert verdict == "fail"
    assert any("uses the nose" in p for p in problems)
    assert any(p.startswith("added removal: confidence >= 0.5") for p in problems)
    assert verdict_of({"implements_behaviour": False, "steps": [], "removals": []})[0] == "not_applicable"
    assert verdict_of(None)[0] == "error"
    assert verdict_of({"implements_behaviour": True, "steps": [], "removals": []})[0] == "fail"
    noted = {
        **PASS_REVIEW,
        "removals": [{"operation": "frames with a missing neck stay unscored", "class": "note"}],
    }
    from core.rule_check import notes_of

    assert verdict_of(noted) == ("pass", []) and notes_of(noted) == [
        "frames with a missing neck stay unscored"
    ]


def _setup(tmp_path, policy="autonomous"):
    from tools.registry import operational_definition_library

    data = {
        "experiment_root": str(tmp_path / "exp"),
        "analysis_context": {},
        "operational_definition_library_dir": str(tmp_path / "defs"),
        "method_library_dir": str(tmp_path / "methods"),
        "experiment_id": "01_S1",
        "review_policy": policy,
        "learning_ledger_path": str(tmp_path / "ledger.jsonl"),
    }

    def call(**kwargs):
        result = operational_definition_library.func({"analysis_data": data}, "call", **kwargs)
        data.update(result.update.get("analysis_data") or {})
        return json.loads(result.update["messages"][0].content.split("\n", 1)[1])

    lab = call(
        action="accept",
        term="supported rearing",
        definition="Nose more than 0.03 arena widths beyond the floor edge and neck-to-tail-base < 0.75 BL.",
        provided_by="user",
        change_reason="the lab's rule",
    )
    return data, lab["definition"]["id"]


def _run_repl(data, query):
    from graph import _call_tools

    state = {
        "messages": [
            AIMessage(
                content="", tool_calls=[{"name": "python_repl_tool", "args": {"query": query}, "id": "c1"}]
            )
        ],
        "analysis_data": data,
    }
    result = _call_tools(state, {"configurable": {}})
    data.update(result.get("analysis_data") or {})
    return result["messages"][0]


PUBLISH = (
    "def score_rearing(x):\n"
    "    return x * 2\n"
    "publish_method('rear-score', function=score_rearing, title='Supported rearing bouts', "
    "computes='supported rearing bouts from tracked keypoints', inputs='x')\n"
)


def test_published_code_for_a_researcher_rule_is_checked(tmp_path, monkeypatch):
    import core.rule_check as rc

    calls = []

    def reviewer(analysis_data, system, user):
        calls.append(user)
        return json.dumps(FAIL_REVIEW), {"input_tokens": 10, "output_tokens": 5}, 0.1, "test-model"

    monkeypatch.setattr(rc, "_invoke_reviewer", reviewer)
    data, lab_id = _setup(tmp_path)
    message = _run_repl(data, PUBLISH)
    assert len(calls) == 1 and "neck-to-tail-base < 0.75 BL" in calls[0] and "def score_rearing" in calls[0]
    assert "RULE_CHECK" in message.content and "FAIL" in message.content
    assert data["rule_checks"][-1]["verdict"] == "fail"
    events = [json.loads(line) for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert any(e["event"] == "rule_check" and e["verdict"] == "fail" for e in events)
    issues = rc.finalization_issues(data)
    assert issues and lab_id in issues[0] and "does not follow" in issues[0]

    # Corrected code that passes clears the gate.
    monkeypatch.setattr(rc, "_invoke_reviewer", lambda *a: (json.dumps(PASS_REVIEW), None, 0.1, "test-model"))
    fixed = PUBLISH.replace("x * 2", "x * 3").replace(
        "inputs='x')", "inputs='x', change_reason='use the neck')"
    )
    message = _run_repl(data, fixed)
    assert "PASS" in message.content
    assert rc.finalization_issues(data) == []


def test_unattended_run_must_publish_code_for_a_researcher_rule(tmp_path):
    from core.rule_check import finalization_issues

    data, lab_id = _setup(tmp_path)
    issues = finalization_issues(data)
    assert issues and "No published code" in issues[0] and lab_id in issues[0]
    interactive, _ = _setup(tmp_path / "chat", policy="ask")
    assert finalization_issues(interactive) == []


def test_unchanged_code_is_not_rechecked(tmp_path):
    import core.rule_check as rc

    data, lab_id = _setup(tmp_path)
    count = []

    def reviewer(*args):
        count.append(1)
        return json.dumps(PASS_REVIEW), None, 0.0, "m"

    card = {"id": "rear-score", "version": 1, "definitions": [{"id": lab_id}]}
    rc.queue_checks(data, card=card, source="def f():\n    return 1\n")
    rc.process_pending(data, reviewer=reviewer)
    rc.queue_checks(data, card={**card, "version": 2}, source="def f():\n    return 1\n")
    records = rc.process_pending(data, reviewer=reviewer)
    assert len(count) == 1 and records[0]["reused"] and records[0]["verdict"] == "pass"


def test_researcher_rule_text_is_in_the_context_every_turn(tmp_path):
    from core.lab_memory import context_lines

    data, lab_id = _setup(tmp_path)
    text = "\n".join(context_lines(data))
    assert f"Researcher's rule (binding) `{lab_id}`" in text
    assert "neck-to-tail-base < 0.75 BL" in text
    assert "Rule check: no published code yet." in text


def test_reviewer_failure_does_not_break_the_call(tmp_path, monkeypatch):
    import core.rule_check as rc

    def broken(*args):
        raise RuntimeError("service down")

    monkeypatch.setattr(rc, "_invoke_reviewer", broken)
    data, _lab_id = _setup(tmp_path)
    message = _run_repl(data, PUBLISH)
    assert "could not run" in message.content
    assert data["rule_checks"][-1]["verdict"] == "error"
    # A check that could not run does not block the report.
    assert rc.finalization_issues(data) == []
