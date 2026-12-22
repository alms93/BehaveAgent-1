"""Skill storage, retrieval and learning."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from core.skill_learning import maybe_autodraft_skill_candidate
from core.skill_library import (
    accept_skill_draft,
    find_similar_skill,
    find_skill,
    is_skill_draft,
    list_draft_skills,
    list_enabled_skill_index,
    list_library_skills,
    list_skills,
    save_skill,
)
from graph import _build_skill_messages, _call_agent
from tools.registry import load_agent_skill


def test_desktop_import_path_uses_the_shared_skill_library():
    from behaveagent_qt.utils import skills
    from core import skill_library

    for name in (
        "save_skill",
        "list_skills",
        "load_skill",
        "find_skill",
        "accept_skill_draft",
        "protocol_version_path",
    ):
        assert getattr(skills, name) is getattr(skill_library, name)


def test_concurrent_drafts_with_identical_titles_are_both_retained(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from core import skill_library

    serialize = skill_library._serialize_frontmatter
    ready = Barrier(2)

    def synchronize_writes(metadata):
        header = serialize(metadata)
        ready.wait(timeout=3)
        return header

    monkeypatch.setattr(skill_library, "_serialize_frontmatter", synchronize_writes)

    def save(content):
        return save_skill(skills_dir=str(tmp_path), title="Animal counts", content=content)

    with ThreadPoolExecutor(max_workers=2) as pool:
        saved = list(pool.map(save, ["draft one", "draft two"]))
    assert {entry["id"] for entry in saved} == {"animal-counts", "animal-counts-2"}
    assert {entry["content"] for entry in list_skills(str(tmp_path), seed_defaults=False)} == {
        "draft one",
        "draft two",
    }


def test_failed_edit_preserves_previous_skill_and_leaves_no_temporary_file(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    import pytest

    original = save_skill(skills_dir=str(tmp_path), title="Animal counts", content="original")
    path = Path(original["file_path"])
    before = path.read_bytes()
    publish = os.replace

    def fail_publish(source, destination):
        if Path(destination) == path:
            raise OSError("cannot publish")
        return publish(source, destination)

    monkeypatch.setattr(os, "replace", fail_publish)
    with pytest.raises(OSError, match="cannot publish"):
        save_skill(
            skills_dir=str(tmp_path), title="Animal counts", content="revised", existing_path=str(path)
        )
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_edit_preserves_skill_symlink_and_permissions(tmp_path):
    target = tmp_path / "shared"
    target.write_text("first revision", encoding="utf-8")
    target.chmod(0o640)
    link = tmp_path / "animal-counts.md"
    link.symlink_to(target)
    saved = save_skill(
        skills_dir=str(tmp_path), title="Animal counts", content="new", existing_path=str(link)
    )
    assert link.is_symlink()
    assert saved["file_path"] == str(link)
    assert saved["content"] == "new"
    assert target.read_text(encoding="utf-8").endswith("new\n")
    assert target.stat().st_mode & 0o777 == 0o640


def _save_runtime_test_skills(tmp_path):
    save_skill(
        skills_dir=str(tmp_path),
        title="Create Agent Skill",
        description="Help the user draft a reusable markdown skill for the agent.",
        when_to_use="Use when the user wants to create, improve, or save a reusable skill.",
        tags=["skill", "skills", "create"],
        content="Draft a reusable skill.",
    )
    save_skill(
        skills_dir=str(tmp_path),
        title="Ladder Rung Analysis",
        description="Analyze ladder rung walking videos and paw placement metrics.",
        when_to_use="Use for ladder rung walking behavioral analysis.",
        tags=["ladder", "analysis"],
        content="Measure paw placement and slips from tracking data.",
    )


def test_skill_draft_helpers_partition_accept_and_exclude_from_index(tmp_path):
    save_skill(
        skills_dir=str(tmp_path),
        title="Library Skill",
        description="Ready to use.",
        tags=["analysis"],
        content="Use this in the library.",
        enabled=True,
    )
    save_skill(
        skills_dir=str(tmp_path),
        title="Draft Skill",
        description="Waiting for review.",
        tags=["tracking", "auto-drafted", "candidate"],
        content="Draft workflow steps.",
        enabled=False,
    )

    library = list_library_skills(str(tmp_path))
    drafts = list_draft_skills(str(tmp_path))
    assert [skill["title"] for skill in library] == ["Library Skill"]
    assert [skill["title"] for skill in drafts] == ["Draft Skill"]
    assert is_skill_draft(drafts[0]) is True
    assert is_skill_draft(library[0]) is False

    index = list_enabled_skill_index(skills_dir=str(tmp_path))
    assert [skill["id"] for skill in index] == ["library-skill"]

    accepted = accept_skill_draft(drafts[0], skills_dir=str(tmp_path))
    assert accepted["enabled"] is True
    assert "auto-drafted" not in accepted["tags"]
    assert "candidate" not in accepted["tags"]
    assert list_draft_skills(str(tmp_path)) == []
    assert len(list_library_skills(str(tmp_path))) == 2


def test_skill_index_filters_skill_creation_when_user_asks_to_use_skills(tmp_path):
    _save_runtime_test_skills(tmp_path)
    analysis_data = {
        "skills_settings": {
            "skills/auto_enabled": True,
            "paths/skills": str(tmp_path),
        }
    }

    messages = _build_skill_messages(
        analysis_data,
        "please use relevant skills for this ladder rung analysis",
    )

    assert messages
    content = messages[0].content
    assert "ladder-rung-analysis" in content
    assert "create-agent-skill" not in content


def test_find_skill_returns_requested_skill_not_first_enabled_skill(tmp_path):
    _save_runtime_test_skills(tmp_path)

    skill = find_skill("ladder-rung-analysis", skills_dir=str(tmp_path))

    assert skill is not None
    assert skill["id"] == "ladder-rung-analysis"
    assert skill["title"] == "Ladder Rung Analysis"


def test_active_skill_injects_full_instructions_as_system_context(tmp_path):
    _save_runtime_test_skills(tmp_path)
    analysis_data = {
        "active_skills": [
            {
                "id": "ladder-rung-analysis",
                "title": "Ladder Rung Analysis",
                "when_to_use": "Use for ladder rung walking behavioral analysis.",
                "file_path": str(tmp_path / "ladder-rung-analysis.md"),
            }
        ],
        "skills_settings": {
            "skills/auto_enabled": True,
            "paths/skills": str(tmp_path),
        },
    }

    messages = _build_skill_messages(
        analysis_data,
        "continue the ladder rung analysis",
    )

    assert messages
    combined = "\n\n".join(message.content for message in messages)
    assert "Active Skill Instructions" in combined
    assert "Ladder Rung Analysis" in combined
    assert "Use for ladder rung walking behavioral analysis." in combined
    assert "Measure paw placement and slips from tracking data." in combined
    assert "Other Available Skills" not in combined


def test_loading_same_skill_twice_returns_loop_guard(tmp_path):
    _save_runtime_test_skills(tmp_path)
    analysis_data = {
        "active_skills": [{"id": "ladder-rung-analysis", "title": "Ladder Rung Analysis"}],
        "skills_settings": {
            "skills/auto_enabled": True,
            "skills/max_active": 1,
            "paths/skills": str(tmp_path),
        },
    }

    result = load_agent_skill.func(
        state={"analysis_data": analysis_data},
        tool_call_id="call-1",
        skill_id_or_title="ladder-rung-analysis",
    )

    message = result.update["messages"][0]
    assert "already active" in message.content
    assert "Measure paw placement" not in message.content


def test_load_agent_skill_activates_without_returning_instruction_body(tmp_path):
    _save_runtime_test_skills(tmp_path)
    analysis_data = {
        "skills_settings": {
            "skills/auto_enabled": True,
            "paths/skills": str(tmp_path),
        },
    }

    result = load_agent_skill.func(
        state={"analysis_data": analysis_data},
        tool_call_id="call-1",
        skill_id_or_title="ladder-rung-analysis",
    )

    message = result.update["messages"][0]
    assert "Activated skill" in message.content
    assert "Measure paw placement and slips from tracking data." not in message.content
    assert analysis_data["active_skills"][0]["id"] == "ladder-rung-analysis"


def test_load_agent_skill_enforces_max_active_by_replacing_oldest(tmp_path):
    _save_runtime_test_skills(tmp_path)
    save_skill(
        skills_dir=str(tmp_path),
        title="Open Field Analysis",
        description="Analyze open-field exploration.",
        when_to_use="Use for open-field behavior analysis.",
        tags=["open-field", "analysis"],
        content="Compute locomotion and occupancy metrics.",
    )
    analysis_data = {
        "active_skills": [{"id": "ladder-rung-analysis", "title": "Ladder Rung Analysis"}],
        "skills_settings": {
            "skills/auto_enabled": True,
            "skills/max_active": 1,
            "paths/skills": str(tmp_path),
        },
    }

    result = load_agent_skill.func(
        state={"analysis_data": analysis_data},
        tool_call_id="call-1",
        skill_id_or_title="open-field-analysis",
    )

    message = result.update["messages"][0]
    assert "Activated skill" in message.content
    assert "Deactivated older active skill" in message.content
    assert [skill["id"] for skill in analysis_data["active_skills"]] == ["open-field-analysis"]


def test_active_skill_normalization_enforces_max_active_for_saved_sessions(tmp_path):
    _save_runtime_test_skills(tmp_path)
    saved = save_skill(
        skills_dir=str(tmp_path),
        title="Open Field Analysis",
        description="Analyze open-field exploration.",
        when_to_use="Use for open-field behavior analysis.",
        tags=["open-field", "analysis"],
        content="Compute locomotion and occupancy metrics.",
    )
    analysis_data = {
        "active_skills": [
            {
                "id": "ladder-rung-analysis",
                "title": "Ladder Rung Analysis",
                "file_path": str(tmp_path / "ladder-rung-analysis.md"),
            },
            {
                "id": saved["id"],
                "title": saved["title"],
                "file_path": saved["file_path"],
            },
        ],
        "skills_settings": {
            "skills/auto_enabled": True,
            "skills/max_active": 1,
            "paths/skills": str(tmp_path),
        },
    }

    messages = _build_skill_messages(analysis_data, "continue")
    combined = "\n\n".join(message.content for message in messages)

    assert [skill["id"] for skill in analysis_data["active_skills"]] == ["open-field-analysis"]
    assert "### Active Skill 1: Open Field Analysis" in combined
    assert "### Active Skill 1: Ladder Rung Analysis" not in combined


def test_agent_keeps_skill_loader_visible_after_one_skill_is_active(monkeypatch):
    captured = {}

    def fake_get_tools(settings=None):
        captured["settings"] = dict(settings or {})
        return []

    class FakeLLM:
        def invoke(self, messages, config=None):
            return AIMessage(content="done")

    def fake_create_llm_with_tools(model_name, tools, streaming=True, **kwargs):
        captured["tools"] = tools
        captured["reasoning_effort"] = kwargs.get("reasoning_effort")
        return FakeLLM()

    monkeypatch.setattr("graph.get_tools", fake_get_tools)
    monkeypatch.setattr("graph.create_llm_with_tools", fake_create_llm_with_tools)

    _call_agent(
        {
            "messages": [
                HumanMessage(content="use the ladder rung skill"),
                AIMessage(content="Skill loaded."),
            ],
            "analysis_data": {
                "active_skills": [{"id": "ladder-rung-analysis", "title": "Ladder Rung Analysis"}],
                "reasoning_effort": "high",
                "skills_settings": {
                    "skills/auto_enabled": True,
                },
            },
        },
        {"configurable": {"model": "test-model"}},
    )

    assert captured["settings"]["skills/auto_enabled"] is True
    assert captured["reasoning_effort"] == "high"


def test_agent_keeps_active_skill_across_new_user_turn(tmp_path, monkeypatch):
    captured = {}
    _save_runtime_test_skills(tmp_path)

    def fake_get_tools(settings=None):
        captured["settings"] = dict(settings or {})
        return []

    class FakeLLM:
        def invoke(self, messages, config=None):
            captured["messages"] = messages
            return AIMessage(content="done")

    def fake_create_llm_with_tools(model_name, tools, streaming=True, **kwargs):
        captured["tools"] = tools
        return FakeLLM()

    monkeypatch.setattr("graph.get_tools", fake_get_tools)
    monkeypatch.setattr("graph.create_llm_with_tools", fake_create_llm_with_tools)

    analysis_data = {
        "active_skills": [
            {
                "id": "ladder-rung-analysis",
                "title": "Ladder Rung Analysis",
                "when_to_use": "Use for ladder rung walking behavioral analysis.",
                "file_path": str(tmp_path / "ladder-rung-analysis.md"),
                "status": "pending",
            }
        ],
        "skills_settings": {
            "skills/auto_enabled": True,
            "paths/skills": str(tmp_path),
        },
    }

    _call_agent(
        {
            "messages": [HumanMessage(content="continue the ladder rung analysis")],
            "analysis_data": analysis_data,
        },
        {"configurable": {"model": "test-model"}},
    )

    assert analysis_data["active_skills"]
    assert analysis_data["active_skills"][0]["id"] == "ladder-rung-analysis"
    assert captured["settings"]["skills/auto_enabled"] is True
    system_text = "\n".join(
        getattr(message, "content", "")
        for message in captured["messages"]
        if getattr(message, "type", None) == "system"
    )
    assert "Active Skill Instructions" in system_text
    assert "Ladder Rung Analysis" in system_text
    assert "Measure paw placement and slips from tracking data." in system_text


def test_long_active_skill_body_survives_tool_output_summarization_limit(tmp_path, monkeypatch):
    long_instruction = (
        "Start long skill instructions.\n" + ("calibration detail\n" * 180) + "END_OF_LONG_SKILL"
    )
    saved = save_skill(
        skills_dir=str(tmp_path),
        title="Long Calibration Skill",
        description="Exercise a long skill body.",
        when_to_use="Use for long calibration workflows.",
        tags=["calibration"],
        content=long_instruction,
        enabled=True,
    )
    assert len(long_instruction) > 1800

    captured = {}

    def fake_get_tools(settings=None):
        return []

    class FakeLLM:
        def invoke(self, messages, config=None):
            captured["messages"] = messages
            return AIMessage(content="done")

    def fake_create_llm_with_tools(model_name, tools, streaming=True, **kwargs):
        return FakeLLM()

    monkeypatch.setattr("graph.get_tools", fake_get_tools)
    monkeypatch.setattr("graph.create_llm_with_tools", fake_create_llm_with_tools)

    _call_agent(
        {
            "messages": [HumanMessage(content="continue calibration")],
            "analysis_data": {
                "active_skills": [
                    {
                        "id": saved["id"],
                        "title": saved["title"],
                        "file_path": saved["file_path"],
                    }
                ],
                "skills_settings": {
                    "skills/auto_enabled": True,
                    "paths/skills": str(tmp_path),
                },
            },
        },
        {"configurable": {"model": "test-model"}},
    )

    system_text = "\n".join(
        getattr(message, "content", "")
        for message in captured["messages"]
        if getattr(message, "type", None) == "system"
    )
    assert "Start long skill instructions." in system_text
    assert "END_OF_LONG_SKILL" in system_text
    assert "TOOL_CONTEXT_SUMMARY" not in system_text


def test_skill_candidate_auto_draft_skips_similar_existing_skill(tmp_path, monkeypatch):
    save_skill(
        skills_dir=str(tmp_path),
        title="Compare Groups From Tracking Metrics",
        description="Analyze grouped behavior videos from tracking metrics.",
        when_to_use="Use after tracking multiple videos with condition labels.",
        tags=["tracking", "group-comparison"],
        content="Compute per-video metrics and compare groups.",
        enabled=True,
    )

    class FakeLLM:
        def invoke(self, messages):
            return AIMessage(
                content="""{
                "should_draft": true,
                "reason": "Another group comparison workflow.",
                "title": "Group Comparison From Tracking Data",
                "description": "Compare behavior groups using tracking metrics.",
                "when_to_use": "Use after tracking multiple videos with condition labels.",
                "tags": ["tracking", "group-comparison"],
                "content": "Load tracking datasets, compute metrics, and compare groups."
            }"""
            )

    monkeypatch.setattr("core.skill_learning.create_llm", lambda *args, **kwargs: FakeLLM())
    analysis_data = {
        "skills_settings": {
            "skills/auto_enabled": True,
            "skills/auto_draft_candidates": True,
            "skills/reflection_cadence": 1,
            "paths/skills": str(tmp_path),
        }
    }
    state = {"messages": [], "input_messages_len": [1], "analysis_data": analysis_data}
    messages = [
        HumanMessage(content="compare the groups from the tracked videos"),
        ToolMessage(
            content="Computed metrics for 12 videos.", tool_call_id="call-1", name="python_repl_tool"
        ),
    ]

    saved = maybe_autodraft_skill_candidate(
        state,
        messages,
        AIMessage(content="Done."),
        "test-model",
    )

    assert saved is None
    assert len(list_skills(str(tmp_path))) == 1
    assert analysis_data["skill_learning"]["latest_skip"]["reason"] == "duplicate_existing_skill"


def test_skill_similarity_helpers_detect_near_duplicate_titles(tmp_path):
    existing = save_skill(
        skills_dir=str(tmp_path),
        title="Ladder Rung Analysis",
        description="Analyze ladder rung walking videos and paw placement metrics.",
        when_to_use="Use for ladder rung walking behavioral analysis.",
        tags=["ladder", "analysis"],
        content="Measure paw placement and slips from tracking data.",
        enabled=True,
    )
    candidate = {
        "title": "Ladder Rung Walking Analysis",
        "description": "Analyze ladder rung walking and paw placement.",
        "when_to_use": "Use for ladder rung walking behavioral analysis.",
        "tags": ["ladder", "analysis"],
        "content": "Measure paw placement from tracking data.",
    }

    similar, score = find_similar_skill(candidate, skills_dir=str(tmp_path))

    assert similar is not None
    assert similar["id"] == existing["id"]
    assert score >= 0.68


def test_skill_candidate_auto_draft_saves_disabled_candidate(tmp_path, monkeypatch):
    class FakeLLM:
        def invoke(self, messages):
            return AIMessage(
                content="""{
                "should_draft": true,
                "reason": "The run used a reusable tracking-analysis workflow.",
                "title": "Compare Groups From Tracking Metrics",
                "description": "Analyze grouped behavior videos from tracking metrics.",
                "when_to_use": "Use after tracking multiple videos with condition labels.",
                "tags": ["tracking", "group-comparison"],
                "content": "1. Discover tracking datasets with list_tracking_datasets().\\n2. Load datasets with load_tracking_dataset().\\n3. Compute per-video metrics and validate missingness before comparing groups."
            }"""
            )

    monkeypatch.setattr("core.skill_learning.create_llm", lambda *args, **kwargs: FakeLLM())
    analysis_data = {
        "skills_settings": {
            "skills/auto_enabled": True,
            "skills/auto_draft_candidates": True,
            "skills/reflection_cadence": 1,
            "paths/skills": str(tmp_path),
        }
    }
    state = {
        "messages": [],
        "input_messages_len": [1],
        "analysis_data": analysis_data,
    }
    messages = [
        HumanMessage(content="compare the groups from the tracked videos"),
        AIMessage(content="", tool_calls=[{"name": "python_repl_tool", "args": {}, "id": "call-1"}]),
        ToolMessage(
            content="Computed metrics for 12 videos and published group comparison plots.",
            tool_call_id="call-1",
            name="python_repl_tool",
        ),
    ]
    response = AIMessage(content="Done, the group comparison is ready.")

    saved = maybe_autodraft_skill_candidate(state, messages, response, "test-model")
    skills = list_skills(str(tmp_path))

    assert saved is not None
    assert saved["enabled"] is False
    assert saved["title"] == "Compare Groups From Tracking Metrics"
    assert "auto-drafted" in saved["tags"]
    assert any(skill["title"] == "Compare Groups From Tracking Metrics" for skill in skills)
    assert (
        analysis_data["skill_learning"]["latest_candidate"]["title"] == "Compare Groups From Tracking Metrics"
    )


def test_skill_candidate_auto_draft_skips_failed_tool_runs(tmp_path, monkeypatch):
    called = False

    def fake_create_llm(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("LLM should not be called for failed tool runs")

    monkeypatch.setattr("core.skill_learning.create_llm", fake_create_llm)
    analysis_data = {
        "skills_settings": {
            "skills/auto_enabled": True,
            "skills/auto_draft_candidates": True,
            "skills/reflection_cadence": 1,
            "paths/skills": str(tmp_path),
        }
    }
    state = {"input_messages_len": [1], "analysis_data": analysis_data}
    messages = [
        HumanMessage(content="analyze this"),
        ToolMessage(
            content="Error executing code: traceback",
            tool_call_id="call-1",
            name="python_repl_tool",
            status="error",
        ),
    ]

    saved = maybe_autodraft_skill_candidate(
        state,
        messages,
        AIMessage(content="I could not finish."),
        "test-model",
    )

    assert saved is None
    assert called is False
    assert list(tmp_path.glob("*.md")) == []


# Robustness: soft dedup, recovered errors, generic artifacts, visibility
def _fake_llm(content_json):
    class FakeLLM:
        def invoke(self, messages):
            return AIMessage(content=content_json)

    return FakeLLM()


def _autodraft_state(tmp_path):
    analysis_data = {
        "skills_settings": {
            "skills/auto_enabled": True,
            "skills/auto_draft_candidates": True,
            "skills/reflection_cadence": 1,
            "paths/skills": str(tmp_path),
        }
    }
    state = {"messages": [], "input_messages_len": [1], "analysis_data": analysis_data}
    return state, analysis_data


def _ok_run_messages():
    return [
        HumanMessage(content="do a reusable analysis"),
        AIMessage(content="", tool_calls=[{"name": "python_repl_tool", "args": {}, "id": "c1"}]),
        ToolMessage(content="Computed and published results.", tool_call_id="c1", name="python_repl_tool"),
    ]


_UNIQUE_CANDIDATE = """{
  "should_draft": true,
  "reason": "Reusable workflow.",
  "title": "Novel Zone Occupancy Workflow",
  "description": "Compute compartment occupancy from grounded arena geometry.",
  "when_to_use": "Use when computing time per zone in an open field.",
  "tags": ["zones", "occupancy"],
  "content": "1. Reuse grounded corners. 2. Build zones. 3. Compute occupancy and QA."
}"""


def test_overlapping_candidate_is_drafted_with_flag(tmp_path, monkeypatch):
    import core.skill_library as skills_mod

    existing = {"id": "existing-zone-skill", "title": "Existing Zone Skill"}
    monkeypatch.setattr(skills_mod, "find_similar_skill", lambda *a, **k: (existing, 0.75))
    monkeypatch.setattr("core.skill_learning.create_llm", lambda *a, **k: _fake_llm(_UNIQUE_CANDIDATE))

    state, analysis_data = _autodraft_state(tmp_path)
    saved = maybe_autodraft_skill_candidate(state, _ok_run_messages(), AIMessage(content="Done."), "m")

    assert saved is not None  # mid-overlap is drafted, not silently dropped
    assert "possible-overlap" in saved["tags"]
    rec = analysis_data["skill_learning"]["latest_candidate"]
    assert rec["possible_overlap"]["id"] == "existing-zone-skill"


def test_near_exact_duplicate_is_skipped(tmp_path, monkeypatch):
    import core.skill_library as skills_mod

    existing = {"id": "dup-skill", "title": "Dup Skill"}
    monkeypatch.setattr(skills_mod, "find_similar_skill", lambda *a, **k: (existing, 0.95))
    monkeypatch.setattr("core.skill_learning.create_llm", lambda *a, **k: _fake_llm(_UNIQUE_CANDIDATE))

    state, analysis_data = _autodraft_state(tmp_path)
    saved = maybe_autodraft_skill_candidate(state, _ok_run_messages(), AIMessage(content="Done."), "m")

    assert saved is None
    assert analysis_data["skill_learning"]["latest_skip"]["reason"] == "duplicate_existing_skill"


def test_recovered_error_run_still_drafts(tmp_path, monkeypatch):
    monkeypatch.setattr("core.skill_learning.create_llm", lambda *a, **k: _fake_llm(_UNIQUE_CANDIDATE))
    state, _analysis_data = _autodraft_state(tmp_path)
    messages = [
        HumanMessage(content="do a reusable analysis"),
        ToolMessage(
            content="Error executing code: traceback",
            tool_call_id="c1",
            name="python_repl_tool",
            status="error",
        ),
        ToolMessage(content="Recovered and published results.", tool_call_id="c2", name="python_repl_tool"),
    ]
    saved = maybe_autodraft_skill_candidate(state, messages, AIMessage(content="Done."), "m")
    assert saved is not None  # net success despite a recovered error


def test_generic_file_types_are_not_rejected(tmp_path, monkeypatch):
    candidate = _UNIQUE_CANDIDATE.replace("Build zones.", "Save filtered coords as .npy and overlay as .mp4.")
    monkeypatch.setattr("core.skill_learning.create_llm", lambda *a, **k: _fake_llm(candidate))
    state, _analysis_data = _autodraft_state(tmp_path)
    saved = maybe_autodraft_skill_candidate(state, _ok_run_messages(), AIMessage(content="Done."), "m")
    assert saved is not None  # .npy/.mp4 are generic, no longer auto-rejected


def test_local_paths_are_still_rejected(tmp_path, monkeypatch):
    candidate = _UNIQUE_CANDIDATE.replace(
        "Build zones.", "Load /home/example/data/run.npy from conversation_histories/sess1."
    )
    monkeypatch.setattr("core.skill_learning.create_llm", lambda *a, **k: _fake_llm(candidate))
    state, _analysis_data = _autodraft_state(tmp_path)
    saved = maybe_autodraft_skill_candidate(state, _ok_run_messages(), AIMessage(content="Done."), "m")
    assert saved is None  # absolute/session-local paths still blocked


def test_describe_latest_skill_outcome_reports_draft_and_skip():
    from core.skill_learning import describe_latest_skill_outcome

    drafted = {"skill_learning": {"latest_candidate": {"title": "My Skill"}}}
    assert "My Skill" in describe_latest_skill_outcome(drafted)

    protocol = {"skill_learning": {"latest_candidate": {"title": "My Protocol", "kind": "protocol"}}}
    assert "protocol candidate" in describe_latest_skill_outcome(protocol)

    overlap = {
        "skill_learning": {
            "latest_candidate": {"title": "My Skill", "possible_overlap": {"title": "Old Skill"}}
        }
    }
    assert "Old Skill" in describe_latest_skill_outcome(overlap)

    skipped = {
        "skill_learning": {
            "latest_skip": {"reason": "duplicate_existing_skill", "similar_skill_title": "Existing"}
        }
    }
    note = describe_latest_skill_outcome(skipped)
    assert "Skipped" in note and "Existing" in note

    assert describe_latest_skill_outcome({}) is None


# Cross-run reflection: digests, cadence, defer, protocols, revisions
def test_run_digest_captures_tools_and_outcome():
    from core.run_digest import build_run_digest, recent_run_digests, record_run_digest

    state = {"input_messages_len": [1], "analysis_data": {}}
    messages = [
        HumanMessage(content="seed"),
        HumanMessage(content="compute zone occupancy"),
        AIMessage(content="", tool_calls=[{"name": "pointing_tool", "args": {}, "id": "a"}]),
        ToolMessage(content="Pointing complete.", tool_call_id="a", name="pointing_tool"),
        ToolMessage(content="Published occupancy.", tool_call_id="b", name="python_repl_tool"),
    ]
    digest = build_run_digest(state, messages, AIMessage(content="Done."))
    assert digest["tools"] == ["pointing_tool", "python_repl_tool"]
    assert digest["outcome"] == "success"
    assert digest["request"] == "compute zone occupancy"

    data = {}
    record_run_digest(data, digest)
    assert recent_run_digests(data, 5)[-1]["n_steps"] == 2


def test_reflection_runs_only_every_nth_run(tmp_path, monkeypatch):
    calls = {"n": 0}

    def fake_create_llm(*a, **k):
        calls["n"] += 1
        return _fake_llm(_UNIQUE_CANDIDATE)

    monkeypatch.setattr("core.skill_learning.create_llm", fake_create_llm)
    analysis_data = {
        "skills_settings": {
            "skills/auto_enabled": True,
            "skills/auto_draft_candidates": True,
            "skills/reflection_cadence": 5,
            "paths/skills": str(tmp_path),
        }
    }
    state = {"input_messages_len": [1], "analysis_data": analysis_data}
    for _ in range(5):
        maybe_autodraft_skill_candidate(state, _ok_run_messages(), AIMessage(content="Done."), "m")

    assert calls["n"] == 1  # only the 5th run triggered reflection
    assert analysis_data["skill_learning"]["run_count"] == 5


def test_reflector_defer_proposes_nothing(tmp_path, monkeypatch):
    defer = '{"defer": true, "should_draft": false, "reason": "analysis ongoing"}'
    monkeypatch.setattr("core.skill_learning.create_llm", lambda *a, **k: _fake_llm(defer))
    state, analysis_data = _autodraft_state(tmp_path)
    saved = maybe_autodraft_skill_candidate(state, _ok_run_messages(), AIMessage(content="Done."), "m")
    assert saved is None
    assert analysis_data["skill_learning"]["latest_skip"]["reason"] == "analysis_in_progress"


_PROTOCOL_CANDIDATE = """{
  "defer": false,
  "should_draft": true,
  "kind": "protocol",
  "reason": "full assay workflow",
  "refines_existing_id": "",
  "title": "NORT Full Analysis",
  "description": "End-to-end novel object recognition analysis.",
  "when_to_use": "Use to analyze a complete NORT experiment.",
  "tags": ["nort"],
  "content": "1. Ground arena. 2. Track. 3. Define zones. 4. Metrics. 5. QA."
}"""


def test_protocol_kind_is_saved_to_protocols_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("core.skill_learning.create_llm", lambda *a, **k: _fake_llm(_PROTOCOL_CANDIDATE))
    skills_dir = tmp_path / "skills"
    protocols_dir = tmp_path / "protocols"
    analysis_data = {
        "skills_settings": {
            "skills/auto_enabled": True,
            "skills/auto_draft_candidates": True,
            "skills/reflection_cadence": 1,
            "paths/skills": str(skills_dir),
            "paths/protocols": str(protocols_dir),
        }
    }
    state = {"input_messages_len": [1], "analysis_data": analysis_data}
    saved = maybe_autodraft_skill_candidate(state, _ok_run_messages(), AIMessage(content="Done."), "m")

    assert saved is not None
    assert str(protocols_dir) in saved["file_path"]
    assert saved["type"] == "protocol"
    assert analysis_data["skill_learning"]["latest_candidate"]["kind"] == "protocol"
    # protocols dir must NOT be seeded with the default skill
    assert not (protocols_dir / "create-agent-skill.md").exists()


def test_revision_draft_supersedes_original_on_accept(tmp_path):
    from pathlib import Path

    from core.skill_library import accept_skill_draft, find_skill, save_skill

    skills_dir = str(tmp_path)
    original = save_skill(
        skills_dir=skills_dir,
        title="Define Arena Zones",
        description="v1",
        when_to_use="zones",
        tags=["zones"],
        content="OLD CONTENT",
        enabled=True,
    )
    revision = save_skill(
        skills_dir=skills_dir,
        title="Define Arena Zones",
        description="v2",
        when_to_use="zones",
        tags=["zones", "auto-drafted", "candidate"],
        content="NEW IMPROVED CONTENT",
        enabled=False,
        revises=original["id"],
    )
    assert revision["file_path"] != original["file_path"]  # distinct draft file

    accept_skill_draft(revision, skills_dir=skills_dir)

    target = find_skill(original["id"], skills_dir=skills_dir)
    assert "NEW IMPROVED CONTENT" in target["content"]
    assert target["enabled"] is True
    backup = Path(original["file_path"]).with_name(Path(original["file_path"]).name + ".bak")
    assert backup.exists() and "OLD CONTENT" in backup.read_text()
    assert not Path(revision["file_path"]).exists()  # revision draft consumed


def test_duplicate_threshold_setting_controls_suppression(tmp_path, monkeypatch):
    import core.skill_library as skills_mod

    existing = {"id": "x", "title": "X"}
    monkeypatch.setattr(skills_mod, "find_similar_skill", lambda *a, **k: (existing, 0.8))
    monkeypatch.setattr("core.skill_learning.create_llm", lambda *a, **k: _fake_llm(_UNIQUE_CANDIDATE))

    # Aggressive: a 0.75 cutoff makes a 0.8-similar proposal a duplicate -> skipped.
    state, analysis_data = _autodraft_state(tmp_path)
    analysis_data["skills_settings"]["skills/duplicate_threshold"] = 0.75
    saved = maybe_autodraft_skill_candidate(state, _ok_run_messages(), AIMessage(content="Done."), "m")
    assert saved is None
    assert analysis_data["skill_learning"]["latest_skip"]["reason"] == "duplicate_existing_skill"

    # Lenient (default 0.9): the same 0.8 proposal is only an overlap -> drafted, flagged.
    second = tmp_path / "second"
    second.mkdir()
    state2, _ = _autodraft_state(second)
    saved2 = maybe_autodraft_skill_candidate(state2, _ok_run_messages(), AIMessage(content="Done."), "m")
    assert saved2 is not None
    assert "possible-overlap" in saved2["tags"]


def test_bundled_skill_is_seeded_once_and_local_edits_stay_local(tmp_path, monkeypatch):
    from core import skill_library as skills

    monkeypatch.setattr(skills, "REPO_ROOT", tmp_path)
    identifier = "define-operational-behavior-with-user-confirmation"
    items = {item["id"]: item for item in skills.list_skills()}
    assert identifier in items
    local = tmp_path / "skills" / (identifier + ".md")
    assert local.is_file()
    local.unlink()
    assert identifier not in {item["id"] for item in skills.list_skills()}
