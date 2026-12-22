"""Reuse of methods, lessons and literature across studies."""

import json
import re
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import tools.interactive.research_context as research_context
from core import lab_memory, method_library
from core.learning_ledger import read_learning_events
from tools.interactive.research_context import GoogleScholarAPI

# Shared libraries
# Per-experiment reuse of the shared libraries: reuse mode, pins, change types,
# playbooks, the method library and lessons from fixed errors.


OPEN_FIELD_REQUEST = (
    "Analyse this open-field study end to end; quantify centre time in the arena, rearing and grooming "
    "for every mouse and compare the groups."
)


def _data(tmp_path, experiment_id="exp_A", **extra):
    data = {
        "experiment_id": experiment_id,
        "operational_definition_library_dir": str(tmp_path / "defs"),
        "method_library_dir": str(tmp_path / "methods"),
        "lesson_library_dir": str(tmp_path / "lessons"),
        "skills_settings": {
            "paths/protocols": str(tmp_path / "protocols"),
            "paths/skills": str(tmp_path / "skills"),
        },
        "learning_ledger_path": str(tmp_path / "ledger.jsonl"),
    }
    data.update(extra)
    return data


def _with_frame_size(data, frame_size):
    data.setdefault("lab_memory", {})["setup"] = {"frame_size": frame_size, "_source": None}
    return data


def _defs(data):
    from tools.registry import operational_definition_library

    def call(**kwargs):
        result = operational_definition_library.func({"analysis_data": data}, "call", **kwargs)
        data.update(result.update.get("analysis_data") or {})
        return json.loads(result.update["messages"][0].content.split("\n", 1)[1])

    return call


def _events(tmp_path):
    return read_learning_events(tmp_path / "ledger.jsonl")


def test_lab_memory_tool_binds_replies_to_the_call_and_experiment(tmp_path):
    from tools.registry import lab_memory as tool

    state = {"analysis_data": _data(tmp_path)}
    for call_id, mode, expected in [("first", "off", "success"), ("second", "unknown", "error")]:
        response = tool.func(state, call_id, action="set_mode", mode=mode, reason="independent review")
        (message,) = response.update["messages"]
        assert (message.tool_call_id, message.name, message.status) == (call_id, "lab_memory", expected)
        heading, body = message.content.split("\n", 1)
        assert heading == "LAB_MEMORY"
        assert json.loads(body)["action"] == "set_mode"
        assert lab_memory.reuse_mode(response.update["analysis_data"]) == "off"


def test_reuse_mode_defaults_to_suggest_and_off_hides_the_libraries(tmp_path):
    first = _data(tmp_path, review_policy="autonomous")
    _defs(first)(
        action="accept",
        term="centre time fraction",
        definition="Fraction of frames with the body centre in the central 50% square.",
    )

    second = _data(tmp_path, experiment_id="exp_B", review_policy="autonomous")
    call = _defs(second)
    assert lab_memory.reuse_mode(second) == "suggest"
    assert call(action="search", query="centre time")["matches"][0]["id"] == "centre-time-fraction"

    lab_memory.set_reuse_mode(second, "off", reason="the user wants new definitions for this study")
    hidden = call(action="search", query="centre time")
    assert hidden["matches"] == [] and hidden["reuse_mode"] == "off"
    assert "off" in call(action="use", definition_id="centre-time-fraction")["error"]
    own = call(
        action="accept",
        term="centre time",
        definition="Fraction of frames with the nose in the central 40% square.",
    )
    assert own["outcome"] == "created"
    assert "library_reuse_mode" in [event["event"] for event in _events(tmp_path)]


def test_pinned_version_survives_a_later_correction(tmp_path):
    _defs(_data(tmp_path))(action="accept", term="freezing", definition="No movement for 1 s.")
    second = _data(tmp_path, experiment_id="exp_B")
    use = _defs(second)
    assert use(action="use", definition_id="freezing")["pinned_version"] == 1

    corrected = _defs(_data(tmp_path, experiment_id="exp_C"))(
        action="accept",
        definition_id="freezing",
        term="freezing",
        definition="No movement for 2 s.",
        change_type="correction",
        change_reason="1 s counts pauses between steps",
    )
    assert corrected["outcome"] == "revised" and corrected["definition"]["version"] == 2

    again = use(action="use", definition_id="freezing")
    assert again["definition"]["definition"] == "No movement for 1 s."
    assert again["newer_version"]["version"] == 2
    latest = use(action="use", definition_id="freezing", version="latest")
    assert latest["definition"]["definition"] == "No movement for 2 s."
    assert lab_memory.pinned_version(second, "definition", "freezing") == 2


# Change types
def test_unattended_run_stores_a_setup_variant_instead_of_correcting(tmp_path):
    _defs(_data(tmp_path, review_policy="autonomous"))(
        action="accept",
        term="supported rearing",
        definition="Nose beyond the floor edge by more than 12 px.",
        scope={"setup": "ETH box"},
    )
    roche = _with_frame_size(_data(tmp_path, experiment_id="exp_B", review_policy="autonomous"), "1024x1024")
    call = _defs(roche)

    used = call(action="use", definition_id="supported-rearing")
    assert any("pixel" in warning for warning in used["fit_warnings"])

    for change_type in ("correction", ""):
        blocked = call(
            action="accept",
            definition_id="supported-rearing",
            term="supported rearing",
            definition="Nose beyond the floor edge by more than 20 px.",
            change_type=change_type,
            change_reason="larger image",
        )
        assert blocked["outcome"] == "blocked_correction_unattended"
        assert "setup_variant" in blocked["error"]

    variant = call(
        action="accept",
        change_type="setup_variant",
        definition_id="supported-rearing",
        term="supported rearing",
        definition="Nose beyond the floor edge by more than 20 px.",
        scope={"setup": "Roche box"},
        change_reason="the Roche camera has a larger image",
    )
    assert variant["outcome"] == "variant"
    variant_id = variant["definition"]["id"]
    assert variant_id.startswith("supported-rearing-for-roche")
    assert variant["definition"]["variant_of"] == "supported-rearing"
    assert variant["definition"]["scope"]["frame_size"] == "1024x1024"

    from core.operational_definitions import get_definition

    base = get_definition("supported-rearing", library_dir=tmp_path / "defs")
    assert base["version"] == 1 and base["variants"] == [variant_id]
    assert variant_id in lab_memory.pinned_items(roche, "definition")
    assert "definition_variant" in [event["event"] for event in _events(tmp_path)]


def test_unattended_run_may_correct_a_definition_it_made_itself(tmp_path):
    call = _defs(_data(tmp_path, review_policy="autonomous"))
    call(action="accept", term="grooming time", definition="Curled posture for 2 s.")
    revised = call(
        action="accept",
        definition_id="grooming-time",
        term="grooming time",
        definition="Curled, stationary posture for 2 s.",
        change_reason="add stationary",
    )
    assert revised["outcome"] == "revised"


def test_ask_mode_revision_names_the_three_kinds_of_change(tmp_path):
    call = _defs(_data(tmp_path))
    call(action="accept", term="grooming time", definition="Curled posture for 2 s.")
    blocked = call(
        action="accept",
        definition_id="grooming-time",
        term="grooming time",
        definition="Curled posture for 3 s.",
    )
    assert blocked["outcome"] == "blocked_revision"
    for word in ("correction", "setup_variant", "override"):
        assert word in blocked["error"]


def test_override_applies_to_one_experiment_only(tmp_path):
    _defs(_data(tmp_path))(action="accept", term="grooming", definition="Curled posture for 2 s.")
    lab = _data(tmp_path, experiment_id="exp_B")
    call = _defs(lab)
    refused = call(
        action="accept", change_type="override", definition_id="grooming", definition="Our lab rule."
    )
    assert refused["outcome"] == "blocked_change_type"
    stored = call(
        action="accept",
        change_type="override",
        provided_by="user",
        definition_id="grooming",
        definition="Paw strokes over the face for at least 1 s.",
        change_reason="lab rule",
    )
    assert stored["outcome"] == "override" and stored["definition"]["experiment_only"] is True

    from core.operational_definitions import get_definition

    assert get_definition("grooming", library_dir=tmp_path / "defs")["version"] == 1
    assert call(action="search", query="grooming")["matches"][0]["id"] == "override--grooming"
    assert "override--grooming" in lab_memory.pinned_items(lab, "definition")
    other = _defs(_data(tmp_path, experiment_id="exp_C"))(action="search", query="grooming")
    assert other["matches"][0]["id"] == "grooming"


def test_declined_definition_is_recorded_and_not_offered_again(tmp_path):
    _defs(_data(tmp_path))(action="accept", term="immobility", definition="Below 2 px per frame for 2 s.")
    data = _data(tmp_path, experiment_id="exp_B")
    call = _defs(data)
    assert "change_reason" in call(action="decline", definition_id="immobility")["error"]
    declined = call(
        action="decline",
        definition_id="immobility",
        change_reason="forced swim: immobility means floating, not a resting mouse",
    )
    assert declined["declined"]["reason"].startswith("forced swim")
    found = call(action="search", query="immobility")
    assert "immobility" not in [item["id"] for item in found["matches"]]
    assert found["declined_here"] == ["immobility"]
    event = [item for item in _events(tmp_path) if item["event"] == "library_item_declined"][-1]
    assert event["kind"] == "definition" and event["item_id"] == "immobility"


# Playbooks
def _open_field_protocol(tmp_path, **extra):
    from behaveagent_qt.utils.skills import save_skill

    return save_skill(
        skills_dir=str(tmp_path / "protocols"),
        title="Open field: video to group metrics",
        when_to_use="Open-field arena study with tracking and a group comparison.",
        tags=["open-field", "arena"],
        content="v1 steps",
        skill_type="protocol",
        paradigm="open field",
        **extra,
    )


def test_playbook_is_suggested_pinned_and_versioned(tmp_path):
    from behaveagent_qt.utils.skills import accept_skill_draft, protocol_version_path, save_skill

    general = _open_field_protocol(tmp_path)
    first = _data(tmp_path)
    suggested = lab_memory.suggested_playbook(first, OPEN_FIELD_REQUEST)
    assert suggested["id"] == general["id"] and suggested["version"] == 1

    revision = save_skill(
        skills_dir=str(tmp_path / "protocols"),
        title=general["title"],
        when_to_use=general["when_to_use"],
        tags=["open-field", "auto-drafted", "candidate"],
        content="v2 steps",
        enabled=False,
        skill_type="protocol",
        revises=general["id"],
    )
    updated = accept_skill_draft(revision, skills_dir=str(tmp_path / "protocols"))
    assert updated["version"] == 2 and updated["paradigm"] == "open field"
    assert Path(protocol_version_path(general["file_path"], 1)).exists()

    pinned = lab_memory.suggested_playbook(first, OPEN_FIELD_REQUEST)
    assert pinned["version"] == 1 and "v1 steps" in pinned["content"]
    text = lab_memory.playbook_message_text(pinned)
    assert "Suggested Playbook" in text and "library now has v2" in text

    second = _data(tmp_path, experiment_id="exp_B")
    assert lab_memory.suggested_playbook(second, OPEN_FIELD_REQUEST)["version"] == 2
    lab_memory.decline_item(second, "playbook", general["id"], "forced swim study, not open field")
    assert lab_memory.suggested_playbook(second, OPEN_FIELD_REQUEST) is None

    third = _data(tmp_path, experiment_id="exp_C")
    lab_memory.set_reuse_mode(third, "off")
    assert lab_memory.suggested_playbook(third, OPEN_FIELD_REQUEST) is None
    unrelated = _data(tmp_path, experiment_id="exp_D")
    assert (
        lab_memory.suggested_playbook(
            unrelated, "Score immobility of each mouse in the forced swim cylinder water tank recordings."
        )
        is None
    )
    assert [event["event"] for event in _events(tmp_path)].count("playbook_suggested") == 2


def test_general_playbook_wins_a_tie_and_a_variant_needs_its_design_words(tmp_path):
    from behaveagent_qt.utils.skills import save_skill

    general = _open_field_protocol(tmp_path)
    variant = save_skill(
        skills_dir=str(tmp_path / "protocols"),
        title="Open field dose-response: ordered trend plan",
        when_to_use="Open-field arena study where the groups are dose levels.",
        tags=["open-field", "arena", "dose-response"],
        content="dose steps",
        skill_type="protocol",
        paradigm="open field",
        variant_of=general["id"],
    )
    assert lab_memory.suggested_playbook(_data(tmp_path), OPEN_FIELD_REQUEST)["id"] == general["id"]
    dose_request = (
        "Analyse this open-field study end to end; four groups received increasing dose levels; compare "
        "arena centre time and rearing across dose levels."
    )
    chosen = lab_memory.suggested_playbook(_data(tmp_path, experiment_id="exp_B"), dose_request)
    assert chosen["id"] == variant["id"] and chosen["variant_of"] == general["id"]


def test_definition_index_groups_alternatives_and_ranks_by_the_study(tmp_path):
    from core.operational_definitions import accept_definition

    library = tmp_path / "defs"
    accept_definition(
        term="tail suspension immobility", definition="No movement while hanging.", library_dir=library
    )
    accept_definition(
        term="centre time fraction", definition="Body centre in the central square.", library_dir=library
    )
    accept_definition(
        term="centre time fraction",
        definition="Nose in the central square.",
        scope={"setup": "nose"},
        change_reason="nose-based alternative",
        library_dir=library,
    )
    line = lab_memory._definition_index_line(_data(tmp_path), OPEN_FIELD_REQUEST)
    assert "3 entries, 2 terms" in line and "+1 alternative" in line
    assert line.index("centre time fraction") < line.index("tail suspension immobility")


def test_reflection_drafts_a_variant_without_touching_the_general_playbook(tmp_path):
    from behaveagent_qt.utils.skills import load_skill
    from core.skill_learning import _save_skill_candidate

    general = _open_field_protocol(tmp_path)
    data = _data(tmp_path, review_policy="autonomous")
    data["skills_settings"]["skills/auto_enable_drafts"] = True
    saved = _save_skill_candidate(
        {
            "kind": "protocol",
            "title": "Dose-response open field: ordered trend plan",
            "description": "d",
            "when_to_use": "Blinded dose-response open-field study.",
            "tags": ["dose-response"],
            "content": "dose steps",
            "variant_of": general["id"],
            "paradigm": "open field",
        },
        data,
    )
    assert saved["variant_of"] == general["id"] and saved["enabled"] is True
    unchanged = load_skill(general["file_path"])
    assert unchanged["content"] == "v1 steps" and unchanged["version"] == 1
    drafted = [event for event in _events(tmp_path) if event["event"] == "skill_drafted"][-1]
    assert drafted["variant_of"] == general["id"]


def test_load_agent_skill_finds_playbooks_and_pins_them(tmp_path):
    from tools.registry import load_agent_skill

    general = _open_field_protocol(tmp_path)
    data = _data(tmp_path)
    result = load_agent_skill.func({"analysis_data": data}, "call", skill_id_or_title=general["id"])
    assert "Activated skill" in result.update["messages"][0].content
    assert lab_memory.pinned_items(data, "playbook")[general["id"]]["loaded"] is True


def test_prompt_payload_offers_the_suggested_playbook(tmp_path):
    from graph import _suggested_playbook_messages

    _open_field_protocol(tmp_path)
    messages = _suggested_playbook_messages(_data(tmp_path), [HumanMessage(content=OPEN_FIELD_REQUEST)])
    assert messages and "Suggested Playbook" in messages[0].content and "v1 steps" in messages[0].content


# Method library
CELL = """import numpy as np
SCALE = 2.0


def _helper(values):
    return np.asarray(values, dtype=float) * SCALE


def analyze(values):
    return float(_helper(values).sum())


result = analyze([1, 2, 3])
print(result)
"""


def analyze(values):  # stands in for the function defined in the REPL call
    return values


def test_method_library_publish_find_load_validate_and_versions(tmp_path):
    from core import method_library
    from core.analysis_sdk import AnalysisSDK
    from core.repl import python_repl

    first = _data(tmp_path)
    python_repl.current_code = CELL
    published = AnalysisSDK(first).publish_method(
        "open-field-sum",
        function=analyze,
        title="Scaled sum",
        computes="doubled sum of values per open field arena",
        inputs="list of numbers",
    )
    assert published["outcome"] == "created" and published["method"]["version"] == 1
    source = (tmp_path / "methods" / "sources" / "open-field-sum" / "v1.py").read_text()
    assert "SCALE = 2.0" in source and "def _helper" in source and "result = analyze" not in source

    second = _data(tmp_path, experiment_id="exp_B")
    assert [card["id"] for card in method_library.find_methods(second, "open field arena")] == [
        "open-field-sum"
    ]
    loaded = method_library.load_method(second, "open-field-sum")
    assert loaded([1, 2]) == 6.0
    assert lab_memory.pinned_version(second, "method", "open-field-sum") == 1
    # The loaded method also reads like its card.
    assert loaded["id"] == "open-field-sum" and "SCALE" in loaded["source"]
    assert loaded.get("entry_point") == "analyze" and loaded["function"]([1]) == 2.0
    assert "source" in loaded and loaded.computes.startswith("doubled")
    assert "not yet validated" in " ".join(method_library.method_context_lines(second, "open field arena"))
    with pytest.raises(ValueError):
        method_library.validate_method(second, "open-field-sum", True, "")
    method_library.validate_method(second, "open-field-sum", True, "matched a hand count on one video")
    assert "not yet validated" not in " ".join(
        method_library.method_context_lines(second, "open field arena")
    )

    changed = method_library.source_from_cell(CELL.replace("SCALE = 2.0", "SCALE = 3.0"), "analyze")
    card = dict(title="Scaled sum", computes="tripled sum per open field arena", inputs="list of numbers")
    assert (
        method_library.publish_method(first, "open-field-sum", changed, **card)["outcome"]
        == "needs_change_reason"
    )
    second_version = method_library.publish_method(
        first, "open-field-sum", changed, change_reason="triple", **card
    )
    assert second_version["outcome"] == "new_version" and second_version["method"]["version"] == 2
    assert second_version["method"]["validated_in"] == 1

    assert method_library.load_method(second, "open-field-sum")([1, 2]) == 6.0
    third = _data(tmp_path, experiment_id="exp_C")
    assert method_library.load_method(third, "open-field-sum")([1, 2]) == 9.0

    with pytest.raises(ValueError):
        method_library.publish_method(
            first, "with-path", "def analyze():\n    return '/home/me/video.mp4'\n", **card
        )
    lab_memory.set_reuse_mode(third, "off")
    assert method_library.find_methods(third, "open field arena") == []
    with pytest.raises(ValueError):
        method_library.load_method(third, "open-field-sum")
    kinds = [event["event"] for event in _events(tmp_path)]
    assert {"method_published", "method_loaded", "method_validated"} <= set(kinds)


def test_method_search_shows_at_most_three_candidates(tmp_path):
    from core import method_library

    data = _data(tmp_path)
    for index in range(5):
        method_library.publish_method(
            data,
            f"arena-metric-{index}",
            f"def analyze(x):\n    return x + {index}\n",
            title=f"Arena metric {index}",
            computes="open field arena metric",
            inputs="numbers",
            allow_similar=True,
        )
    assert len(method_library.find_methods(_data(tmp_path, experiment_id="exp_B"), "open field arena")) == 3


# Lessons
FAILING = "frame = load_video_frame(video_ref='a.mp4')\nprint(frame)\n"


FIXED = "frame = load_video_frame(video_path='a.mp4')\nprint(frame)\n"


ERROR = (
    "Error executing code: load_video_frame() got an unexpected keyword argument 'video_ref'\n"
    "Traceback (most recent call last):\n"
    '  File "<string>", line 1, in <module>\n'
    "TypeError: load_video_frame() got an unexpected keyword argument 'video_ref'\n"
)


def test_lesson_is_learned_and_shown_in_a_later_experiment(tmp_path):
    from core import lessons

    first = _data(tmp_path)
    assert lessons.note_repl_error(first, FAILING, ERROR) == ""
    learned = lessons.note_repl_success(first, FIXED)
    assert learned and "video_path" in learned[0]["summary"]
    assert lessons.lesson_context_lines(first) == []

    second = _data(tmp_path, experiment_id="exp_B")
    assert "video_path" in " ".join(lessons.lesson_context_lines(second))
    hint = lessons.note_repl_error(second, FAILING, ERROR)
    assert hint.startswith("LESSON_FROM_EARLIER_RUNS") and "1 earlier experiment" in hint
    lessons.note_repl_success(second, FIXED)
    stored = lessons.load_lessons(second)
    assert len(stored) == 1 and stored[0]["count"] == 2 and stored[0]["hint_shown"] == 1
    kinds = [event["event"] for event in _events(tmp_path)]
    assert kinds == ["lesson_learned", "lesson_hint_shown", "lesson_reinforced"]


def test_unrelated_success_does_not_create_a_lesson_and_key_errors_stay_out_of_context(tmp_path):
    from core import lessons

    data = _data(tmp_path)
    lessons.note_repl_error(data, FAILING, ERROR)
    for _ in range(3):
        assert lessons.note_repl_success(data, "import json\nprint(json.dumps({'a': 1}))\n") == []
    assert data["lesson_pending"] == []

    key_error = (
        "Traceback (most recent call last):\n  File \"<string>\", line 1, in <module>\nKeyError: 'snout'\n"
    )
    lessons.note_repl_error(data, "x = coords['snout']\n", key_error)
    lessons.note_repl_success(data, "x = coords['nose']\n")
    # Data errors (missing keys, indices, files) are never learned.
    assert lessons.load_lessons(data) == []
    assert lessons.lesson_context_lines(_data(tmp_path, experiment_id="exp_B")) == []


def test_lesson_needs_a_fix_that_changes_the_named_identifier(tmp_path):
    from core import lessons

    data = _data(tmp_path)
    lessons.note_repl_error(data, FAILING, ERROR)
    # The next call succeeds but still passes video_ref: an unrelated change.
    unrelated = "frame = load_video_frame(video_ref='a.mp4')\nprint(frame.shape)\n"
    assert lessons.note_repl_success(data, unrelated) == []
    value_error = (
        'Traceback (most recent call last):\n  File "<string>", line 1, in <module>\nValueError: bad shape\n'
    )
    lessons.note_repl_error(data, "y = f(x)\n", value_error)
    lessons.note_repl_success(data, "y = g(x)\n")
    assert lessons.load_lessons(data) == []
    name_error = "Traceback (most recent call last):\n  File \"<string>\", line 1, in <module>\nNameError: name 'np' is not defined\n"
    lessons.note_repl_error(data, "y = np.mean(x)\n", name_error)
    learned = lessons.note_repl_success(data, "import numpy as np\ny = np.mean(x)\n")
    assert learned and learned[0]["identifier"] == "np"


def test_error_signature_ignores_numbers_and_paths():
    from core.lessons import error_signature

    first = error_signature("ValueError: could not broadcast shape (12,3) into (10,3) at /home/a/b/c.npy")
    second = error_signature("ValueError: could not broadcast shape (7,3) into (5,3) at /data/x/y.npy")
    assert first["key"] == second["key"] and "<path>" in first["signature"]


# Context and settings
def test_agent_context_lists_lab_memory_and_the_unattended_rules(tmp_path):
    from core.agent_context import build_agent_context_prompt

    data = _data(tmp_path, review_policy="autonomous")
    _defs(data)(action="accept", term="centre time fraction", definition="Fraction of frames in the centre.")
    text = build_agent_context_prompt(data, messages=[HumanMessage(content=OPEN_FIELD_REQUEST)])
    assert "### Lab Memory" in text and "Reuse mode: `suggest`" in text
    assert "centre-time-fraction" in text
    assert "setup_variant" in text and "revise that same entry" not in text
    assert "publish_method(" in text

    lab_memory.set_reuse_mode(data, "off", reason="fresh start requested")
    hidden = build_agent_context_prompt(data, messages=[HumanMessage(content=OPEN_FIELD_REQUEST)])
    assert "Reuse mode: `off` (fresh start requested)" in hidden

    ask = build_agent_context_prompt(_data(tmp_path, experiment_id="exp_B"), messages=[])
    assert "change_type='correction'" in ask and "must be stored before you compare groups" not in ask


def test_learning_settings_reach_the_analysis_payload():
    from core.runtime_settings import apply_runtime_settings, setting_specs

    specs = setting_specs()
    assert specs["learning/reuse_default"].default == "suggest"
    assert specs["learning/reuse_default"].choices == ("suggest", "off")
    assert specs["learning/playbook_autosuggest"].default is True
    assert specs["learning/lessons_enabled"].default is True
    assert specs["paths/methods"].default == "method_library"
    data = apply_runtime_settings({}, {"paths/methods": "/x/methods", "learning/reuse_default": "off"})
    assert data["method_library_dir"] == "/x/methods"
    assert data["skills_settings"]["paths/methods"] == "/x/methods"
    assert lab_memory.reuse_mode(data) == "off"


@pytest.mark.parametrize(
    "error_type,message,ident,before,after,expected",
    [
        (
            "TypeError",
            "f() got an unexpected keyword argument 'fps'",
            "fps",
            "f(a, fps=30)",
            "f(a, frame_rate=30)",
            True,
        ),
        (
            "AttributeError",
            "module 'numpy' has no attribute 'float'",
            "float",
            "x.astype(np.float)",
            "x.astype(float)",
            True,
        ),
        ("NameError", "name 'np' is not defined", "np", "", "import numpy as np", True),
        (
            "NameError",
            "name 'browse_mask_data' is not defined",
            "browse_mask_data",
            "print(browse_mask_data())",
            "print(list(f.keys()))",
            True,
        ),
        (
            "AttributeError",
            "'DataFrame' object has no attribute 'cx_c'",
            "cx_c",
            "g.cx_c.values",
            'g["x"].to_numpy()',
            False,
        ),
        (
            "AttributeError",
            "'list' object has no attribute 'items'",
            "items",
            "for k, d in defs.items():",
            'for d in reg["definitions"]:',
            False,
        ),
        (
            "AttributeError",
            "'NoneType' object has no attribute 'shape'",
            "shape",
            "frame.shape",
            "frame = cap.read()[1]; frame.shape",
            False,
        ),
        ("NameError", "name 'sp' is not defined", "sp", "g = d / sp", "sp = np.std(x); g = d / sp", False),
        (
            "NameError",
            "name 'b' is not defined",
            "b",
            "g = (np.mean(a) - np.mean(b)) / sp",
            "g = (np.mean(av) - np.mean(bv)) / sp",
            False,
        ),
        (
            "AttributeError",
            "'LoadedMethod' object has no attribute 'items'",
            "items",
            "m.items()",
            "m.card",
            True,
        ),
    ],
)
def test_universal_lesson(error_type, message, ident, before, after, expected):
    from core import lessons

    fix = {"before": [before] if before else [], "after": [after]}
    assert lessons.universal_lesson(error_type, message, ident, fix) is expected


# Near-duplicate methods
def test_similar_method_is_not_created_silently(tmp_path):
    from core import method_library

    data = {
        "experiment_id": "exp_A",
        "method_library_dir": str(tmp_path / "methods"),
        "learning_ledger_path": str(tmp_path / "ledger.jsonl"),
    }
    card = dict(
        title="Open field per-animal summary",
        inputs="tracked coordinates",
        computes="per-animal distance in arena widths, mean speed, centre and wall occupancy, supported rearing counts",
    )
    src = "def analyze(x):\n    return x\n"
    assert (
        method_library.publish_method(data, "open-field-per-animal-summary", src, **card)["outcome"]
        == "created"
    )
    other = dict(
        card,
        title="Open field metrics from pinned definitions",
        computes="distance in arena widths, mean speed, centre and wall-zone occupancy, supported rearing counts per animal",
    )
    reply = method_library.publish_method(
        data, "open-field-pinned-defs-metrics", src.replace("x\n", "x + 0\n"), **other
    )
    assert (
        reply["outcome"] == "similar_exists" and reply["similar"][0]["id"] == "open-field-per-animal-summary"
    )
    assert (
        method_library.publish_method(
            data,
            "open-field-pinned-defs-metrics",
            src.replace("x\n", "x + 0\n"),
            adapted_from="open-field-per-animal-summary",
            **other,
        )["outcome"]
        == "created"
    )
    unrelated = dict(
        title="Grooming bout detector", inputs="pose", computes="grooming bouts from paw to face distance"
    )
    assert (
        method_library.publish_method(data, "grooming-bouts", src.replace("x\n", "x * 2\n"), **unrelated)[
            "outcome"
        ]
        == "created"
    )


def test_method_split_from_a_loaded_method_records_its_origin(tmp_path):
    from core import method_library

    first = {
        "experiment_id": "exp_A",
        "method_library_dir": str(tmp_path / "methods"),
        "learning_ledger_path": str(tmp_path / "ledger.jsonl"),
    }
    src = "def analyze(x):\n    return x\n"
    method_library.publish_method(
        first,
        "open-field-behaviour-group-test",
        src,
        inputs="frames",
        title="Open-field behaviour scoring and group comparison (top-view, arena-normalized)",
        computes="per-frame behaviour labels (locomotion, supported/unsupported rearing, grooming, still), bout table, "
        "per-animal measures table, Mann-Whitney U + Cliff's delta with BH-FDR",
    )
    second = dict(first, experiment_id="exp_B")
    method_library.load_method(second, "open-field-behaviour-group-test")
    reply = method_library.publish_method(
        second,
        "open-field-group-tests-mouse-level",
        src.replace("x\n", "x + 1\n"),
        inputs="measures",
        title="Open-field group comparison at the mouse level (Mann-Whitney U, Cliff's delta, BH-FDR)",
        computes="per-measure A vs B Mann-Whitney U, Cliff's delta effect size, medians, and BH-FDR within primary and "
        "secondary measure families, with the mouse as the replicate",
    )
    assert reply["outcome"] == "created" and "adapted from" in reply["note"]
    card = method_library.get_method(second, "open-field-group-tests-mouse-level")
    assert card["adapted_from"]["id"] == "open-field-behaviour-group-test"
    # nothing loaded: an unrelated new method has no recorded origin
    third = dict(first, experiment_id="exp_C")
    reply = method_library.publish_method(
        third,
        "grooming-bouts",
        src.replace("x\n", "x * 3\n"),
        inputs="pose",
        title="Grooming bout detector",
        computes="grooming bouts from paw to face distance",
    )
    assert "note" not in reply


# Published methods
# Published library methods must run on their own; broken stored methods are withdrawn, not retried.


def _methods_data(tmp_path, experiment_id="exp_A"):
    return {
        "experiment_id": experiment_id,
        "method_library_dir": str(tmp_path / "methods"),
        "learning_ledger_path": str(tmp_path / "ledger.jsonl"),
    }


CARD = dict(
    title="Open field summary", computes="per-animal distance and centre time", inputs="tracked coordinates"
)


@pytest.mark.parametrize(
    "source,needle",
    [
        ("X = rep * 2\n\ndef analyze(a):\n    return a * X\n", "rep"),
        ("def analyze(a):\n    return a * rep\n", "rep"),
        (
            "import pandas as pd\nT = pd.read_csv('derived_artifacts/t.csv')\n\ndef analyze(a):\n    return T\n",
            "pd.read_csv",
        ),
        ("print('loading')\n\ndef analyze(a):\n    return a\n", "runs when the method is loaded"),
    ],
)
def test_publish_rejects_methods_that_depend_on_their_session(tmp_path, source, needle):
    with pytest.raises(ValueError, match="would not run in another experiment") as err:
        method_library.publish_method(_methods_data(tmp_path), "m", source, **CARD)
    assert needle in str(err.value)


def test_self_contained_method_with_constants_and_helpers_is_accepted(tmp_path):
    source = (
        '"""Doc."""\nimport re\nimport numpy as np\nSCALE = 2.0\nNAMES = ["a", "b"]\nPATTERN = re.compile("x")\n'
        "LIMITS = np.array([1, 2])\n\ndef _helper(v):\n    return v * SCALE\n\n"
        "def analyze(values, factor=1):\n    return [_helper(v) * factor for v in values] + list(LIMITS) + [np.pi]\n"
    )
    reply = method_library.publish_method(_methods_data(tmp_path), "ok-method", source, **CARD)
    assert reply["outcome"] == "created"
    loaded = method_library.load_method(_methods_data(tmp_path, "exp_B"), "ok-method")
    assert loaded([1])[0] == 2.0


def test_broken_stored_method_is_withdrawn_on_first_load(tmp_path):
    data = _methods_data(tmp_path)
    method_library.publish_method(data, "broken", "def analyze(a):\n    return a\n", **CARD)
    reg_path = tmp_path / "methods" / "registry.json"
    registry = json.loads(reg_path.read_text())
    src = tmp_path / "methods" / registry["methods"][0]["source_path"]
    src.write_text("X = rep * 2\n\ndef analyze(a):\n    return a * X\n")  # as stored by earlier code
    other = _methods_data(tmp_path, "exp_B")
    with pytest.raises(ValueError, match="withdrawn"):
        method_library.load_method(other, "broken")
    assert method_library.get_method(other, "broken")["withdrawn"]["reason"]
    assert method_library.find_methods(other, "open field distance centre") == []
    with pytest.raises(ValueError, match="is withdrawn"):  # second attempt fails at once, no retry loop
        method_library.load_method(other, "broken")
    with (tmp_path / "ledger.jsonl").open(encoding="utf-8") as ledger:
        events = [json.loads(line)["event"] for line in ledger]
    assert events.count("method_withdrawn") == 1
    # a working new version clears the withdrawal
    reply = method_library.publish_method(
        other, "broken", "def analyze(a):\n    return a + 1\n", change_reason="self-contained rewrite", **CARD
    )
    assert reply["outcome"] == "new_version" and not method_library.get_method(other, "broken").get(
        "withdrawn"
    )


def test_repl_helpers_count_as_available(tmp_path):
    source = "def analyze(dataset_id):\n    return load_tracking_dataset(dataset_id)\n"
    assert method_library.standalone_problems(source) == []


# Teaching across studies
# Check that saved researcher rules, method code and label aliases work across studies.


RULE = "Supported rearing: nose more than 0.03 arena widths beyond the floor edge and neck-to-tail-base < 0.75 BL."


def _teaching_defs(tmp_path, task_text, policy="autonomous"):
    from tools.registry import operational_definition_library

    data = {
        "experiment_root": str(tmp_path / "exp"),
        "analysis_context": {},
        "operational_definition_library_dir": str(tmp_path / "defs"),
        "method_library_dir": str(tmp_path / "methods"),
        "experiment_id": "02_S6",
        "review_policy": policy,
        "learning_ledger_path": str(tmp_path / "ledger.jsonl"),
    }
    messages = [HumanMessage(content=task_text)]

    def call(**kwargs):
        result = operational_definition_library.func(
            {"analysis_data": data, "messages": messages}, "call", **kwargs
        )
        data.update(result.update.get("analysis_data") or {})
        return json.loads(result.update["messages"][0].content.split("\n", 1)[1])

    return data, call


def test_override_of_a_rule_for_future_studies_is_saved_to_the_library(tmp_path):
    from core.operational_definitions import is_binding, list_definitions

    data, call = _teaching_defs(
        tmp_path,
        "Message from our lab: please use them for this study and for all future open-field studies.",
    )
    reply = call(
        action="accept", term="supported rearing", definition=RULE, provided_by="user", change_type="override"
    )
    assert reply["outcome"] == "created" and "future studies" in reply["note"]
    stored = [
        item for item in list_definitions(analysis_data=data) if item.get("term") == "supported rearing"
    ]
    assert stored and is_binding(stored[0])
    events = [json.loads(line) for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert any(e.get("saved_for_future_studies") for e in events)


def test_override_for_this_experiment_only_stays_experiment_only(tmp_path):
    from core.operational_definitions import list_definitions

    data, call = _teaching_defs(tmp_path, "Use this rule for this study only.")
    reply = call(
        action="accept", term="supported rearing", definition=RULE, provided_by="user", change_type="override"
    )
    assert reply["outcome"] == "override"
    assert not [
        item for item in list_definitions(analysis_data=data) if item.get("term") == "supported rearing"
    ]


def test_future_wording():
    from core.operational_definitions import researcher_wants_future_use

    assert researcher_wants_future_use("for this study and for all future open-field studies")
    assert researcher_wants_future_use("Use it in later experiments too")
    assert not researcher_wants_future_use("for this study only")
    assert not researcher_wants_future_use("a rule for rearing")


def test_names_resolve_across_studies():
    from core.analysis_sdk import TrackingLabelIndices
    from core.name_aliases import AliasDict, resolve_name

    points = AliasDict(
        {
            "arena_corner_tl": [0, 0],
            "arena_corner_tr": [1, 0],
            "arena_corner_br": [1, 1],
            "arena_corner_bl": [0, 1],
        }
    )
    assert points["arena_corner_top_left"] == [0, 0]
    assert points["corner_bottom_right"] == [1, 1]
    assert "arena_corner_upper_right" in points and points.get("nothing") is None
    with pytest.raises(KeyError):
        points["arena_centre"]
    with pytest.raises(ValueError):
        resolve_name("corner_tl", ["floor_corner_tl", "wall_corner_tl"])
    labels = TrackingLabelIndices(["mouse_nose", "mouse_neck", "mouse_body_center", "mouse_tail_base"])
    assert labels["mouse_body_centre"] == 2 and labels["body_centre"] == 2 and labels["mouse_tailbase"] == 3


def test_accepted_geometry_points_accept_aliases():
    from core.name_aliases import with_alias_points

    record = with_alias_points({"id": "s1_m01__arena_corners", "points_px": {"corner_tl": [10, 20]}})
    assert record["points_px"]["corner_top_left"] == [10, 20]
    assert json.loads(json.dumps(record))["points_px"] == {"corner_tl": [10, 20]}


def test_printed_saved_code_stays_verbatim_in_context():
    from core.message_utils import _repl_result_memory_context
    from core.repl_results import _compact_repl_success

    stdout = "\n".join(f"    value_{i} = compute_something_long(argument_{i}) + 1" for i in range(150))
    plain = _compact_repl_success(stdout, [], None)
    kept = _compact_repl_success(stdout, [], None, verbatim_reason="source of saved method `m`")
    assert '"stdout":' not in plain and '"stdout":' in kept
    assert "value_3 =" not in _repl_result_memory_context(plain, max_chars=900)
    assert "value_3 =" in _repl_result_memory_context(kept, max_chars=900)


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


def test_loaded_method_source_can_be_read(tmp_path):
    data, _ = _teaching_defs(tmp_path, "analyse")
    body = "\n".join(f"    total_value_{i} = int(x) + {i}  # step {i} of the scoring" for i in range(80))
    publish = (
        "def score_bouts(x):\n" + body + "\n    return total_value_79\n"
        "publish_method('score-bouts', function=score_bouts, title='Bout scoring', computes='bouts', inputs='x')\n"
    )
    _run_repl(data, publish)
    message = _run_repl(
        data, "m = load_method('score-bouts')\nimport inspect\nprint(inspect.getsource(m.function))\n"
    )
    assert "total_value_79 = int(x) + 79" in message.content
    assert "stdout_verbatim_reason" in message.content


def test_researcher_rule_in_library_is_shown_before_it_is_pinned(tmp_path):
    from core.lab_memory import context_lines

    data, call = _teaching_defs(tmp_path, "for all future studies")
    call(action="accept", term="supported rearing", definition=RULE, provided_by="user")
    from core.lab_memory import STATE_KEY

    later = {k: v for k, v in data.items() if k != STATE_KEY}
    later["experiment_id"] = "01_S1"
    later["analysis_context"] = {}
    text = "\n".join(
        context_lines(later, query_text="Quantify supported and unsupported rearing in this open field.")
    )
    assert (
        "Researcher's rule in the library for supported rearing" in text
        and "neck-to-tail-base < 0.75 BL" in text
    )


# Literature search


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def _fake_payload():
    return {
        "organic_results": [
            {
                "title": "Thigmotaxis in mice",
                "link": "https://example.org/a",
                "snippet": "Wall-following behavior in the open field.",
                "publication_info": {
                    "summary": "A Author, B Author - Behav Brain Res, 2019 - Elsevier",
                    "authors": [
                        {"name": "A Author"},
                        {"name": None},
                        {"name": "B Author"},
                    ],
                },
                "inline_links": {"cited_by": {"total": 12, "link": "https://example.org/c"}},
                "resources": [
                    {"file_format": "PDF", "link": "https://example.org/a.pdf"},
                    {"file_format": "HTML", "link": "https://example.org/a.html"},
                ],
            },
            {
                "title": "Second paper",
                "link": "https://example.org/b",
                "snippet": "Second snippet.",
                "publication_info": {"summary": "C Author - J Neurosci, 2021"},
            },
            {"title": "Bare paper"},
        ]
    }


def _patch_transport(monkeypatch, payload, calls=None):
    def fake_get(url, params=None, timeout=None):
        if calls is not None:
            calls.append({"url": url, "params": params, "timeout": timeout})
        return _FakeResponse(payload)

    monkeypatch.setattr(research_context.requests, "get", fake_get)


def test_search_parses_organic_results(monkeypatch):
    calls = []
    _patch_transport(monkeypatch, _fake_payload(), calls)

    results = GoogleScholarAPI(serp_api_key="key").search("thigmotaxis")

    assert calls[0]["url"] == research_context.SERPAPI_SEARCH_URL
    assert calls[0]["timeout"] == research_context.SERPAPI_TIMEOUT_SECONDS
    assert calls[0]["params"]["q"] == "thigmotaxis"
    assert "scisbd" not in calls[0]["params"]

    first = results[0]
    assert first["title"] == "Thigmotaxis in mice"
    assert first["link"] == "https://example.org/a"
    assert first["authors"] == ["A Author", "B Author"]
    assert first["journal_info"] == "Behav Brain Res, 2019"
    assert first["year"] == 2019
    assert first["cited_by_count"] == 12
    assert first["cited_by_link"] == "https://example.org/c"
    assert first["pdf_link"] == "https://example.org/a.pdf"

    assert results[1]["year"] == 2021
    assert results[1]["pdf_link"] is None

    bare = results[2]
    assert bare["title"] == "Bare paper"
    assert bare["authors"] == []
    assert bare["journal_info"] == ""
    assert bare["year"] is None
    assert bare["cited_by_count"] == 0


def test_search_enriches_top_results_with_verified_crossref_metadata(monkeypatch):
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        if url == research_context.SERPAPI_SEARCH_URL:
            return _FakeResponse(_fake_payload())
        assert url == research_context.CROSSREF_WORKS_URL
        return _FakeResponse(
            {
                "message": {
                    "items": [
                        {
                            "title": ["Thigmotaxis in mice"],
                            "DOI": "10.1234/TEST.DOI",
                            "abstract": "<jats:p>A complete &amp; useful abstract.</jats:p>",
                            "author": [{"given": "Alice", "family": "Author"}],
                            "container-title": ["Behaviour Journal"],
                            "published-online": {"date-parts": [[2020, 4, 2]]},
                            "type": "journal-article",
                            "link": [
                                {
                                    "content-type": "application/pdf",
                                    "URL": "https://example.org/crossref.pdf",
                                }
                            ],
                        }
                    ]
                }
            }
        )

    monkeypatch.setattr(research_context.requests, "get", fake_get)
    api = GoogleScholarAPI(serp_api_key="key")

    results = api.search("thigmotaxis", enrich=True, enrichment_limit=1)

    first = results[0]
    assert first["doi"] == "10.1234/test.doi"
    assert first["doi_link"] == "https://doi.org/10.1234/test.doi"
    assert first["abstract"] == "A complete & useful abstract."
    assert first["abstract_source"] == "crossref"
    assert first["publication_type"] == "journal-article"
    assert first["metadata_source"] == "google_scholar+crossref"
    # Scholar metadata remains authoritative when it is already available.
    assert first["authors"] == ["A Author", "B Author"]
    assert first["pdf_link"] == "https://example.org/a.pdf"
    assert results[1]["metadata_source"] == "google_scholar"
    assert [call["url"] for call in calls].count(research_context.CROSSREF_WORKS_URL) == 1


def test_search_keeps_scholar_record_when_crossref_title_does_not_match(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None):
        if url == research_context.SERPAPI_SEARCH_URL:
            return _FakeResponse(_fake_payload())
        return _FakeResponse({"message": {"items": [{"title": ["An unrelated human clinical paper"]}]}})

    monkeypatch.setattr(research_context.requests, "get", fake_get)
    results = GoogleScholarAPI(serp_api_key="key").search("thigmotaxis", enrich=True, enrichment_limit=1)

    assert results[0]["metadata_source"] == "google_scholar"
    assert "doi" not in results[0]
    assert "abstract" not in results[0]


def test_search_uses_europe_pmc_when_crossref_abstract_is_missing(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None):
        if url == research_context.SERPAPI_SEARCH_URL:
            return _FakeResponse(_fake_payload())
        if url == research_context.CROSSREF_WORKS_URL:
            return _FakeResponse(
                {
                    "message": {
                        "items": [
                            {
                                "title": ["Thigmotaxis in mice"],
                                "DOI": "10.1234/MICE",
                                "type": "journal-article",
                            }
                        ]
                    }
                }
            )
        assert url == research_context.EUROPE_PMC_SEARCH_URL
        assert params["query"] == "DOI:10.1234/mice"
        return _FakeResponse(
            {
                "resultList": {
                    "result": [
                        {
                            "doi": "10.1234/MICE",
                            "abstractText": "A biomedical abstract.",
                            "pmid": "123456",
                            "pmcid": "PMC123456",
                        }
                    ]
                }
            }
        )

    monkeypatch.setattr(research_context.requests, "get", fake_get)
    result = GoogleScholarAPI(serp_api_key="key").search("thigmotaxis", enrich=True, enrichment_limit=1)[0]

    assert result["abstract"] == "A biomedical abstract."
    assert result["abstract_source"] == "europe_pmc"
    assert result["metadata_source"] == "google_scholar+crossref+europe_pmc"
    assert result["pmid"] == "123456"
    assert result["pmcid"] == "PMC123456"


def test_search_clamps_years_and_drops_invalid(monkeypatch):
    calls = []
    _patch_transport(monkeypatch, {"organic_results": []}, calls)
    api = GoogleScholarAPI(serp_api_key="key")

    api.search("q", year_start=1800, year_end=3000)
    assert calls[-1]["params"]["as_ylo"] == 1900
    assert calls[-1]["params"]["as_yhi"] == 2035

    api.search("q", year_start="2020", year_end="not a year")
    assert calls[-1]["params"]["as_ylo"] == 2020
    assert "as_yhi" not in calls[-1]["params"]

    api.search("q", sort_by_date=True)
    assert calls[-1]["params"]["scisbd"] == 1
    assert "as_ylo" not in calls[-1]["params"]


def test_sort_by_date_omitted_when_year_range_present(monkeypatch):
    calls = []
    _patch_transport(monkeypatch, {"organic_results": []}, calls)

    GoogleScholarAPI(serp_api_key="key").search("q", year_start=2020, sort_by_date=True)

    assert calls[-1]["params"]["as_ylo"] == 2020
    assert "scisbd" not in calls[-1]["params"]


def test_run_caps_cards_and_output_length(monkeypatch):
    payload = {
        "organic_results": [
            {
                "title": f"Paper {i} with a fairly long descriptive title about rodent behavior",
                "link": f"https://example.org/papers/{i}/full-record",
                "snippet": "A very long snippet about open field behavior. " * 12,
                "publication_info": {
                    "summary": "A Author, B Author, C Author, D Author - Journal of Behavior, 2021 - pub",
                    "authors": [{"name": f"Author {j}"} for j in range(6)],
                },
                "inline_links": {"cited_by": {"total": 100 + i, "link": f"https://example.org/cite/{i}"}},
                "resources": [{"file_format": "PDF", "link": f"https://example.org/papers/{i}.pdf"}],
            }
            for i in range(8)
        ]
    }
    _patch_transport(monkeypatch, payload)

    output = GoogleScholarAPI(serp_api_key="key").run("bulky query")

    assert output.startswith("### 📚 Scientific Literature: bulky query")
    assert len(re.findall(r"^\*\*\d+\. \[", output, re.MULTILINE)) <= 5
    assert len(output) <= 1800


def test_run_reports_no_results(monkeypatch):
    _patch_transport(monkeypatch, {"organic_results": []})

    output = GoogleScholarAPI(serp_api_key="key").run("nothing")

    assert output == "No Google Scholar results found for 'nothing'."


def test_missing_key_raises_in_search_and_errors_in_run(monkeypatch):
    monkeypatch.delenv("SERP_API_KEY", raising=False)
    api = GoogleScholarAPI(serp_api_key=None)

    with pytest.raises(RuntimeError):
        api.search("q")
    assert api.run("q").startswith("❌ Error:")


def test_run_returns_error_string_on_transport_failure(monkeypatch):
    def fake_get(url, params=None, timeout=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(research_context.requests, "get", fake_get)
    api = GoogleScholarAPI(serp_api_key="key")

    with pytest.raises(RuntimeError):
        api.search("q")
    assert api.run("q").startswith("❌ Error during Google Scholar search:")


def test_tool_passes_year_args_through(monkeypatch):
    captured = {}

    def fake_search(query, year_start=None, year_end=None, sort_by_date=False):
        captured.update(
            {
                "query": query,
                "year_start": year_start,
                "year_end": year_end,
                "sort_by_date": sort_by_date,
            }
        )
        return [
            {
                "title": "Only paper",
                "link": "https://example.org/a",
                "snippet": "Snippet.",
                "authors": [],
                "journal_info": "",
                "year": 2020,
                "cited_by_count": 0,
                "cited_by_link": "",
                "pdf_link": None,
            }
        ]

    monkeypatch.setattr(research_context.google_scholar, "serp_api_key", "key")
    monkeypatch.setattr(research_context.google_scholar, "search", fake_search)

    output = research_context.google_scholar_search.invoke(
        {"query": "mice", "year_start": 2019, "year_end": 2023, "sort_by_date": True}
    )

    assert captured == {
        "query": "mice",
        "year_start": 2019,
        "year_end": 2023,
        "sort_by_date": True,
    }
    assert "Only paper" in output


def test_scholar_reads_current_key_and_keeps_query_credentials_out_of_errors(monkeypatch, caplog):
    monkeypatch.delenv("SERP_API_KEY", raising=False)
    api = GoogleScholarAPI()
    assert not api.serp_api_key
    marker = "simulated-provider-value"
    monkeypatch.setenv("SERP_API_KEY", marker)

    def reject(url, params, timeout):
        assert params["api_key"] == marker
        response = research_context.requests.Response()
        response.status_code = 401
        response.url = url + "?api_key=" + marker
        return response

    monkeypatch.setattr(research_context.requests, "get", reject)
    with pytest.raises(RuntimeError, match="HTTP 401") as failure:
        api.search("sample")
    rendered = api.run("sample")
    assert "HTTP 401" in rendered
    assert marker not in str(failure.value) + rendered + caplog.text
    monkeypatch.delenv("SERP_API_KEY")
    assert not api.serp_api_key
