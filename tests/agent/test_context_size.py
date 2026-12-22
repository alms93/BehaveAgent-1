"""Shorter context that keeps results and errors usable."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from core.agent_context import _published_repl_results_lines
from core.analysis_sdk import AnalysisSDK
from core.context_budget import (
    MIDTURN_FOLD_BATCH,
    MIDTURN_FOLD_KEEP_RECENT,
    MIDTURN_FOLD_MIN_MESSAGES,
    TOOL_CONTEXT_CHARS,
)
from core.message_utils import (
    MIDTURN_FOLD_HEADER,
    clean_orphan_tool_messages,
    fold_current_turn_messages,
    prepare_messages_for_context,
)
from tools.interactive.experiment_file_reader import read_experiment_file

# Folding within a turn
# Tests for mid-turn tool-protocol folding.
#
# Within one long turn every step's AIMessage+ToolMessages otherwise stay in the
# LLM payload forever. Folding replaces complete fixed batches of whole steps
# behind the keep-recent tail with one stable digest AIMessage each, so digest
# bytes never change as the turn grows and no tool_use/tool_result is orphaned.


def _repl_step(i, *, error=False):
    ai = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "python_repl_tool",
                "args": {"query": f"# Goal: compute step {i} metric\nprint({i})"},
                "id": f"call-{i}",
            }
        ],
    )
    if error:
        content = (
            "REPL_ERROR_SUMMARY\n"
            + json.dumps({"type": "runtime_error"})
            + f"\nError: ValueError: bad step {i}"
        )
    else:
        content = "REPL_RESULT_MEMORY\n" + json.dumps(
            {
                "status": "success",
                "stdout_facts": [f"fact {i}a", f"fact {i}b"],
                "stdout_tail": [f"tail {i}"],
            }
        )
    return [ai, ToolMessage(content=content, tool_call_id=f"call-{i}", name="python_repl_tool")]


def _visual_step(i):
    ai = AIMessage(
        content="",
        tool_calls=[{"name": "visual_inspect_tool", "args": {}, "id": f"call-{i}"}],
    )
    content = f"**Analysis Goal:** verify overlay {i}\nQA_STATUS: PASS\nREASON: markers sit on the animal.\n"
    return [ai, ToolMessage(content=content, tool_call_id=f"call-{i}", name="visual_inspect_tool")]


def _turn(steps, *, error_at=None, visual_at=None, prose_at=None):
    messages = [HumanMessage(content="run the full analysis")]
    for i in range(steps):
        if visual_at is not None and i == visual_at:
            messages += _visual_step(i)
        elif prose_at is not None and i == prose_at:
            messages.append(AIMessage(content=f"Step {i}: switching to bout detection."))
            messages += _repl_step(i)
        else:
            messages += _repl_step(i, error=(i == error_at))
    return messages


def _digests(messages):
    return [
        msg
        for msg in messages
        if isinstance(msg, AIMessage)
        and not getattr(msg, "tool_calls", None)
        and isinstance(msg.content, str)
        and msg.content.startswith(MIDTURN_FOLD_HEADER)
    ]


def test_fold_is_deterministic():
    messages = _turn(30, error_at=2)
    first = fold_current_turn_messages(messages)
    second = fold_current_turn_messages(messages)
    assert [type(m) for m in first] == [type(m) for m in second]
    assert [m.content for m in first] == [m.content for m in second]


def test_digest_prefix_is_byte_stable_as_turn_grows():
    messages = _turn(30, error_at=2)
    folded = fold_current_turn_messages(messages)
    digests = _digests(folded)
    assert len(digests) == 3

    grown = messages + [m for i in range(30, 36) for m in _repl_step(i)]
    folded_grown = fold_current_turn_messages(grown)
    digests_grown = _digests(folded_grown)
    assert len(digests_grown) == 4
    for before, after in zip(digests, digests_grown):
        assert after.content == before.content


def test_no_folding_under_threshold():
    messages = _turn(MIDTURN_FOLD_MIN_MESSAGES // 2)
    assert len(messages) - 1 == MIDTURN_FOLD_MIN_MESSAGES
    assert fold_current_turn_messages(messages) == messages
    over = _turn(MIDTURN_FOLD_MIN_MESSAGES // 2 + 1)
    assert _digests(fold_current_turn_messages(over))


def test_whole_step_atomicity_no_orphans():
    messages = _turn(30, prose_at=4)
    multi = AIMessage(
        content="",
        tool_calls=[
            {"name": "python_repl_tool", "args": {"query": "# Goal: pair\n1"}, "id": "pair-a"},
            {"name": "pointing_tool", "args": {}, "id": "pair-b"},
        ],
    )
    messages[15:15] = [
        multi,
        ToolMessage(content="REPL_RESULT_MEMORY\n{}", tool_call_id="pair-a", name="python_repl_tool"),
        ToolMessage(content="points", tool_call_id="pair-b", name="pointing_tool"),
    ]
    folded = fold_current_turn_messages(messages)
    assert clean_orphan_tool_messages(folded) == folded
    call_ids = {
        tc["id"]
        for msg in folded
        if isinstance(msg, AIMessage)
        for tc in getattr(msg, "tool_calls", None) or []
    }
    response_ids = {msg.tool_call_id for msg in folded if isinstance(msg, ToolMessage)}
    assert call_ids == response_ids


def test_keep_recent_tail_untouched():
    messages = _turn(30)
    folded = fold_current_turn_messages(messages)
    tail = messages[-MIDTURN_FOLD_KEEP_RECENT:]
    folded_tail = folded[-MIDTURN_FOLD_KEEP_RECENT:]
    assert all(kept is original for kept, original in zip(folded_tail, tail))


def test_repl_facts_tail_and_qa_lines_carried_into_digest():
    messages = _turn(30, visual_at=3)
    digest_text = "\n".join(d.content for d in _digests(fold_current_turn_messages(messages)))
    assert "fact 0a" in digest_text
    assert "tail 0" in digest_text
    assert "QA_STATUS: PASS" in digest_text
    assert "Analysis Goal" in digest_text
    assert "compute step 0 metric" in digest_text


def test_error_step_carries_short_error_line():
    messages = _turn(30, error_at=2)
    digest_text = _digests(fold_current_turn_messages(messages))[0].content
    assert "-> error" in digest_text
    assert "Error: ValueError: bad step 2" in digest_text


def test_prose_units_carried_verbatim():
    messages = _turn(30, prose_at=4)
    digest_text = "\n".join(d.content for d in _digests(fold_current_turn_messages(messages)))
    assert "Step 4: switching to bout detection." in digest_text


def test_digest_is_plain_aimessage_without_tool_calls():
    digests = _digests(fold_current_turn_messages(_turn(30)))
    assert digests
    for digest in digests:
        assert isinstance(digest, AIMessage)
        assert not isinstance(digest, SystemMessage)
        assert not digest.tool_calls
        assert len(digest.content) <= 4000


def _through_pipeline(messages, model_name):
    from graph import _normalize_provider_system_messages

    prepared = prepare_messages_for_context(messages)
    prepared = clean_orphan_tool_messages(prepared)
    return _normalize_provider_system_messages(prepared, model_name)


def _text_of(message):
    content = message.content
    if isinstance(content, list):
        return "\n".join(block.get("text", "") for block in content if isinstance(block, dict))
    return content


def test_digests_pass_pipeline_untruncated_and_breakpoint_is_stable():
    dynamic = SystemMessage(
        content="## Agent Context\nstate",
        additional_kwargs={"behaveagent_dynamic_context": True},
    )
    messages = [SystemMessage(content="static prompt")] + _turn(30) + [dynamic]
    folded = fold_current_turn_messages(messages)
    digest_contents = [d.content for d in _digests(folded)]
    assert digest_contents

    out = _through_pipeline(folded, "claude-sonnet-4-6")
    out_texts = [_text_of(m) for m in out]
    for digest in digest_contents:
        assert digest in out_texts

    grown = messages[:-1] + _repl_step(30) + [dynamic]
    out_grown = _through_pipeline(fold_current_turn_messages(grown), "claude-sonnet-4-6")

    marked = [
        index
        for index, msg in enumerate(out)
        if not isinstance(msg, SystemMessage)
        and isinstance(msg.content, list)
        and any("cache_control" in block for block in msg.content if isinstance(block, dict))
    ]
    assert marked and marked[0] <= len(out) - 8
    prefix = [_text_of(m) for m in out[: marked[0] + 1]]
    grown_prefix = [_text_of(m) for m in out_grown[: marked[0] + 1]]
    assert grown_prefix == prefix


def _search_step(i):
    ai = AIMessage(
        content="",
        tool_calls=[{"name": "video_search", "args": {"query": f"segment {i}"}, "id": f"call-{i}"}],
    )
    body = "\n".join(
        f"match {i}-{j}: clip at {j * 4}s score {0.9 - j / 100:.2f} preview /exp/clips/{i}_{j}.mp4"
        for j in range(30)
    )
    return [ai, ToolMessage(content=body, tool_call_id=f"call-{i}", name="video_search")]


def test_end_to_end_payload_shrinks(monkeypatch):
    import graph
    from core.message_utils import summarize_context_messages

    messages = [HumanMessage(content="find all interaction bouts")]
    for i in range(60):
        messages += _search_step(i)

    folded_chars = summarize_context_messages(graph.prepare_agent_messages(messages, {}, {}))["total_chars"]
    monkeypatch.setattr(graph, "fold_current_turn_messages", lambda m: m)
    unfolded_chars = summarize_context_messages(graph.prepare_agent_messages(messages, {}, {}))["total_chars"]
    assert folded_chars < unfolded_chars * 0.6


def test_gpt_56_preserves_full_active_reasoning_tool_chain():
    import graph

    messages = [HumanMessage(content="analyze the experiment")]
    for index in range(30):
        messages.extend(_repl_step(index))

    prepared = graph.prepare_agent_messages(
        messages,
        {"model_option": "gpt-5.6-sol"},
        {},
    )

    assert not any(
        isinstance(message, AIMessage)
        and isinstance(message.content, str)
        and MIDTURN_FOLD_HEADER in message.content
        for message in prepared
    )
    repl_calls = [
        call
        for message in prepared
        if isinstance(message, AIMessage)
        for call in (message.tool_calls or [])
        if call.get("name") == "python_repl_tool"
    ]
    assert len(repl_calls) == 30
    assert repl_calls[0]["args"]["query"].endswith("print(0)")


def test_direct_runtime_keeps_recent_code_with_legacy_opt_out():
    import graph

    messages = [HumanMessage(content="calculate")]
    for i in range(4):
        messages.extend(_repl_step(i))
    for budget in (24000, 0):
        prepared = graph.prepare_agent_messages(
            messages,
            {"model_option": "ollama:glm-5.3-flash"},
            {"context/recent_repl_code_chars": budget},
        )
        calls = [call for m in prepared if isinstance(m, AIMessage) for call in m.tool_calls]
        assert "original_query_chars=" in calls[0]["args"]["query"]
        assert calls[-1]["args"]["query"].endswith("print(3)") == bool(budget)


def test_recent_code_budget_preserves_both_argument_forms_without_mutation():
    from core.message_utils import clean_orphan_tool_messages, prepare_messages_for_context

    messages = [HumanMessage(content="calculate")]
    for i in range(3):
        query = f"print({i})"
        call = {"name": "python_repl_tool", "id": f"r{i}", "args": {"query": query}}
        raw = {
            "id": f"r{i}",
            "type": "function",
            "function": {"name": call["name"], "arguments": json.dumps(call["args"])},
        }
        messages.extend(
            [
                AIMessage(content="", tool_calls=[call], additional_kwargs={"tool_calls": [raw]}),
                ToolMessage(content="ok", name=call["name"], tool_call_id=call["id"]),
            ]
        )
    prepared = prepare_messages_for_context(messages, recent_repl_code_chars=len("print(2)"))
    assert len(clean_orphan_tool_messages(prepared)) == len(messages)
    for i in range(3):
        m = prepared[1 + i * 2]
        assert m.tool_calls[0]["args"] == json.loads(
            m.additional_kwargs["tool_calls"][0]["function"]["arguments"]
        )
        assert (m.tool_calls[0]["args"]["query"] == f"print({i})") == (i == 2)
        assert messages[1 + i * 2].tool_calls[0]["args"]["query"] == f"print({i})"


def test_batch_constant_governs_fold_extent():
    messages = _turn(30)
    turn_length = len(messages) - 1
    boundary = turn_length - MIDTURN_FOLD_KEEP_RECENT
    expected_batches = 0
    consumed = 0
    while consumed + MIDTURN_FOLD_BATCH <= boundary:
        expected_batches += 1
        consumed += MIDTURN_FOLD_BATCH
    assert len(_digests(fold_current_turn_messages(messages))) == expected_batches


# Compact tool results
# Preserve actionable REPL output and pointing results in compact agent context.


def _coordinate_table():
    frames = [0, 153, 244, 636, 738, 943, 1170, 1272, 1505, 1642, 2408, 2863, 3647, 4260, 4692, 5050, 5288]
    return "\n".join(f"{f}: nose(344, 204) body(304, 181) tail(279, 162)" for f in frames)


def test_small_stdout_is_kept_verbatim_in_repl_payload():
    from core.repl_results import _compact_repl_success

    payload = _compact_repl_success(_coordinate_table(), [], "/tmp/run.log")
    assert '"stdout"' in payload
    assert "5288: nose(344, 204)" in payload


def test_small_stdout_survives_context_compaction():
    from core.message_utils import _repl_result_memory_context
    from core.repl_results import _compact_repl_success

    payload = _compact_repl_success(_coordinate_table(), [], "/tmp/run.log")
    context = _repl_result_memory_context(payload, max_chars=900)
    # The agent can now read the whole printed table instead of re-running.
    assert "0: nose(344, 204)" in context
    assert "5288: nose(344, 204)" in context


def test_large_stdout_is_not_kept_verbatim():
    from core.repl_results import _compact_repl_success

    big = "x" * 5000 + "\nshape (3, 2)"
    payload = _compact_repl_success(big, [], "/tmp/run.log")
    assert '"stdout"' not in payload
    assert "shape" in payload  # keyword facts still extracted


def _batch_frames():
    return [
        {
            "frame_index": 5,
            "returned_points": [
                {"label": "mouse_nose", "x_px": 344.8, "y_px": 204.2, "missing": False},
                {"label": "mouse_tail_base", "x_px": 279.0, "y_px": 162.9, "missing": False},
            ],
        },
        {
            "frame_index": 0,
            "returned_points": [
                {"label": "mouse_nose", "x_px": 100.4, "y_px": 50.5, "missing": False},
                {"label": "mouse_tail_base", "x_px": None, "y_px": None, "missing": True},
            ],
        },
    ]


def test_format_batch_coordinate_table_orders_and_rounds():
    from interactive_tools import _format_batch_coordinate_table

    lines, omitted = _format_batch_coordinate_table(_batch_frames())
    assert omitted == 0
    assert lines[0].startswith("  - frame 0:")  # sorted by frame_index
    assert "mouse_nose=(100, 50)" in lines[0]  # rounded ints
    assert "mouse_tail_base=missing" in lines[0]
    assert "mouse_nose=(345, 204)" in lines[1]


def test_format_batch_coordinate_table_caps_frames():
    from interactive_tools import _format_batch_coordinate_table

    frames = [{"frame_index": i, "returned_points": []} for i in range(50)]
    lines, omitted = _format_batch_coordinate_table(frames, max_frames=40)
    assert len(lines) == 40
    assert omitted == 10


def test_pointing_context_drops_details_and_keeps_coordinates():
    from core.message_utils import _pointing_context_result

    body = "\n".join(
        [
            "Pointing batch complete for `trial.mp4`.",
            "- Points: 51 total, 0 missing",
            "- Pixel coordinates per frame (x, y):",
            "  - frame 0: mouse_nose=(345, 204)",
            "  - frame 5288: mouse_nose=(351, 157)",
            "  - qa_overlay: `/p/sheet.png`",
            "  - qa_overlay: `/p/sheet.png`",
            "POINTING_TOOL_DETAILS " + ("{" + "x" * 40000 + "}"),
        ]
    )
    context = _pointing_context_result(body)

    assert "POINTING_TOOL_DETAILS" not in context
    assert context.count("qa_overlay: `/p/sheet.png`") == 1
    assert "frame 5288: mouse_nose=(351, 157)" in context
    assert len(context) < 3000


def test_pointing_tool_message_routed_through_pointing_compactor():
    from core.message_utils import prepare_messages_for_context

    body = (
        "Pointing batch complete for `trial.mp4`.\n"
        "- Pixel coordinates per frame (x, y):\n"
        + "\n".join(f"  - frame {i}: mouse_nose=({i}, {i})" for i in range(30))
        + "\nPOINTING_TOOL_DETAILS "
        + ("{" + "y" * 20000 + "}")
    )
    messages = [
        AIMessage(content="", tool_calls=[{"name": "pointing_tool", "args": {}, "id": "p1"}]),
        ToolMessage(content=body, tool_call_id="p1", name="pointing_tool"),
    ]
    prepared = prepare_messages_for_context(messages)
    tool_text = prepared[-1].content
    assert "POINTING_TOOL_DETAILS" not in tool_text
    assert "frame 29: mouse_nose=(29, 29)" in tool_text


def test_classifier_steers_xy_keyerror_to_pixel_fields():
    from core.repl_diagnostics import _classify_repl_error

    for missing in ("x", "y"):
        summary = _classify_repl_error(f"KeyError: '{missing}'", {})
        assert '"type": "pointing_coordinate_field"' in summary
        assert "x_px" in summary and "y_px" in summary


def test_classifier_other_keyerror_unchanged():
    from core.repl_diagnostics import _classify_repl_error

    summary = _classify_repl_error("KeyError: 'random_thing'", {})
    assert '"type": "missing_key"' in summary


def _repl_turn(n):
    msgs = [HumanMessage(content="Return pixel coordinates for each frame.")]
    for i in range(n):
        msgs.append(
            AIMessage(content="", tool_calls=[{"name": "python_repl_tool", "args": {}, "id": f"c{i}"}])
        )
        msgs.append(
            ToolMessage(content="REPL_RESULT_MEMORY\n{}", tool_call_id=f"c{i}", name="python_repl_tool")
        )
    return msgs


def test_consecutive_repl_streak_counts_and_breaks():
    from core.agent_context import _consecutive_python_repl_calls

    assert _consecutive_python_repl_calls(_repl_turn(5)) == 5

    interrupted = _repl_turn(2)
    interrupted.insert(1, ToolMessage(content="ok", tool_call_id="other", name="pointing_tool"))
    # trailing two repl calls still consecutive; the pointing result is earlier
    assert _consecutive_python_repl_calls(interrupted) == 2


def test_thrash_nudge_fires_at_threshold_not_before():
    from core.agent_context import _repl_thrash_nudge

    assert _repl_thrash_nudge(_repl_turn(4)) is None
    nudge = _repl_thrash_nudge(_repl_turn(6))
    assert nudge is not None
    assert "6 times in a row" in nudge
    assert "publish_result" in nudge


def test_thrash_nudge_appears_in_agent_context_prompt():
    from core.agent_context import build_agent_context_prompt

    prompt = build_agent_context_prompt({}, messages=_repl_turn(7))
    assert "7 times in a row" in prompt


# Read_experiment_file: clear, non-contradictory messages
class _FakeSDK:
    def __init__(self, files):
        self._files = files
        self.analysis_data = {}

    def list_experiment_files(self):
        return self._files


def test_read_experiment_file_no_match_redirects_to_repl_not_contradiction():
    import pytest

    from tools.interactive.experiment_file_reader import _resolve_experiment_file_item

    sdk = _FakeSDK(
        [
            {
                "id": "NORT-1.1_prompt",
                "label": "NORT-1.1_prompt.txt",
                "path": "/d/NORT-1.1_prompt.txt",
                "kind": "document",
            },
        ]
    )
    with pytest.raises(KeyError) as exc:
        _resolve_experiment_file_item(sdk, "artifacts/frame10_localization.json")
    message = str(exc.value)
    # Must NOT claim nothing is available when a file list exists.
    assert "No readable experiment files are available" not in message
    assert "No experiment file matches" in message
    assert "python_repl_tool" in message  # redirects session artifacts to the REPL


def test_read_experiment_file_truly_empty_keeps_add_data_message():
    import pytest

    from tools.interactive.experiment_file_reader import _resolve_experiment_file_item

    with pytest.raises(KeyError) as exc:
        _resolve_experiment_file_item(_FakeSDK([]), "anything")
    assert "No readable experiment files are available" in str(exc.value)


def test_read_experiment_file_exact_match_resolves():
    from tools.interactive.experiment_file_reader import _resolve_experiment_file_item

    item = {"id": "events", "label": "events.csv", "path": "/d/events.csv", "kind": "table_data"}
    assert _resolve_experiment_file_item(_FakeSDK([item]), "events")["id"] == "events"


# REPL log path is hidden from model context
def test_repl_context_keeps_log_handle_without_absolute_path():
    from core.message_utils import _repl_result_memory_context
    from core.repl_results import _compact_repl_success

    payload = _compact_repl_success("x" * 5000, [], "/exp/logs/python_repl/run_123.log")
    assert "/exp/logs/python_repl/run_123.log" in payload  # raw record keeps it for the UI
    context = _repl_result_memory_context(payload, max_chars=900)
    assert "full_log" not in context
    assert '"log_name":"run_123.log"' in context
    assert "/exp/logs/python_repl/" not in context


# Mask -> polygon / bbox helpers
def test_mask_to_bbox_and_polygon():
    import numpy as np

    from core.analysis_sdk import mask_to_bbox, mask_to_polygon

    mask = np.zeros((20, 20), np.uint8)
    mask[5:15, 4:12] = 1
    assert mask_to_bbox(mask) == [4, 5, 11, 14]
    poly = mask_to_polygon(mask, epsilon=0)
    assert len(poly) >= 4 and all(len(pt) == 2 for pt in poly)


def test_mask_helpers_handle_empty_and_3d():
    import numpy as np

    from core.analysis_sdk import mask_to_bbox, mask_to_polygon

    assert mask_to_bbox(np.zeros((5, 5))) is None
    assert mask_to_polygon(np.zeros((5, 5))) == []
    mask3d = np.zeros((1, 20, 20), np.uint8)
    mask3d[0, 5:15, 4:12] = 1
    assert mask_to_bbox(mask3d) == [4, 5, 11, 14]


def test_mask_helpers_bound_in_repl_namespace():
    from core.analysis_sdk import make_repl_globals

    globals_map = make_repl_globals({})
    assert callable(globals_map.get("mask_to_polygon"))
    assert callable(globals_map.get("mask_to_bbox"))


# Geometry-commitment rule: reuse grounded landmarks, don't re-derive
def test_pointing_prompt_has_geometry_commitment_rule():
    from prompt import POINTING_TOOL_PROMPT

    text = POINTING_TOOL_PROMPT.lower()
    # Must steer reuse of grounded coordinates, not pixel re-derivation.
    assert "get_pointing_point" in POINTING_TOOL_PROMPT
    assert "accept_geometry" in POINTING_TOOL_PROMPT
    assert "mask_to_bbox" in POINTING_TOOL_PROMPT or "mask_to_polygon" in POINTING_TOOL_PROMPT
    assert "raw pixel" in text
    assert "never run both" in text


def test_geometry_commitment_rule_reaches_system_prompt_when_pointing_enabled():
    from prompt import get_system_prompt

    settings = {"tools/pointing_tool_enabled": True}
    prompt = get_system_prompt(settings=settings, analysis_data={}, messages=[])
    assert "automatically promoted into the canonical accepted-geometry registry" in prompt
    assert "There is no second manual promotion step" in prompt


# Complete results behind a compact context
# Regression coverage for complete results crossing bounded agent context.


def test_publication_roundtrip_preserves_large_values_and_revisions(tmp_path):
    state = {"experiment_root": str(tmp_path), "analysis_context": {}}
    sdk = AnalysisSDK(state)
    data = {
        "rows": [{"value": n / 7} for n in range(100)],
        "text": "x" * 4000,
        "nested": {"a": {"b": {"c": {"d": [42]}}}},
    }
    first = sdk.publish_result(
        "full",
        result_id="stable",
        data=data,
        table=pd.DataFrame({"x": range(100)}),
        metrics={"array": np.arange(50)},
    )
    assert len(state["analysis_context"]["python_repl_results"][0]["data"]["rows"]["items"]) == 30
    full = AnalysisSDK(state).get_published_result("stable")
    assert full["data"] == data
    assert full["table"]["data"] == [[n] for n in range(100)]
    assert full["metrics"]["array"] == list(range(50))
    assert sdk.resolve_artifact(Path(first["result_path"]).name)["path"] == first["result_path"]
    second = sdk.publish_result("full", result_id="stable", data={"answer": 99})
    assert second["revision"] == 2
    assert sdk.get_published_result("stable")["data"] == {"answer": 99}
    assert json.loads(Path(first["result_path"]).read_text())["data"] == data


def test_failed_publication_preserves_previous_revision(tmp_path):
    sdk = AnalysisSDK({"experiment_root": str(tmp_path)})
    sdk.publish_result("result", result_id="a", data={"value": 1})
    with pytest.raises(TypeError, match="Unsupported"):
        sdk.publish_result("result", result_id="a", data=object())
    assert sdk.get_published_result("a")["revision"] == 1
    assert len(sdk.list_published_results()) == 1


def test_historical_preview_is_not_reported_as_complete(tmp_path):
    sdk = AnalysisSDK(
        {
            "experiment_root": str(tmp_path),
            "analysis_context": {
                "python_repl_results": [{"id": "old", "data": {"count": 75, "items": [1, 2]}}]
            },
        }
    )
    with pytest.raises(ValueError, match="only a preview"):
        sdk.get_published_result("old")


def test_published_payload_integrity_is_checked(tmp_path):
    sdk = AnalysisSDK({"experiment_root": str(tmp_path)})
    record = sdk.publish_result("r", data={"a": 1})
    Path(record["result_path"]).write_text('{"data": "modified"}')
    with pytest.raises(ValueError, match="changed"):
        sdk.get_published_result(record["id"])


def test_large_output_bundle_registers_and_validates_beyond_context_preview(tmp_path):
    from langchain_core.messages import HumanMessage

    from graph import _analysis_finalization_issues
    from tools.registry import _auto_register_published_artifacts

    data = {"experiment_root": str(tmp_path)}
    artifacts = {}
    for index in range(40):
        path = tmp_path / f"subject_{index}.csv"
        path.write_text("time,value\n0,1\n")
        artifacts[f"subject_{index}"] = str(path)
    sdk = AnalysisSDK(data)
    preview = sdk.publish_result("measurements", result_id="all_subjects", artifacts=artifacts)
    assert preview["artifacts"]["count"] == 40
    assert len(preview["artifacts"]["items"]) == 30
    registered = _auto_register_published_artifacts(data, [preview])
    assert len(registered) == 1
    assert len(registered[0]["paths"]) == 40
    assert preview["derived_artifact_ids"] == [registered[0]["id"]]
    messages = [
        HumanMessage(content="measure subjects"),
        ToolMessage(
            name="python_repl_tool",
            tool_call_id="results",
            content="REPL_RESULT_MEMORY\n" + json.dumps({"published_results": [preview]}),
        ),
    ]
    assert _analysis_finalization_issues(data, messages) == []
    Path(artifacts["subject_39"]).unlink()
    assert any("subject_39.csv" in issue for issue in _analysis_finalization_issues(data, messages))


def test_exact_pages_survive_context_preparation_and_reconstruct_text(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    original = ('λ 🐁 "quoted" \\ newline\n' * 500) + "the last exact value: 0.8717121824403044"
    (data / "results.txt").write_text(original)
    state = {"analysis_data": {"experiment_root": str(tmp_path), "data_dir": str(data)}}
    offset, parts = 0, []
    while offset is not None:
        raw = read_experiment_file.func(state=state, file="results.txt", start=offset)
        assert len(raw) <= TOOL_CONTEXT_CHARS
        message = ToolMessage(content=raw, name="read_experiment_file", tool_call_id="page")
        prepared = prepare_messages_for_context([message])[0]
        assert prepared.content == raw
        page = json.loads(prepared.content)
        parts.append(page["text"])
        if page["next_start"] is not None:
            assert page["next_start"] > offset
        offset = page["next_start"]
    assert "".join(parts) == original
    with pytest.raises(ValueError, match="offset"):
        read_experiment_file.func(state=state, file="results.txt", start=-1)
    with pytest.raises(ValueError, match="either"):
        read_experiment_file.func(state=state, file="results.txt", start=0, query="summarize")


def test_single_large_preview_does_not_bypass_context_budget(tmp_path):
    state = {"experiment_root": str(tmp_path)}
    record = AnalysisSDK(state).publish_result("large", data={str(i): "x" * 800 for i in range(80)})
    lines = _published_repl_results_lines(state, char_budget=800)
    assert sum(len(x) for x in lines if x.startswith("- ")) <= 800
    assert record["id"] in "\n".join(lines)
    assert "preview_omitted" in "\n".join(lines)


def test_published_payload_can_be_read_through_registered_exact_pages(tmp_path):
    state = {"experiment_root": str(tmp_path)}
    record = AnalysisSDK(state).publish_result("complete", data={"values": list(range(200))})
    parts, offset = [], 0
    while offset is not None:
        page = json.loads(
            read_experiment_file.func(
                state={"analysis_data": state},
                file=Path(record["result_path"]).name,
                start=offset,
                max_chars=300,
            )
        )
        parts.append(page["text"])
        offset = page["next_start"]
    assert json.loads("".join(parts))["data"]["values"] == list(range(200))
