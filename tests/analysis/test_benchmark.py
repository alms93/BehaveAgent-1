"""Center and periphery benchmark of the agent and Python tool."""

import json
import os

import numpy as np
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


def _write_tracking_result(tmp_path, video_name, coords, fps=2.0):
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir(exist_ok=True)
    video_path = videos_dir / video_name
    video_path.write_bytes(b"")

    coord_dir = tmp_path / "long_term_memory" / "coordinates" / video_name.replace(".mp4", "")
    coord_dir.mkdir(parents=True, exist_ok=True)
    coords_path = coord_dir / f"{video_name.replace('.mp4', '')}_mouse_body_center_raw.npy"
    np.save(coords_path, np.asarray(coords, dtype=np.float32))
    metadata_path = coord_dir / "metadata.json"
    metadata_path.write_text(json.dumps({"datasets": {}}), encoding="utf-8")

    return {
        "id": f"{video_name.replace('.mp4', '')}_mouse_body_center",
        "video_name": video_name,
        "video_path": str(video_path),
        "labels": ["mouse_body_center"],
        "coordinate_paths": {"raw": str(coords_path)},
        "metadata_path": str(metadata_path),
        "fps": fps,
        "total_frames": int(np.asarray(coords).shape[0]),
    }


def _write_pointing_metadata(tmp_path, video_path, points):
    pointing_dir = tmp_path / "pointing"
    pointing_dir.mkdir(exist_ok=True)
    metadata_path = pointing_dir / f"{os.path.basename(video_path).replace('.mp4', '')}_metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "media": {"source_path": video_path, "frame_index": 0},
                "artifacts": {},
                "targets": [
                    {
                        "label": label,
                        "xy_px": xy,
                        "description": label,
                        "qa_status": "PASS",
                        "usable": True,
                    }
                    for label, xy in points.items()
                ],
            }
        ),
        encoding="utf-8",
    )
    return metadata_path


def _build_center_periphery_context(tmp_path):
    zone_data_dir = tmp_path / "data"
    zone_data_dir.mkdir()
    videos = ["Mouse_1_condition_A.mp4", "Mouse_1_condition_B.mp4"]
    zone_path = zone_data_dir / "open_field_outer_and_center_zone_30pct.json"
    zone_path.write_text(
        json.dumps(
            {
                video: {
                    "outer_box_axis_aligned": {
                        "left": 0,
                        "right": 10,
                        "top": 0,
                        "bottom": 10,
                    },
                    "center_zone_30pct": {
                        "left": 4,
                        "right": 6,
                        "top": 4,
                        "bottom": 6,
                    },
                }
                for video in videos
            }
        ),
        encoding="utf-8",
    )

    tracking_results = {
        videos[0]: _write_tracking_result(
            tmp_path,
            videos[0],
            [[1, 1], [5, 5], [9, 9], [5, 5]],
            fps=2.0,
        ),
        videos[1]: _write_tracking_result(
            tmp_path,
            videos[1],
            [[5, 5], [5, 5], [5, 5], [1, 1]],
            fps=2.0,
        ),
    }
    corner_points = {
        "top_left_inner_corner_of_open_field_box": [0, 0],
        "top_right_inner_corner_of_open_field_box": [10, 0],
        "bottom_right_inner_corner_of_open_field_box": [10, 10],
        "bottom_left_inner_corner_of_open_field_box": [0, 10],
    }
    for result in tracking_results.values():
        _write_pointing_metadata(tmp_path, result["video_path"], corner_points)

    analysis_data = {
        "experiment_root": str(tmp_path),
        "data_dir": str(zone_data_dir),
        "analysis_context": {},
        "tracking_state": {"tracking_results": tracking_results},
        "video_metadata": {
            "videos_folder": str(tmp_path / "videos"),
            "videos": {video: {"path": tracking_results[video]["video_path"]} for video in videos},
        },
        "skills_settings": {"skills/auto_enabled": False},
    }
    expected = {
        "Mouse_1_condition_A.mp4": {"time_in_center_s": 1.0, "time_in_periphery_s": 1.0},
        "Mouse_1_condition_B.mp4": {"time_in_center_s": 1.5, "time_in_periphery_s": 0.5},
    }
    return analysis_data, expected


def _center_periphery_query():
    return """
# AGENT_BENCHMARK_GENERATED_CODE_SHOULD_BE_REDACTED
import json, numpy as np

zone_artifact = resolve_artifact('open_field_outer', kind='structured_data')
with open(zone_artifact['path'], 'r') as handle:
    zones = json.load(handle)

videos = ['Mouse_1_condition_A.mp4', 'Mouse_1_condition_B.mp4']
results = []
for video in videos:
    pts = load_pointing_points_for_video(video)
    corners = [
        pts['top_left_inner_corner_of_open_field_box']['xy_px'],
        pts['top_right_inner_corner_of_open_field_box']['xy_px'],
        pts['bottom_right_inner_corner_of_open_field_box']['xy_px'],
        pts['bottom_left_inner_corner_of_open_field_box']['xy_px'],
    ]
    xs = [point[0] for point in corners]
    ys = [point[1] for point in corners]
    ox0, ox1 = min(xs), max(xs)
    oy0, oy1 = min(ys), max(ys)
    center = zones[video]['center_zone_30pct']
    cx0, cx1 = center['left'], center['right']
    cy0, cy1 = center['top'], center['bottom']

    ds = load_tracking_dataset(select_tracking_datasets([video])[0]['id'])
    xy = np.asarray(ds['coords_flat'], dtype=float)
    x = xy[:, 0]
    y = xy[:, 1]
    valid = np.isfinite(x) & np.isfinite(y)
    in_outer = valid & (x >= ox0) & (x <= ox1) & (y >= oy0) & (y <= oy1)
    in_center = in_outer & (x >= cx0) & (x <= cx1) & (y >= cy0) & (y <= cy1)
    in_periphery = in_outer & (~in_center)
    fps = float(ds['fps'])
    results.append({
        'video': video,
        'time_in_center_s': float(in_center.sum() / fps),
        'time_in_periphery_s': float(in_periphery.sum() / fps),
        'center_pct_of_outer_time': float(100 * in_center.sum() / in_outer.sum()),
    })

publish_result('agent benchmark center vs periphery', data={'results': results})
print(json.dumps({'results': results}, indent=2))
"""


def _result_items(value):
    if isinstance(value, list):
        return value
    if isinstance(value, dict) and value.get("type") == "list":
        items = value.get("items")
        if isinstance(items, list):
            return items
    return []


def _results_from_record(record):
    data = record.get("data")
    if not isinstance(data, dict):
        return []
    return _result_items(data.get("results") or data.get("center_periphery_results"))


def _latest_center_periphery_results_from_messages(messages):
    for message in reversed(messages):
        if not (
            isinstance(message, ToolMessage)
            and message.name == "python_repl_tool"
            and str(message.content).startswith("REPL_RESULT_MEMORY")
        ):
            continue
        payload = json.loads(str(message.content).split("\n", 1)[1])
        for record in reversed(payload.get("published_results") or []):
            results = _results_from_record(record)
            if results:
                return results
    return []


def _latest_center_periphery_results(analysis_data):
    records = (analysis_data.get("analysis_context") or {}).get("python_repl_results") or []
    for record in reversed(records):
        results = _results_from_record(record)
        if results:
            return results
    return []


def _assert_expected_center_periphery(final_state, expected):
    results = _latest_center_periphery_results_from_messages(final_state.get("messages") or [])
    if not results:
        results = _latest_center_periphery_results(final_state["analysis_data"])
    assert results, "No center/periphery results were published by python_repl_tool."
    by_video = {item["video"]: item for item in results}
    for video, values in expected.items():
        result = by_video[video]
        center_s = result.get("time_in_center_s", result.get("center_seconds"))
        periphery_s = result.get("time_in_periphery_s", result.get("periphery_seconds"))
        assert center_s == pytest.approx(values["time_in_center_s"])
        assert periphery_s == pytest.approx(values["time_in_periphery_s"])


def test_center_periphery_assertion_accepts_live_agent_seconds_aliases():
    expected = {
        "Mouse_1_condition_A.mp4": {"time_in_center_s": 1.0, "time_in_periphery_s": 1.0},
        "Mouse_1_condition_B.mp4": {"time_in_center_s": 1.5, "time_in_periphery_s": 0.5},
    }
    payload = {
        "status": "success",
        "published_results": [
            {
                "title": "open_field_center_periphery_time",
                "data": {
                    "results": {
                        "type": "list",
                        "count": 2,
                        "items": [
                            {
                                "video": "Mouse_1_condition_A.mp4",
                                "center_seconds": 1.0,
                                "periphery_seconds": 1.0,
                            },
                            {
                                "video": "Mouse_1_condition_B.mp4",
                                "center_seconds": 1.5,
                                "periphery_seconds": 0.5,
                            },
                        ],
                    }
                },
            }
        ],
    }
    final_state = {
        "messages": [
            ToolMessage(
                content="REPL_RESULT_MEMORY\n" + json.dumps(payload),
                tool_call_id="live-repl",
                name="python_repl_tool",
            )
        ],
        "analysis_data": {"analysis_context": {}},
    }

    _assert_expected_center_periphery(final_state, expected)


def _benchmark_prompt():
    return (
        "Using the existing tracking coordinates, pointing corner metadata, and the saved "
        "open_field_outer_and_center_zone_30pct JSON file, compare how much time each "
        "video spends in the center zone versus the periphery. Use python_repl_tool, "
        "inspect/use the loader helper APIs rather than guessing raw keys, publish a compact "
        "result, and report the numbers."
    )


def test_agent_graph_center_periphery_benchmark_context_loop(monkeypatch, tmp_path):
    import graph
    from graph import invoke_our_graph

    analysis_data, expected = _build_center_periphery_context(tmp_path)
    captured_calls = []

    class ScriptedLLM:
        def invoke(self, messages, config=None):
            captured_calls.append(messages)
            if len(captured_calls) == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "python_repl_tool",
                            "args": {"query": _center_periphery_query()},
                            "id": "agent-benchmark-repl",
                        }
                    ],
                )
            tool_results = [
                msg for msg in messages if isinstance(msg, ToolMessage) and msg.name == "python_repl_tool"
            ]
            assert tool_results
            assert "REPL_RESULT_MEMORY" in tool_results[-1].content
            assert "time_in_center_s" in tool_results[-1].content
            return AIMessage(content="A: 1.0s center, 1.0s periphery. B: 1.5s center, 0.5s periphery.")

    scripted_llm = ScriptedLLM()
    monkeypatch.setattr(graph, "create_llm_with_tools", lambda *_args, **_kwargs: scripted_llm)

    final_state = invoke_our_graph(
        [HumanMessage(content=_benchmark_prompt())],
        analysis_data,
        "gpt-test",
        settings={
            "context/recent_repl_code_chars": 0,
            "skills/auto_enabled": False,
            "tools/tracking_and_pose_estimation": False,
            "tools/pointing_tool": False,
            "tools/visual_inspect_tool": False,
            "tools/google_scholar_search": False,
            "tools/NEUROSAM": False,
            "tools/focus_or_trim_video_segment": False,
        },
    )

    _assert_expected_center_periphery(final_state, expected)
    second_call = json.dumps(captured_calls[1], default=str)
    assert "AGENT_BENCHMARK_GENERATED_CODE_SHOULD_BE_REDACTED" not in second_call
    assert "original_query_chars=" in second_call


@pytest.mark.skipif(
    os.environ.get("BEHAVEAGENT_RUN_LIVE_AGENT_BENCHMARK") != "1",
    reason="Set BEHAVEAGENT_RUN_LIVE_AGENT_BENCHMARK=1 to run the live model agent benchmark.",
)
def test_live_agent_solves_center_vs_periphery_benchmark(tmp_path):
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is required for the live agent benchmark.")

    from graph import invoke_our_graph

    analysis_data, expected = _build_center_periphery_context(tmp_path)
    model_name = os.environ.get("BEHAVEAGENT_LIVE_AGENT_MODEL", "gpt-5.4")
    final_state = invoke_our_graph(
        [HumanMessage(content=_benchmark_prompt())],
        analysis_data,
        model_name,
        settings={
            "skills/auto_enabled": False,
            "tools/tracking_and_pose_estimation": False,
            "tools/pointing_tool": False,
            "tools/visual_inspect_tool": False,
            "tools/google_scholar_search": False,
            "tools/NEUROSAM": False,
            "tools/focus_or_trim_video_segment": False,
        },
    )

    _assert_expected_center_periphery(final_state, expected)
