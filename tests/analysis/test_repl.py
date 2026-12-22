"""Running generated Python: isolation, errors, plots and published results."""

import json
import os
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pytest
from langchain_core.messages import AIMessage

from core import state_store
from core.analysis_sdk import AnalysisSDK
from core.derived_artifact_registry import _validate_artifact_path
from core.repl import CustomPythonREPL
from core.repl_diagnostics import _classify_repl_error
from core.repl_results import _compact_repl_error, _compact_repl_success, _stdout_tail
from core.state_utils import compact_analysis_data_inplace
from core.tracking_dataset_registry import get_accepted_tracking_dataset

# Python tool


def _run_repl_tool(tmp_path, query, analysis_data=None):
    from graph import _call_tools

    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "python_repl_tool",
                        "args": {"query": query},
                        "id": "call-repl",
                    }
                ],
            )
        ],
        "analysis_data": analysis_data or {"experiment_root": str(tmp_path), "analysis_context": {}},
    }
    result = _call_tools(state, {"configurable": {}})
    return result, result["messages"][0]


def test_tracking_stdout_accepts_json_escapes_and_python_literals():
    from core.repl_results import _extract_stdout_facts

    stdout = (
        '{"kind":"tracking_aux","video_name":"clips\\/a.mp4","shape":[5,2],"labels":null}\n'
        "{'kind': 'tracking_coordinates', 'video_name': 'b.mp4', 'shape': (5, 2)}"
    )
    assert _extract_stdout_facts(stdout) == [
        "tracking_aux video=clips/a.mp4 shape=[5, 2]",
        "tracking_coordinates video=b.mp4 shape=(5, 2)",
    ]


def test_repl_tool_forwards_source_for_focused_error_receipt(tmp_path):
    _, message = _run_repl_tool(tmp_path, "x = 0\nresult = 3 / x")
    assert "Generated code: line 2" in message.content
    assert "Expression: result = 3 / x" in message.content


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


def _parse_repl_memory(content):
    assert content.startswith("REPL_RESULT_MEMORY")
    return json.loads(content.split("\n", 1)[1])


def test_caught_registration_failure_survives_context_and_repairs_without_recomputation(tmp_path):
    from langchain_core.messages import HumanMessage

    from core.message_utils import prepare_messages_for_context
    from graph import _analysis_finalization_issues

    table = tmp_path / "metrics.csv"
    table.write_text("value\n42\n")
    before = (table.read_bytes(), table.stat().st_mtime_ns)
    data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    _, failed = _run_repl_tool(
        tmp_path,
        """
try:
    register_derived_artifact("Analysis Bundle", paths={"tables": "."})
except ValueError:
    pass
print("ordinary diagnostic line\\n" * 2000)
""",
        data,
    )
    receipt = _parse_repl_memory(failed.content)
    assert failed.status == "error"
    assert receipt["status"] == "partial"
    assert receipt["registration_failures"][0]["artifact_id"] == "analysis_bundle"
    assert "path is a directory" in receipt["registration_failures"][0]["error"]
    prepared = prepare_messages_for_context([failed])[0]
    assert "path is a directory" in prepared.content
    assert "do not recompute" in prepared.content
    assert "partial" in Path(receipt["full_log"]).read_text()

    messages = [HumanMessage(content="analyze"), failed]
    assert "registration failed" in _analysis_finalization_issues(data, messages)[0]
    # A different successful registration must not conceal this bundle's failure.
    _, other = _run_repl_tool(tmp_path, 'register_derived_artifact("other", paths="metrics.csv")', data)
    messages.append(other)
    assert _analysis_finalization_issues(data, messages)
    assert _analysis_finalization_issues(data, messages + [HumanMessage(content="new request")]) == []

    _, repaired = _run_repl_tool(
        tmp_path,
        """
register_derived_artifact({"id": "Analysis Bundle", "paths": {"tables": ["metrics.csv"]}})
""",
        data,
    )
    messages.append(repaired)
    assert repaired.status == "success"
    assert _analysis_finalization_issues(data, messages) == []
    assert (table.read_bytes(), table.stat().st_mtime_ns) == before


@pytest.mark.parametrize("repair_first", [False, True])
def test_registration_outcome_tracks_last_attempt_within_cell(tmp_path, repair_first):
    from langchain_core.messages import HumanMessage

    from graph import _analysis_finalization_issues

    (tmp_path / "metrics.csv").write_text("value\n42\n")
    data = {"experiment_root": str(tmp_path)}
    valid = 'register_derived_artifact("bundle", paths="metrics.csv")\n'
    invalid = 'try:\n    register_derived_artifact("bundle", paths=".")\nexcept ValueError:\n    pass\n'
    _, message = _run_repl_tool(tmp_path, valid + invalid if repair_first else invalid + valid, data)
    assert message.status == ("error" if repair_first else "success")
    issues = _analysis_finalization_issues(data, [HumanMessage(content="analyze"), message])
    assert bool(issues) == repair_first


def test_registration_failure_survives_later_python_exception(tmp_path):
    from langchain_core.messages import HumanMessage

    from graph import _analysis_finalization_issues

    data = {"experiment_root": str(tmp_path)}
    _, message = _run_repl_tool(
        tmp_path,
        """
try:
    register_derived_artifact("bundle", paths=".")
except ValueError:
    pass
raise RuntimeError("later plotting error")
""",
        data,
    )
    assert message.status == "error"
    assert "later plotting error" in message.content
    assert "path is a directory" in message.content
    assert _analysis_finalization_issues(data, [HumanMessage(content="analyze"), message])


def test_automatic_registration_rejection_is_visible(tmp_path):
    from langchain_core.messages import HumanMessage

    from graph import _analysis_finalization_issues

    (tmp_path / "empty.csv").touch()
    data = {"experiment_root": str(tmp_path)}
    _, message = _run_repl_tool(tmp_path, 'publish_result("empty", artifacts={"table": "empty.csv"})', data)
    assert message.status == "error"
    receipt = _parse_repl_memory(message.content)
    assert "file is empty" in receipt["registration_failures"][0]["error"]
    assert receipt["published_results"]
    assert _analysis_finalization_issues(data, [HumanMessage(content="analyze"), message])


def test_repl_extracts_pretty_printed_multiline_json():
    from core.repl_results import _extract_json_blocks

    stdout = "diagnostic before result\n" + json.dumps(
        {"summary_metrics": {"score": 0.9}, "bouts": [{"start": 1}, {"start": 2}]},
        indent=2,
    )

    assert _extract_json_blocks(stdout) == [
        {"summary_metrics": {"score": 0.9}, "bouts": [{"start": 1}, {"start": 2}]}
    ]


def test_discovery_repl_execution_stops_at_task_deadline():
    repl = CustomPythonREPL()
    repl.globals["analysis_data"] = {
        "_discovery_task_runtime": {
            "deadline_monotonic": time.monotonic() + 0.05,
        }
    }

    started = time.monotonic()
    result = repl.run_structured("counter = 0\nwhile True:\n    counter += 1")

    assert time.monotonic() - started < 1.0
    assert result.error is not None
    assert "exceeded its wall-clock allowance" in result.error


def test_repl_automatically_retains_substantive_json_when_publish_is_omitted(tmp_path):
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    result, message = _run_repl_tool(
        tmp_path,
        "import json\n"
        "result = {'summary_metrics': {'score': 0.9}, "
        "'bouts': [{'start': i, 'end': i + 1} for i in range(8)]}\n"
        "print(json.dumps(result, indent=2))\n",
        analysis_data=analysis_data,
    )

    assert message.status != "error"
    records = result["analysis_data"]["analysis_context"]["python_repl_results"]
    assert len(records) == 1
    assert records[0]["title"] == "Structured REPL result"
    assert records[0]["data"]["summary_metrics"]["score"] == 0.9
    assert records[0]["data"]["bouts"]["count"] == 8


def test_publish_result_stable_id_keeps_ordered_revisions_and_latest_lookup(tmp_path):
    from core.analysis_sdk import AnalysisSDK

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    sdk = AnalysisSDK(analysis_data)
    first = sdk.publish_result(
        "Frame classifications",
        result_id="W01 frame classifications",
        data={"qualified_frames": 10},
        depends_on={"tracking": "tracking-v1"},
        parameters={"distance_px": 10},
        status="partial",
    )
    second = sdk.publish_result(
        "Frame classifications",
        result_id="W01 frame classifications",
        data={"qualified_frames": 12},
        depends_on={"tracking": "tracking-v1"},
        parameters={"distance_px": 10},
        status="completed",
    )

    assert first["id"] == second["id"] == "w01_frame_classifications"
    assert first["revision"] == 1
    assert second["revision"] == 2
    assert sdk.get_published_result("w01_frame_classifications")["data"] == {"qualified_frames": 12}
    assert len(sdk.list_published_results()) == 2


def test_repl_keeps_published_checkpoint_when_later_statement_fails(tmp_path):
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    result, message = _run_repl_tool(
        tmp_path,
        "out_dir = os.path.join('derived_artifacts', 'checkpoint')\n"
        "os.makedirs(out_dir, exist_ok=True)\n"
        "table_path = os.path.join(out_dir, 'frames.json')\n"
        "with open(table_path, 'w') as handle:\n"
        "    json.dump({'qualified_frames': [1, 2, 3]}, handle)\n"
        "publish_result('Frame classifications', result_id='w01_frames', "
        "data={'artifact_paths': {'frame_table': table_path}}, status='partial')\n"
        "raise RuntimeError('plotting failed after checkpoint')\n",
        analysis_data=analysis_data,
    )

    assert message.status == "error"
    records = result["analysis_data"]["analysis_context"]["python_repl_results"]
    assert records[-1]["id"] == "w01_frames"
    assert records[-1]["status"] == "partial"
    registry = result["analysis_data"]["analysis_context"]["derived_artifacts"]
    assert len(registry) == 1
    assert "REPL_DERIVED_ARTIFACTS" in message.content
    assert "w01_frames_artifacts" in message.content


def test_repl_auto_registers_explicitly_published_artifact_paths(tmp_path):
    analysis_data = {
        "experiment_root": str(tmp_path),
        "analysis_context": {
            "accepted_tracking_datasets": {"mouse_raw": {"id": "mouse_raw", "status": "accepted"}}
        },
    }
    result, message = _run_repl_tool(
        tmp_path,
        "out_dir = os.path.join('derived_artifacts', 'summary')\n"
        "os.makedirs(out_dir, exist_ok=True)\n"
        "table_path = os.path.join(out_dir, 'summary.json')\n"
        "with open(table_path, 'w') as handle:\n"
        "    json.dump({'score': 0.9}, handle)\n"
        "publish_result('Analysis summary', data={\n"
        "    'artifact_paths': {'summary_json': table_path},\n"
        "    'summary_metrics': {'score': 0.9},\n"
        "})\n",
        analysis_data=analysis_data,
    )

    assert message.status != "error"
    memory = _parse_repl_memory(message.content)
    registry = result["analysis_data"]["analysis_context"]["derived_artifacts"]
    assert len(registry) == 1
    pointer = next(iter(registry.values()))
    manifest = json.loads(Path(pointer["record_path"]).read_text(encoding="utf-8"))
    assert manifest["artifact_type"] == "repl_output_bundle"
    assert manifest["status"] == "generated"
    assert manifest["depends_on"]["tracking"] == "mouse_raw"
    assert manifest["paths"]["summary_json"] == str(
        tmp_path / "derived_artifacts" / "summary" / "summary.json"
    )
    published = result["analysis_data"]["analysis_context"]["python_repl_results"][0]
    assert published["derived_artifact_ids"] == [manifest["id"]]
    assert memory["derived_artifact_ids"] == [manifest["id"]]


def test_repl_does_not_duplicate_explicitly_registered_published_paths(tmp_path):
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    result, message = _run_repl_tool(
        tmp_path,
        "out_dir = os.path.join('derived_artifacts', 'summary')\n"
        "os.makedirs(out_dir, exist_ok=True)\n"
        "table_path = os.path.join(out_dir, 'summary.json')\n"
        "with open(table_path, 'w') as handle:\n"
        "    json.dump({'score': 0.9}, handle)\n"
        "publish_result('Analysis summary', data={\n"
        "    'artifact_paths': {'summary_json': table_path},\n"
        "})\n"
        "register_derived_artifact(\n"
        "    'manual_summary', paths={'summary_json': table_path}, status='completed'\n"
        ")\n",
        analysis_data=analysis_data,
    )

    assert message.status != "error"
    registry = result["analysis_data"]["analysis_context"]["derived_artifacts"]
    assert list(registry) == ["manual_summary"]


def test_python_repl_tool_description_guides_artifact_paths_and_rect_zones():
    from tools.registry import python_repl_tool

    description = python_repl_tool.description

    assert "artifact dict" in description
    assert "path" in description
    assert "left/right/top/bottom" in description
    assert "coordinate_key" in description
    assert "coords_flat" in description
    assert "coords_3d" in description
    assert "label_indices" in description
    assert "do not use `coords` or `coordinates`" in description
    assert "current working directory" in description
    assert "experiment root" in description
    assert "load_video_frame(...)" in description
    assert "returns a dict" in description
    assert 'result["frame"]' in description
    assert 'result["fps"]' in description
    assert "always" in description
    assert "RGB arrays" in description
    assert "do not swap color channels" in description
    assert "pre-bound" in description
    assert "Do not import `analysis_sdk`" in description
    assert 'dataset["coords_3d"][:, dataset["label_indices"]["nose"], :]' in description
    assert "coords_flat is 2D" in description


def test_python_repl_tool_rejects_analysis_sdk_module_import_as_repl_usage_error(tmp_path):
    _, message = _run_repl_tool(
        tmp_path,
        "from analysis_sdk import select_tracking_datasets, load_tracking_dataset\n"
        "print(select_tracking_datasets())\n",
    )

    assert message.status == "error"
    assert "MISSING_DEPENDENCY_REQUEST" not in message.content
    assert "REPL_ERROR_SUMMARY" in message.content
    assert "unavailable_repl_module" in message.content
    assert "analysis_sdk" in message.content
    assert "select_tracking_datasets" in message.content


def test_python_repl_tool_guides_flat_tracking_array_shape_mismatch(tmp_path):
    _, message = _run_repl_tool(
        tmp_path,
        "import numpy as np\n"
        "coords = np.zeros((10, 6), dtype=float)\n"
        "print('coords_flat shape', coords.shape)\n"
        "coords[:, 0, :]\n",
    )

    assert message.status == "error"
    assert "array_shape_mismatch" in message.content
    assert "coords_flat is 2D" in message.content
    assert "coords_3d" in message.content


def test_python_repl_tool_guides_nonfinite_spatial_queries(tmp_path):
    _, message = _run_repl_tool(
        tmp_path,
        "raise ValueError(\"'x' must be finite, check for nan or inf values\")\n",
    )

    assert message.status == "error"
    assert "nonfinite_query_points" in message.content
    assert "np.isfinite" in message.content
    assert "valid" in message.content


def test_python_repl_tool_guides_missing_recall_result_helper(tmp_path):
    _, message = _run_repl_tool(tmp_path, "recall_result('nort_bouts_no_min_duration')\n")

    assert message.status == "error"
    assert "unavailable_repl_helper" in message.content
    assert "recall_result" in message.content
    assert "analysis_data" in message.content
    assert "python_repl_results" in message.content


def test_extract_artifact_paths_does_not_invent_absolute_path_from_relative_subpath():
    from tools.registry import _extract_artifact_paths

    paths = _extract_artifact_paths(
        "saved plots/nort_no_min_duration_summary.png\n"
        "absolute /tmp/nort_no_min_duration_summary.png\n"
        '{"video_file":"videos\\/subject.mp4"}\n'
        '{"video_file":"\\/data\\/subject.mp4"}\n'
    )

    assert "/nort_no_min_duration_summary.png" not in paths
    assert "/subject.mp4" not in paths
    assert "/tmp/nort_no_min_duration_summary.png" in paths


def test_run_structured_records_show_plot_once(tmp_path):
    repl = CustomPythonREPL()
    repl.globals["analysis_data"] = {"experiment_root": str(tmp_path)}

    result = repl.run_structured("plt.figure()\nplt.plot([0, 1], [0, 1])\nplt.title('line')\nplt.show()\n")

    assert result.error is None
    assert len(result.plot_paths) == 1
    assert result.plot_paths[0].startswith(str(tmp_path / "plots"))
    assert os.path.exists(result.plot_paths[0])
    assert result.plot_paths[0] in result.stdout


def test_run_structured_uses_experiment_root_as_cwd_for_repl_writes(tmp_path, monkeypatch):
    fake_process_cwd = tmp_path / "process_cwd"
    experiment_root = tmp_path / "experiment"
    fake_process_cwd.mkdir()
    experiment_root.mkdir()
    monkeypatch.chdir(fake_process_cwd)

    repl = CustomPythonREPL()
    repl.globals["analysis_data"] = {"experiment_root": str(experiment_root)}

    result = repl.run_structured(
        "out_dir = os.path.join(os.getcwd(), 'analysis_plots')\n"
        "os.makedirs(out_dir, exist_ok=True)\n"
        "path = os.path.join(out_dir, 'metrics.json')\n"
        "with open(path, 'w') as handle:\n"
        "    json.dump({'cwd': os.getcwd()}, handle)\n"
        "print(path)\n"
    )

    expected_path = experiment_root / "analysis_plots" / "metrics.json"
    wrong_path = fake_process_cwd / "analysis_plots" / "metrics.json"

    assert result.error is None
    assert Path(os.getcwd()) == fake_process_cwd
    assert expected_path.exists()
    assert not wrong_path.exists()
    assert json.loads(expected_path.read_text(encoding="utf-8"))["cwd"] == str(experiment_root)


def test_python_repl_tool_returns_exact_plot_path_once(tmp_path):
    from graph import _call_tools

    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "python_repl_tool",
                        "args": {"query": "plt.figure(); plt.plot([1, 2], [3, 4]); plt.show()"},
                        "id": "call-plot",
                    }
                ],
            )
        ],
        "analysis_data": {"experiment_root": str(tmp_path), "analysis_context": {}},
    }

    result = _call_tools(state, {"configurable": {}})

    message = result["messages"][0]
    artifact_paths = list(message.artifact or [])
    plot_paths = [path for path in artifact_paths if str(path).endswith(".png")]
    assert len(plot_paths) == 1
    assert plot_paths[0].startswith(str(tmp_path / "plots"))
    assert os.path.exists(plot_paths[0])


def test_repl_preserves_and_registers_explicit_relative_plot_path(tmp_path):
    result, message = _run_repl_tool(
        tmp_path,
        "requested = os.path.join("
        "'derived_artifacts', 'object_interaction', 'results.png')\n"
        "os.makedirs(os.path.dirname(requested), exist_ok=True)\n"
        "plt.figure(); plt.plot([1, 2], [3, 4])\n"
        "plt.savefig(requested)\n"
        "register_derived_artifact("
        "'object_interaction_results', "
        "paths={'plot_png': requested}, status='completed')\n",
    )

    plot_paths = [str(path) for path in (message.artifact or []) if str(path).endswith(".png")]
    assert len(plot_paths) == 1
    assert Path(plot_paths[0]).exists()
    requested_path = tmp_path / "derived_artifacts" / "object_interaction" / "results.png"
    assert requested_path.exists()
    assert Path(plot_paths[0]) == requested_path

    manifest_path = tmp_path / "long_term_memory" / "derived" / "registry" / "object_interaction_results.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["paths"]["plot_png"] == plot_paths[0]
    assert (
        result["analysis_data"]["analysis_context"]["derived_artifacts"]["object_interaction_results"][
            "status"
        ]
        == "completed"
    )


def test_repl_registers_manifest_dictionary_with_explicit_relative_plot_path(tmp_path):
    result, message = _run_repl_tool(
        tmp_path,
        "requested = os.path.join('derived_artifacts', 'report', 'summary.png')\n"
        "os.makedirs(os.path.dirname(requested), exist_ok=True)\n"
        "plt.figure(); plt.plot([1, 2], [2, 1]); plt.savefig(requested)\n"
        "manifest = {\n"
        "    'artifact_type': 'analysis_report',\n"
        "    'label': 'Object investigation summary',\n"
        "    'paths': [requested],\n"
        "    'parameters': {'distance_threshold_px': 12},\n"
        "    'status': 'ready',\n"
        "    'qa': {'plot': 'PASS'},\n"
        "}\n"
        "register_derived_artifact(manifest)\n",
    )

    plot_paths = [str(path) for path in (message.artifact or []) if str(path).endswith(".png")]
    assert len(plot_paths) == 1
    assert Path(plot_paths[0]).exists()
    assert Path(plot_paths[0]) == (tmp_path / "derived_artifacts" / "report" / "summary.png")

    manifest_path = (
        tmp_path / "long_term_memory" / "derived" / "registry" / "object_investigation_summary.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["artifact_type"] == "analysis_report"
    assert manifest["paths"]["path_0"] == plot_paths[0]
    assert manifest["parameters"]["distance_threshold_px"] == 12
    assert manifest["qa_status"] == "PASS"
    assert (
        result["analysis_data"]["analysis_context"]["derived_artifacts"]["object_investigation_summary"][
            "status"
        ]
        == "ready"
    )


def test_repl_redirects_bare_plot_name_and_rewrites_resolved_registration(tmp_path):
    result, message = _run_repl_tool(
        tmp_path,
        "from pathlib import Path\n"
        "requested = 'summary.png'\n"
        "plt.figure(); plt.plot([1, 2], [2, 1]); plt.savefig(requested)\n"
        "register_derived_artifact("
        "'bare_plot', paths={'plot_png': str(Path(requested).resolve())})\n",
    )

    plot_paths = [str(path) for path in (message.artifact or []) if str(path).endswith(".png")]
    expected = tmp_path / "plots" / "summary.png"
    assert plot_paths == [str(expected)]
    assert expected.exists()
    assert not (tmp_path / "summary.png").exists()

    manifest_path = tmp_path / "long_term_memory" / "derived" / "registry" / "bare_plot.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["paths"]["plot_png"] == str(expected)
    assert (
        result["analysis_data"]["analysis_context"]["derived_artifacts"]["bare_plot"]["status"] == "accepted"
    )


def test_repl_pdfpages_writer_is_not_redirected_as_a_filename(tmp_path):
    from PyPDF2 import PdfReader

    pdf_path = tmp_path / "analysis_outputs" / "three_page_report.pdf"
    query = (
        "from matplotlib.backends.backend_pdf import PdfPages\n"
        f"pdf_path = {str(pdf_path)!r}\n"
        "os.makedirs(os.path.dirname(pdf_path), exist_ok=True)\n"
        "with PdfPages(pdf_path) as pdf:\n"
        "    for page in range(3):\n"
        "        fig, ax = plt.subplots()\n"
        "        ax.plot([0, 1], [page, page + 1])\n"
        "        ax.set_title(f'Page {page + 1}')\n"
        "        pdf.savefig(fig)\n"
        "        plt.close(fig)\n"
        "register_derived_artifact('three_page_report', paths={'pdf': pdf_path})\n"
    )

    result, _message = _run_repl_tool(tmp_path, query)

    assert pdf_path.exists()
    assert len(PdfReader(str(pdf_path)).pages) == 3
    assert not any("PdfPages object at" in path.name for path in tmp_path.rglob("*"))
    assert (
        result["analysis_data"]["analysis_context"]["derived_artifacts"]["three_page_report"]["status"]
        == "accepted"
    )


def test_python_repl_tool_keeps_execution_log_out_of_visible_artifacts(tmp_path):
    result, message = _run_repl_tool(tmp_path, "print('done')")

    artifact_paths = [str(path) for path in (message.artifact or [])]
    assert not any(path.endswith(".log") for path in artifact_paths)

    context = result["analysis_data"]["analysis_context"]
    repl_logs = context["python_repl_logs"]
    assert repl_logs[-1]["path"].endswith(".log")
    assert os.path.exists(repl_logs[-1]["path"])
    # One registry per execution: the log entry also carries the execution
    # bookkeeping, instead of a parallel python_repl_executions list.
    assert repl_logs[-1]["title"] == "Python REPL execution"
    assert repl_logs[-1]["status"] == "success"
    assert "python_repl_executions" not in context
    assert len(repl_logs) == 1


def test_python_repl_tool_computes_center_vs_periphery_from_realistic_context(tmp_path):
    zone_data_dir = tmp_path / "data"
    zone_data_dir.mkdir()
    zone_path = zone_data_dir / "open_field_outer_and_center_zone_30pct.json"
    videos = ["Mouse_1_condition_A.mp4", "Mouse_1_condition_B.mp4"]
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
    }

    query = """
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

    entry = select_tracking_datasets([video])[0]
    ds = load_tracking_dataset(entry['id'])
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
        'frames_in_center': int(in_center.sum()),
        'frames_in_periphery': int(in_periphery.sum()),
        'time_in_center_s': float(in_center.sum() / fps),
        'time_in_periphery_s': float(in_periphery.sum() / fps),
        'center_pct_of_outer_time': float(100 * in_center.sum() / in_outer.sum()),
    })

publish_result('center vs periphery occupancy', data={'results': results, 'zone_schema': list(zones[videos[0]].keys())})
print('center_periphery_results rows', len(results))
"""

    result, message = _run_repl_tool(tmp_path, query, analysis_data)
    memory = _parse_repl_memory(message.content)
    published = memory["published_results"][0]["data"]["results"]["items"]

    assert message.status == "success"
    assert published[0]["time_in_center_s"] == 1.0
    assert published[0]["time_in_periphery_s"] == 1.0
    assert published[1]["time_in_center_s"] == 1.5
    assert published[1]["time_in_periphery_s"] == 0.5
    assert memory["published_results"][0]["data"]["zone_schema"]["items"] == [
        "outer_box_axis_aligned",
        "center_zone_30pct",
    ]
    assert result["analysis_data"]["analysis_context"]["python_repl_results"]


def test_python_repl_tool_plots_tracking_summary_and_publishes_shape_facts(tmp_path):
    video_name = "Mouse_1_condition_A.mp4"
    tracking_result = _write_tracking_result(
        tmp_path,
        video_name,
        [[0, 0], [1, 2], [3, 3], [6, 3]],
        fps=4.0,
    )
    analysis_data = {
        "experiment_root": str(tmp_path),
        "analysis_context": {},
        "tracking_state": {"tracking_results": {video_name: tracking_result}},
    }

    query = """
import numpy as np

entry = select_tracking_datasets(['Mouse_1_condition_A.mp4'])[0]
ds = load_tracking_dataset(entry['id'])
xy = np.asarray(ds['coords_flat'], dtype=float)
step_distance = np.sqrt(np.sum(np.diff(xy, axis=0) ** 2, axis=1))

plt.figure()
plt.plot(step_distance, marker='o')
plt.title('step distance')
plt.xlabel('step')
plt.ylabel('pixels')
plt.show()

publish_result(
    'tracking movement summary',
    facts={'labels': ds['labels'], 'shape': list(xy.shape)},
    metrics={'mean_step_distance_px': float(step_distance.mean())},
)
print('Coordinate shape:', xy.shape, 'labels:', ds['labels'], 'fps:', ds['fps'])
"""

    _, message = _run_repl_tool(tmp_path, query, analysis_data)
    memory = _parse_repl_memory(message.content)
    plot_paths = [path for path in message.artifact if str(path).endswith(".png")]
    published = memory["published_results"][0]

    assert message.status == "success"
    assert len(plot_paths) == 1
    assert os.path.exists(plot_paths[0])
    assert published["facts"]["shape"]["items"] == [4, 2]
    assert published["facts"]["labels"]["items"] == ["mouse_body_center"]
    assert published["metrics"]["mean_step_distance_px"] > 0
    assert any("Coordinate shape:" in fact for fact in memory["stdout_facts"])


def test_python_repl_tool_reads_experiment_table_and_publishes_group_summary(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    table_path = data_dir / "arena_events.csv"
    table_path.write_text(
        "condition,center_entries,duration_s\nA,2,300\nA,4,300\nB,5,300\nB,7,300\n",
        encoding="utf-8",
    )
    analysis_data = {
        "experiment_root": str(tmp_path),
        "data_dir": str(data_dir),
        "analysis_context": {},
    }

    query = """
import pandas as pd

file_info = load_experiment_file_text('arena_events')
df = pd.read_csv(file_info['path'])
summary = (
    df.groupby('condition', as_index=False)
      .agg(mean_center_entries=('center_entries', 'mean'), n=('center_entries', 'size'))
)
publish_result('arena event table summary', table=summary, facts={'source_file': file_info['label']})
print('columns:', list(df.columns), 'rows:', len(df))
"""

    _, message = _run_repl_tool(tmp_path, query, analysis_data)
    memory = _parse_repl_memory(message.content)
    published = memory["published_results"][0]

    assert message.status == "success"
    assert published["facts"]["source_file"] == "arena_events.csv"
    assert published["table"]["shape"] == [2, 3]
    assert published["table"]["columns"] == ["condition", "mean_center_entries", "n"]
    assert published["table"]["head"][0]["mean_center_entries"] == 3.0
    assert published["table"]["head"][1]["mean_center_entries"] == 6.0


def test_python_repl_tool_failed_schema_probe_keeps_stdout_facts(tmp_path):
    video_name = "Mouse_1_condition_A.mp4"
    tracking_result = _write_tracking_result(tmp_path, video_name, [[0, 0], [1, 1]], fps=2.0)
    analysis_data = {
        "experiment_root": str(tmp_path),
        "analysis_context": {},
        "tracking_state": {"tracking_results": {video_name: tracking_result}},
    }

    query = """
entry = select_tracking_datasets(['Mouse_1_condition_A.mp4'])[0]
ds = load_tracking_dataset(entry['id'])
print('dataset keys:', list(ds.keys()))
print('coords_flat shape=', ds['coords_flat'].shape, 'dtype=', ds['coords_flat'].dtype)
raise KeyError('coordinates')
"""

    _, message = _run_repl_tool(tmp_path, query, analysis_data)

    assert message.status == "error"
    assert "stdout_facts_before_error" in message.content
    assert "dataset keys:" in message.content
    assert "coords_flat shape=" in message.content


def test_repl_run_drops_user_variables():
    repl = CustomPythonREPL()

    first = repl.run("selected_id = 'abc'")
    assert first == ""

    try:
        repl.run("print(selected_id)")
    except Exception as exc:
        assert "selected_id" in str(exc)
    else:
        raise AssertionError("REPL user variable unexpectedly persisted")


def test_repl_state_persistence_api_removed():
    import core.repl as repl_module

    assert not hasattr(repl_module, "save_repl_state")
    assert not hasattr(repl_module, "load_repl_state")
    assert not hasattr(repl_module.CustomPythonREPL, "snapshot_state")
    assert not hasattr(repl_module.CustomPythonREPL, "restore_state")
    assert not hasattr(repl_module.CustomPythonREPL, "save_state_to_file")
    assert not hasattr(repl_module.CustomPythonREPL, "load_state_from_file")


def test_repl_core_binding_names_are_single_source():
    import core.repl as repl_module

    repl = CustomPythonREPL()
    expected = (
        repl_module.BASE_REPL_NAMES | repl_module.SDK_REPL_HELPER_NAMES | repl_module.REPL_CONTROL_NAMES
    )

    assert repl._core_binding_names == expected
    assert "select_tracking_datasets" in repl._core_binding_names
    assert "load_tracking_dataset" in repl._core_binding_names
    assert "list_tracking_models" in repl._core_binding_names
    assert "resolve_tracking_label" in repl._core_binding_names
    assert "help_repl" in repl._core_binding_names
    assert "analysis_data" not in repl._core_binding_names
    assert "analysis_data" in repl_module.REPL_RUNTIME_BINDING_NAMES
    assert not hasattr(repl, "_persist_exclude_names")


def test_exit_ends_the_cell_and_not_the_run():
    repl = CustomPythonREPL()

    quiet = repl.run_structured("print('done')\nraise SystemExit\nprint('never')")
    failed = repl.run_structured("import sys\nprint('before')\nsys.exit('missing file')")

    assert quiet.error is None
    assert "done" in quiet.stdout and "never" not in quiet.stdout.splitlines()
    assert "stopped at exit()" in quiet.stdout
    assert "missing file" in failed.error and "before" in failed.stdout


@pytest.mark.parametrize(
    "code",
    [
        "n = 0\nwhile True:\n    n += 1",
        "n = 0\nwhile True:\n    try:\n        n += 1\n    except Exception:\n        pass",
        "import time\nwhile True:\n    time.sleep(0.01)",
    ],
)
def test_stop_interrupts_running_python(code):
    import sys
    import threading

    from core.cancellation import clear_current_cancel_event, set_current_cancel_event

    outcome = {}
    cancel = threading.Event()

    def work():
        set_current_cancel_event(cancel)
        try:
            outcome["result"] = CustomPythonREPL().run_structured(code)
        finally:
            clear_current_cancel_event()

    stdout = sys.stdout
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    time.sleep(0.3)
    assert thread.is_alive()
    cancel.set()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert "Execution cancelled by user" in outcome["result"].error
    assert sys.stdout is stdout


def test_cancellable_execution_adds_no_line_tracing():
    import sys
    import threading

    from core.cancellation import clear_current_cancel_event, set_current_cancel_event

    set_current_cancel_event(threading.Event())
    try:
        result = CustomPythonREPL().run_structured("import sys\nprint(sys.gettrace())")
    finally:
        clear_current_cancel_event()

    expected = str(sys.gettrace())
    assert result.stdout.strip() == expected


def test_code_in_a_markdown_fence_runs():
    result = CustomPythonREPL().run_structured("```python\nprint(6 * 7)\n```")

    assert result.error is None
    assert result.stdout.strip() == "42"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("list experiment files and read sample sheet", "description in words"),
        ("[python_repl_tool query omitted from model context; 900 characters]", "placeholder"),
    ],
)
def test_text_that_is_not_code_is_explained(tmp_path, query, expected):
    _, message = _run_repl_tool(tmp_path, query)

    assert message.status == "error"
    assert "not_python_code" in message.content
    assert expected in message.content


def test_a_real_syntax_error_keeps_its_line():
    result = CustomPythonREPL().run_structured("x = 1\nprint(x")

    assert "Syntax error" in result.error
    assert "not Python source code" not in result.error


@pytest.mark.parametrize("query", ["exec(open('a.py').read())", "import importlib.util"])
def test_blocked_calls_name_the_replacement(tmp_path, query):
    _, message = _run_repl_tool(tmp_path, query)

    assert message.status == "error"
    assert "blocked_call" in message.content
    assert "load_saved_code" in message.content


def test_load_saved_code_reuses_a_file_from_the_experiment(tmp_path):
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    (tmp_path / "speed.py").write_text(
        "LIMIT = 3\ndef double(value):\n    return np.asarray(value) * 2 + LIMIT\n", encoding="utf-8"
    )
    _, message = _run_repl_tool(
        tmp_path,
        "module = load_saved_code('speed.py')\nprint(module.LIMIT, module['double']([1, 2]).tolist())",
        analysis_data,
    )
    assert message.status != "error"
    assert "3 [5, 7]" in message.content

    outside = tmp_path.parent / "outside.py"
    outside.write_text("x = 1", encoding="utf-8")
    (tmp_path / "bad.py").write_text("import subprocess", encoding="utf-8")
    _, escaped = _run_repl_tool(tmp_path, "load_saved_code('../outside.py')", analysis_data)
    _, blocked = _run_repl_tool(tmp_path, "load_saved_code('bad.py')", analysis_data)
    assert "inside the experiment folder" in escaped.content
    assert "subprocess" in blocked.content and blocked.status == "error"


def test_publish_result_keeps_missing_values_as_null(tmp_path):
    from core.analysis_sdk import AnalysisSDK

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    sdk = AnalysisSDK(analysis_data)
    sdk.publish_result("Speed", result_id="speed", data={"mean": [1.5, float("nan")], "ratio": np.inf})

    saved = sdk.get_published_result("speed")
    assert saved["data"] == {"mean": [1.5, None], "ratio": None}
    assert saved["nonfinite_values_stored_as_null"] == 2


def test_saved_code_can_be_published_as_a_method(tmp_path):
    analysis_data = {
        "experiment_root": str(tmp_path),
        "analysis_context": {},
        "method_library_dir": str(tmp_path / "library"),
    }
    (tmp_path / "stats.py").write_text(
        "import numpy as np\n\ndef _center(values):\n    return values - np.nanmean(values)\n\n"
        "def spread(values):\n    return float(np.nanmax(np.abs(_center(values))))\n",
        encoding="utf-8",
    )
    details = "title='Spread', computes='Largest distance from the mean.', inputs='A numeric array.'"
    _, from_function = _run_repl_tool(
        tmp_path,
        "saved = load_saved_code('stats.py')\n"
        f"print(publish_method('spread-a', function=saved.spread, {details})['outcome'])",
        analysis_data,
    )
    _, from_source = _run_repl_tool(
        tmp_path,
        "source = open('stats.py').read()\n"
        f"print(publish_method('spread-b', source=source, allow_similar=True, {details})['outcome'])\n"
        "print(load_method('spread-b')(np.array([1.0, 2.0, 6.0])))",
        analysis_data,
    )
    _, unclear = _run_repl_tool(
        tmp_path,
        "source = 'def one():\\n    return 1\\n\\ndef two():\\n    return 2\\n'\n"
        f"publish_method('two-functions', source=source, {details})",
        analysis_data,
    )

    assert from_function.status != "error" and "created" in from_function.content
    assert from_source.status != "error" and "3.0" in from_source.content
    assert "entry_point='two'" in unclear.content


@pytest.mark.parametrize("publisher", ["publish_result", "analysis_sdk.publish_result"])
def test_named_plots_and_artifact_ids_are_valid_declared_outputs(tmp_path, publisher):
    from langchain_core.messages import HumanMessage

    from graph import _analysis_finalization_issues

    analysis_data = {
        "experiment_root": str(tmp_path),
        "plots_dir": str(tmp_path / "plots"),
        "analysis_context": {},
    }
    _, message = _run_repl_tool(
        tmp_path,
        "pd.DataFrame({'a': [1, 2]}).to_csv('speed.csv', index=False)\n"
        "plt.plot([1, 2])\nplt.savefig('speed.png')\n"
        "record = analysis_sdk.register_derived_artifact("
        "'speed_table', paths={'table': 'speed.csv', 'plot': 'speed.png'})\n"
        "method = save_analysis_method('speed_method', 'def analyze(x):\\n    return x\\n')\n"
        f"{publisher}('Speed', result_id='speed', data={{'artifacts': {{'table_id': 'speed_table'}}}}, "
        "artifacts={'bundle': 'speed_table', 'figure': 'speed.png', 'record': record, 'method': method})",
        analysis_data,
    )

    assert message.status != "error"
    assert not (tmp_path / "speed.png").exists()
    messages = [HumanMessage(content="analyze"), message]
    assert _analysis_finalization_issues(analysis_data, messages) == []

    _, missing = _run_repl_tool(
        tmp_path, "publish_result('Gone', artifacts={'figure': 'gone.png'})", analysis_data
    )
    issues = _analysis_finalization_issues(analysis_data, [HumanMessage(content="analyze"), missing])
    assert any("gone.png" in issue for issue in issues)


# Execution
# REPL isolation, capture lifetime, registry exports and diagnostics.


# Engine hygiene
def test_environment_is_built_once_not_per_call():
    repl = CustomPythonREPL()
    calls = []
    repl._install_static_environment = lambda: calls.append(1)  # type: ignore[method-assign]

    repl.run("x = 1")
    repl.run("y = 2")

    assert calls == [], "static environment must not be rebuilt on every run"


def test_plot_interception_is_scoped_and_restored(tmp_path):
    repl = CustomPythonREPL()
    repl.globals["analysis_data"] = {"experiment_root": str(tmp_path)}

    show_before = plt.show
    savefig_before = plt.savefig

    result = repl.run_structured("plt.figure(); plt.plot([0, 1], [1, 0]); plt.show()")

    assert result.error is None
    assert len(result.plot_paths) == 1
    assert plt.show is show_before, "plt.show must be restored after the run"
    assert plt.savefig is savefig_before, "plt.savefig must be restored after the run"


def test_plot_interception_restored_even_on_error(tmp_path):
    repl = CustomPythonREPL()
    repl.globals["analysis_data"] = {"experiment_root": str(tmp_path)}
    show_before = plt.show

    result = repl.run_structured("plt.figure()\nraise ValueError('boom')")

    assert result.error is not None
    assert plt.show is show_before


def test_open_figures_do_not_leak_into_the_next_run(tmp_path):
    repl = CustomPythonREPL()
    repl.globals["analysis_data"] = {"experiment_root": str(tmp_path)}

    # First run opens a figure but never shows it (e.g. it raised midway).
    repl.run_structured("plt.figure(); plt.plot([0, 1], [0, 1])")
    # Second run shows exactly one figure of its own.
    result = repl.run_structured("plt.figure(); plt.plot([1, 0], [0, 1]); plt.show()")

    assert result.error is None
    assert len(result.plot_paths) == 1, "a leaked figure must not be saved by the next run"


def test_user_variables_and_imports_do_not_leak_between_calls():
    repl = CustomPythonREPL()

    repl.run("import math as _math_alias\nleaked = _math_alias.pi")
    result = repl.run_structured("print(leaked)")

    assert result.error is not None
    assert "leaked" in result.error


def test_validation_blocks_dangerous_imports_and_calls():
    repl = CustomPythonREPL()
    for code in ("import subprocess", "eval('1+1')", "__import__('os')"):
        result = repl.run_structured(code)
        assert result.error is not None, code
        assert "not allowed" in result.error


# Module separation
def test_repl_plumbing_lives_in_dedicated_modules():
    from core.repl_dependencies import _detect_optional_dependency_preflight, install_python_package
    from core.repl_diagnostics import INTERNAL_REPL_MODULE_NAMES, _classify_repl_error
    from core.repl_results import _compact_repl_success, _extract_artifact_paths, _write_repl_log

    assert callable(_classify_repl_error)
    assert callable(_compact_repl_success)
    assert callable(_write_repl_log)
    assert callable(_extract_artifact_paths)
    assert callable(install_python_package)
    assert callable(_detect_optional_dependency_preflight)
    assert "analysis_sdk" in INTERNAL_REPL_MODULE_NAMES


def test_registry_reexports_moved_symbols_for_stable_imports():
    import tools.registry as registry

    for name in (
        "_classify_repl_error",
        "_compact_repl_error",
        "_compact_repl_success",
        "_extract_stdout_facts",
        "_write_repl_log",
        "_extract_artifact_paths",
        "install_python_package",
        "python_repl_tool",
        "load_agent_skill",
    ):
        assert hasattr(registry, name), name


# Diagnostics rules table
def test_classifier_unknown_error_falls_back_to_runtime_error():
    from core.repl_diagnostics import _classify_repl_error

    summary = _classify_repl_error("ZzzError: nothing recognizable here", {})
    assert summary.startswith("REPL_ERROR_SUMMARY")
    assert '"type": "runtime_error"' in summary


@pytest.mark.parametrize(
    "error_text, expected_type",
    [
        ("No module named 'analysis_sdk'", "unavailable_repl_module"),
        ("ValueError: 'x' must be finite", "nonfinite_query_points"),
        ("IndexError: too many indices for array", "array_shape_mismatch"),
        ("NameError: name 'recall_result' is not defined", "unavailable_repl_helper"),
        ("operands could not be broadcast together", "array_shape_broadcast_mismatch"),
        ("KeyError: 0", "dict_indexed_like_list"),
    ],
)
def test_classifier_maps_known_failures(error_text, expected_type):
    from core.repl_diagnostics import _classify_repl_error

    assert f'"type": "{expected_type}"' in _classify_repl_error(error_text, {})


def test_classifier_nonfinite_outranks_keyerror():
    """Precedence: a non-finite spatial query is reported even with a KeyError present."""
    from core.repl_diagnostics import _classify_repl_error

    text = "KeyError: 'nose'\nValueError: 'x' must be finite"
    assert '"type": "nonfinite_query_points"' in _classify_repl_error(text, {})


def test_missing_path_summary_includes_artifact_kinds():
    from core.repl_diagnostics import _classify_repl_error

    analysis_data = {"analysis_context": {"artifacts": [{"kind": "tracking_coordinates"}]}}
    summary = _classify_repl_error(
        "TypeError: expected str, bytes or os.PathLike object, not NoneType",
        analysis_data,
    )
    assert '"type": "missing_path"' in summary
    assert "tracking_coordinates" in summary


# Dependency detection
def test_preflight_flags_missing_optional_package(monkeypatch):
    import core.repl_dependencies as dependencies

    monkeypatch.setattr(dependencies.importlib.util, "find_spec", lambda name: None)
    package, reason = dependencies._detect_optional_dependency_preflight("print(df.to_markdown())")

    assert package == "tabulate"
    assert reason


def test_extract_missing_dependency_name_skips_internal_modules():
    from core.repl_dependencies import _extract_missing_dependency_name

    assert _extract_missing_dependency_name("No module named 'umap'") == "umap"
    assert _extract_missing_dependency_name("No module named 'analysis_sdk'") is None


def test_install_python_package_rejects_unsafe_names():
    from core.repl_dependencies import install_python_package

    ok, message = install_python_package("bad name; rm -rf /")
    assert ok is False
    assert "Refusing" in message


# Validation and result receipts


def test_compact_context_keeps_handles_and_schema_with_long_paths(tmp_path):
    from core.message_utils import _repl_result_memory_context
    from core.repl_results import _write_repl_log

    data = {"experiment_root": str(tmp_path)}
    log = _write_repl_log(data, query="print('details')", status="success", stdout="recoverable details")
    raw = _compact_repl_success(
        "coords_3d shape=(100, 3, 2)\n" + "irrelevant noise\n" * 500,
        ["/tmp/" + "long_directory/" * 80 + "plot.png"],
        log,
        published_results=[{"id": "result_a", "data": {"large": "x" * 2000}}],
        derived_artifact_ids=["bundle_a"],
    )
    text = _repl_result_memory_context(raw, max_chars=900)
    receipt = json.loads(text.split("\n", 1)[1])
    assert len(text) <= 900
    assert receipt["context_complete"] is False
    assert receipt["derived_artifact_ids"] == ["bundle_a"]
    assert receipt["published_result_ids"] == ["result_a"]
    assert "coords_3d shape=(100, 3, 2)" in receipt["stdout_facts"]
    recovered = AnalysisSDK(data).resolve_artifact(receipt["log_name"], kind="python_repl_log")
    from pathlib import Path

    assert "recoverable details" in Path(recovered["path"]).read_text()


def test_compact_context_does_not_claim_partial_values_are_complete():
    from core.message_utils import _repl_result_memory_context

    raw = _compact_repl_success(
        "", [], None, published_results=[{"id": "small", "metrics": {"value": 1.23456789}}]
    )
    receipt = json.loads(_repl_result_memory_context(raw).split("\n", 1)[1])
    assert receipt["context_complete"] is True
    assert receipt["published_results"][0]["metrics"]["value"] == 1.23456789
    raw = _compact_repl_success("", [], None, derived_artifact_ids=["x" * 3000])
    text = _repl_result_memory_context(raw, max_chars=900)
    assert len(text) <= 900
    assert json.loads(text.split("\n", 1)[1])["context_complete"] is False
    # The execution wrapper already summarized this output before compaction.
    raw = _compact_repl_success("unstructured output\n" * 200, [], None)
    receipt = json.loads(_repl_result_memory_context(raw).split("\n", 1)[1])
    assert receipt["context_complete"] is False


def test_error_receipt_locates_generated_expression_for_repair():
    from core.repl import CustomPythonREPL

    query = "def calculate():\n    denominator = 0\n    return 42 / denominator\ncalculate()"
    run = CustomPythonREPL().run_structured(query)
    receipt = _compact_repl_error(run.error, {}, "/tmp/failure.log", query=query)
    assert "Generated code: line 3 in calculate" in receipt
    assert "Expression: return 42 / denominator" in receipt
    assert "ZeroDivisionError" in receipt
    # The reported expression supplies enough detail for a focused correction.
    repaired = query.replace("denominator = 0", "denominator = 2")
    assert CustomPythonREPL().run_structured(repaired).error is None


def test_syntax_error_receipt_locates_original_query():
    from core.repl import CustomPythonREPL

    query = "x = 1\nif True print(x)"
    run = CustomPythonREPL().run_structured(query)
    receipt = _compact_repl_error(run.error, {}, None, query=query)
    assert "Generated code: line 2" in receipt
    assert "Expression: if True print(x)" in receipt


def _classified(text, analysis_data=None):
    return json.loads(_classify_repl_error(text, analysis_data or {}).split("\n", 1)[1])


class TestDiagnosticsHints:
    @pytest.mark.parametrize(
        "attribute",
        [
            "astype",
            "shape",
            "dtype",
            "ndim",
            "size",
            "reshape",
            "flatten",
            "ravel",
            "squeeze",
            "transpose",
            "T",
        ],
    )
    def test_dictionary_array_misuse_without_loader_in_trace(self, attribute):
        # Ordinary Python tracebacks may contain only the failing helper line.
        try:
            getattr({"mask": np.zeros((3, 5))}, attribute)
        except AttributeError as exc:
            summary = _classified(f"AttributeError: {exc}")
        assert summary["type"] == "dictionary_used_as_array"
        hint = summary["suggested_next_step"]
        for field in ["mask", "frame", "coords_3d", "coords_flat"]:
            assert f"result['{field}']" in hint
        assert "inspect keys rather than assuming a field" in hint

    @pytest.mark.parametrize(
        "error",
        [
            "AttributeError: 'list' object has no attribute 'astype'",
            "AttributeError: 'dict' object has no attribute 'predict'",
            "AttributeError: 'NoneType' object has no attribute 'shape'",
            "AttributeError: module 'numpy' has no attribute 'astype'",
        ],
    )
    def test_other_attribute_errors_do_not_claim_dictionary_array_misuse(self, error):
        assert _classified(error)["type"] != "dictionary_used_as_array"

    def test_synthetic_mask_loader_recovery_preserves_metadata(self, monkeypatch):
        from core.analysis_sdk import mask_to_bbox, mask_to_polygon

        masks = np.zeros((2, 1, 9, 13), dtype=np.uint8)
        masks[1, 0, 2:6, 4:10] = 1
        sdk = AnalysisSDK({})
        monkeypatch.setattr(sdk, "load_segmentation_masks", lambda _: masks)
        result = sdk.load_segmentation_mask_frame(1)
        with pytest.raises(AttributeError) as failure:
            result.astype(np.uint8)
        assert _classified(f"AttributeError: {failure.value}")["type"] == "dictionary_used_as_array"
        # Apply the suggested field selection to the real loader return.
        selected = result["mask"].astype(np.uint8)
        np.testing.assert_array_equal(selected, masks[1, 0])
        assert mask_to_bbox(selected) == [4, 2, 9, 5]
        assert len(mask_to_polygon(selected)) == 4
        assert result["frame_index"] == 1
        assert result["area_px"] == 24

    def test_module_attribute_error_reports_api_mismatch_with_version(self):
        summary = _classified("AttributeError: module 'numpy' has no attribute 'trapezoid'")
        assert summary["type"] == "library_api_mismatch"
        assert summary["module"] == "numpy"
        assert summary["installed_version"] == np.__version__
        assert "list_data" not in summary["suggested_next_step"]

    def test_sentence_shaped_keyerror_passes_loader_guidance_through(self):
        message = "No tracking coordinate datasets are available. Run tracking first or inspect list_data()."
        summary = _classified(f"KeyError: '{message}'")
        assert summary["type"] == "no_matching_data"
        assert summary["suggested_next_step"].startswith("No tracking coordinate datasets")

    def test_plain_keyerror_still_classified_as_missing_key(self):
        summary = _classified("KeyError: 'genotype'")
        assert summary["type"] == "missing_key"
        assert summary["missing_key"] == "genotype"

    def test_json_decode_error_gets_truncation_hint(self):
        summary = _classified(
            "json.decoder.JSONDecodeError: Unterminated string starting at: line 31 column 65 (char 4015)"
        )
        assert summary["type"] == "invalid_json_content"
        assert "json.loads" in summary["suggested_next_step"]

    def test_derived_csv_named_after_video_is_not_video_resolution_error(self):
        summary = _classified(
            "FileNotFoundError: [Errno 2] No such file or directory: 'results/video.mp4.csv'"
        )
        assert summary["type"] != "video_path_not_resolved"

    def test_none_image_shape_hint(self):
        summary = _classified("AttributeError: 'NoneType' object has no attribute 'shape'")
        assert summary["type"] == "empty_image_or_failed_read"

    def test_runtime_fallback_no_longer_suggests_data_discovery_first(self):
        summary = _classified("ZeroDivisionError: division by zero")
        assert summary["type"] == "runtime_error"
        assert not summary["suggested_next_step"].startswith("Call list_data()")


class TestPublishResult:
    def test_single_path_string_artifact_is_not_exploded(self):
        sdk = AnalysisSDK({})
        record = sdk.publish_result("t", artifacts="/exp/results/plot.png")
        items = record["artifacts"]["items"] if isinstance(record["artifacts"], dict) else record["artifacts"]
        assert items == ["/exp/results/plot.png"]

    def test_pathlike_artifact_accepted(self, tmp_path):
        sdk = AnalysisSDK({})
        record = sdk.publish_result("t", artifacts=tmp_path / "plot.png")
        items = record["artifacts"]["items"] if isinstance(record["artifacts"], dict) else record["artifacts"]
        assert items == [str(tmp_path / "plot.png")]

    def test_republished_result_id_title_lookup_returns_newest(self):
        sdk = AnalysisSDK({})
        sdk.publish_result("Bout metrics", data={"n": 1}, result_id="bouts_v1")
        sdk.publish_result("Bout metrics", data={"n": 2}, result_id="bouts_v1")
        by_title = sdk.get_published_result("Bout metrics")
        assert by_title["revision"] == 2

    def test_compaction_dedupes_republished_ids_keeping_newest(self):
        analysis_data = {}
        sdk = AnalysisSDK(analysis_data)
        for n in range(3):
            sdk.publish_result("Bout metrics", data={"n": n}, result_id="bouts_v1")
        sdk.publish_result("Other", data={"x": 1}, result_id="other")
        compact_analysis_data_inplace(analysis_data)
        records = state_store.read_memory(analysis_data)["python_repl_results"]
        ids = [record["id"] for record in records]
        assert ids == ["bouts_v1", "other"]
        assert records[0]["revision"] == 3


class TestArtifactValidation:
    def test_missing_optional_validator_dependency_does_not_invalidate(self, tmp_path, monkeypatch):
        pdf = tmp_path / "report.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake content")
        import builtins

        real_import = builtins.__import__

        def blocked(name, *args, **kwargs):
            if name == "PyPDF2":
                raise ImportError("No module named 'PyPDF2'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", blocked)
        assert _validate_artifact_path(str(pdf)) is None


class TestTrackingRefMatching:
    def _data(self):
        analysis_data = {}
        context = state_store.memory(analysis_data)
        context["accepted_tracking_datasets"] = {
            "trial1_filtered": {"id": "trial1_filtered", "video": "trial1.mp4"},
            "trial10_filtered": {"id": "trial10_filtered", "video": "trial10.mp4"},
        }
        return analysis_data

    def test_exact_video_stem_wins_over_substring(self):
        record = get_accepted_tracking_dataset(self._data(), "trial1")
        assert record["video"] == "trial1.mp4"

    def test_ambiguous_substring_raises_instead_of_guessing(self):
        with pytest.raises(ValueError, match="matches multiple"):
            get_accepted_tracking_dataset(self._data(), "trial")


class TestStdoutTail:
    def test_tail_keeps_final_lines(self):
        stdout = "\n".join([f"debug {i}" for i in range(100)] + ["RESULT: p=0.03", "done"])
        assert _stdout_tail(stdout)[-2:] == ["RESULT: p=0.03", "done"]

    def test_error_compaction_includes_tail(self):
        stdout = "\n".join([f"noise {i}" for i in range(50)] + ["final result 42"])
        text = _compact_repl_error("ValueError: boom", {}, None, stdout=stdout)
        assert "final result 42" in text

    def test_success_payload_includes_tail_only_when_long(self):
        long_stdout = "x" * 3000 + "\nRESULT tail line"
        payload = json.loads(_compact_repl_success(long_stdout, [], None).split("\n", 1)[1])
        assert payload["stdout_tail"][-1] == "RESULT tail line"
        short = json.loads(_compact_repl_success("short", [], None).split("\n", 1)[1])
        assert short["stdout_tail"] == []


def _run_repl(tmp_path, query, analysis_data=None):
    from langchain_core.messages import AIMessage

    from graph import _call_tools

    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "python_repl_tool", "args": {"query": query}, "id": "call-repl"}],
            )
        ],
        "analysis_data": analysis_data or {"experiment_root": str(tmp_path), "analysis_context": {}},
    }
    result = _call_tools(state, {"configurable": {}})
    return result, result["messages"][0]


class TestPathHandling:
    def test_raw_video_readers_resolve_registered_basename(self, tmp_path):
        video_path = tmp_path / "videos" / "mouse.avi"
        video_path.parent.mkdir()
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (32, 24))
        assert writer.isOpened()
        for value in (0, 60, 120):
            writer.write(np.full((24, 32, 3), value, dtype=np.uint8))
        writer.release()

        analysis_data = {
            "experiment_root": str(tmp_path),
            "analysis_context": {},
            "video_metadata": {"videos": {video_path.name: {"path": str(video_path)}}},
            "video_inventory": {"videos": {video_path.name: {"path": str(video_path)}}},
        }
        _, message = _run_repl(
            tmp_path,
            "import cv2, imageio\n"
            "cap = cv2.VideoCapture('mouse.avi')\n"
            "frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))\n"
            "fps = float(cap.get(cv2.CAP_PROP_FPS))\n"
            "cap.release()\n"
            "reader = imageio.get_reader('mouse.avi')\n"
            "imageio_fps = float(reader.get_meta_data()['fps'])\n"
            "reader.close()\n"
            "print(f'frames={frames} fps={fps:.1f} duration={frames/fps:.1f} imageio_fps={imageio_fps:.1f}')\n",
            analysis_data=analysis_data,
        )

        assert message.status != "error"
        assert "frames=3 fps=5.0 duration=0.6 imageio_fps=5.0" in message.content

    def test_relative_subpath_write_auto_creates_dirs(self, tmp_path):
        _run_repl(
            tmp_path,
            "plt.figure(); plt.plot([1, 2])\nplt.savefig('derived_artifacts/report/fig.png')\n",
        )
        assert (tmp_path / "derived_artifacts" / "report" / "fig.png").exists()

    def test_absolute_long_term_memory_path_is_preserved(self, tmp_path):
        target = tmp_path / "long_term_memory" / "derived" / "qa.png"
        _run_repl(
            tmp_path,
            "import os\n"
            f"os.makedirs({str(target.parent)!r}, exist_ok=True)\n"
            "plt.figure(); plt.plot([1, 2])\n"
            f"plt.savefig({str(target)!r})\n",
        )
        assert target.exists()
        assert not (tmp_path / "plots" / "qa.png").exists()

    def test_generated_video_goes_to_experiment_videos_not_input_folder(self, tmp_path):
        input_folder = tmp_path / "user_recordings"
        input_folder.mkdir()
        analysis_data = {
            "experiment_root": str(tmp_path),
            "analysis_context": {},
            "video_metadata": {"videos_folder": str(input_folder)},
        }
        _run_repl(
            tmp_path,
            "import cv2\n"
            "import numpy as np\n"
            "w = cv2.VideoWriter('out.avi', cv2.VideoWriter_fourcc(*'MJPG'), 5.0, (32, 32))\n"
            "for _ in range(3):\n"
            "    w.write(np.zeros((32, 32, 3), dtype=np.uint8))\n"
            "w.release()\n",
            analysis_data=analysis_data,
        )
        assert (tmp_path / "videos" / "out.avi").exists()
        assert not (input_folder / "out.avi").exists()


class TestAstValidator:
    def _validate(self, code):
        from core.repl import python_repl

        return python_repl._validate_code(code)

    def test_benign_modules_are_allowed(self):
        self._validate("import platform\nprint(platform.system())")
        self._validate("from importlib.metadata import version\nprint(version('numpy'))")
        self._validate("from urllib.parse import urlencode\nprint(urlencode({'a': 1}))")
        self._validate("import pickle\n")

    def test_shell_and_network_escapes_stay_blocked(self):
        with pytest.raises(ValueError):
            self._validate("import urllib.request\n")
        with pytest.raises(ValueError):
            self._validate("import os\nos.system('ls')")
        with pytest.raises(ValueError):
            self._validate("import subprocess\n")


class TestDependencyPreflight:
    def test_mention_in_comment_or_string_does_not_abort(self, monkeypatch):
        from core import repl_dependencies

        monkeypatch.setattr(repl_dependencies.importlib.util, "find_spec", lambda name: None)
        package, _ = repl_dependencies._detect_optional_dependency_preflight(
            "# uses df.to_markdown() later\nx = 'call to_markdown(df)'\nprint(x)\n"
        )
        assert package is None

    def test_real_call_still_detected(self, monkeypatch):
        from core import repl_dependencies

        monkeypatch.setattr(repl_dependencies.importlib.util, "find_spec", lambda name: None)
        package, _ = repl_dependencies._detect_optional_dependency_preflight(
            "import pandas as pd\ndf = pd.DataFrame()\nprint(df.to_markdown())\n"
        )
        assert package == "tabulate"


class TestDerivedArtifactMatching:
    def _records(self):
        return [
            {
                "id": "bouts_v2",
                "title": "Bout table",
                "artifact_type": "csv_table",
                "qa_status": "PASS",
                "updated_at": "2026-08-14T10:00:00",
            },
            {
                "id": "zone_time",
                "title": "Zone occupancy",
                "artifact_type": "csv_table",
                "qa_status": "PASS",
                "updated_at": "2026-08-14T12:00:00",
            },
        ]

    def test_qa_status_and_type_no_longer_match_as_refs(self, monkeypatch):
        from core import derived_artifact_registry as reg

        monkeypatch.setattr(reg, "list_derived_artifacts", lambda _data: self._records())
        assert reg.get_derived_artifact({}, "PASS") is None
        assert reg.get_derived_artifact({}, "csv_table") is None
        assert reg.get_derived_artifact({}, "bouts_v2")["id"] == "bouts_v2"

    def test_no_ref_returns_newest_not_alphabetical(self, monkeypatch):
        from core import derived_artifact_registry as reg

        monkeypatch.setattr(reg, "list_derived_artifacts", lambda _data: self._records())
        assert reg.get_derived_artifact({})["id"] == "zone_time"

    def test_find_compatible_matches_superset_depends_on(self, tmp_path, monkeypatch):
        from core import derived_artifact_registry as reg

        artifact = tmp_path / "table.csv"
        artifact.write_text("a,b\n1,2\n")
        record = {
            "id": "bundle",
            "artifact_type": "repl_output_bundle",
            "status": "generated",
            "depends_on": {"tracking": "t1", "published_result": "auto_injected"},
            "parameters": {},
            "paths": {"table": str(artifact)},
            "updated_at": "2026-08-14T10:00:00",
        }
        monkeypatch.setattr(reg, "list_derived_artifacts", lambda _data: [record])
        found = reg.find_compatible_derived_artifact(
            {},
            artifact_type="repl_output_bundle",
            depends_on={"tracking": "t1"},
        )
        assert found is not None and found["id"] == "bundle"
        assert (
            reg.find_compatible_derived_artifact(
                {},
                artifact_type="repl_output_bundle",
                depends_on={"tracking": "OTHER"},
            )
            is None
        )


class TestReplReset:
    def test_reset_preserves_sdk_helpers(self, tmp_path):
        from core.repl import python_repl
        from tools.registry import _bind_repl_analysis_context

        _bind_repl_analysis_context({"experiment_root": str(tmp_path), "analysis_context": {}})
        assert "publish_result" in python_repl.globals
        python_repl.reset()
        assert "publish_result" in python_repl.globals
        assert "load_tracking_dataset" in python_repl.globals


def test_tracking_dictionary_unpack_error_points_to_named_fields():
    import json

    from core.repl_diagnostics import _classify_repl_error

    result = json.loads(
        _classify_repl_error(
            "a, b, c, d, e, f = load_tracking_dataset(record)\n"
            "ValueError: too many values to unpack (expected 6)",
            {},
        ).split("\n", 1)[1]
    )
    assert result["type"] == "tracking_dataset_dict_unpack_error"
    assert "ds['coords_3d']" in result["suggested_next_step"]
    assert "Do not add or remove tuple variables" in result["suggested_next_step"]
