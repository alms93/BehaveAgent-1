"""Experiment files, design, references and definitions."""

import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import pytest
from langchain_core.messages import ToolMessage

import interactive_tools
from core import analysis_sdk
from core.experiment_data import (
    clean_video_ref,
    experiment_mention_inventory,
    extract_experiment_mentions,
    import_and_register,
    import_path,
    match_video_reference,
    prompt_with_experiment_mentions,
    register_data_file,
    register_video,
    resolve_experiment_mentions,
    resolve_video_reference,
)
from core.experiments import ExperimentManager
from tools.interactive import visual_inspect

# Experiment files


def _manager(tmp_path):
    manager = ExperimentManager(tmp_path / "experiments")
    manager.create_experiment("demo", "Demo")
    return manager


def test_import_registers_video_and_never_overwrites(tmp_path):
    manager = _manager(tmp_path)
    source = tmp_path / "mouse.mp4"
    source.write_bytes(b"first")
    analysis = {"analysis_context": {}}

    first, _ = import_and_register(
        analysis,
        source,
        experiment_manager=manager,
        experiment_id="demo",
    )
    second = import_path(
        source,
        experiment_manager=manager,
        experiment_id="demo",
    )

    assert Path(first).parent == manager.get_videos_path("demo")
    assert Path(second).name == "mouse_1.mp4"
    assert analysis["video_path"] == first
    assert analysis["video_metadata"]["videos"]["mouse.mp4"]["path"] == first


def test_register_data_file_uses_analysis_context_ledger(tmp_path):
    path = tmp_path / "observations.csv"
    path.write_text("frame,value\n1,2\n")
    analysis = {"analysis_context": {}}

    entry = register_data_file(analysis, path)

    assert entry["kind"] == "table_data"
    assert analysis["active_data_path"] == str(path.resolve())
    assert analysis["analysis_context"]["data_files"][0]["path"] == str(path.resolve())


def test_experiment_mentions_share_inventory_resolution_and_prompt_context(
    tmp_path,
):
    manager = _manager(tmp_path)
    root = manager.get_experiment_path("demo")
    video = root / "videos" / "mouse trial.mp4"
    data = root / "data" / "scores.csv"
    video.parent.mkdir(parents=True, exist_ok=True)
    data.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"video")
    data.write_text("score\n1\n")
    analysis = {"analysis_context": {}}

    inventory = experiment_mention_inventory(
        analysis,
        experiment_root=root,
    )
    message = 'compare @"videos/mouse trial.mp4" with @data/scores.csv'
    resolved = resolve_experiment_mentions(
        message,
        analysis,
        experiment_root=root,
    )
    augmented = prompt_with_experiment_mentions(message, resolved)

    assert inventory["videos/mouse trial.mp4"] == "video"
    assert inventory["data/scores.csv"] == "table data"
    assert extract_experiment_mentions(message) == [
        "videos/mouse trial.mp4",
        "data/scores.csv",
    ]
    assert resolved == [str(video.resolve()), str(data.resolve())]
    assert str(video.resolve()) in augmented
    assert str(data.resolve()) in augmented
    assert augmented.endswith(message)


def test_simultaneous_imports_allocate_unique_complete_files(tmp_path):
    manager = _manager(tmp_path)
    source = tmp_path / "mouse.mp4"
    content = b"complete video bytes" * 1024
    source.write_bytes(content)

    def copy_once(_index):
        return import_path(
            source,
            experiment_manager=manager,
            experiment_id="demo",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        imported = list(pool.map(copy_once, range(8)))

    paths = [Path(item) for item in imported]
    assert len(set(paths)) == 8
    assert {path.name for path in paths} == {
        "mouse.mp4",
        *(f"mouse_{index}.mp4" for index in range(1, 8)),
    }
    assert all(path.read_bytes() == content for path in paths)
    assert not list(manager.get_videos_path("demo").glob(".import-*.tmp"))


def test_replacing_same_basename_from_new_source_resets_tracking_state(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first = first_dir / "mouse.mp4"
    second = second_dir / "mouse.mp4"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    analysis = {"analysis_context": {}}

    register_video(analysis, first)
    video = analysis["video_metadata"]["videos"]["mouse.mp4"]
    video.update(
        {
            "processed": True,
            "tracking_status": "completed",
            "tracking_results": {"stale": True},
        }
    )
    analysis["tracking_state"] = {
        "processed_videos": ["mouse.mp4", "other.mp4"],
        "tracking_status": {
            "mouse.mp4": "completed",
            "other.mp4": "completed",
        },
        "tracking_results": {
            "mouse.mp4": {"video_path": str(first)},
            "other.mp4": {"video_path": "other.mp4"},
        },
    }

    entry = register_video(analysis, second)

    assert entry == {
        "filename": "mouse.mp4",
        "path": str(second.resolve()),
        "processed": False,
        "tracking_status": "pending",
    }
    assert analysis["tracking_state"]["processed_videos"] == ["other.mp4"]
    assert analysis["tracking_state"]["tracking_status"]["mouse.mp4"] == "pending"
    assert "mouse.mp4" not in analysis["tracking_state"]["tracking_results"]
    assert analysis["tracking_state"]["tracking_results"]["other.mp4"] == {"video_path": "other.mp4"}


def test_absolute_video_cannot_bypass_registered_source_inventory(tmp_path):
    source = tmp_path / "videos" / "mouse.mp4"
    overlay = tmp_path / "derived_artifacts" / "mouse.mp4"
    source.parent.mkdir()
    overlay.parent.mkdir()
    source.write_bytes(b"source")
    overlay.write_bytes(b"rendered overlay")
    analysis = {"analysis_context": {}}
    register_video(analysis, source)

    assert resolve_video_reference(analysis, str(source)) == str(source.resolve())
    try:
        resolve_video_reference(analysis, str(overlay))
    except FileNotFoundError as exc:
        assert "not a registered source video" in str(exc)
    else:
        raise AssertionError("an unregistered absolute overlay must not become source data")


# Experiment design


def test_experiment_design_is_flexible_merged_and_durable(tmp_path):
    from core.analysis_sdk import AnalysisSDK, make_repl_globals

    analysis_data = {
        "experiment_id": "mixed-assay",
        "experiment_root": str(tmp_path),
        "analysis_context": {},
    }
    sdk = AnalysisSDK(analysis_data)
    sdk.update_experiment_design(
        {
            "assays": ["OFT", "NOT"],
            "biological_replicate_unit": "one animal per video",
            "genotype_mapping": {"A": "heterozygous", "B": "knockout"},
            "setup": {"camera": "top"},
        },
        source="sample_sheet",
    )
    updated = sdk.update_experiment_design(
        {"genotype_mapping": {"C": "wild type"}, "unknowns": ["sex"]},
        source="user",
    )

    assert updated["genotype_mapping"] == {
        "A": "heterozygous",
        "B": "knockout",
        "C": "wild type",
    }
    assert updated["setup"] == {"camera": "top"}
    payload = json.loads((tmp_path / "long_term_memory" / "experiment_design" / "design.json").read_text())
    assert payload["design"] == updated
    assert payload["provenance"]["sources"] == ["sample_sheet", "user"]
    globals_map = make_repl_globals(analysis_data)
    assert globals_map["get_experiment_design"]()["assays"] == ["OFT", "NOT"]
    assert callable(globals_map["update_experiment_design"])


def test_normal_and_discovery_context_surface_complete_experiment_design(tmp_path):
    from core.agent_context import build_agent_context_prompt, build_discovery_context_prompt
    from core.experiment_design import update_experiment_design

    analysis_data = {
        "experiment_id": "grin2a",
        "experiment_root": str(tmp_path),
        "analysis_context": {},
    }
    update_experiment_design(
        analysis_data,
        {
            "assays": ["OFT", "NOT"],
            "biological_replicate_unit": "one distinct animal per video file",
            "cohort_relationship": "independent_unpaired_cohorts",
            "genotype_mapping": {
                "A": "Grin2a heterozygous",
                "B": "Grin2a homozygous knockout",
                "C": "wild type",
            },
            "recording_side_role": "technical metadata, not a biological factor",
        },
    )

    normal = build_agent_context_prompt(analysis_data, messages=[])
    discovery = build_discovery_context_prompt(analysis_data, messages=[])
    for prompt in (normal, discovery):
        assert "Experimental Design" in prompt
        assert "Grin2a homozygous knockout" in prompt
        assert "one distinct animal per video file" in prompt
        assert "independent_unpaired_cohorts" in prompt
        assert "do not replace its mappings with filename guesses" in prompt


def test_missing_experiment_design_is_explicit_not_silently_ignored():
    from core.agent_context import build_discovery_context_prompt

    prompt = build_discovery_context_prompt(
        {"experiment_id": "missing-design"},
        messages=[],
    )

    assert "No canonical experimental design is recorded" in prompt
    assert "unknowns" in prompt


def test_persisted_experiment_design_is_available_before_state_hydration(tmp_path):
    from core.agent_context import build_discovery_context_prompt
    from core.experiment_design import get_experiment_design

    design_dir = tmp_path / "long_term_memory" / "experiment_design"
    design_dir.mkdir(parents=True)
    design_dir.joinpath("design.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "design": {
                    "study_type": "longitudinal single-unit recording",
                    "experimental_unit": "rat",
                    "primary_measurements": ["spike_times_s", "peak_waveform_uv"],
                },
                "provenance": {},
            }
        ),
        encoding="utf-8",
    )
    analysis_data = {
        "experiment_id": "neuron-study",
        "experiment_root": str(tmp_path),
        "analysis_context": {},
    }

    assert get_experiment_design(analysis_data)["experimental_unit"] == "rat"
    prompt = build_discovery_context_prompt(analysis_data)
    assert "longitudinal single-unit recording" in prompt
    assert "peak_waveform_uv" in prompt


# Video references
# Resolve linked experiment videos consistently in tools and the REPL.


NAMES = ["S6_M01.mp4", "S6_M02.mp4", "S3_M01.mp4"]


class VideoReferenceLayout(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.store = root / "experiment" / "videos"
        self.store.mkdir(parents=True)
        for name in NAMES:
            (self.store / name).write_bytes(b"\0")
        self.run = root / "run"
        self.run.mkdir()
        (self.run / "videos").symlink_to(self.store)
        self.paths = {name: str((self.store / name).resolve()) for name in NAMES}
        self.data = {
            "experiment_root": str(self.run),
            "working_directory": str(self.run),
            "video_inventory": {"videos": {name: {"path": path} for name, path in self.paths.items()}},
            "video_metadata": {
                "videos_folder": str(self.store),
                "videos": {name: {"path": path} for name, path in self.paths.items()},
            },
        }

    def tearDown(self):
        self._tmp.cleanup()

    def test_canonical_resolver_accepts_common_spellings(self):
        target = self.paths["S6_M02.mp4"]
        for ref in [
            "videos/S6_M02.mp4",
            "./videos/S6_M02.mp4",
            str(self.run / "videos" / "S6_M02.mp4"),
            "S6_M02.mp4",
            "S6_M02",
            "s6_m02.MP4",
            "S6_M02..mp4",
            "S6_M02.mp4.mp4",
            "S6_M02.mp4.",
            "'S6_M02.mp4'",
            "M02.mp4",
            "M02",
        ]:
            with self.subTest(ref=ref):
                self.assertEqual(resolve_video_reference(self.data, ref), target)

    def test_ambiguous_and_unknown_references_name_the_candidates(self):
        with self.assertRaisesRegex(ValueError, "S3_M01.mp4.*S6_M01.mp4"):
            resolve_video_reference(self.data, "M01")
        with self.assertRaises(FileNotFoundError):
            resolve_video_reference(self.data, "S9_M01.mp4")
        with self.assertRaises(FileNotFoundError):
            resolve_video_reference(self.data, "video.mp4")

    def test_unregistered_absolute_video_is_still_rejected(self):
        overlay = Path(self._tmp.name) / "S6_M02_overlay.mp4"
        overlay.write_bytes(b"\0")
        with self.assertRaises(FileNotFoundError):
            resolve_video_reference(self.data, str(overlay))

    def test_shared_tracking_selection_uses_the_same_rules(self):
        available = list(self.paths.values())
        selected, error = interactive_tools._resolve_experiment_video_selection(
            available,
            ["videos/S6_M02.mp4", "./videos/S3_M01.mp4", "S6_M01..mp4"],
            all_videos=False,
            analysis_data=self.data,
        )
        self.assertIsNone(error)
        self.assertEqual(
            selected,
            [self.paths["S6_M02.mp4"], self.paths["S3_M01.mp4"], self.paths["S6_M01.mp4"]],
        )
        _, error = interactive_tools._resolve_experiment_video_selection(
            available, ["M01"], all_videos=False, analysis_data=self.data
        )
        self.assertIn("ambiguous", error)
        _, error = interactive_tools._resolve_experiment_video_selection(
            available, ["S9_M01.mp4"], all_videos=False, analysis_data=self.data
        )
        self.assertIn("not in the active experiment", error)
        self.assertIn("S6_M01.mp4", error)

    def test_overlay_qa_accepts_relative_overlay_and_its_source_video(self):
        out = self.run / "outputs" / "S6_M01"
        out.mkdir(parents=True)
        overlay = out / "S6_M01_tracking_overlay.mp4"
        overlay.write_bytes(b"\0")
        known = {os.path.realpath(overlay)}
        with mock.patch.object(visual_inspect, "_known_tracking_overlay_paths", return_value=known):
            for ref in [
                "outputs/S6_M01/S6_M01_tracking_overlay.mp4",
                str(overlay),
                "videos/S6_M01.mp4",
                "S6_M01.mp4",
            ]:
                with self.subTest(ref=ref):
                    self.assertEqual(
                        visual_inspect._resolve_tracking_overlay_video(self.data, ref),
                        os.path.realpath(overlay),
                    )
            self.assertIsNone(visual_inspect._resolve_tracking_overlay_video(self.data, "S6_M02.mp4"))
            error = visual_inspect._tracking_overlay_qa_input_error(
                self.data,
                inspection_type="video_frames",
                video_path="S6_M02.mp4",
                image_paths=None,
                analysis_goal="qa_tracking_overlay",
            )
            self.assertIn("S6_M01_tracking_overlay.mp4", error)

    def test_sdk_and_mask_lookup_tolerate_partial_names(self):
        name, path = analysis_sdk._find_video_for_base(self.data, "M02")
        self.assertEqual((name, path), ("S6_M02.mp4", self.paths["S6_M02.mp4"]))
        self.assertEqual(match_video_reference("S6_M01.mp4", ["S6_M01", "S6_M02"]), "S6_M01")

    def test_clean_video_ref(self):
        self.assertEqual(clean_video_ref('"dir/x..mp4"'), "dir/x.mp4")
        self.assertEqual(clean_video_ref("a.b.mp4"), "a.b.mp4")
        self.assertEqual(clean_video_ref("plain"), "plain")


# Tool arguments
# Regression coverage for tool arguments and file resolution.


def test_load_video_frame_accepts_video_ref_and_video_aliases():
    from core.analysis_sdk import AnalysisSDK

    sdk = AnalysisSDK.__new__(AnalysisSDK)
    seen = []

    def fake_resolve(ref):
        seen.append(ref)
        raise LookupError("stop")

    sdk.resolve_video_path = fake_resolve
    for kwargs in ({"video_ref": "a.mp4"}, {"video": "b.mp4"}, {"video_path": "c.mp4"}):
        with pytest.raises(LookupError):
            sdk.load_video_frame(**kwargs)
    assert seen == ["a.mp4", "b.mp4", "c.mp4"]


def test_pointing_tool_accepts_video_path_alias(monkeypatch):
    import interactive_tools as it

    captured = {}

    class FakePointing:
        def __init__(self, **kwargs):
            pass

        def run(self, **kwargs):
            captured.update(kwargs)
            raise LookupError("stop")

    monkeypatch.setattr(it, "PointingTool", FakePointing)
    try:
        it.pointing_tool.func(
            state={"analysis_data": {}},
            tool_call_id="c1",
            video_path="S7_M01.mp4",
            targets=[{"name": "nose", "description": "tip of the snout"}],
        )
    except Exception:
        pass
    assert captured.get("image_path") == "S7_M01.mp4"


def test_visual_inspect_recovers_retyped_artifact_timestamp(tmp_path):
    from tools.interactive.visual_inspect import resolve_image_path

    folder = tmp_path / "long_term_memory" / "pointing"
    folder.mkdir(parents=True)
    real = folder / "sample_20000101_224739_135323_points_overlay.png"
    real.write_bytes(b"png")
    (folder / "sample_20000101_230000_000001_points_overlay.png").write_bytes(b"png")
    data = {"experiment_root": str(tmp_path)}
    guess = "long_term_memory/pointing/sample_20000101_224740_000000_points_overlay.png"
    assert resolve_image_path(guess, data) == str(real)
    far = "long_term_memory/pointing/sample_20000101_200000_000000_points_overlay.png"
    assert resolve_image_path(far, data) is None


def test_repl_preloads_pandas():
    from core.repl import BASE_REPL_NAMES

    assert "pd" in BASE_REPL_NAMES


def test_tracking_objects_rebuilt_from_saved_model(monkeypatch):
    import interactive_tools as it
    from tools.interactive import tracking_model_library as lib

    monkeypatch.setattr(it, "get_pending_action", lambda data, name: None)
    monkeypatch.setattr(
        lib,
        "get_model_card",
        lambda model_id, data=None: {
            "tracking_schema": {
                "object_names": ["mouse"],
                "phrases": ["the mouse"],
                "keypoint_sequences": [["nose", "body_center", "tail_base"]],
            }
        },
    )
    objects = it._tracking_objects_from_saved_model({}, "m1")
    assert objects == [
        {
            "name": "mouse",
            "phrase": "the mouse",
            "keypoints": [
                {"name": "nose", "description": "nose"},
                {"name": "body_center", "description": "body center"},
                {"name": "tail_base", "description": "tail base"},
            ],
        }
    ]


def test_preview_change_message_names_the_difference():
    import interactive_tools as it

    preview = {
        "video_path": "/v/S1_M01.mp4",
        "scope": "single_video",
        "tracking_request": {},
        "tracking_objects": [{"name": "mouse", "keypoints": [{"name": "nose"}]}],
    }
    text = it._describe_tracking_request_change(
        preview,
        "/v/S1_M01.mp4",
        [{"name": "mouse", "keypoints": [{"name": "nose"}]}],
        "experiment_shared",
        {"target_video_paths": ["/v/S1_M01.mp4", "/v/S1_M02.mp4"]},
    )
    assert (
        "videos 1 -> 2" in text and "S1_M02.mp4" in text and "scope single_video -> experiment_shared" in text
    )


# Operational definitions


def test_operational_definition_library_persists_outside_experiment_root(tmp_path):
    from core import artifact_paths
    from core.operational_definitions import (
        delete_definition,
        list_definitions,
        resolve_library_dir,
        save_definition,
        search_definitions,
    )

    experiment_root = tmp_path / "experiment"
    library_root = tmp_path / "global_defs"
    analysis_data = {
        "experiment_root": str(experiment_root),
        "operational_definition_library_dir": str(library_root),
    }

    assert artifact_paths.global_operational_definition_library_dir(analysis_data) == library_root
    assert resolve_library_dir(analysis_data) == library_root
    assert str(experiment_root) not in str(resolve_library_dir(analysis_data))

    saved = save_definition(
        term="Object investigation",
        definition=(
            "Count object investigation when the nose is near the object boundary "
            "and the head is oriented toward the object for a sustained bout."
        ),
        aliases=["object sniffing"],
        scope={"species": ["mouse"], "assays": ["novel_object_recognition"]},
        analysis_data=analysis_data,
    )

    assert saved["id"] == "object-investigation"
    assert saved["status"] == "accepted"
    assert saved["scope"]["assays"] == ["novel_object_recognition"]
    assert list_definitions(analysis_data=analysis_data)[0]["term"] == "Object investigation"
    assert search_definitions("sniffing", analysis_data=analysis_data)[0]["id"] == saved["id"]

    updated = save_definition(
        term="Object investigation",
        definition="Count only sustained nose-oriented investigation of the object.",
        definition_id=saved["id"],
        analysis_data=analysis_data,
    )

    assert updated["id"] == saved["id"]
    assert updated["version"] == 2
    assert list_definitions(analysis_data=analysis_data)[0]["definition"].startswith("Count only")

    assert delete_definition(saved["id"], analysis_data=analysis_data) is True
    assert list_definitions(analysis_data=analysis_data) == []


def test_operational_definition_library_tool_search_accept_and_delete(tmp_path):
    from tools.registry import get_tools, operational_definition_library

    analysis_data = {"operational_definition_library_dir": str(tmp_path / "defs")}
    state = {"analysis_data": analysis_data}

    accepted = operational_definition_library.func(
        state,
        "call_accept",
        action="accept",
        term="Freezing",
        definition="Count freezing when the tracked body center remains immobile for a sustained bout.",
        aliases=["immobility"],
        scope={"species": ["mouse"]},
    )
    accepted_message = accepted.update["messages"][0]
    assert isinstance(accepted_message, ToolMessage)
    assert accepted_message.name == "operational_definition_library"
    assert "freezing" in accepted_message.content.lower()

    search = operational_definition_library.func(
        {"analysis_data": accepted.update["analysis_data"]},
        "call_search",
        action="search",
        query="immobility",
    )
    assert "Freezing" in search.update["messages"][0].content

    delete = operational_definition_library.func(
        {"analysis_data": search.update["analysis_data"]},
        "call_delete",
        action="delete",
        definition_id="freezing",
    )
    assert "deleted" in delete.update["messages"][0].content.lower()
    assert "operational_definition_library" in {tool.name for tool in get_tools({})}


def test_skills_dialog_has_operational_definitions_tab(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PyQt6.QtWidgets import QApplication

    from behaveagent_qt.widgets.skills_dialog import SkillsDialog
    from core.operational_definitions import save_definition

    app = QApplication.instance() or QApplication([])
    save_definition(
        term="Arm entry",
        definition="Count arm entry when the tracked body center crosses from the hub into an arm zone.",
        analysis_data={"operational_definition_library_dir": str(tmp_path / "defs")},
    )

    class _Settings:
        def get(self, key, default=None):
            values = {
                "paths/skills": str(tmp_path / "skills"),
                "paths/operational_definitions": str(tmp_path / "defs"),
            }
            return values.get(key, default)

    dialog = SkillsDialog(settings=_Settings())

    tab_labels = [dialog.tabs.tabText(index) for index in range(dialog.tabs.count())]
    assert any(label.startswith("Operational Definitions") for label in tab_labels)
    assert dialog.definition_panel.definitions[0]["term"] == "Arm entry"
    dialog.close()
    app.processEvents()


def test_skills_dialog_shows_protocol_drafts_in_protocols_tab(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PyQt6.QtWidgets import QApplication

    from behaveagent_qt.utils.skills import save_skill
    from behaveagent_qt.widgets.skills_dialog import SkillsDialog

    app = QApplication.instance() or QApplication([])
    skills_dir = tmp_path / "skills"
    protocols_dir = tmp_path / "protocols"
    save_skill(
        skills_dir=str(protocols_dir),
        title="Open Field Protocol",
        description="Draft protocol.",
        when_to_use="Use for open field assays.",
        tags=["protocol", "auto-drafted", "candidate"],
        content="1. Load tracking. 2. Compute metrics.",
        enabled=False,
        skill_type="protocol",
    )

    class _Settings:
        def get(self, key, default=None):
            values = {
                "paths/skills": str(skills_dir),
                "paths/protocols": str(protocols_dir),
                "paths/operational_definitions": str(tmp_path / "defs"),
            }
            return values.get(key, default)

    dialog = SkillsDialog(settings=_Settings())

    tab_labels = [dialog.tabs.tabText(index) for index in range(dialog.tabs.count())]
    assert any(label.startswith("Protocols") for label in tab_labels)
    assert dialog.draft_skills == []
    assert [protocol["title"] for protocol in dialog.protocols] == ["Open Field Protocol"]
    assert dialog.protocol_accept_button.isEnabled()
    assert dialog.protocol_reject_button.isEnabled()
    dialog._accept_protocol_draft()
    assert dialog.protocols[0]["type"] == "protocol"
    assert dialog.protocols[0]["enabled"] is True
    assert "auto-drafted" not in dialog.protocols[0]["tags"]
    assert dialog.protocol_accept_button.isEnabled() is False
    dialog.close()
    app.processEvents()


def _defs_tool(tmp_path, ledger=True):
    from tools.registry import operational_definition_library

    data = {
        "operational_definition_library_dir": str(tmp_path / "defs"),
        "experiment_id": "01_S1",
        "review_policy": "autonomous",
    }
    if ledger:
        data["learning_ledger_path"] = str(tmp_path / "ledger.jsonl")

    def call(**kwargs):
        result = operational_definition_library.func({"analysis_data": data}, "call", **kwargs)
        data.update(result.update.get("analysis_data") or {})
        return json.loads(result.update["messages"][0].content.split("\n", 1)[1])

    def events():
        path = tmp_path / "ledger.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    return call, events


def test_use_reuses_a_definition_without_storing_a_copy(tmp_path):
    call, events = _defs_tool(tmp_path)
    call(
        action="accept",
        term="distance travelled (arena widths)",
        definition="Sum of body-centre steps / arena width.",
    )
    used = call(action="use", definition_id="distance-travelled-arena-widths")
    assert used["definition"]["id"] == "distance-travelled-arena-widths"
    listed = call(action="list")
    assert len(listed["definitions"]) == 1
    assert [e["event"] for e in events()] == ["definition_saved", "definition_reused"]
    assert events()[-1]["via"] == "use"


def test_similar_new_definition_is_refused_until_reason_given(tmp_path):
    call, events = _defs_tool(tmp_path)
    call(
        action="accept",
        term="distance travelled (arena widths)",
        definition="Sum of body-centre steps / arena width.",
    )
    refused = call(
        action="accept",
        term="Distance traveled",
        definition="Path length of the centroid in arena widths.",
        scope={"notes": "used in run 04_S1"},
    )
    assert refused["outcome"] == "blocked_similar"
    assert refused["existing"][0]["id"] == "distance-travelled-arena-widths"
    assert len(call(action="list")["definitions"]) == 1
    kept = call(
        action="accept",
        term="Distance traveled",
        definition="Path length of the nose in arena widths.",
        change_reason="nose path, not body centre: a different measure",
    )
    assert kept["outcome"] == "created"
    assert len(call(action="list")["definitions"]) == 2
    assert [e["event"] for e in events()] == [
        "definition_saved",
        "definition_blocked_similar",
        "definition_saved",
    ]
    assert events()[-1]["similar_ids"] == ["distance-travelled-arena-widths"]


def test_different_behaviours_sharing_a_word_are_not_duplicates(tmp_path):
    call, _events = _defs_tool(tmp_path)
    call(
        action="accept",
        term="supported rearing",
        definition="Nose beyond the floor edge while foreshortened.",
    )
    unsupported = call(
        action="accept", term="unsupported rearing", definition="Foreshortened away from walls."
    )
    rearing = call(action="accept", term="rearing", definition="Supported or unsupported rearing.")
    grooming = call(action="accept", term="grooming time", definition="Curled, stationary posture.")
    assert {unsupported["outcome"], rearing["outcome"], grooming["outcome"]} == {"created"}


def test_revision_keeps_one_entry_with_history_and_needs_a_reason(tmp_path):
    call, events = _defs_tool(tmp_path)
    call(
        action="accept",
        term="centre time fraction",
        definition="Fraction of frames in the central 50% square.",
    )
    blocked = call(
        action="accept",
        definition_id="centre-time-fraction",
        term="centre time fraction",
        definition="Fraction of frames with the body centre in the central 50% square.",
    )
    assert blocked["outcome"] == "blocked_revision"
    revised = call(
        action="accept",
        definition_id="centre-time-fraction",
        term="centre time fraction",
        definition="Fraction of frames with the body centre in the central 50% square.",
        change_reason="name the tracked point",
    )
    assert revised["outcome"] == "revised" and revised["definition"]["version"] == 2
    same = call(
        action="accept",
        definition_id="centre-time-fraction",
        term="centre time fraction",
        definition="Fraction of frames with the body centre in the central 50% square.",
    )
    assert same["outcome"] == "unchanged"
    from core.operational_definitions import get_definition

    entry = get_definition("centre-time-fraction", library_dir=tmp_path / "defs")
    assert len(entry["history"]) == 1 and entry["history"][0]["version"] == 1
    assert [e["event"] for e in events()] == [
        "definition_saved",
        "definition_blocked_revision",
        "definition_revised",
        "definition_reused",
    ]


def test_user_definition_is_binding_and_deviation_is_logged(tmp_path):
    call, events = _defs_tool(tmp_path)
    lab = call(
        action="accept",
        term="supported rearing (open field, wall rearing; lab protocol)",
        definition="Nose > 0.03 arena widths beyond the floor edge AND neck-to-tail-base < 0.75 BL.",
        provided_by="user",
    )
    assert lab["definition"]["provided_by"] == "user" and lab["definition"]["binding"] is True
    rewrite = call(
        action="accept",
        definition_id=lab["definition"]["id"],
        term="supported rearing",
        definition="Compact posture near the wall.",
        change_reason="neck unreliable",
    )
    assert rewrite["outcome"] == "blocked_binding"
    own = call(
        action="accept",
        term="rearing (supported), top-view compact posture near wall",
        definition="Speed < 0.2 aw/s, area ratio < 0.85, wall distance < 0.12 aw.",
    )
    assert own["outcome"] == "blocked_similar"
    deviation = call(
        action="accept",
        term="rearing (supported), top-view compact posture near wall",
        definition="Speed < 0.2 aw/s, area ratio < 0.85, wall distance < 0.12 aw.",
        change_reason="neck keypoint unreliable after two re-tracking attempts",
    )
    assert deviation["outcome"] == "deviation" and "report" in deviation["note"]
    found = call(action="search", query="supported rearing")
    assert found["matches"][0]["id"] == lab["definition"]["id"]
    kinds = [e["event"] for e in events()]
    assert kinds[0] == "definition_saved" and events()[0]["authority"] == "user"
    assert "definition_blocked_binding" in kinds and kinds[-2] == "definition_deviation"


def test_plain_resave_keeps_provenance(tmp_path):
    from core.operational_definitions import accept_definition, get_definition, save_definition

    lib = tmp_path / "defs"
    accept_definition(term="freezing", definition="No movement for 1 s.", provided_by="user", library_dir=lib)
    save_definition(
        term="freezing",
        definition="No movement for 1 s.",
        definition_id="freezing",
        notes="edited in the dialog",
        library_dir=lib,
    )
    entry = get_definition("freezing", library_dir=lib)
    assert entry["provenance"]["provided_by"] == "user"


def test_setup_variant_in_empty_library_is_stored_as_new(tmp_path):
    from core.operational_definitions import accept_definition, list_definitions

    lib = tmp_path / "defs"
    entry, outcome, info = accept_definition(
        term="supported rearing (top-view proxy)",
        definition="Nose beyond the wall edge and body compressed.",
        scope={"setup": "top-view open field"},
        change_type="setup_variant",
        change_reason="No rearing definition existed in the library.",
        library_dir=lib,
    )
    assert outcome == "created"
    assert "new definition" in info["note"]
    assert info["requested_change_type"] == "setup_variant"
    assert [item["id"] for item in list_definitions(library_dir=lib)] == [entry["id"]]
    assert not entry.get("variant_of")


def test_setup_variant_without_original_id_lists_similar_definitions(tmp_path):
    from core.operational_definitions import accept_definition

    lib = tmp_path / "defs"
    base, outcome, _ = accept_definition(
        term="supported rearing", definition="Paws on the wall.", library_dir=lib
    )
    assert outcome == "created"
    _, outcome, info = accept_definition(
        term="supported rearing",
        definition="Nose beyond the wall edge.",
        scope={"setup": "top view"},
        change_type="setup_variant",
        change_reason="Top view only.",
        library_dir=lib,
    )
    assert outcome == "blocked_variant"
    assert base["id"] in info["similar_ids"]
    assert info["similar"]
    assert "separate behavior" in info["problem"]


def test_blocked_variant_of_a_different_behavior_can_be_stored_as_new(tmp_path):
    from core.operational_definitions import accept_definition, list_definitions

    lib = tmp_path / "defs"
    base, _, _ = accept_definition(
        term="supported rearing", definition="Nose beyond the wall edge.", library_dir=lib
    )
    _, outcome, _ = accept_definition(
        term="supported rearing bouts",
        definition="Bouts of nose beyond the wall edge for at least 0.2 s.",
        scope={"setup": "top view"},
        change_type="setup_variant",
        change_reason="Bout-level measure.",
        library_dir=lib,
    )
    assert outcome == "blocked_variant"
    entry, outcome, _ = accept_definition(
        term="supported rearing bouts",
        definition="Bouts of nose beyond the wall edge for at least 0.2 s.",
        scope={"setup": "top view"},
        change_type="new",
        change_reason="A bout count, not a frame rule; separate from supported rearing.",
        library_dir=lib,
    )
    assert outcome == "created"
    assert not entry.get("variant_of")
    assert {item["id"] for item in list_definitions(library_dir=lib)} == {base["id"], entry["id"]}


def test_setup_variant_with_original_id_still_creates_variant(tmp_path):
    from core.operational_definitions import accept_definition

    lib = tmp_path / "defs"
    base, _, _ = accept_definition(
        term="supported rearing",
        definition="Paws on the wall.",
        scope={"setup": "side view"},
        library_dir=lib,
    )
    entry, outcome, _ = accept_definition(
        term="supported rearing",
        definition="Nose beyond the wall edge.",
        definition_id=base["id"],
        scope={"setup": "top view"},
        change_type="setup_variant",
        change_reason="Top view only.",
        library_dir=lib,
    )
    assert outcome == "variant"
    assert entry["variant_of"] == base["id"]
