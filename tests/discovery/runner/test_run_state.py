"""Run configuration, checkpoints and durable state."""

import json
import os
import threading
from pathlib import Path

import pytest

from ..builders import _analysis_task, _parallel_task, _ParallelRoles, _resolvable_decision_contract

# Configuration
# Discovery configuration tests.


def test_discovery_config_dialog_returns_budgeted_configuration(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PyQt6.QtWidgets import QApplication

    from behaveagent_qt.widgets.discovery_dialog import DiscoveryConfigDialog

    app = QApplication.instance() or QApplication([])
    dialog = DiscoveryConfigDialog()
    dialog.goal_edit.setText("Find unexpected spatial strategy")
    dialog.max_rounds_spinbox.setValue(3)
    dialog.max_minutes_spinbox.setValue(20)
    dialog.max_landscape_analyses_spinbox.setValue(3)
    dialog.max_react_analyses_spinbox.setValue(2)
    dialog.parallel_analyses_spinbox.setValue(1)
    dialog.allow_gpu_checkbox.setChecked(True)
    dialog.allow_vlm_checkbox.setChecked(False)
    dialog.existing_artifacts_checkbox.setChecked(True)
    config = dialog.discovery_config()

    assert config.goal == "Find unexpected spatial strategy"
    assert config.max_rounds == 3
    assert config.max_minutes == 20
    assert config.max_landscape_analyses == 3
    assert config.max_react_analyses == 2
    assert config.parallel_analyses == 1
    assert config.allow_gpu is False
    assert config.allow_vlm is False
    assert config.existing_artifacts_only is True
    assert not hasattr(config, "definition_mode")
    assert dialog.allow_gpu_checkbox.isEnabled() is False
    dialog.close()
    app.processEvents()


def test_discovery_dialog_uses_shared_config_defaults():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PyQt6.QtWidgets import QApplication

    from behaveagent_qt.widgets.discovery_dialog import DiscoveryConfigDialog
    from core.agent_runtime import discovery_config_from_settings

    app = QApplication.instance() or QApplication([])
    initial = discovery_config_from_settings(
        {
            "discovery/max_rounds": 8,
            "discovery/max_minutes": 45,
            "discovery/max_landscape_analyses": 7,
            "discovery/max_react_analyses": 5,
            "discovery/parallel_analyses": 4,
            "discovery/max_tool_calls": 33,
            "discovery/max_vlm_calls": 6,
            "discovery/allow_gpu": True,
            "discovery/allow_vlm": False,
            "discovery/existing_artifacts_only": False,
            "discovery/depth": "deep",
        }
    )

    dialog = DiscoveryConfigDialog(initial_config=initial)

    assert dialog.discovery_config() == initial
    dialog.close()
    app.processEvents()


def test_discovery_config_dialog_explains_fields_and_researcher_responsibility():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PyQt6.QtWidgets import QApplication

    from behaveagent_qt.widgets.discovery_dialog import DiscoveryConfigDialog

    app = QApplication.instance() or QApplication([])
    dialog = DiscoveryConfigDialog()

    assert dialog.caution_button.text() == "!"
    assert dialog.caution_label.isHidden()

    warning = dialog.caution_label.text()
    assert "cost tokens" in warning
    assert "human in the loop" in warning
    assert "responsibility" in warning
    assert "researcher" in warning

    dialog.caution_button.click()
    assert not dialog.caution_label.isHidden()

    tooltip_checks = [
        (dialog.goal_edit, "Example: Find unexpected spatial strategy"),
        (dialog.max_rounds_spinbox, "Example: 3"),
        (dialog.max_minutes_spinbox, "Example: 20"),
        (dialog.max_landscape_analyses_spinbox, "Example: 1"),
        (dialog.max_react_analyses_spinbox, "Example: 2"),
        (dialog.parallel_analyses_spinbox, "default is 3"),
        (dialog.max_tool_calls_spinbox, "Example: 20"),
        (dialog.max_vlm_calls_spinbox, "Example: 4"),
        (dialog.discovery_depth_combo, "Example: Deep"),
        (dialog.existing_artifacts_checkbox, "Example: checked"),
        (dialog.allow_gpu_checkbox, "Example: checked"),
        (dialog.allow_vlm_checkbox, "Example: checked"),
    ]
    for widget, expected in tooltip_checks:
        assert expected in widget.toolTip()

    dialog.close()
    app.processEvents()


def test_discovery_profile_expansion_fills_run_length_fields():
    from core.discovery import DISCOVERY_PROFILES, DiscoveryConfig

    config = DiscoveryConfig(profile="medium").normalized()

    assert config.profile == "medium"
    assert config.discovery_depth == "balanced"
    assert config.max_rounds == 3
    assert config.max_landscape_analyses == 1
    assert config.max_react_analyses == 8
    assert config.max_tool_calls == 25
    assert config.max_vlm_calls == 20
    assert config.max_minutes == 90

    for name, preset in DISCOVERY_PROFILES.items():
        expanded = DiscoveryConfig(profile=name).normalized()
        for field, value in preset.items():
            assert getattr(expanded, field) == value, (name, field)


def test_discovery_named_profile_is_authoritative_over_stale_explicit_values():
    from core.discovery import DiscoveryConfig

    config = DiscoveryConfig.from_dict(
        {
            "profile": "high",
            "max_rounds": 2,
            "max_minutes": 180,
            "max_landscape_analyses": 2,
            "max_react_analyses": 18,
            "literature_checks": 2,
        }
    )

    assert config.profile == "high"
    assert config.max_rounds == 6
    assert config.discovery_depth == "deep"
    assert config.max_landscape_analyses == 6
    assert config.max_react_analyses == 24
    assert config.max_tool_calls == 40
    assert config.max_vlm_calls == 48
    assert config.max_minutes == 300
    assert config.literature_checks == 12


def test_discovery_unknown_profile_falls_back_to_custom_defaults():
    from core.discovery import DiscoveryConfig

    config = DiscoveryConfig.from_dict({"profile": "galactic"})

    assert config == DiscoveryConfig().normalized()
    assert config.profile == "custom"
    assert config.max_rounds == 3
    assert config.max_minutes == 20
    assert config.max_landscape_analyses == 1
    assert config.max_react_analyses == 2
    assert config.max_tool_calls == 20
    assert config.max_vlm_calls == 4


def test_discovery_profile_round_trips_through_to_dict():
    from core.discovery import DiscoveryConfig

    payload = DiscoveryConfig(profile="max").to_dict()
    assert payload["profile"] == "max"

    restored = DiscoveryConfig.from_dict(payload)
    assert restored == DiscoveryConfig(profile="max").normalized()


def test_discovery_max_profile_uses_broad_complex_run_defaults():
    from core.discovery import DiscoveryConfig

    config = DiscoveryConfig(profile="max").normalized()

    assert config.discovery_depth == "deep"
    assert config.max_rounds == 12
    assert config.max_landscape_analyses == 24
    assert config.max_react_analyses == 72
    assert config.max_tool_calls == 60
    assert config.max_vlm_calls == 120
    assert config.max_minutes == 840
    assert config.literature_checks == 30
    assert config.parallel_analyses == 5


def test_discovery_ultimate_profile_respects_clamps():
    from core.discovery import DiscoveryConfig

    config = DiscoveryConfig(profile="ultimate").normalized()

    assert config.max_rounds == 15
    assert config.max_landscape_analyses == 28
    assert config.max_react_analyses == 80
    assert config.max_tool_calls == 80
    assert config.max_vlm_calls == 160
    assert config.max_minutes == 1080
    assert 1 <= config.max_rounds <= 25
    assert 1 <= config.max_react_analyses <= 80
    assert 1 <= config.max_minutes <= 24 * 60


def test_discovery_config_from_settings_passes_profile_through():
    from core.agent_runtime import discovery_config_from_settings

    config = discovery_config_from_settings(
        {"discovery/profile": "high"},
        goal="Explore social approach dynamics",
    )

    assert config.profile == "high"
    assert config.max_rounds == 6
    assert config.max_landscape_analyses == 6
    assert config.max_react_analyses == 24
    assert config.max_minutes == 300
    assert config.parallel_analyses == 3


def test_discovery_max_parallel_default_allows_explicit_frontend_override():
    from core.agent_runtime import discovery_config_from_settings

    defaulted = discovery_config_from_settings(
        {"discovery/profile": "max", "discovery/parallel_analyses": 3},
        goal="Explore multimodal threat responses",
    )
    overridden = discovery_config_from_settings(
        {"discovery/profile": "max", "discovery/parallel_analyses": 3},
        goal="Explore multimodal threat responses",
        parallel_analyses_override=2,
    )

    assert defaulted.parallel_analyses == 5
    assert defaulted.parallel_analyses_override is False
    assert overridden.parallel_analyses == 2
    assert overridden.parallel_analyses_override is True


def test_discovery_config_from_settings_passes_custom_literature_budget():
    from core.agent_runtime import discovery_config_from_settings

    config = discovery_config_from_settings(
        {
            "discovery/profile": "custom",
            "discovery/literature_checks": 30,
        },
        goal="Compare object-present and no-object cohorts",
    )

    assert config.profile == "custom"
    assert config.literature_checks == 30


def test_discovery_config_from_settings_ignores_stale_named_profile_budgets():
    from core.agent_runtime import discovery_config_from_settings

    config = discovery_config_from_settings(
        {
            "discovery/profile": "high",
            "discovery/max_rounds": 6,
            "discovery/max_minutes": 180,
            "discovery/max_react_analyses": 18,
            "discovery/max_tool_calls": 40,
            "discovery/max_vlm_calls": 12,
            "discovery/depth": "deep",
        },
        goal="Explore threat and escape dynamics",
    )

    assert config.profile == "high"
    assert config.max_rounds == 6
    assert config.max_react_analyses == 24
    assert config.max_tool_calls == 40
    assert config.max_vlm_calls == 48
    assert config.max_minutes == 300


def test_discovery_dialog_profile_presets_populate_and_flip_to_custom():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PyQt6.QtWidgets import QApplication

    from behaveagent_qt.widgets.discovery_dialog import DiscoveryConfigDialog

    app = QApplication.instance() or QApplication([])
    dialog = DiscoveryConfigDialog()

    assert dialog.profile_combo.currentData() == "custom"
    dialog.profile_combo.setCurrentIndex(dialog.profile_combo.findData("high"))

    assert dialog.max_rounds_spinbox.value() == 6
    assert dialog.max_react_analyses_spinbox.value() == 24
    assert dialog.max_tool_calls_spinbox.value() == 40
    assert dialog.max_vlm_calls_spinbox.value() == 48
    assert dialog.max_minutes_spinbox.value() == 300
    assert dialog.discovery_depth_combo.currentData() == "deep"
    assert dialog.discovery_config().profile == "high"
    assert dialog.discovery_config().validation_mode == "exploratory"
    dialog.validation_mode_combo.setCurrentIndex(dialog.validation_mode_combo.findData("strict"))
    assert dialog.discovery_config().validation_mode == "strict"
    assert dialog.discovery_config().profile == "high"

    dialog.max_rounds_spinbox.setValue(4)

    assert dialog.profile_combo.currentData() == "custom"
    config = dialog.discovery_config()
    assert config.profile == "custom"
    assert config.max_rounds == 4
    assert config.max_react_analyses == 24

    dialog.close()
    app.processEvents()


def test_discovery_dialog_max_profile_sets_five_parallel_workers():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PyQt6.QtWidgets import QApplication

    from behaveagent_qt.widgets.discovery_dialog import DiscoveryConfigDialog

    app = QApplication.instance() or QApplication([])
    dialog = DiscoveryConfigDialog()
    dialog.profile_combo.setCurrentIndex(dialog.profile_combo.findData("max"))

    assert dialog.parallel_analyses_spinbox.value() == 5
    assert dialog.discovery_config().parallel_analyses == 5

    dialog.parallel_analyses_spinbox.setValue(4)
    assert dialog.profile_combo.currentData() == "custom"

    dialog.close()
    app.processEvents()


def test_graph_worker_can_start_discovery_run_without_regular_chat(monkeypatch):
    from behaveagent_qt.workers.graph_worker import GraphWorker
    from core.discovery import DiscoveryConfig

    worker = GraphWorker()
    monkeypatch.setattr(worker, "start", lambda: None)

    config = DiscoveryConfig(goal="Explore unexpected object sampling", max_rounds=2)
    worker.execute_discovery(
        messages=[],
        analysis_data={"analysis_context": {}},
        model_option="gpt-test",
        discovery_config=config,
        settings={},
    )

    assert worker._discovery_config.goal == "Explore unexpected object sampling"
    assert worker.messages == []
    assert worker.model_option == "gpt-test"
    assert worker.settings == {}


def test_discovery_depth_controls_hierarchy_without_novelty_quota():
    from core.discovery import DISCOVERY_DEPTH_GUIDANCE, DiscoveryConfig

    assert "primary" in DISCOVERY_DEPTH_GUIDANCE["quick"]
    assert "mechanistic" in DISCOVERY_DEPTH_GUIDANCE["balanced"]
    assert "competing" in DISCOVERY_DEPTH_GUIDANCE["deep"]
    assert DiscoveryConfig(discovery_depth="shallow").normalized().discovery_depth == "quick"
    assert DiscoveryConfig(discovery_depth="standard").normalized().discovery_depth == "balanced"
    assert "novelty_quota" not in DiscoveryConfig(discovery_depth="deep").to_dict()


def test_discovery_mode_replaces_old_autonomous_toggle():
    repo_root = Path(__file__).resolve().parents[3]
    main_window_source = (repo_root / "behaveagent_qt" / "main_window.py").read_text()
    settings_source = (repo_root / "behaveagent_qt" / "widgets" / "settings_dialog.py").read_text()

    assert "Discovery Mode" in main_window_source
    assert "🧬 Discovery Mode" in main_window_source
    assert "🔎 Discovery Mode" not in main_window_source
    assert "DiscoveryConfigDialog" in main_window_source
    assert "_toggle_autonomous_mode" not in main_window_source
    assert "autonomous_enabled" not in main_window_source
    assert "Autonomous Mode" not in settings_source
    assert "autonomous_checkbox" not in settings_source


def test_discovery_parallel_config_clamps_and_roundtrips():
    from core.discovery import DiscoveryConfig

    assert DiscoveryConfig().normalized().parallel_analyses == 3
    assert DiscoveryConfig(parallel_analyses=12).normalized().parallel_analyses == 6
    assert DiscoveryConfig(parallel_analyses=0).normalized().parallel_analyses == 1
    payload = DiscoveryConfig(parallel_analyses=3).to_dict()
    assert DiscoveryConfig.from_dict(payload).parallel_analyses == 3


def test_discovery_config_from_dict_supports_clean_runner_parallel_override():
    from core.discovery import DiscoveryConfig

    assert DiscoveryConfig.from_dict({"goal": "clean run"}).parallel_analyses == 3
    assert (
        DiscoveryConfig.from_dict({"goal": "clean serial run", "parallel_analyses": 1}).parallel_analyses == 1
    )


def test_discovery_descriptions_come_from_the_actual_budgets():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication, QPushButton

    from behaveagent_cli.commands import COMMAND_ARGUMENT_OPTIONS
    from behaveagent_qt.widgets.discovery_dialog import DiscoveryConfigDialog
    from core._discovery.config import discovery_profile_summary
    from core.discovery import DISCOVERY_PROFILES

    app = QApplication.instance() or QApplication([])
    dialog = DiscoveryConfigDialog()
    for name, preset in DISCOVERY_PROFILES.items():
        summary = discovery_profile_summary(name)
        assert summary in dialog.profile_combo.toolTip()
        assert summary in COMMAND_ARGUMENT_OPTIONS[("discovery",)][name]
        label = dialog.profile_combo.itemText(dialog.profile_combo.findData(name))
        assert f"{preset['max_minutes'] / 60:g} h" in label
    assert not any(button.autoDefault() for button in dialog.findChildren(QPushButton))
    dialog.close()
    assert app is not None


# Checkpoints
# Discovery checkpoints tests.


@pytest.fixture
def completed_landscape(tmp_path):
    from core import discovery as discovery_module
    from core.discovery import DiscoveryConfig, start_discovery_run

    source_data = {
        "experiment_root": str(tmp_path / "source"),
        "analysis_context": {},
    }
    config = DiscoveryConfig(max_react_analyses=10, max_rounds=2)
    source = start_discovery_run(source_data, config, run_id="source-run")
    source["scope_map"] = {"domains": [{"id": "paired/movement"}]}
    source["observations"] = [
        {
            "id": "obs-1",
            "domain": "paired/movement",
            "observation": "A reproducible movement pattern was observed.",
            "evidence_status": "complete",
            "source_analysis_id": "survey-1",
            "artifact_ids": ["landscape-artifact"],
            "published_result_ids": ["landscape-result"],
        }
    ]
    source["landscape_findings"] = {
        "status": "complete",
        "breadth_gate": {"passed": True},
        "observation_ids": ["obs-1"],
        "artifact_ids": ["landscape-artifact"],
        "coverage_updates": [
            {
                "domain_id": "paired/movement",
                "status": "signal",
                "analysis_id": "survey-1",
            }
        ],
    }
    source["hypotheses"] = [{"id": "old-hypothesis"}]
    source["definitions"] = [{"term": "old definition"}]
    source["analysis_tasks"] = [{"id": "old-task"}]
    discovery_module._checkpoint_discovery_state(source)

    source_dir = tmp_path / "source" / "long_term_memory" / "discovery" / "source-run"
    (source_dir / "landscape_plan.json").write_text(
        json.dumps(
            [
                {
                    "id": "survey-1",
                    "status": "complete",
                    "attempts": 2,
                    "analysis_slots_used": 2,
                }
            ]
        ),
        encoding="utf-8",
    )
    checkpoint_dir = source_dir / "worker_checkpoints" / "landscape_survey-1"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "attempt-001.json").write_text(
        json.dumps(
            {
                "exports": {
                    "published_results": [
                        {
                            "id": "landscape-result",
                            "data": {"estimate": 1.25},
                        }
                    ],
                    "derived_artifacts": [
                        {
                            "id": "landscape-artifact",
                            "qa_status": "PARTIAL",
                            "qa_impact": "partial",
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    return source_dir, config


@pytest.mark.parametrize("external", [False, True])
def test_landscape_fork_preserves_active_inputs_and_video_metadata(tmp_path, completed_landscape, external):
    from core.experiment_data import register_data_file, register_video
    from core.experiments import ExperimentManager
    from core.session_runtime import load_session, save_session
    from tools.dev.prepare_discovery_landscape_fork import prepare_landscape_fork

    run_dir, _ = completed_landscape
    source = tmp_path / "source"
    analysis = ExperimentManager(tmp_path).build_analysis_context("source")
    data_dir = source / "data"
    (data_dir / "measurements.csv").write_text("different experiment", encoding="utf-8")
    selected = (tmp_path if external else data_dir / "batch") / "measurements.csv"
    selected.parent.mkdir(exist_ok=True)
    selected.write_text("selected dataset", encoding="utf-8")
    register_data_file(analysis, selected)
    video = source / "videos" / "recording.mp4"
    video.write_bytes(b"clip")
    register_video(analysis, video)
    save_session(source / "autosave.json", {"analysis_data": analysis})
    before = (source / "autosave.json").read_bytes()

    target, state = prepare_landscape_fork(
        experiments_dir=tmp_path,
        source_experiment="source",
        source_run_dir=run_dir,
        target_experiment="fork",
        excluded_definition_ids=["excluded"],
    )
    assert (source / "autosave.json").read_bytes() == before
    assert state["excluded_definition_ids"] == ["excluded"]
    assert state["landscape_import"]["analysis_slots_used"] == 2
    restored = load_session(target / "autosave.json")["analysis_data"]
    expected = selected if external else target / "data" / "batch" / "measurements.csv"
    assert Path(restored["active_data_path"]).read_text(encoding="utf-8") == "selected dataset"
    assert restored["active_data_path"] == str(expected)
    assert restored["analysis_context"]["data_files"][0]["path"] == str(expected)
    forked_video = target / "videos" / video.name
    assert restored["active_video_path"] == str(forked_video)
    assert restored["video_metadata"]["videos"][video.name]["path"] == str(forked_video)
    assert forked_video.samefile(video)


def test_landscape_fork_resets_downstream_state_and_accounts_source_slots_separately(
    tmp_path, completed_landscape
):
    from core.discovery import DiscoveryRunner, _director_evidence_context, start_discovery_from_landscape

    source_dir, config = completed_landscape
    target_data = {
        "experiment_root": str(tmp_path / "target"),
        "analysis_context": {},
    }
    forked = start_discovery_from_landscape(
        target_data,
        config,
        source_run_dir=source_dir,
        excluded_definition_ids=["old-grin-definition"],
        run_id="forked-run",
    )

    assert forked["hypotheses"] == []
    assert forked["definitions"] == []
    assert forked["analysis_tasks"] == []
    assert forked["theory_literature"] == []
    assert forked["theory_literature_complete"] is False
    assert forked["coverage_ledger"]["paired/movement"]["status"] == "signal"
    assert forked["landscape_import"]["analysis_slots_used"] == 2
    assert forked["excluded_definition_ids"] == ["old-grin-definition"]
    assert forked["status"] == "running"
    assert forked["active"] is False
    assert (
        target_data["analysis_context"]["derived_artifacts"]["landscape-artifact"]["qa_status"] == "PARTIAL"
    )

    runner = DiscoveryRunner(
        analysis_data=target_data,
        config=config,
        role_client=object(),
        analysis_runner=lambda *args, **kwargs: {},
    )
    resumed = runner._prepare_resume(forked)
    assert runner._analyses_used == 0
    assert runner._landscape_analyses_used == 2
    assert resumed["analysis_budget_usage"]["downstream"]["remaining"] == 10
    target_data["analysis_context"]["python_repl_results"] = []
    evidence = _director_evidence_context(
        resumed,
        target_data,
        [{"id": "h1", "origin_observation_ids": ["obs-1"]}],
    )
    assert evidence[0]["published_results"][0]["data"]["estimate"] == 1.25


def test_hypotheses_persist_immediately_after_generation_on_cancellation(tmp_path):
    from core.cancellation import ExecutionCancelled
    from core.discovery import (
        DISCOVERY_STATUS_CANCELLED,
        DiscoveryConfig,
        DiscoveryRunner,
    )

    class FakeRoleClient:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {
                            "id": "h1",
                            "claim": "Animals pause near the object.",
                            "priority": "high",
                        }
                    ]
                }
            if role == "analysis_planner":
                return {
                    "tasks": [
                        _analysis_task(
                            "h1-t1",
                            "h1",
                            "Do animals pause near the object?",
                            "Quantify animal-level pauses near the accepted object ROI.",
                        )
                    ]
                }
            raise AssertionError(f"cancelled round should not reach {role}")

    analysis_calls = []

    def analysis_runner(prompt, analysis_data, callbacks=None):
        analysis_calls.append(prompt)
        if len(analysis_calls) == 1:
            return {"summary": "structure", "artifact_ids": ["landscape-structure"]}
        raise ExecutionCancelled("Execution cancelled by user.")

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=2),
        role_client=FakeRoleClient(),
        analysis_runner=analysis_runner,
    )

    with pytest.raises(ExecutionCancelled):
        runner.run()

    state = analysis_data["discovery"]
    assert state["status"] == DISCOVERY_STATUS_CANCELLED
    assert [item["id"] for item in state["hypotheses"]] == ["h1"]
    run_dir = Path(state["run_dir"])
    assert [item["id"] for item in json.loads((run_dir / "hypotheses.json").read_text())] == ["h1"]
    assert [item["id"] for item in json.loads((run_dir / "state.json").read_text())["hypotheses"]] == ["h1"]
    saved_tasks = json.loads((run_dir / "analysis_tasks.json").read_text())
    assert saved_tasks[0]["id"] == "h1-t1"
    assert saved_tasks[0]["status"] == "partial"
    assert saved_tasks[0]["result"]["status"] == "partial"
    task_events = [
        json.loads(line) for line in (run_dir / "analysis_task_events.jsonl").read_text().splitlines()
    ]
    assert task_events[-1]["event"] == "interrupted"


def test_landscape_phase_checkpoints_recoverable_state(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    class FakeRoleClient:
        def invoke(self, role, payload):
            if role == "landscape_curator":
                return {"landscape_summary": "Broad survey completed.", "coverage_updates": []}
            raise AssertionError(f"unexpected role {role}")

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=1),
        role_client=FakeRoleClient(),
        analysis_runner=lambda prompt, data, callbacks=None: {
            "summary": "Broad survey completed.",
            "artifact_ids": ["landscape_table"],
            "published_result_ids": [],
        },
    )
    state = start_discovery_run(analysis_data, runner.config)
    state["scope_map"] = {"assays": []}
    state["coverage_ledger"] = {}

    assert runner._run_landscape_exploration(state) is True

    saved = json.loads((Path(state["run_dir"]) / "state.json").read_text())
    assert saved["status"] == "running"
    assert saved["landscape_findings"] == {}
    assert saved["landscape_curation_pending"] is True
    assert state["landscape_findings"]["artifact_ids"] == ["landscape_table"]


def test_resume_removes_legacy_unbound_landscape_observations(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1),
        role_client=object(),
    )
    state = start_discovery_run(analysis_data, runner.config)
    state["observations"] = [
        {"id": "legacy", "observation": "Unbound narrative."},
        {
            "id": "partial",
            "source_analysis_id": "landscape:partial",
            "evidence_status": "partial",
            "artifact_ids": ["partial_figure"],
        },
    ]
    state["blocked_reason"] = "stale failure from the previous attempt"

    resumed = runner._prepare_resume(state)

    assert resumed["blocked_reason"] == ""
    assert resumed["observations"] == []
    assert [item["id"] for item in resumed["provisional_landscape_notes"]] == ["partial"]


def test_resume_recovers_running_hypothesis_task_from_worker_checkpoint(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1),
        role_client=object(),
    )
    state = start_discovery_run(analysis_data, runner.config)
    state["hypotheses"] = [{"id": "h1", "claim": "Claim", "verdict": "undecided"}]
    task = _analysis_task("h1-t1", "h1", "Question?", "Method.")
    task.update({"status": "running", "attempts": 1})
    state["analysis_tasks"] = [task]
    checkpoint_dir = Path(state["run_dir"]) / "worker_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (checkpoint_dir / "h1-t1.json").write_text(
        json.dumps(
            {
                "summary": "Table completed before interruption.",
                "status": "partial",
                "artifact_ids": ["recovered-table"],
                "published_result_ids": ["recovered-result"],
                "exports": {
                    "derived_artifacts": [{"id": "recovered-table", "revision": 1}],
                    "published_results": [{"id": "recovered-result", "revision": 1}],
                },
            }
        ),
        encoding="utf-8",
    )

    resumed = runner._prepare_resume(state)

    recovered_task = resumed["analysis_tasks"][0]
    assert recovered_task["status"] == "partial"
    assert recovered_task["result"]["artifact_ids"] == ["recovered-table"]
    assert recovered_task["result"]["published_result_ids"] == ["recovered-result"]
    assert "recovered-table" in analysis_data["analysis_context"]["derived_artifacts"]
    assert [item["id"] for item in analysis_data["analysis_context"]["python_repl_results"]] == [
        "recovered-result"
    ]


def test_partial_runs_seed_carried_directions(tmp_path):
    from core.discovery import DiscoveryConfig, start_discovery_run

    analysis_data = {
        "experiment_root": str(tmp_path),
        "discovery": {
            "status": "partial",
            "next_directions": [
                {
                    "hypothesis_id": "h7",
                    "action": "confirm",
                    "priority": "high",
                    "reason": "finish uncertainty analysis",
                },
            ],
        },
    }

    state = start_discovery_run(
        analysis_data,
        DiscoveryConfig(
            max_rounds=1,
            max_react_analyses=1,
            dataset_memory=True,
        ),
    )

    assert state["carried_directions"]
    assert state["carried_directions"][0]["hypothesis_id"] == "h7"


def test_discovery_resume_continues_from_checkpoint(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner, start_discovery_run

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    config = DiscoveryConfig(max_rounds=3, max_react_analyses=8, literature_checks=0)
    crashed = start_discovery_run(analysis_data, config)
    crashed["rounds"] = [
        {"kind": "phenotype_landscape"},
        {"round": 1, "analyses": [], "status": "complete"},
    ]
    crashed["landscape_findings"] = {"summary": "seen", "surveys": [{"survey_id": "s1"}]}
    crashed["analysis_tasks"] = [
        {
            "id": "h1-t1",
            "hypothesis_ids": ["h1"],
            "status": "complete",
            "attempts": 1,
            "question": "q",
            "method": "m",
            "deliverables": ["d"],
            "success_criteria": ["s"],
            "depends_on": [],
            "task_type": "inferential",
            "priority": "high",
            "computational_cost": "low",
        },
        {
            "id": "h1-t2",
            "hypothesis_ids": ["h1"],
            "status": "running",
            "attempts": 1,
            "question": "q2",
            "method": "m",
            "deliverables": ["d"],
            "success_criteria": ["s"],
            "depends_on": [],
            "task_type": "inferential",
            "priority": "high",
            "computational_cost": "low",
        },
    ]

    executed = []

    def runner_fn(prompt, ad, callbacks=None, **kw):
        executed.append(prompt[:15])
        return {
            "summary": "done",
            "status": "success",
            "artifact_ids": ["resume-result"],
            "published_result_ids": [],
        }

    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=config,
        role_client=_ParallelRoles([_parallel_task("h2-t1", "h2")]),
        analysis_runner=runner_fn,
    )
    result = runner.run(resume_state=crashed)

    assert result["status"] in ("complete", "partial")
    assert all(not p.startswith("Phenotype landscape") for p in executed)
    rounds = [e for e in result["rounds"] if not e.get("kind")]
    assert [e["round"] for e in rounds] == [1, 2, 3]
    interrupted = next(t for t in result["analysis_tasks"] if t["id"] == "h1-t2")
    assert interrupted["status"] in ("failed", "complete")


def test_complete_attempt_checkpoint_wins_over_later_empty_retry(tmp_path):
    from core.discovery import _recover_worker_checkpoint

    run_dir = tmp_path / "run"
    attempt_dir = run_dir / "worker_checkpoints" / "h1-task"
    attempt_dir.mkdir(parents=True)
    (attempt_dir / "attempt-001.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "summary": "The first worker finished before its parent disconnected.",
                "artifact_ids": ["complete-table"],
                "published_result_ids": [],
            }
        ),
        encoding="utf-8",
    )
    (attempt_dir / "attempt-002.json").write_text(
        json.dumps(
            {
                "status": "timed_out",
                "summary": "A later retry failed before publishing anything.",
                "artifact_ids": [],
                "published_result_ids": [],
            }
        ),
        encoding="utf-8",
    )

    recovered = _recover_worker_checkpoint({"analysis_context": {}}, run_dir, "h1-task")

    assert recovered["status"] == "complete"
    assert recovered["artifact_ids"] == ["complete-table"]


# Runtime
# Discovery runtime tests.


def test_discovery_config_creates_durable_run_state(tmp_path):
    from core.discovery import DiscoveryConfig, start_discovery_run

    analysis_data = {"experiment_root": str(tmp_path)}
    config = DiscoveryConfig(
        goal="Find unexpected behavioral structure",
        max_rounds=0,
        max_minutes=0,
        max_react_analyses=0,
    )

    run_state = start_discovery_run(analysis_data, config)

    assert run_state["status"] == "running"
    assert run_state["config"]["max_rounds"] == 1
    assert run_state["config"]["max_minutes"] == 1
    assert run_state["config"]["max_react_analyses"] == 1
    assert "definition_mode" not in run_state["config"]
    assert analysis_data["discovery"]["run_id"] == run_state["run_id"]

    run_dir = tmp_path / "long_term_memory" / "discovery" / run_state["run_id"]
    assert run_dir.is_dir()
    assert json.loads((run_dir / "config.json").read_text())["goal"] == config.goal
    assert (run_dir / "rounds.jsonl").exists()
    for ledger_name in (
        "research_themes.json",
        "hypothesis_generation_rounds.json",
        "branch_requests.json",
        "evidence_ledger.json",
        "hypothesis_outcomes.json",
        "model_board.json",
    ):
        assert json.loads((run_dir / ledger_name).read_text()) == []
    saved_state = json.loads((run_dir / "state.json").read_text())
    assert saved_state["status"] == "running"
    assert saved_state["run_id"] == run_state["run_id"]


def test_start_discovery_run_resets_visual_budget_and_stale_definition_review(tmp_path):
    from core.discovery import DiscoveryConfig, start_discovery_run

    analysis_data = {
        "experiment_root": str(tmp_path),
        "discovery_budget_usage": {"visual_inspect_calls": 4},
        "pending_actions": {
            "discovery_operational_definition_review": {"run_id": "old-run"},
        },
    }

    start_discovery_run(analysis_data, DiscoveryConfig())

    assert analysis_data["discovery_budget_usage"] == {"visual_inspect_calls": 0}
    assert "discovery_operational_definition_review" not in analysis_data["pending_actions"]


def test_discovery_runner_failure_deactivates_run_and_records_reason(tmp_path, monkeypatch):
    from core import discovery as discovery_module
    from core.discovery import (
        DISCOVERY_STATUS_BLOCKED,
        DiscoveryConfig,
        DiscoveryRunner,
    )

    monkeypatch.setattr(discovery_module.time, "sleep", lambda seconds: None)

    class FailingRoleClient:
        def invoke(self, role, payload):
            raise RuntimeError("role model unavailable")

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=1),
        role_client=FailingRoleClient(),
    )

    with pytest.raises(RuntimeError):
        runner.run()

    discovery = analysis_data["discovery"]
    assert discovery["active"] is False
    assert discovery["status"] == DISCOVERY_STATUS_BLOCKED
    assert "role model unavailable" in discovery["blocked_reason"]


def test_discovery_runner_stops_before_role_calls_when_cancelled(tmp_path):
    from core.cancellation import (
        ExecutionCancelled,
        clear_current_cancel_event,
        set_current_cancel_event,
    )
    from core.discovery import (
        DISCOVERY_STATUS_CANCELLED,
        DiscoveryConfig,
        DiscoveryRunner,
    )

    class ForbiddenRoleClient:
        def invoke(self, role, payload):
            raise AssertionError("cancelled run should not invoke roles")

    cancel = threading.Event()
    cancel.set()
    set_current_cancel_event(cancel)
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=1),
        role_client=ForbiddenRoleClient(),
    )
    try:
        with pytest.raises(ExecutionCancelled):
            runner.run()
    finally:
        clear_current_cancel_event()

    assert analysis_data["discovery"]["active"] is False
    assert analysis_data["discovery"]["status"] == DISCOVERY_STATUS_CANCELLED


def test_discovery_runner_coordinates_roles_and_writes_report(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    calls = []

    class FakeRoleClient:
        def invoke(self, role, payload):
            calls.append((role, payload))
            if role == "operational_definitions":
                return {
                    "definitions": [
                        {
                            "term": "freezing",
                            "definition": "Count freezing as sustained near-zero body-center movement.",
                            "status": "accepted",
                        }
                    ]
                }
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {
                            "id": "h1",
                            "claim": "Animals may show early-session freezing.",
                            "priority": "high",
                        }
                    ]
                }
            if role == "analysis_planner":
                return {
                    "tasks": [
                        _analysis_task(
                            "h1-t1",
                            "h1",
                            "Does body-center speed support early-session freezing?",
                            "Summarize first-minute immobility at the animal level.",
                        )
                    ]
                }
            if role == "skeptic":
                return {"critiques": [{"target": "h1", "issue": "Check tracking dropouts."}]}
            if role == "director":
                return {
                    "direction_graph": {
                        "nodes": [{"id": "h1", "type": "hypothesis"}],
                        "edges": [{"source": "definition:freezing", "target": "h1", "type": "depends_on"}],
                    },
                    "next_directions": ["Validate immobility threshold visually."],
                    "evidence_updates": [
                        {
                            "hypothesis_id": "h1",
                            "direction": "supports",
                            "note": "The prespecified animal-level result supported the claim.",
                            "confidence": "medium",
                            "verdict": "supported",
                            "evidence_tier": "exploratory_same_data",
                        }
                    ],
                }
            if role == "synthesis":
                return {"report": "# Discovery Report\n\nHypothesis h1 remains provisional."}
            raise AssertionError(f"unexpected role {role}")

    def fake_analysis_runner(prompt, analysis_data, callbacks=None):
        analysis_data.setdefault("analysis_context", {}).setdefault("discovery_analysis_prompts", []).append(
            prompt
        )
        return {"summary": "analysis complete", "artifacts": ["plots/h1.png"]}

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(
            goal="Discover freezing patterns",
            max_rounds=1,
            max_react_analyses=2,
        ),
        role_client=FakeRoleClient(),
        analysis_runner=fake_analysis_runner,
    )

    result = runner.run()

    assert result["status"] == "complete"
    assert result["rounds"][0]["hypotheses"][0]["id"] == "h1"
    assert result["definitions"][0]["status"] == "frozen"
    assert "tested_by" in {edge["type"] for edge in result["direction_graph"]["edges"]}
    prompts = analysis_data["analysis_context"]["discovery_analysis_prompts"]
    assert prompts[0].startswith("Landscape phase: construct_breadth")
    assert len(prompts[1:]) == 1
    assert "Does body-center speed support early-session freezing?" in prompts[1]
    assert calls[0][0] == "scope_mapper"
    assert [role for role, _ in calls[:4]] == [
        "scope_mapper",
        "landscape_curator",
        "hypothesis",
        "operational_definitions",
    ]
    assert any(role == "analysis_planner" for role, _ in calls)
    assert calls[-1][0] == "synthesis"

    run_dir = tmp_path / "long_term_memory" / "discovery" / result["run_id"]
    assert (run_dir / "final_report.md").read_text().startswith("# Discovery Report")
    saved_edge_types = {
        edge["type"] for edge in json.loads((run_dir / "direction_graph.json").read_text())["edges"]
    }
    assert {"tested_by", "used_by"}.issubset(saved_edge_types)


class _RunDiscoveryFakeRoleClient:
    constructions: list[dict] = []

    def __init__(self, model_name=None, *, analysis_data=None, settings=None):
        type(self).constructions.append(
            {
                "role_setting": (settings or {}).get("discovery/role_reasoning_effort"),
                "analysis_effort": (analysis_data or {}).get("reasoning_effort"),
            }
        )

    def invoke(self, role, payload):
        if role == "operational_definitions":
            return {"definitions": []}
        if role == "hypothesis":
            return {
                "hypotheses": [
                    {
                        "id": "h1",
                        "claim": "Animals pause near the object.",
                        "analysis_prompt": "Quantify pauses near the object.",
                        "priority": "high",
                        "novelty": 3,
                    }
                ]
            }
        if role == "skeptic":
            return {"critiques": []}
        if role == "director":
            return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
        if role == "synthesis":
            return {"report": "# Discovery Report\n\nDone."}
        return {}


def test_run_discovery_overrides_analysis_effort_and_restores(tmp_path, monkeypatch):
    from core import agent_runtime
    from core.discovery import DiscoveryConfig

    _RunDiscoveryFakeRoleClient.constructions = []
    monkeypatch.setattr("core.discovery.DiscoveryRoleClient", _RunDiscoveryFakeRoleClient)
    observed = []
    observed_skill_settings = []
    observed_conversation_memory = []

    def fake_stream(messages, analysis_data, model, settings, callbacks=None, recursion_limit=400):
        observed.append(analysis_data.get("reasoning_effort"))
        observed_skill_settings.append(settings.get("skills/auto_enabled"))
        observed_conversation_memory.append(analysis_data.get("conversation_memory"))
        return iter(())

    outcome = agent_runtime.run_discovery(
        {
            "experiment_root": str(tmp_path),
            "analysis_context": {},
            "reasoning_effort": "high",
            "conversation_memory": {
                "checkpoint": {"summary": "Preserve outside Discovery only"},
            },
        },
        model="gpt-test",
        settings={
            "discovery/role_reasoning_effort": "high",
            "discovery/analysis_reasoning_effort": "medium",
        },
        config=DiscoveryConfig(
            goal="Explore pauses",
            max_rounds=1,
            max_react_analyses=2,
            parallel_analyses=1,
        ),
        stream_factory=fake_stream,
    )

    assert outcome.status == "partial"
    assert observed and set(observed) == {"medium"}
    assert _RunDiscoveryFakeRoleClient.constructions == [{"role_setting": "high", "analysis_effort": "high"}]
    assert outcome.analysis_data["reasoning_effort"] == "high"
    assert "_agent_prompt_profile" not in outcome.analysis_data
    assert observed_skill_settings and set(observed_skill_settings) == {False}
    assert observed_conversation_memory and all(value is None for value in observed_conversation_memory)
    assert outcome.analysis_data["conversation_memory"]["checkpoint"]["summary"] == (
        "Preserve outside Discovery only"
    )


def test_run_discovery_without_analysis_effort_setting_keeps_user_effort(tmp_path, monkeypatch):
    from core import agent_runtime
    from core.discovery import DiscoveryConfig

    _RunDiscoveryFakeRoleClient.constructions = []
    monkeypatch.setattr("core.discovery.DiscoveryRoleClient", _RunDiscoveryFakeRoleClient)
    observed = []

    def fake_stream(messages, analysis_data, model, settings, callbacks=None, recursion_limit=400):
        observed.append(analysis_data.get("reasoning_effort"))
        return iter(())

    outcome = agent_runtime.run_discovery(
        {
            "experiment_root": str(tmp_path),
            "analysis_context": {},
            "reasoning_effort": "high",
        },
        model="gpt-test",
        settings={},
        config=DiscoveryConfig(
            goal="Explore pauses",
            max_rounds=1,
            max_react_analyses=2,
            parallel_analyses=1,
        ),
        stream_factory=fake_stream,
    )

    assert outcome.status == "partial"
    assert observed and set(observed) == {"high"}
    assert outcome.analysis_data["reasoning_effort"] == "high"


def test_run_discovery_explicitly_resumes_partial_checkpoint(tmp_path, monkeypatch):
    from core import agent_runtime
    from core import discovery as discovery_module
    from core.discovery import DiscoveryConfig

    run_dir = tmp_path / "long_term_memory" / "discovery" / "partial-run"
    run_dir.mkdir(parents=True)
    checkpoint = {
        "run_id": "partial-run",
        "run_dir": str(run_dir.resolve()),
        "status": "partial",
        "active": False,
        "config": DiscoveryConfig(
            goal="Continue the exact run",
            max_rounds=1,
            max_react_analyses=1,
            parallel_analyses=1,
        ).to_dict(),
    }
    (run_dir / "state.json").write_text(json.dumps(checkpoint), encoding="utf-8")
    received_resume_states = []

    class FakeRunner:
        def __init__(self, **kwargs):
            pass

        def run(self, resume_state=None):
            received_resume_states.append(resume_state)
            return {
                **dict(resume_state or {}),
                "run_id": "partial-run",
                "status": "partial",
                "final_report_path": "",
            }

    monkeypatch.setattr(discovery_module, "DiscoveryRunner", FakeRunner)

    outcome = agent_runtime.run_discovery(
        {"experiment_root": str(tmp_path), "analysis_context": {}},
        model="gpt-test",
        settings={},
        config=DiscoveryConfig(
            goal="Continue the exact run",
            max_rounds=1,
            max_react_analyses=1,
            parallel_analyses=1,
        ),
        resume_run_dir=run_dir,
    )

    assert outcome.status == "partial"
    assert len(received_resume_states) == 1
    assert received_resume_states[0]["run_id"] == "partial-run"


def test_mechanical_failure_predicate_flags_only_mechanical_failures():
    from core.discovery import _mechanical_failure_summary

    assert _mechanical_failure_summary({"summary": "done", "error": "boom"}) == "boom"
    assert _mechanical_failure_summary({"summary": "partial output", "status": "error"}) == "partial output"
    assert "KeyError" in _mechanical_failure_summary({"summary": "Traceback: KeyError: 'zones'"})
    assert (
        _mechanical_failure_summary(
            {"summary": "No genotype effect; the difference is absent.", "status": "success"}
        )
        == ""
    )
    assert _mechanical_failure_summary({"summary": "No difference between groups."}) == ""
    assert _mechanical_failure_summary("plain text") == ""


def test_mechanical_analysis_failure_retried_once_with_error_context(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    class FakeRoleClient:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {
                            "id": "h1",
                            "claim": "Speed drops in the first minute.",
                            "priority": "high",
                        }
                    ]
                }
            if role == "analysis_planner":
                return {
                    "tasks": [
                        _analysis_task(
                            "h1-t1",
                            "h1",
                            "Does speed drop in the first minute?",
                            "Estimate one animal-level early-speed contrast.",
                        )
                    ]
                }
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
            if role == "synthesis":
                return {"report": "# Discovery Report", "established_findings": []}
            raise AssertionError(f"unexpected role {role}")

    prompts = []

    def analysis_runner(prompt, analysis_data, callbacks=None):
        prompts.append(prompt)
        if prompt.startswith("Landscape phase:"):
            return {
                "summary": "structure ok",
                "artifact_ids": ["landscape-structure"],
            }
        if len(prompts) == 2:
            return {
                "summary": "Analysis FAILED: KeyError: 'arena' while loading the geometry schema",
                "artifacts": [],
            }
        return {"summary": "Retry still hit a TypeError in the loader", "artifacts": []}

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=2),
        role_client=FakeRoleClient(),
        analysis_runner=analysis_runner,
    )

    result = runner.run()

    assert len(prompts) == 3
    assert "Does speed drop in the first minute?" in prompts[1]
    assert prompts[2].startswith(prompts[1])
    assert "The previous attempt failed with: Analysis FAILED: KeyError: 'arena'" in prompts[2]
    assert "Repair only that mechanical issue" in prompts[2]
    entry = result["rounds"][0]["analyses"][0]
    assert entry["retried_after_failure"] == (
        "Analysis FAILED: KeyError: 'arena' while loading the geometry schema"
    )
    assert entry["result"]["summary"] == "Retry still hit a TypeError in the loader"
    # The failed task and its bounded retry consume two downstream slots.
    assert runner._analyses_used == 2


def test_scientific_null_result_is_not_retried(tmp_path):
    from core.discovery import DiscoveryConfig, DiscoveryRunner

    class FakeRoleClient:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {
                    "hypotheses": [
                        {
                            "id": "h1",
                            "claim": "Speed drops in the first minute.",
                            "priority": "high",
                        }
                    ]
                }
            if role == "analysis_planner":
                return {
                    "tasks": [
                        _analysis_task(
                            "h1-t1",
                            "h1",
                            "Does speed drop in the first minute?",
                            "Estimate one animal-level early-speed contrast.",
                        )
                    ]
                }
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
            if role == "synthesis":
                return {"report": "# Discovery Report", "established_findings": []}
            raise AssertionError(f"unexpected role {role}")

    prompts = []

    def analysis_runner(prompt, analysis_data, callbacks=None):
        prompts.append(prompt)
        if prompt.startswith("Landscape phase:"):
            return {
                "summary": "structure ok",
                "artifact_ids": ["landscape-structure"],
            }
        return {
            "summary": "No genotype difference in early-session speed; the effect is absent.",
            "artifacts": [],
        }

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    result = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=1, max_react_analyses=1),
        role_client=FakeRoleClient(),
        analysis_runner=analysis_runner,
    ).run()

    assert len(prompts) == 2
    assert "Does speed drop in the first minute?" in prompts[1]
    assert "retried_after_failure" not in result["rounds"][0]["analyses"][0]


def test_discovery_runtime_detects_created_and_revised_durable_results():
    from core.agent_runtime import (
        _discovery_durable_updates,
        _discovery_durable_versions,
    )

    analysis_data = {
        "analysis_context": {
            "derived_artifacts": {
                "a": {"id": "a", "revision": 1, "updated_at": "t1"},
            },
            "python_repl_results": [
                {"id": "r", "revision": 1, "updated_at": "t1"},
            ],
        }
    }
    before = _discovery_durable_versions(analysis_data)
    analysis_data["analysis_context"]["derived_artifacts"].update(
        {
            "a": {"id": "a", "revision": 2, "updated_at": "t2"},
            "b": {"id": "b", "revision": 1, "updated_at": "t2"},
        }
    )
    analysis_data["analysis_context"]["python_repl_results"].extend(
        [
            {"id": "r", "revision": 2, "updated_at": "t2"},
            {"id": "s", "revision": 1, "updated_at": "t2"},
        ]
    )

    updates = _discovery_durable_updates(
        before,
        _discovery_durable_versions(analysis_data),
    )

    assert updates == {
        "artifact_ids": ["a", "b"],
        "published_result_ids": ["r", "s"],
    }


def test_discovery_task_completion_survives_ledger_replacement(tmp_path):
    import json as json_module

    from core.discovery import DiscoveryConfig, DiscoveryRunner

    def _task(tid, hyp, deps):
        return {
            "id": tid,
            "hypothesis_ids": [hyp],
            "question": f"q {tid}",
            "method": "m",
            "deliverables": ["d"],
            "success_criteria": ["s"],
            "depends_on": deps,
            "task_type": "inferential",
            "priority": "high",
            "computational_cost": "low",
            "decision_contract": _resolvable_decision_contract(),
        }

    class FakeRoles:
        def invoke(self, role, payload):
            if role == "operational_definitions":
                return {"definitions": []}
            if role == "hypothesis":
                return {"hypotheses": [{"id": "h1", "claim": "one"}]}
            if role == "analysis_planner":
                return {"tasks": [_task("h1-t1", "h1", []), _task("h1-t2", "h1", ["h1-t1"])]}
            if role == "skeptic":
                return {"critiques": []}
            if role == "director":
                return {"direction_graph": {"nodes": [], "edges": []}, "next_directions": []}
            if role == "synthesis":
                return {"report": "# R", "established_findings": []}
            return {}

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}

    def ledger_replacing_runner(prompt, current_analysis_data, callbacks=None, **kwargs):
        discovery = current_analysis_data.get("discovery")
        if isinstance(discovery, dict) and discovery.get("analysis_tasks"):
            discovery["analysis_tasks"] = json_module.loads(json_module.dumps(discovery["analysis_tasks"]))
        return {
            "summary": "done",
            "status": "success",
            "artifact_ids": ["result"],
            "published_result_ids": [],
        }

    runner = DiscoveryRunner(
        analysis_data=analysis_data,
        config=DiscoveryConfig(max_rounds=2, max_react_analyses=6, literature_checks=0),
        role_client=FakeRoles(),
        analysis_runner=ledger_replacing_runner,
    )

    result = runner.run()

    statuses = {t["id"]: t.get("status") for t in result.get("analysis_tasks", [])}
    assert statuses == {"h1-t1": "complete", "h1-t2": "complete"}
