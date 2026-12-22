"""Settings, library and anchor review dialogs."""

from __future__ import annotations

import json
import os
from unittest.mock import Mock

import numpy as np
import pytest
from PyQt6.QtCore import QCoreApplication, QEvent, QPointF
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QApplication, QDialog

from behaveagent_qt.main_window import MainWindow
from behaveagent_qt.widgets import skills_dialog
from behaveagent_qt.widgets.anchor_review_dialog import AnchorReviewDialog, ReviewPointItem
from core.skill_library import save_skill

# Settings


_APP = QApplication.instance() or QApplication([])


class _FakeSettings:
    def __init__(self, values: dict | None = None):
        self.values = dict(values or {})

    def get(self, key: str, default=None):
        return self.values.get(key, default)

    def set(self, key: str, value):
        self.values[key] = value

    def sync(self):
        pass

    def get_available_models(self):
        return [
            ("OpenAI", "gpt-5.6-sol"),
            ("OpenAI", "gpt-5.6-terra"),
            ("OpenAI", "gpt-5.6-luna"),
            ("OpenAI", "gpt-test"),
        ]

    def get_available_codex_models(self):
        return [
            "gpt-5.6-sol",
            "gpt-5.6-terra",
            "gpt-5.6-luna",
            "codex-test-model",
        ]

    def get_model_option(self):
        return self.values.get("model/current", "gpt-test")

    def set_model_option(self, model: str):
        self.values["model/current"] = model

    def update_default_model_in_config(self, model: str, display_text: str = ""):
        return None

    def update_config_env_values(self, values: dict[str, str]):
        return set(values)


def _select_backend(dialog, backend: str) -> None:
    idx = dialog.grounding_backend_combo.findData(backend)
    assert idx >= 0
    dialog.grounding_backend_combo.setCurrentIndex(idx)


def test_missing_key_dialog_saves_only_supplied_keys_and_activates_them(monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QDialog, QLineEdit

    from behaveagent_qt.widgets.settings_dialog import ApiKeyDialog
    from core.llm import missing_model_api_key
    from core.runtime_settings import update_config_env_values

    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "inherited")
    path = tmp_path / "config.env"
    path.write_text("EXISTING=keep\n", encoding="utf-8")
    settings = _FakeSettings()
    monkeypatch.setattr(
        settings,
        "update_config_env_values",
        lambda values: update_config_env_values(values, config_path=path),
    )
    dialog = ApiKeyDialog(None, settings, "openai")
    assert "anthropic" not in dialog.fields
    assert all(edit.echoMode() == QLineEdit.EchoMode.Password for edit in dialog.fields.values())
    assert not any(edit.text() for edit in dialog.fields.values())
    assert not dialog.save_button.isEnabled()
    dialog.fields["google"].setText("optional")
    dialog.fields["openai"].setText("   ")
    assert not dialog.save_button.isEnabled()
    dialog.fields["openai"].setText("  supplied  ")
    dialog.save_button.click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert missing_model_api_key("gpt-5.6-sol") is None
    assert os.environ["GOOGLE_API_KEY"] == "optional"
    assert set(path.read_text().splitlines()) == {
        "EXISTING=keep",
        'OPENAI_API_KEY="supplied"',
        'GOOGLE_API_KEY="optional"',
    }
    assert path.stat().st_mode & 0o077 == 0
    assert settings.values == {}


def test_missing_key_dialog_stays_open_on_save_error_and_allows_cancel(monkeypatch):
    from PyQt6.QtWidgets import QDialog, QMessageBox

    from behaveagent_qt.widgets.settings_dialog import ApiKeyDialog

    def fail(_updates):
        raise OSError("private diagnostic")

    settings = _FakeSettings()
    monkeypatch.setattr(settings, "update_config_env_values", fail)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    dialog = ApiKeyDialog(None, settings, "google")
    dialog.show()
    dialog.fields["google"].setText("private input")
    dialog.save_button.click()
    assert warnings and "private" not in warnings[0]
    assert dialog.isVisible()
    dialog.reject()
    assert dialog.result() == QDialog.DialogCode.Rejected


def test_model_key_dialog_skips_codex_and_configured_direct_api(monkeypatch):
    window = MainWindow.__new__(MainWindow)
    window.settings = _FakeSettings({"agent/runtime": "codex_subscription"})
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert window._ensure_model_credentials()
    window.settings.set("agent/runtime", "direct_api")
    monkeypatch.setenv("OPENAI_API_KEY", "provided")
    assert window._ensure_model_credentials()


def test_missing_key_before_discovery_can_be_cancelled_without_starting_a_worker(monkeypatch):
    from PyQt6.QtWidgets import QDialog, QMainWindow

    from behaveagent_qt.widgets.settings_dialog import ApiKeyDialog

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    window = MainWindow.__new__(MainWindow)
    QMainWindow.__init__(window)
    window.settings = _FakeSettings()
    window._handling_anchor_review = False
    prompts = []

    def cancel(dialog):
        assert window._modal_config_dialog_open
        prompts.append((dialog.provider, dialog.save_button.text()))
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ApiKeyDialog, "exec", cancel)
    window._open_discovery_mode_dialog()
    assert prompts == [("openai", "Save and continue")]
    assert not window._modal_config_dialog_open
    window.deleteLater()


def test_only_edited_api_keys_are_written_to_local_settings(monkeypatch):
    from behaveagent_qt.widgets.settings_dialog import SettingsDialog

    monkeypatch.setenv("GOOGLE_API_KEY", "from-shell")
    monkeypatch.setenv("OPENAI_API_KEY", "another-value")
    settings = _FakeSettings()
    writes = []
    monkeypatch.setattr(settings, "update_config_env_values", writes.append)
    dialog = SettingsDialog(settings=settings)
    dialog.review_anchors_checkbox.toggle()
    assert dialog._save_settings()
    assert writes == []
    dialog.google_key_edit.setText("updated")
    assert dialog._save_settings()
    assert writes == [{"GOOGLE_API_KEY": "updated"}]
    dialog.google_key_edit.clear()
    assert dialog._save_settings()
    assert writes[-1] == {"GOOGLE_API_KEY": ""}


def test_settings_dialog_loads_and_saves_shared_agent_runtime(monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from behaveagent_qt.widgets.settings_dialog import SettingsDialog

    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)
    settings = _FakeSettings(
        {
            "agent/runtime": "codex_subscription",
            "codex/model": "codex-test-model",
        }
    )
    dialog = SettingsDialog(settings=settings)

    assert dialog.agent_runtime_combo.currentData() == "codex_subscription"
    assert dialog.codex_model_edit.text() == "codex-test-model"

    direct_index = dialog.agent_runtime_combo.findData("direct_api")
    dialog.agent_runtime_combo.setCurrentIndex(direct_index)
    dialog.codex_model_edit.setText("")
    dialog._save_settings()

    assert settings.values["agent/runtime"] == "direct_api"
    assert settings.values["codex/model"] == ""


def test_settings_dialog_lists_and_saves_gpt_56_for_both_runtimes(monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from behaveagent_qt.widgets.settings_dialog import SettingsDialog

    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)
    settings = _FakeSettings({"model/current": "gpt-test", "codex/model": ""})
    dialog = SettingsDialog(settings=settings)

    expected = {"gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"}
    direct_models = {
        str(dialog.model_combo.itemData(index) or "") for index in range(dialog.model_combo.count())
    }
    codex_models = {
        str(dialog.codex_model_combo.itemData(index) or "")
        for index in range(dialog.codex_model_combo.count())
    }
    assert expected <= direct_models
    assert expected <= codex_models

    dialog.model_combo.setCurrentIndex(dialog.model_combo.findData("gpt-5.6-terra"))
    dialog.codex_model_combo.setCurrentIndex(dialog.codex_model_combo.findData("gpt-5.6-luna"))
    dialog._save_settings()

    assert settings.values["model/current"] == "gpt-5.6-terra"
    assert settings.values["codex/model"] == "gpt-5.6-luna"


def test_settings_dialog_round_trips_custom_agent_model(monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from behaveagent_qt.widgets.settings_dialog import SettingsDialog

    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)
    settings = _FakeSettings({"model/current": "ollama:llama3", "codex/model": ""})
    dialog = SettingsDialog(settings=settings)

    assert dialog.model_combo.currentData() == "ollama:llama3"
    assert dialog.model_combo.currentText() == "ollama:llama3"

    dialog._save_settings()

    assert settings.values["model/current"] == "ollama:llama3"


def test_settings_dialog_saves_model_typed_over_a_selection(monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from behaveagent_qt.widgets.settings_dialog import SettingsDialog

    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)
    settings = _FakeSettings({"model/current": "gpt-test", "codex/model": ""})
    dialog = SettingsDialog(settings=settings)

    dialog.model_combo.setCurrentIndex(dialog.model_combo.findData("gpt-5.6-sol"))
    dialog.model_combo.setEditText("my-custom-model")
    dialog._save_settings()

    assert settings.values["model/current"] == "my-custom-model"


def test_settings_dialog_keeps_typed_ollama_model_prefix(monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from behaveagent_qt.widgets.settings_dialog import SettingsDialog

    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)
    settings = _FakeSettings({"model/current": "gpt-test", "codex/model": ""})
    dialog = SettingsDialog(settings=settings)

    dialog.model_combo.setEditText("ollama:llama3")
    dialog._save_settings()

    assert settings.values["model/current"] == "ollama:llama3"


def test_settings_dialog_strips_typed_provider_display_prefix(monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from behaveagent_qt.widgets.settings_dialog import SettingsDialog

    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)
    settings = _FakeSettings({"model/current": "gpt-test", "codex/model": ""})
    dialog = SettingsDialog(settings=settings)

    dialog.model_combo.setEditText("OpenAI: gpt-custom")
    dialog._save_settings()

    assert settings.values["model/current"] == "gpt-custom"


def test_settings_dialog_disables_grounding_superres_for_paintpoint():
    from behaveagent_qt.widgets.settings_dialog import SettingsDialog

    dialog = SettingsDialog(
        settings=_FakeSettings(
            {
                "tracking/grounding_backend": "paintpoint",
                "tracking/use_superresolution_for_grounding": True,
            }
        )
    )

    assert dialog.grounding_backend_combo.currentData() == "paintpoint"
    assert dialog.grounding_superres_checkbox.isChecked() is True
    assert dialog.grounding_superres_checkbox.isEnabled() is False
    assert dialog.grounding_superres_scale_combo.isEnabled() is False

    _select_backend(dialog, "seedvl")

    assert dialog.grounding_superres_checkbox.isEnabled() is True
    assert dialog.grounding_superres_checkbox.isChecked() is True
    assert dialog.grounding_superres_scale_combo.isEnabled() is True
    dialog.grounding_superres_checkbox.setChecked(False)
    assert dialog.grounding_superres_scale_combo.isEnabled() is False


def test_settings_dialog_preserves_grounding_superres_when_saving_under_paintpoint(
    monkeypatch,
):
    from PyQt6.QtWidgets import QMessageBox

    from behaveagent_qt.widgets.settings_dialog import SettingsDialog

    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)

    settings = _FakeSettings(
        {
            "tracking/grounding_backend": "seedvl",
            "tracking/use_superresolution_for_grounding": True,
        }
    )
    dialog = SettingsDialog(settings=settings)
    _select_backend(dialog, "paintpoint")

    dialog._save_settings()

    assert settings.values["tracking/grounding_backend"] == "paintpoint"
    assert settings.values["tracking/use_superresolution_for_grounding"] is True


def test_settings_dialog_loads_and_saves_refinement_inference_stride(monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from behaveagent_qt.widgets.settings_dialog import SettingsDialog

    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)

    settings = _FakeSettings(
        {
            "tracking/iterative_refinement_enabled": True,
            "tracking/iterative_refinement_inference_stride": 10,
        }
    )
    dialog = SettingsDialog(settings=settings)

    assert dialog.iterative_refinement_inference_stride_spinbox.isEnabled() is True
    assert dialog.iterative_refinement_inference_stride_spinbox.value() == 10

    dialog.iterative_refinement_inference_stride_spinbox.setValue(5)
    dialog._save_settings()

    assert settings.values["tracking/iterative_refinement_inference_stride"] == 5


def test_settings_dialog_shows_and_saves_paintpoint_direct_bbox_option(monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from behaveagent_qt.widgets.settings_dialog import SettingsDialog

    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)

    settings = _FakeSettings(
        {
            "tracking/grounding_backend": "seedvl",
            "tracking/paintpoint_use_direct_bbox_localization": True,
        }
    )
    dialog = SettingsDialog(settings=settings)

    assert dialog.paintpoint_grounding_group.isHidden() is True

    _select_backend(dialog, "paintpoint")

    assert dialog.paintpoint_grounding_group.isHidden() is False
    assert dialog.paintpoint_direct_bbox_checkbox.isChecked() is True
    tooltip = dialog.paintpoint_direct_bbox_checkbox.toolTip().lower()
    assert "cheaper" in tooltip
    assert "test" in tooltip
    assert "small" in tooltip

    dialog.paintpoint_direct_bbox_checkbox.setChecked(False)
    dialog._save_settings()

    assert settings.values["tracking/grounding_backend"] == "paintpoint"
    assert settings.values["tracking/paintpoint_use_direct_bbox_localization"] is False


def test_settings_dialog_shows_and_saves_paintpoint_manual_examples(monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from behaveagent_qt.widgets.settings_dialog import SettingsDialog

    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)

    settings = _FakeSettings(
        {
            "tracking/grounding_backend": "seedvl",
            "tracking/paintpoint_use_manual_examples": True,
            "tracking/paintpoint_manual_example_count": 3,
        }
    )
    dialog = SettingsDialog(settings=settings)

    assert dialog.paintpoint_grounding_group.isHidden() is True

    _select_backend(dialog, "paintpoint")

    assert dialog.paintpoint_grounding_group.isHidden() is False
    assert dialog.paintpoint_manual_examples_checkbox.isChecked() is True
    assert dialog.paintpoint_manual_example_count_spinbox.value() == 3
    assert dialog.paintpoint_manual_example_count_spinbox.isEnabled() is True
    tooltip = dialog.paintpoint_manual_examples_checkbox.toolTip().lower()
    assert "manually labeled" in tooltip
    assert "crop-matched" in tooltip
    assert "dot-overlaid" in tooltip
    assert "green-screen" in tooltip

    dialog.paintpoint_manual_examples_checkbox.setChecked(False)
    dialog._save_settings()

    assert settings.values["tracking/grounding_backend"] == "paintpoint"
    assert settings.values["tracking/paintpoint_use_manual_examples"] is False
    assert settings.values["tracking/paintpoint_manual_example_count"] == 3


class _FakeQSettings:
    def __init__(self, values: dict):
        self.values = dict(values)
        self.sync_count = 0

    def contains(self, key: str):
        return key in self.values

    def value(self, key: str, default=None, type=None):
        value = self.values.get(key, default)
        if type is bool:
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return bool(value)
        if type is int:
            return int(value)
        if type is str:
            return str(value)
        return value

    def setValue(self, key: str, value):
        self.values[key] = value

    def allKeys(self):
        return list(self.values)

    def remove(self, key: str):
        self.values.pop(key, None)

    def sync(self):
        self.sync_count += 1


def test_settings_keep_stored_superres_but_export_it_disabled_for_paintpoint():
    from behaveagent_qt.utils.settings import Settings

    settings = Settings.__new__(Settings)
    settings.qsettings = _FakeQSettings(
        {
            "tracking/grounding_backend": "paintpoint",
            "tracking/use_superresolution_for_grounding": True,
        }
    )

    assert settings.get("tracking/use_superresolution_for_grounding", False) is True
    tracking = settings.get_tracking_settings()
    assert tracking["grounding_backend"] == "paintpoint"
    assert tracking["use_superresolution_for_grounding"] is False


def test_settings_exports_paintpoint_direct_bbox_only_for_paintpoint():
    from behaveagent_qt.utils.settings import Settings

    settings = Settings.__new__(Settings)
    settings.qsettings = _FakeQSettings(
        {
            "tracking/grounding_backend": "paintpoint",
            "tracking/paintpoint_use_direct_bbox_localization": True,
        }
    )

    tracking = settings.get_tracking_settings()

    assert tracking["grounding_backend"] == "paintpoint"
    assert tracking["paintpoint_use_direct_bbox_localization"] is True

    settings.qsettings.values["tracking/grounding_backend"] = "seedvl"

    tracking = settings.get_tracking_settings()

    assert tracking["grounding_backend"] == "seedvl"
    assert tracking["paintpoint_use_direct_bbox_localization"] is False


def test_settings_exports_paintpoint_manual_examples_only_for_paintpoint():
    from behaveagent_qt.utils.settings import Settings

    settings = Settings.__new__(Settings)
    settings.qsettings = _FakeQSettings(
        {
            "tracking/grounding_backend": "paintpoint",
            "tracking/paintpoint_use_manual_examples": True,
            "tracking/paintpoint_manual_example_count": 4,
        }
    )

    tracking = settings.get_tracking_settings()

    assert tracking["grounding_backend"] == "paintpoint"
    assert tracking["paintpoint_use_manual_examples"] is True
    assert tracking["paintpoint_manual_example_count"] == 4

    settings.qsettings.values["tracking/grounding_backend"] = "seedvl"

    tracking = settings.get_tracking_settings()

    assert tracking["grounding_backend"] == "seedvl"
    assert tracking["paintpoint_use_manual_examples"] is False
    assert tracking["paintpoint_manual_example_count"] == 4


def test_gui_settings_migrate_to_shared_store_without_overwriting_cli_values(
    tmp_path,
):
    from behaveagent_qt.utils.settings import Settings
    from core.runtime_settings import JsonSettingsStore

    qsettings = _FakeQSettings(
        {
            "window/maximized": True,
            "tracking/target_anchor_count": "70",
            "reasoning/effort": "high",
            "skills/max_active": 3,
        }
    )
    shared = JsonSettingsStore(tmp_path / "settings.json")
    shared.set("tracking/target_anchor_count", 95)

    settings = Settings(qsettings=qsettings, global_store=shared)

    assert settings.get("tracking/target_anchor_count") == 95
    assert settings.get("reasoning/effort") == "high"
    assert settings.get("skills/max_active") == 1
    assert settings.get("window/maximized", False) is True
    assert "tracking/target_anchor_count" not in qsettings.values
    assert "reasoning/effort" not in qsettings.values
    assert qsettings.values["settings_migrations/shared_json_v1"] is True
    reloaded = JsonSettingsStore(tmp_path / "settings.json")
    assert reloaded.get("tracking/target_anchor_count") == 95
    assert reloaded.get("reasoning/effort") == "high"


def test_legacy_migration_keeps_unparseable_values_in_qsettings(tmp_path):
    from behaveagent_qt.utils.settings import Settings
    from core.runtime_settings import JsonSettingsStore

    qsettings = _FakeQSettings(
        {
            "tracking/target_anchor_count": "garbage",
            "reasoning/effort": "high",
        }
    )
    shared = JsonSettingsStore(tmp_path / "settings.json")

    Settings(qsettings=qsettings, global_store=shared)

    assert qsettings.values["tracking/target_anchor_count"] == "garbage"
    assert not shared.contains("tracking/target_anchor_count")
    assert "reasoning/effort" not in qsettings.values
    assert shared.get("reasoning/effort") == "high"


def test_relative_workspace_paths_resolve_against_repo_root(tmp_path):
    from pathlib import Path

    import behaveagent_qt.utils.settings as settings_module

    repo_root = Path(settings_module.__file__).resolve().parents[2]
    resolved = settings_module.resolve_workspace_path("conversation_histories")
    assert resolved == str(repo_root / "conversation_histories")

    absolute = tmp_path / "sessions"
    assert settings_module.resolve_workspace_path(str(absolute)) == str(absolute)


def test_gui_and_cli_share_updates_and_seed_vl_is_grounding_only(tmp_path):
    from behaveagent_qt.utils.settings import Settings
    from core.runtime_settings import JsonSettingsStore

    qsettings = _FakeQSettings(
        {
            "model/current": "seed-vl-1-5-pro",
        }
    )
    settings_path = tmp_path / "settings.json"
    settings = Settings(
        qsettings=qsettings,
        global_store=JsonSettingsStore(settings_path),
    )

    settings.set("discovery/max_rounds", 7)

    cli_store = JsonSettingsStore(settings_path)
    assert cli_store.get("discovery/max_rounds") == 7
    assert settings.get_model_option() == settings.get("model/openai")
    assert all(
        "seed" not in f"{provider} {model}".lower() for provider, model in settings.get_available_models()
    )
    assert {
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
    } <= {model for _provider, model in settings.get_available_models()}
    assert settings.get_available_codex_models()[:3] == [
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
    ]
    with pytest.raises(ValueError, match="visual-grounding backend"):
        settings.set_model_option("seed-vl-1-5-pro")


# Libraries
# Exercise the library panels without writing to the user's settings or skill folders.


@pytest.fixture
def dialog(tmp_path):
    app = QApplication.instance() or QApplication([])
    paths = {
        f"paths/{name}": str(tmp_path / name) for name in ("skills", "protocols", "operational_definitions")
    }
    for label in ("A", "B"):
        save_skill(skills_dir=paths["paths/skills"], title=label, content=f"Read {label}")
    window = skills_dialog.SkillsDialog(settings=paths)
    yield window
    window.close()
    window.deleteLater()
    app.processEvents()


def test_library_selection_survives_reordering_and_drives_the_preview(dialog):
    panel = dialog.library_panel
    skills = sorted(panel.skills, key=lambda record: record["title"])
    panel.set_skills(skills, selected_path=skills[-1]["file_path"])
    assert panel.selected_skill() == skills[-1]
    panel.set_skills(list(reversed(skills)), selected_path=panel.selected_path())
    assert panel.selected_skill() == skills[-1]
    assert skills[-1]["content"] in panel.preview.toPlainText()
    callback = Mock()
    panel.set_double_click_callback(callback)
    panel.skills_list.itemDoubleClicked.emit(panel.skills_list.currentItem())
    callback.assert_called_once_with()
    panel.set_skills([])
    assert panel.selected_skill() is None
    assert not dialog.library_edit_button.isEnabled()


def test_cancelled_library_editors_are_released(dialog, monkeypatch):
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.DialogCode.Rejected)
    dialog._edit_library_skill()
    dialog._create_definition()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not dialog.findChildren(skills_dialog.SkillEditorDialog)
    assert not dialog.findChildren(skills_dialog.OperationalDefinitionEditorDialog)


def test_failed_skill_save_reports_error_and_preserves_library(dialog, monkeypatch):
    def accept(editor):
        editor.skill_data = {"title": "Example", "content": "test"}
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(skills_dialog.SkillEditorDialog, "exec", accept)
    monkeypatch.setattr(skills_dialog, "save_skill", Mock(side_effect=OSError("disk full")))
    error = Mock()
    monkeypatch.setattr(skills_dialog.QMessageBox, "critical", error)
    updated = Mock()
    dialog.skills_updated.connect(updated)
    previous = dialog.library_panel.selected_path()
    dialog._edit_library_skill()
    assert dialog.library_panel.selected_path() == previous
    updated.assert_not_called()
    assert "disk full" in str(error.call_args)


def test_edited_skill_keeps_selection_and_updates_preview(dialog, monkeypatch):
    panel = dialog.library_panel
    path = panel.selected_path()

    def edit(editor):
        editor.content_edit.setPlainText("Revised instructions")
        editor._save()
        return editor.result()

    monkeypatch.setattr(skills_dialog.SkillEditorDialog, "exec", edit)
    updated = Mock()
    dialog.skills_updated.connect(updated)
    dialog._edit_library_skill()
    updated.assert_called_once_with()
    assert panel.selected_path() == path
    assert "Revised instructions" in panel.preview.toPlainText()


# Anchor review


def _app():
    global _APP
    _APP = QApplication.instance() or QApplication([])
    return _APP


def _dialog(tmp_path, monkeypatch, coords, labels=("nose", "ear1", "ear2"), frame_indices=None):
    _app()
    path = tmp_path / "anchors.npy"
    np.save(path, np.asarray(coords, dtype=np.float32))
    if frame_indices is None:
        frame_indices = list(range(np.asarray(coords).shape[0]))

    def fake_load_sampled_frames(self):
        return [np.zeros((80, 100, 3), dtype=np.uint8) for _ in frame_indices]

    monkeypatch.setattr(AnchorReviewDialog, "_load_sampled_frames", fake_load_sampled_frames)
    return AnchorReviewDialog(
        video_path=str(tmp_path / "fake.mp4"),
        frame_indices=frame_indices,
        label_order=list(labels),
        anchor_coords_path=str(path),
    )


def test_review_point_marker_uses_screen_space_hit_area():
    item = ReviewPointItem("ear1", QColor(255, 0, 0), radius=7.0)

    assert item.flags() & item.GraphicsItemFlag.ItemIgnoresTransformations
    assert item.hit_radius <= 7.0


def test_manual_placement_advances_to_next_missing_keypoint(tmp_path, monkeypatch):
    dialog = _dialog(tmp_path, monkeypatch, np.full((1, 6), np.nan, dtype=np.float32))

    assert dialog.active_label_combo.currentText() == "nose"
    dialog.place_or_move_active_label(10, 20)

    assert dialog.active_label_combo.currentText() == "ear1"


def test_frame_change_selects_first_missing_keypoint_when_current_is_labeled(tmp_path, monkeypatch):
    coords = np.array(
        [
            [1, 1, 2, 2, 3, 3],
            [10, 10, np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    dialog = _dialog(tmp_path, monkeypatch, coords)

    assert dialog.active_label_combo.currentText() == "nose"
    dialog.next_frame()

    assert dialog.active_label_combo.currentText() == "ear1"


def test_deleting_point_makes_deleted_keypoint_active(tmp_path, monkeypatch):
    coords = np.array([[10, 10, 20, 20, np.nan, np.nan]], dtype=np.float32)
    dialog = _dialog(tmp_path, monkeypatch, coords)
    dialog.set_active_label("ear2")

    dialog.delete_nearest_point(20, 20)

    assert dialog.active_label_combo.currentText() == "ear1"


def test_load_anchors_json_rejects_file_without_matching_frames(tmp_path, monkeypatch):
    coords = np.array([[10, 10, 20, 20, 30, 30]], dtype=np.float32)
    dialog = _dialog(tmp_path, monkeypatch, coords)
    payload = {
        "version": 1,
        "label_order": ["nose", "ear1", "ear2"],
        "anchors": {"999": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]},
    }
    wrong_path = tmp_path / "other_video_anchors.json"
    wrong_path.write_text(json.dumps(payload), encoding="utf-8")

    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *_args, **_kwargs: (str(wrong_path), "JSON (*.json)"),
    )
    warnings = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, _title, message: warnings.append(message),
    )

    before = dialog.edited_anchor_coords.copy()
    before_frames = list(dialog.frame_indices)
    dialog._on_load_anchors_json()

    assert len(warnings) == 1
    assert "left unchanged" in warnings[0]
    assert np.array_equal(dialog.edited_anchor_coords, before)
    assert dialog.frame_indices == before_frames


def test_load_anchors_json_applies_only_matching_frames(tmp_path, monkeypatch):
    coords = np.full((3, 6), np.nan, dtype=np.float32)
    dialog = _dialog(tmp_path, monkeypatch, coords)
    payload = {
        "version": 1,
        "label_order": ["nose", "ear1", "ear2"],
        "anchors": {
            "1": [[1.0, 2.0], [3.0, 4.0], None],
            "9": [[7.0, 8.0], None, None],
        },
    }
    saved = tmp_path / "same_video_anchors.json"
    saved.write_text(json.dumps(payload), encoding="utf-8")

    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *_args, **_kwargs: (str(saved), "JSON (*.json)"),
    )
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: None)

    dialog._on_load_anchors_json()

    assert dialog.frame_indices == [1]
    row = dialog.edited_anchor_coords[1].reshape(3, 2)
    assert row[0].tolist() == [1.0, 2.0]
    assert row[1].tolist() == [3.0, 4.0]
    assert np.isnan(row[2]).all()


def test_horizontal_wheel_scroll_does_not_zoom(tmp_path, monkeypatch):
    from PyQt6.QtCore import QPoint, Qt
    from PyQt6.QtGui import QWheelEvent

    dialog = _dialog(tmp_path, monkeypatch, np.full((1, 6), np.nan, dtype=np.float32))
    dialog.view.resetTransform()

    def wheel(dx, dy):
        return QWheelEvent(
            QPointF(10, 10),
            QPointF(10, 10),
            QPoint(0, 0),
            QPoint(dx, dy),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )

    dialog.view.wheelEvent(wheel(-120, 0))
    assert dialog.view.transform().m11() == 1.0

    dialog.view.wheelEvent(wheel(0, 120))
    assert dialog.view.transform().m11() > 1.0


def test_placement_and_nudge_clamp_to_frame_bounds(tmp_path, monkeypatch):
    dialog = _dialog(tmp_path, monkeypatch, np.full((1, 6), np.nan, dtype=np.float32))

    dialog.place_or_move_active_label(500.0, -40.0)
    row = dialog.edited_anchor_coords[0].reshape(3, 2)
    assert row[0].tolist() == [99.0, 0.0]

    dialog.set_active_label("nose")
    dialog.nudge_active_label(50.0, -10.0)
    row = dialog.edited_anchor_coords[0].reshape(3, 2)
    assert row[0].tolist() == [99.0, 0.0]


def test_right_click_delete_ignores_far_clicks(tmp_path, monkeypatch):
    coords = np.array([[10, 10, np.nan, np.nan, np.nan, np.nan]], dtype=np.float32)
    dialog = _dialog(tmp_path, monkeypatch, coords)
    dialog.view.resetTransform()

    dialog.delete_nearest_point(90.0, 70.0)
    row = dialog.edited_anchor_coords[0].reshape(3, 2)
    assert row[0].tolist() == [10.0, 10.0]

    dialog.delete_nearest_point(12.0, 12.0)
    row = dialog.edited_anchor_coords[0].reshape(3, 2)
    assert np.isnan(row[0]).all()


def test_image_space_overlay_follows_dragged_point(tmp_path, monkeypatch):
    coords = np.array([[10, 10, np.nan, np.nan, np.nan, np.nan]], dtype=np.float32)
    dialog = _dialog(tmp_path, monkeypatch, coords)
    dialog.template_size = 12
    dialog.search_radius = 20
    dialog._refresh_points()

    dialog.point_items["nose"].setPos(QPointF(30, 40))

    overlay_pos = dialog.overlay_items["nose"].pos()
    assert (overlay_pos.x(), overlay_pos.y()) == (30, 40)


def _pointing_dialog(monkeypatch, entries):
    _app()

    def fake_load_sampled_frames(self):
        count = len(self.pointing_entries) if self.pointing_entries else 1
        return [np.zeros((80, 100, 3), dtype=np.uint8) for _ in range(count)]

    monkeypatch.setattr(AnchorReviewDialog, "_load_sampled_frames", fake_load_sampled_frames)
    return AnchorReviewDialog(
        video_path="img0.png",
        frame_indices=[0],
        label_order=[],
        anchor_coords_path=None,
        mode="pointing",
        entries=entries,
    )


def test_undo_restores_point_coordinates_after_placement(tmp_path, monkeypatch):
    dialog = _dialog(tmp_path, monkeypatch, np.full((1, 6), np.nan, dtype=np.float32))

    dialog.place_or_move_active_label(10, 20)
    assert dialog.edited_anchor_coords[0, 0] == 10.0

    dialog.undo_last_edit()

    assert np.isnan(dialog.edited_anchor_coords[0, 0])
    assert np.isnan(dialog.edited_anchor_coords[0, 1])


def test_undo_restores_nudge_and_delete(tmp_path, monkeypatch):
    coords = np.array([[10, 10, 20, 20, 30, 30]], dtype=np.float32)
    dialog = _dialog(tmp_path, monkeypatch, coords)

    dialog.set_active_label("nose")
    dialog.nudge_active_label(3.0, 0.0)
    assert dialog.edited_anchor_coords[0, 0] == 13.0

    dialog.delete_nearest_point(20, 20)
    assert np.isnan(dialog.edited_anchor_coords[0, 2])

    dialog.undo_last_edit()
    assert dialog.edited_anchor_coords[0, 2] == 20.0

    dialog.undo_last_edit()
    assert dialog.edited_anchor_coords[0, 0] == 10.0


def test_undo_stack_is_bounded(tmp_path, monkeypatch):
    dialog = _dialog(tmp_path, monkeypatch, np.full((1, 6), np.nan, dtype=np.float32))

    for index in range(60):
        dialog.set_active_label("nose")
        dialog.place_or_move_active_label(float(index), float(index))

    assert len(dialog._undo_stack) == dialog._undo_limit


def test_undo_switches_back_to_the_edited_page_and_restores_polygons(monkeypatch):
    entries = [
        {
            "display_name": "vid1.mp4",
            "image_path": "img0.png",
            "points": [{"label": "nose", "x_px": 5.0, "y_px": 6.0}],
            "polygons": [{"label": "mask", "points": [[0, 0], [10, 0], [10, 10], [0, 10]]}],
        },
        {
            "display_name": "vid2.mp4",
            "image_path": "img1.png",
            "points": [{"label": "nose", "x_px": 7.0, "y_px": 8.0}],
            "polygons": [],
        },
    ]
    dialog = _pointing_dialog(monkeypatch, entries)

    assert dialog.current_index == 0
    assert dialog.remove_polygon_vertex(0, 0)
    assert len(dialog.entry_polygons[0][0]["points"]) == 3

    dialog.next_frame()
    assert dialog.current_index == 1

    dialog.undo_last_edit()

    assert dialog.current_index == 0
    assert len(dialog.entry_polygons[0][0]["points"]) == 4
    assert dialog.entry_polygons[0][0]["points"][0] == [0.0, 0.0]
    assert dialog.edited_polygons is dialog.entry_polygons[0]


def test_undo_restores_point_edit_made_on_another_page(monkeypatch):
    entries = [
        {
            "display_name": "vid1.mp4",
            "image_path": "img0.png",
            "points": [{"label": "nose", "x_px": 5.0, "y_px": 6.0}],
            "polygons": [],
        },
        {
            "display_name": "vid2.mp4",
            "image_path": "img1.png",
            "points": [{"label": "nose", "x_px": 7.0, "y_px": 8.0}],
            "polygons": [],
        },
    ]
    dialog = _pointing_dialog(monkeypatch, entries)

    dialog.place_or_move_active_label(50.0, 60.0)
    assert dialog.edited_anchor_coords[0, 0] == 50.0

    dialog.next_frame()
    dialog.undo_last_edit()

    assert dialog.current_index == 0
    assert dialog.edited_anchor_coords[0, 0] == 5.0
    assert dialog.edited_anchor_coords[0, 1] == 6.0


def test_undo_stack_clears_on_approval(tmp_path, monkeypatch):
    dialog = _dialog(tmp_path, monkeypatch, np.full((1, 6), np.nan, dtype=np.float32))
    dialog.place_or_move_active_label(10, 20)
    assert dialog._undo_stack

    dialog.accept()

    assert dialog._undo_stack == []


def test_anchor_export_does_not_count_failed_images(tmp_path, monkeypatch):
    import cv2
    import pytest

    from behaveagent_qt.utils.anchor_review_export import export_anchor_review_bundle
    from core.media_review import MediaReviewError

    monkeypatch.setattr(cv2, "imwrite", lambda *_: False)
    with pytest.raises(MediaReviewError):
        export_anchor_review_bundle(
            output_dir=str(tmp_path),
            artifact_prefix="test",
            frame_indices=[0],
            frames_bgr=[np.zeros((80, 80, 3), dtype=np.uint8)],
            anchor_coords_flat=np.array([[40.0, 40.0]]),
            label_order=["nose"],
            source_crop_size=49,
        )
    assert not list(tmp_path.rglob("index.json"))


def test_drag_uses_the_same_frame_bounds_as_clicks_and_keyboard_edits(tmp_path, monkeypatch):
    dialog = _dialog(tmp_path, monkeypatch, [[10, 20]], labels=("nose",))
    try:
        point = dialog.point_items["nose"]
        point.setPos(QPointF(180, -15))
        assert point.pos() == QPointF(99, 0)
        np.testing.assert_equal(dialog.edited_anchor_coords[0], [99.0, 0.0])
    finally:
        dialog.close()


def test_polygon_drag_keeps_the_vertex_and_saved_geometry_in_the_image(monkeypatch):
    dialog = _pointing_dialog(
        monkeypatch,
        [
            {
                "display_name": "clip",
                "image_path": "frame.png",
                "points": [],
                "polygons": [{"label": "roi", "points": [[0, 0], [10, 0], [10, 10], [0, 10]]}],
            }
        ],
    )
    try:
        vertex = dialog.polygon_vertex_items[0][2]
        vertex.setPos(QPointF(120, 100))
        assert vertex.pos() == QPointF(99, 79)
        assert dialog.edited_polygons[0]["points"][2] == [99, 79]
    finally:
        dialog.close()
