"""
Dialog for managing reusable agent skills.
"""

from __future__ import annotations

import json

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from behaveagent_qt.utils.settings import Settings
from core.operational_definitions import (
    delete_definition,
    format_definition_preview,
    list_definitions,
    save_definition,
)
from core.skill_library import (
    accept_skill_draft,
    delete_skill,
    format_skill_preview,
    is_skill_draft,
    list_draft_skills,
    list_library_skills,
    resolve_protocols_dir,
    resolve_skills_dir,
    save_skill,
)


class SkillEditorDialog(QDialog):
    """Dialog for creating or editing a skill."""

    def __init__(self, parent=None, skill: dict | None = None, *, is_draft: bool = False):
        super().__init__(parent)
        self.skill = skill or {}
        self.is_draft = is_draft
        self.skill_data = None
        self.setWindowTitle("Review Draft Skill" if is_draft else ("Edit Skill" if skill else "New Skill"))
        self.setMinimumSize(760, 560)
        self._init_ui()
        self._load_skill()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        if self.is_draft:
            note = QLabel(
                "This skill was auto-drafted from a successful agent run. Edit it if needed, "
                "then accept it into the library or reject it."
            )
            note.setWordWrap(True)
            note.setStyleSheet("color: #666; margin-bottom: 8px;")
            layout.addWidget(note)

        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("Skill title")
        layout.addWidget(QLabel("Title"))
        layout.addWidget(self.title_edit)

        self.description_edit = QLineEdit()
        self.description_edit.setPlaceholderText("Short description")
        layout.addWidget(QLabel("Description"))
        layout.addWidget(self.description_edit)

        self.when_to_use_edit = QLineEdit()
        self.when_to_use_edit.setPlaceholderText("When should the agent use this skill?")
        layout.addWidget(QLabel("When To Use"))
        layout.addWidget(self.when_to_use_edit)

        self.tags_edit = QLineEdit()
        self.tags_edit.setPlaceholderText("Comma-separated tags")
        layout.addWidget(QLabel("Tags"))
        layout.addWidget(self.tags_edit)

        if not self.is_draft:
            self.enabled_checkbox = QCheckBox("Enabled")
            self.enabled_checkbox.setChecked(True)
            layout.addWidget(self.enabled_checkbox)
        else:
            self.enabled_checkbox = None

        self.content_edit = QTextEdit()
        self.content_edit.setPlaceholderText("Write the skill instructions here...")
        layout.addWidget(QLabel("Instructions"))
        layout.addWidget(self.content_edit, stretch=1)

        button_layout = QHBoxLayout()
        button_layout.addStretch()

        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(cancel_button)

        save_button = QPushButton("Save Draft" if self.is_draft else "Save Skill")
        save_button.clicked.connect(self._save)
        button_layout.addWidget(save_button)

        layout.addLayout(button_layout)

    def _load_skill(self):
        if not self.skill:
            return
        self.title_edit.setText(self.skill.get("title", ""))
        self.description_edit.setText(self.skill.get("description", ""))
        self.when_to_use_edit.setText(self.skill.get("when_to_use", ""))
        self.tags_edit.setText(", ".join(self.skill.get("tags", [])))
        if self.enabled_checkbox is not None:
            self.enabled_checkbox.setChecked(self.skill.get("enabled", True))
        self.content_edit.setPlainText(self.skill.get("content", ""))

    def _save(self):
        title = self.title_edit.text().strip()
        content = self.content_edit.toPlainText().strip()
        if not title:
            QMessageBox.warning(self, "Missing Title", "Please enter a title for the skill.")
            return
        if not content:
            QMessageBox.warning(self, "Missing Instructions", "Please enter the skill instructions.")
            return

        self.skill_data = {
            "title": title,
            "description": self.description_edit.text().strip(),
            "when_to_use": self.when_to_use_edit.text().strip(),
            "tags": [tag.strip() for tag in self.tags_edit.text().split(",") if tag.strip()],
            "enabled": self.enabled_checkbox.isChecked() if self.enabled_checkbox is not None else False,
            "content": content,
            "existing_path": self.skill.get("file_path"),
            "skill_type": str(self.skill.get("type") or "skill").strip() or "skill",
            "revises": str(self.skill.get("revises") or "").strip(),
        }
        self.accept()


class OperationalDefinitionEditorDialog(QDialog):
    """Dialog for creating or editing an operational definition."""

    def __init__(self, parent=None, definition: dict | None = None):
        super().__init__(parent)
        self.definition = definition or {}
        self.definition_data = None
        self.setWindowTitle("Edit Operational Definition" if definition else "New Operational Definition")
        self.setMinimumSize(760, 520)
        self._init_ui()
        self._load_definition()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        self.term_edit = QLineEdit()
        self.term_edit.setPlaceholderText("Behavior or event name, e.g. freezing")
        layout.addWidget(QLabel("Term"))
        layout.addWidget(self.term_edit)

        self.aliases_edit = QLineEdit()
        self.aliases_edit.setPlaceholderText("Comma-separated aliases")
        layout.addWidget(QLabel("Aliases"))
        layout.addWidget(self.aliases_edit)

        self.status_combo = QComboBox()
        for status in ("accepted", "draft", "superseded", "disabled"):
            self.status_combo.addItem(status.title(), status)
        layout.addWidget(QLabel("Status"))
        layout.addWidget(self.status_combo)

        self.scope_edit = QTextEdit()
        self.scope_edit.setMaximumHeight(90)
        self.scope_edit.setPlaceholderText(
            '{"species": ["mouse"], "assays": ["open_field"], "required_data": ["tracking"]}'
        )
        layout.addWidget(QLabel("Scope JSON"))
        layout.addWidget(self.scope_edit)

        self.definition_edit = QTextEdit()
        self.definition_edit.setPlaceholderText("Write a clear 1-2 sentence operational definition.")
        layout.addWidget(QLabel("Definition"))
        layout.addWidget(self.definition_edit, stretch=1)

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(cancel_button)
        save_button = QPushButton("Save Definition")
        save_button.clicked.connect(self._save)
        button_layout.addWidget(save_button)
        layout.addLayout(button_layout)

    def _load_definition(self):
        if not self.definition:
            return
        self.term_edit.setText(str(self.definition.get("term") or ""))
        self.aliases_edit.setText(", ".join(self.definition.get("aliases") or []))
        status = str(self.definition.get("status") or "accepted")
        index = self.status_combo.findData(status)
        if index >= 0:
            self.status_combo.setCurrentIndex(index)
        scope = self.definition.get("scope") or {}
        if scope:
            self.scope_edit.setPlainText(json.dumps(scope, indent=2, sort_keys=True))
        self.definition_edit.setPlainText(str(self.definition.get("definition") or ""))

    def _save(self):
        term = self.term_edit.text().strip()
        definition = self.definition_edit.toPlainText().strip()
        if not term:
            QMessageBox.warning(self, "Missing Term", "Please enter the behavior or event term.")
            return
        if not definition:
            QMessageBox.warning(self, "Missing Definition", "Please enter the operational definition.")
            return

        raw_scope = self.scope_edit.toPlainText().strip()
        scope = {}
        if raw_scope:
            try:
                parsed = json.loads(raw_scope)
            except Exception as exc:
                QMessageBox.warning(self, "Invalid Scope JSON", f"Scope must be valid JSON:\n{exc}")
                return
            if not isinstance(parsed, dict):
                QMessageBox.warning(self, "Invalid Scope JSON", "Scope JSON must be an object.")
                return
            scope = parsed

        self.definition_data = {
            "definition_id": self.definition.get("id"),
            "term": term,
            "aliases": [alias.strip() for alias in self.aliases_edit.text().split(",") if alias.strip()],
            "scope": scope,
            "status": self.status_combo.currentData() or "accepted",
            "definition": definition,
        }
        self.accept()


class _LibraryPanel(QWidget):
    """List editor with a read-only preview and stable selection across refreshes."""

    selection_changed = pyqtSignal(object)

    def __init__(self, parent, *, initial_title: str, preview_heading: str):
        super().__init__(parent)
        self.initial_title = initial_title
        self.preview_heading = preview_heading
        self._double_click_callback = None
        self._init_ui()

    def set_double_click_callback(self, callback):
        self._double_click_callback = callback

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.item_list = QListWidget()
        self.item_list.setMinimumWidth(280)
        self.item_list.itemSelectionChanged.connect(self._on_selection_changed)
        self.item_list.itemDoubleClicked.connect(self._on_item_double_clicked)
        left_layout.addWidget(self.item_list, stretch=1)

        self.left_button_row = QHBoxLayout()
        left_layout.addLayout(self.left_button_row)

        splitter.addWidget(left_panel)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(12, 0, 0, 0)

        self.title_label = QLabel(self.initial_title)
        self.title_label.setStyleSheet("font-size: 16px; font-weight: 600;")
        right_layout.addWidget(self.title_label)

        self.meta_label = QLabel("")
        self.meta_label.setWordWrap(True)
        self.meta_label.setStyleSheet("color: #666;")
        right_layout.addWidget(self.meta_label)

        preview_group = QGroupBox(self.preview_heading)
        preview_layout = QVBoxLayout(preview_group)
        self.preview = QTextEdit()
        self.preview.setReadOnly(True)
        preview_layout.addWidget(self.preview)
        right_layout.addWidget(preview_group, stretch=1)

        self.right_button_row = QHBoxLayout()
        right_layout.addLayout(self.right_button_row)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        layout.addWidget(splitter, stretch=1)

    def _on_item_double_clicked(self, _item):
        if callable(self._double_click_callback):
            self._double_click_callback()

    @staticmethod
    def _add_button(row: QHBoxLayout, label: str, callback, primary: bool) -> QPushButton:
        button = QPushButton(label)
        if primary:
            button.setStyleSheet("font-weight: 600;")
        button.clicked.connect(callback)
        row.addWidget(button)
        return button

    def add_left_button(self, label: str, callback, *, primary: bool = False) -> QPushButton:
        return self._add_button(self.left_button_row, label, callback, primary)

    def add_right_button(self, label: str, callback, *, primary: bool = False) -> QPushButton:
        return self._add_button(self.right_button_row, label, callback, primary)

    def select_record(self, key) -> bool:
        for index in range(self.item_list.count()):
            item = self.item_list.item(index)
            if item.data(Qt.ItemDataRole.UserRole) == key:
                self.item_list.setCurrentRow(index)
                return True
        return False

    def _set_records(self, records, selected, empty_title, empty_message):
        self.item_list.clear()
        for record in records:
            item = QListWidgetItem(self._row_text(record))
            item.setData(Qt.ItemDataRole.UserRole, record.get(self.record_key))
            self.item_list.addItem(item)
        if not records:
            self.title_label.setText(empty_title)
            self.meta_label.clear()
            self.preview.setPlainText(empty_message)
            self.selection_changed.emit(None)
        elif not selected or not self.select_record(selected):
            self.item_list.setCurrentRow(0)

    def _selected_record(self, records):
        row = self.item_list.currentRow()
        return records[row] if 0 <= row < len(records) else None


class _SkillListPanel(_LibraryPanel):
    """Preview a library skill, a draft or a protocol."""

    record_key = "file_path"

    def __init__(self, parent=None, *, empty_message="Nothing here yet.", preview_heading="Preview"):
        super().__init__(parent, initial_title="Select a skill", preview_heading=preview_heading)
        self.empty_message = empty_message
        self.skills: list[dict] = []
        self.skills_list = self.item_list

    @staticmethod
    def _row_text(skill):
        title = skill.get("title", "Untitled Skill")
        subtitle_parts = []
        if skill.get("description"):
            subtitle_parts.append(skill["description"].strip())
        elif skill.get("when_to_use"):
            subtitle_parts.append(skill["when_to_use"].strip())
        if not skill.get("enabled", True):
            subtitle_parts.append("Disabled")
        subtitle = "\n".join(subtitle_parts)
        return title if not subtitle else f"{title}\n{subtitle}"

    def set_skills(self, skills: list[dict], *, selected_path: str | None = None):
        self.skills = list(skills)
        self._set_records(self.skills, selected_path, "No skills", self.empty_message)

    def selected_skill(self) -> dict | None:
        return self._selected_record(self.skills)

    def selected_path(self) -> str | None:
        skill = self.selected_skill()
        return str(skill.get("file_path")) if skill else None

    def _on_selection_changed(self):
        skill = self.selected_skill()
        self.selection_changed.emit(skill)
        if not skill:
            self.title_label.setText(self.initial_title)
            self.meta_label.setText("")
            self.preview.setPlainText(self.empty_message)
            return

        self.title_label.setText(skill.get("title") or "Untitled Skill")
        meta_parts = []
        if skill.get("id"):
            meta_parts.append(f"ID: {skill['id']}")
        if skill.get("filename"):
            meta_parts.append(skill["filename"])
        if skill.get("enabled", True):
            meta_parts.append("Enabled")
        else:
            meta_parts.append("Disabled")
        self.meta_label.setText(" · ".join(meta_parts))
        self.preview.setPlainText(format_skill_preview(skill))


class _OperationalDefinitionListPanel(_LibraryPanel):
    """Preview accepted operational definitions."""

    record_key = "id"

    def __init__(self, parent=None):
        super().__init__(parent, initial_title="Select a definition", preview_heading="Definition Preview")
        self.definitions: list[dict] = []
        self.definitions_list = self.item_list

    @staticmethod
    def _row_text(definition):
        title = definition.get("term") or "Untitled Definition"
        subtitle_parts = []
        if definition.get("definition"):
            subtitle_parts.append(str(definition["definition"]).strip())
        if definition.get("status") and definition.get("status") != "accepted":
            subtitle_parts.append(str(definition["status"]).title())
        subtitle = "\n".join(subtitle_parts)
        return title if not subtitle else f"{title}\n{subtitle}"

    def set_definitions(self, definitions: list[dict], *, selected_id: str | None = None):
        self.definitions = list(definitions)
        self._set_records(
            self.definitions,
            selected_id,
            "No operational definitions",
            "No accepted operational definitions yet.\n\n"
            "Definitions confirmed by the user can be saved here for reuse across experiments.",
        )

    def selected_definition(self) -> dict | None:
        return self._selected_record(self.definitions)

    def selected_id(self) -> str | None:
        definition = self.selected_definition()
        return str(definition.get("id")) if definition else None

    def _on_selection_changed(self):
        definition = self.selected_definition()
        self.selection_changed.emit(definition)
        if not definition:
            self.title_label.setText(self.initial_title)
            self.meta_label.setText("")
            self.preview.setPlainText("")
            return
        self.title_label.setText(definition.get("term") or "Untitled Definition")
        meta_parts = []
        if definition.get("id"):
            meta_parts.append(f"ID: {definition['id']}")
        meta_parts.append(f"Status: {definition.get('status', 'accepted')}")
        meta_parts.append(f"v{definition.get('version', 1)}")
        self.meta_label.setText(" · ".join(meta_parts))
        self.preview.setPlainText(format_definition_preview(definition))


class SkillsDialog(QDialog):
    """Dialog for browsing, reviewing, and editing saved skills."""

    skills_updated = pyqtSignal()

    def __init__(self, parent=None, settings: Settings | None = None):
        super().__init__(parent)
        self.settings = settings
        self.library_skills: list[dict] = []
        self.draft_skills: list[dict] = []
        self.protocols: list[dict] = []
        self.operational_definitions: list[dict] = []
        self.setWindowTitle("Skills Manager")
        self.setMinimumSize(980, 640)
        self._init_ui()
        self._load_skills()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        summary = QLabel(
            "Manage reusable markdown skills. Enabled library skills can be loaded automatically "
            "during a run. Draft skills are auto-created from successful workflows and need your review."
        )
        summary.setWordWrap(True)
        summary.setStyleSheet("color: #666;")
        layout.addWidget(summary)

        path_label = QLabel(f"Library: {resolve_skills_dir(self._skills_dir())}")
        path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        path_label.setStyleSheet("color: #777;")
        layout.addWidget(path_label)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, stretch=1)

        self.library_panel = _SkillListPanel(
            empty_message="No library skills yet. Create one or accept a draft.",
            preview_heading="Skill Preview",
        )
        self.library_panel.selection_changed.connect(self._update_library_actions)
        self.library_panel.set_double_click_callback(self._edit_library_skill)
        self.library_new_button = self.library_panel.add_left_button("New", self._create_skill)
        self.library_edit_button = self.library_panel.add_left_button("Edit", self._edit_library_skill)
        self.library_delete_button = self.library_panel.add_left_button("Delete", self._delete_library_skill)
        self.library_refresh_button = self.library_panel.add_left_button("Refresh", self._load_skills)
        self.library_panel.left_button_row.addStretch()
        self.tabs.addTab(self.library_panel, "Library")

        self.drafts_panel = _SkillListPanel(
            empty_message="No draft skills waiting for review.\n\n"
            "When auto-drafting is enabled, successful agent runs may create draft candidates here.",
            preview_heading="Draft Preview",
        )
        self.drafts_panel.selection_changed.connect(self._update_draft_actions)
        self.drafts_panel.set_double_click_callback(self._edit_draft_skill)
        self.draft_edit_button = self.drafts_panel.add_left_button("Edit", self._edit_draft_skill)
        self.drafts_panel.left_button_row.addStretch()
        self.draft_accept_button = self.drafts_panel.add_right_button(
            "Accept", self._accept_draft, primary=True
        )
        self.draft_reject_button = self.drafts_panel.add_right_button("Reject", self._reject_draft)
        self.draft_refresh_button = self.drafts_panel.add_right_button("Refresh", self._load_skills)
        self.drafts_panel.right_button_row.addStretch()
        self.tabs.addTab(self.drafts_panel, "Drafts")

        self.protocols_panel = _SkillListPanel(
            empty_message="No protocols yet.\n\n"
            "Protocols are full-experiment workflows. Auto-drafted protocol candidates appear here for review.",
            preview_heading="Protocol Preview",
        )
        self.protocols_panel.selection_changed.connect(self._update_protocol_actions)
        self.protocols_panel.set_double_click_callback(self._edit_protocol)
        self.protocol_edit_button = self.protocols_panel.add_left_button("Edit", self._edit_protocol)
        self.protocol_delete_button = self.protocols_panel.add_left_button("Delete", self._delete_protocol)
        self.protocol_refresh_button = self.protocols_panel.add_left_button("Refresh", self._load_skills)
        self.protocols_panel.left_button_row.addStretch()
        self.protocol_accept_button = self.protocols_panel.add_right_button(
            "Accept Draft", self._accept_protocol_draft, primary=True
        )
        self.protocol_reject_button = self.protocols_panel.add_right_button(
            "Reject Draft", self._reject_protocol_draft
        )
        self.protocols_panel.right_button_row.addStretch()
        self.protocols_tab_index = self.tabs.addTab(self.protocols_panel, "Protocols")

        self.definition_panel = _OperationalDefinitionListPanel()
        self.definition_panel.selection_changed.connect(self._update_definition_actions)
        self.definition_panel.set_double_click_callback(self._edit_definition)
        self.definition_new_button = self.definition_panel.add_left_button("New", self._create_definition)
        self.definition_edit_button = self.definition_panel.add_left_button("Edit", self._edit_definition)
        self.definition_delete_button = self.definition_panel.add_left_button(
            "Delete", self._delete_definition
        )
        self.definition_refresh_button = self.definition_panel.add_left_button(
            "Refresh", self._load_definitions
        )
        self.definition_panel.left_button_row.addStretch()
        self.definitions_tab_index = self.tabs.addTab(self.definition_panel, "Operational Definitions")

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(divider)

        close_layout = QHBoxLayout()
        close_layout.addStretch()
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.accept)
        close_layout.addWidget(close_button)
        layout.addLayout(close_layout)

    def _skills_dir(self) -> str:
        if not self.settings:
            return "skills"
        return self.settings.get("paths/skills", "skills")

    def _protocols_dir(self) -> str:
        if not self.settings:
            return "protocols"
        return str(resolve_protocols_dir(self.settings.get("paths/protocols", "protocols")))

    def _definitions_dir(self) -> str:
        if not self.settings:
            return "operational_definition_library"
        return self.settings.get(
            "paths/operational_definitions",
            "operational_definition_library",
        )

    def _load_skills(self):
        selected_library = self.library_panel.selected_path()
        selected_draft = self.drafts_panel.selected_path()
        selected_protocol = self.protocols_panel.selected_path()
        self.library_skills = list_library_skills(self._skills_dir())
        self.draft_skills = list_draft_skills(self._skills_dir())
        protocol_library = list_library_skills(self._protocols_dir(), seed_defaults=False)
        protocol_drafts = list_draft_skills(self._protocols_dir(), seed_defaults=False)
        self.protocols = protocol_drafts + protocol_library

        self.library_panel.set_skills(self.library_skills, selected_path=selected_library)
        self.drafts_panel.set_skills(self.draft_skills, selected_path=selected_draft)
        self.protocols_panel.set_skills(self.protocols, selected_path=selected_protocol)
        self.tabs.setTabText(0, f"Library ({len(self.library_skills)})")
        self.tabs.setTabText(1, f"Drafts ({len(self.draft_skills)})")
        self.tabs.setTabText(
            self.protocols_tab_index,
            f"Protocols ({len(self.protocols)}/{len(protocol_drafts)} drafts)",
        )
        self._load_definitions()
        if self.draft_skills and self.tabs.currentIndex() == 0 and not self.library_skills:
            self.tabs.setCurrentIndex(1)
        elif (
            protocol_drafts
            and self.tabs.currentIndex() == 0
            and not self.library_skills
            and not self.draft_skills
        ):
            self.tabs.setCurrentIndex(self.protocols_tab_index)

    def _load_definitions(self):
        selected_id = self.definition_panel.selected_id()
        self.operational_definitions = list_definitions(library_dir=self._definitions_dir())
        self.definition_panel.set_definitions(self.operational_definitions, selected_id=selected_id)
        self.tabs.setTabText(
            self.definitions_tab_index,
            f"Operational Definitions ({len(self.operational_definitions)})",
        )

    def _update_library_actions(self, skill: dict | None):
        has_skill = skill is not None
        self.library_edit_button.setEnabled(has_skill)
        self.library_delete_button.setEnabled(has_skill)

    def _update_draft_actions(self, skill: dict | None):
        has_skill = skill is not None
        self.draft_edit_button.setEnabled(has_skill)
        self.draft_accept_button.setEnabled(has_skill)
        self.draft_reject_button.setEnabled(has_skill)

    def _update_protocol_actions(self, protocol: dict | None):
        has_protocol = protocol is not None
        is_draft = bool(protocol and is_skill_draft(protocol))
        self.protocol_edit_button.setEnabled(has_protocol)
        self.protocol_delete_button.setEnabled(has_protocol)
        self.protocol_accept_button.setEnabled(is_draft)
        self.protocol_reject_button.setEnabled(is_draft)

    def _update_definition_actions(self, definition: dict | None):
        has_definition = definition is not None
        self.definition_edit_button.setEnabled(has_definition)
        self.definition_delete_button.setEnabled(has_definition)

    def _edit_skill_file(self, directory, skill=None, *, is_draft=False):
        editor = SkillEditorDialog(self, skill=skill, is_draft=is_draft)
        try:
            if editor.exec() != QDialog.DialogCode.Accepted or not editor.skill_data:
                return
            save_skill(skills_dir=directory, **editor.skill_data)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Save Failed", f"Failed to save skill:\n{exc}")
            return
        finally:
            editor.deleteLater()
        self._load_skills()
        self.skills_updated.emit()

    def _create_skill(self, *_args):
        self._edit_skill_file(self._skills_dir())

    def _edit_library_skill(self, *_args):
        skill = self.library_panel.selected_skill()
        if not skill:
            QMessageBox.information(self, "No Skill Selected", "Select a library skill to edit.")
            return

        self._edit_skill_file(self._skills_dir(), skill)

    def _edit_draft_skill(self, *_args):
        skill = self.drafts_panel.selected_skill()
        if not skill:
            QMessageBox.information(self, "No Draft Selected", "Select a draft skill to review.")
            return

        self._edit_skill_file(self._skills_dir(), skill, is_draft=True)

    def _edit_protocol(self, *_args):
        protocol = self.protocols_panel.selected_skill()
        if not protocol:
            QMessageBox.information(self, "No Protocol Selected", "Select a protocol to edit.")
            return

        self._edit_skill_file(self._protocols_dir(), protocol, is_draft=is_skill_draft(protocol))

    def _delete_library_skill(self, *_args):
        skill = self.library_panel.selected_skill()
        if not skill:
            QMessageBox.information(self, "No Skill Selected", "Select a library skill to delete.")
            return

        reply = QMessageBox.question(
            self,
            "Delete Skill",
            f"Delete skill '{skill.get('title', 'Untitled Skill')}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        delete_skill(skill["file_path"])
        self._load_skills()
        self.skills_updated.emit()

    def _delete_protocol(self, *_args):
        protocol = self.protocols_panel.selected_skill()
        if not protocol:
            QMessageBox.information(self, "No Protocol Selected", "Select a protocol to delete.")
            return

        reply = QMessageBox.question(
            self,
            "Delete Protocol",
            f"Delete protocol '{protocol.get('title', 'Untitled Protocol')}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        delete_skill(protocol["file_path"])
        self._load_skills()
        self.skills_updated.emit()

    def _edit_definition_record(self, definition=None):
        editor = OperationalDefinitionEditorDialog(self, definition=definition)
        try:
            if editor.exec() != QDialog.DialogCode.Accepted or not editor.definition_data:
                return
            saved = save_definition(library_dir=self._definitions_dir(), **editor.definition_data)
        except Exception as exc:
            QMessageBox.critical(self, "Save Failed", f"Failed to save definition:\n{exc}")
            return
        finally:
            editor.deleteLater()
        self._load_definitions()
        self.skills_updated.emit()
        self.definition_panel.select_record(saved.get("id"))

    def _create_definition(self, *_args):
        self._edit_definition_record()

    def _edit_definition(self, *_args):
        definition = self.definition_panel.selected_definition()
        if not definition:
            QMessageBox.information(
                self, "No Definition Selected", "Select an operational definition to edit."
            )
            return
        self._edit_definition_record(definition)

    def _delete_definition(self, *_args):
        definition = self.definition_panel.selected_definition()
        if not definition:
            QMessageBox.information(
                self,
                "No Definition Selected",
                "Select an operational definition to delete.",
            )
            return
        reply = QMessageBox.question(
            self,
            "Delete Operational Definition",
            f"Delete definition '{definition.get('term', 'Untitled Definition')}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        if not delete_definition(definition.get("id"), library_dir=self._definitions_dir()):
            QMessageBox.warning(self, "Delete Failed", "The selected definition could not be deleted.")
            return
        self._load_definitions()
        self.skills_updated.emit()

    def _accept_draft(self, *_args):
        skill = self.drafts_panel.selected_skill()
        if not skill:
            QMessageBox.information(self, "No Draft Selected", "Select a draft skill to accept.")
            return

        accepted = accept_skill_draft(skill, skills_dir=self._skills_dir())
        self._load_skills()
        self.skills_updated.emit()
        self.tabs.setCurrentIndex(0)
        self.library_panel.select_record(accepted.get("file_path"))

    def _accept_protocol_draft(self, *_args):
        protocol = self.protocols_panel.selected_skill()
        if not protocol:
            QMessageBox.information(self, "No Protocol Selected", "Select a draft protocol to accept.")
            return
        if not is_skill_draft(protocol):
            QMessageBox.information(self, "Not a Draft", "The selected protocol is already accepted.")
            return

        accepted = accept_skill_draft(protocol, skills_dir=self._protocols_dir())
        self._load_skills()
        self.skills_updated.emit()
        self.tabs.setCurrentIndex(self.protocols_tab_index)
        self.protocols_panel.select_record(accepted.get("file_path"))

    def _reject_draft(self, *_args):
        skill = self.drafts_panel.selected_skill()
        if not skill:
            QMessageBox.information(self, "No Draft Selected", "Select a draft skill to reject.")
            return

        reply = QMessageBox.question(
            self,
            "Reject Draft Skill",
            (
                f"Reject and delete draft '{skill.get('title', 'Untitled Skill')}'?\n\n"
                "This removes the auto-drafted file permanently."
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        delete_skill(skill["file_path"])
        self._load_skills()
        self.skills_updated.emit()

    def _reject_protocol_draft(self, *_args):
        protocol = self.protocols_panel.selected_skill()
        if not protocol:
            QMessageBox.information(self, "No Protocol Selected", "Select a draft protocol to reject.")
            return
        if not is_skill_draft(protocol):
            QMessageBox.information(self, "Not a Draft", "The selected protocol is already accepted.")
            return

        reply = QMessageBox.question(
            self,
            "Reject Draft Protocol",
            (
                f"Reject and delete draft protocol '{protocol.get('title', 'Untitled Protocol')}'?\n\n"
                "This removes the auto-drafted file permanently."
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        delete_skill(protocol["file_path"])
        self._load_skills()
        self.skills_updated.emit()
