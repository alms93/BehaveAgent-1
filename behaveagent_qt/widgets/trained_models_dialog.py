"""
Dialog for managing reusable trained tracking models.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from behaveagent_qt.utils.settings import Settings
from tools.interactive.tracking_model_library import (
    delete_model_card,
    list_model_cards,
    resolve_model_library_dir,
    update_model_card,
)


class TrainedModelEditorDialog(QDialog):
    """Dialog for editing agent-facing model-card text."""

    def __init__(self, parent=None, card: dict | None = None):
        super().__init__(parent)
        self.card = card or {}
        self.card_data: dict | None = None
        self.setWindowTitle("Edit Trained Model")
        self.setMinimumSize(760, 560)
        self._init_ui()
        self._load_card()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Readable model name shown to you and the agent")
        layout.addWidget(QLabel("Name"))
        layout.addWidget(self.name_edit)

        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("Short model title")
        layout.addWidget(QLabel("Title"))
        layout.addWidget(self.title_edit)

        self.enabled_checkbox = QCheckBox("Enabled for agent reuse")
        self.enabled_checkbox.setChecked(True)
        layout.addWidget(self.enabled_checkbox)

        self.description_edit = QTextEdit()
        self.description_edit.setPlaceholderText("What this model was trained on and what it tracks...")
        self.description_edit.setMinimumHeight(110)
        layout.addWidget(QLabel("Description The Agent Sees"))
        layout.addWidget(self.description_edit)

        self.when_to_use_edit = QTextEdit()
        self.when_to_use_edit.setPlaceholderText("When should the agent suggest or reuse this model?")
        self.when_to_use_edit.setMinimumHeight(110)
        layout.addWidget(QLabel("When To Use"))
        layout.addWidget(self.when_to_use_edit)

        self.notes_edit = QTextEdit()
        self.notes_edit.setPlaceholderText("Extra reuse notes, caveats, or preview instructions...")
        self.notes_edit.setMinimumHeight(90)
        layout.addWidget(QLabel("Reuse Notes"))
        layout.addWidget(self.notes_edit)

        button_layout = QHBoxLayout()
        button_layout.addStretch()

        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(cancel_button)

        save_button = QPushButton("Save")
        save_button.clicked.connect(self._save)
        button_layout.addWidget(save_button)

        layout.addLayout(button_layout)

    def _load_card(self):
        self.name_edit.setText(self.card.get("display_name") or self.card.get("title") or "")
        self.title_edit.setText(self.card.get("title") or "")
        self.enabled_checkbox.setChecked(bool(self.card.get("enabled", True)))
        self.description_edit.setPlainText(self.card.get("description") or "")
        self.when_to_use_edit.setPlainText(self.card.get("when_to_use") or "")
        self.notes_edit.setPlainText(self.card.get("reuse_notes") or "")

    def _save(self):
        display_name = self.name_edit.text().strip()
        if not display_name:
            QMessageBox.warning(self, "Missing Name", "Please enter a readable model name.")
            return

        self.card_data = {
            "display_name": display_name,
            "title": self.title_edit.text().strip(),
            "enabled": self.enabled_checkbox.isChecked(),
            "description": self.description_edit.toPlainText().strip(),
            "when_to_use": self.when_to_use_edit.toPlainText().strip(),
            "reuse_notes": self.notes_edit.toPlainText().strip(),
        }
        self.accept()


class TrainedModelsDialog(QDialog):
    """Dialog for browsing, editing, and deleting trained model cards."""

    models_updated = pyqtSignal()

    def __init__(self, parent=None, settings: Settings | None = None):
        super().__init__(parent)
        self.settings = settings
        self.cards: list[dict] = []
        self.setWindowTitle("Trained Models")
        self.setMinimumSize(980, 620)
        self._init_ui()
        self._load_cards()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        library_dir = resolve_model_library_dir(model_library_dir=self._model_library_dir())
        summary = QLabel(
            "Manage trained tracking model cards. Editing changes what the agent sees; "
            "deleting removes the registry entry and copied model files."
        )
        summary.setWordWrap(True)
        summary.setStyleSheet("color: #666;")
        layout.addWidget(summary)

        path_label = QLabel(f"Library: {library_dir}")
        path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        path_label.setStyleSheet("color: #777;")
        layout.addWidget(path_label)

        content_layout = QHBoxLayout()

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.models_list = QListWidget()
        self.models_list.itemSelectionChanged.connect(self._update_preview)
        self.models_list.itemDoubleClicked.connect(self._edit_selected_model)
        left_layout.addWidget(self.models_list, stretch=1)

        button_row = QHBoxLayout()
        self.edit_button = QPushButton("Edit")
        self.edit_button.clicked.connect(self._edit_selected_model)
        button_row.addWidget(self.edit_button)

        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self._delete_selected_model)
        button_row.addWidget(self.delete_button)

        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self._load_cards)
        button_row.addWidget(self.refresh_button)

        left_layout.addLayout(button_row)
        content_layout.addWidget(left_panel, stretch=1)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(QLabel("Model Card Preview"))

        self.preview = QTextEdit()
        self.preview.setReadOnly(True)
        right_layout.addWidget(self.preview, stretch=1)

        content_layout.addWidget(right_panel, stretch=1)
        layout.addLayout(content_layout, stretch=1)

        close_layout = QHBoxLayout()
        close_layout.addStretch()
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.accept)
        close_layout.addWidget(close_button)
        layout.addLayout(close_layout)

    def _model_library_dir(self) -> str:
        if not self.settings:
            return "model_library"
        return self.settings.get("paths/model_library", "model_library")

    def _load_cards(self):
        selected_id = self._selected_model_id()
        self.cards = list_model_cards(model_library_dir=self._model_library_dir())
        self.models_list.clear()

        for card in self.cards:
            label = card.get("display_name") or card.get("title") or card.get("id") or "Untitled model"
            if not card.get("enabled", True):
                label = f"{label} [disabled]"
            schema = card.get("tracking_schema") or {}
            subtitle = (
                f"{card.get('id', '')}\n"
                f"{schema.get('object_count', '?')} object(s), "
                f"{', '.join(schema.get('keypoint_names') or []) or 'unknown keypoints'}"
            )
            item = QListWidgetItem(f"{label}\n{subtitle}")
            item.setData(Qt.ItemDataRole.UserRole, card.get("id"))
            self.models_list.addItem(item)

        if not self.cards:
            self.preview.setPlainText("No trained models saved yet.")
            return

        row_to_select = 0
        if selected_id:
            for idx, card in enumerate(self.cards):
                if card.get("id") == selected_id:
                    row_to_select = idx
                    break
        self.models_list.setCurrentRow(row_to_select)

    def _selected_model_id(self) -> str | None:
        current_item = self.models_list.currentItem()
        return str(current_item.data(Qt.ItemDataRole.UserRole)) if current_item else None

    def _selected_model(self) -> dict | None:
        selected_id = self._selected_model_id()
        if not selected_id:
            return None
        for card in self.cards:
            if card.get("id") == selected_id:
                return card
        return None

    def _update_preview(self):
        card = self._selected_model()
        if not card:
            self.preview.setPlainText("Select a trained model to preview it.")
            return

        schema = card.get("tracking_schema") or {}
        generalist = card.get("generalist_reuse") or {}
        source_names = [str(path).split("/")[-1] for path in (card.get("source_videos") or [])]
        anchors = (card.get("training_anchors") or {}).get("final_merged") or []
        preview_parts = [
            f"# {card.get('display_name') or card.get('title') or 'Untitled Model'}",
            "",
            f"Enabled: {'Yes' if card.get('enabled', True) else 'No'}",
            f"Model ID: {card.get('id')}",
            f"Created: {card.get('created_at', 'unknown')}",
            f"Training mode: {card.get('training_mode', 'fresh')}",
            f"Scope: {card.get('scope', 'unknown')}",
            "",
            "## Schema",
            f"Objects trained: {schema.get('object_count', 'unknown')}",
            f"Keypoints per object: {schema.get('keypoints_per_object', 'unknown')}",
            f"Keypoints: {', '.join(schema.get('keypoint_names') or []) or 'unknown'}",
            f"Phrases: {', '.join(schema.get('phrases') or []) or 'unknown'}",
            f"Count flexible: {'Yes' if generalist.get('count_flexible') else 'No'}",
            "",
            "## Agent-Facing Description",
            card.get("description") or "(empty)",
            "",
            "## When To Use",
            card.get("when_to_use") or "(empty)",
            "",
            "## Reuse Notes",
            card.get("reuse_notes") or "(empty)",
            "",
            "## Source Videos",
            "\n".join(f"- {name}" for name in source_names) if source_names else "(unknown)",
            "",
            "## Training Anchors",
            "\n".join(f"- {item.get('video_name', 'video')}: {item.get('path')}" for item in anchors)
            if anchors
            else "(not stored)",
            "",
            "## Files",
            f"Bundle: {card.get('bundle_dir') or '(missing)'}",
            f"Card: {card.get('card_path') or '(registry only)'}",
        ]
        self.preview.setPlainText("\n".join(preview_parts))

    def _edit_selected_model(self, *_args):
        card = self._selected_model()
        if not card:
            QMessageBox.information(self, "No Model Selected", "Select a trained model to edit.")
            return

        editor = TrainedModelEditorDialog(self, card=card)
        if editor.exec() != QDialog.DialogCode.Accepted or not editor.card_data:
            return

        updated = update_model_card(
            card.get("id"),
            editor.card_data,
            model_library_dir=self._model_library_dir(),
        )
        if not updated:
            QMessageBox.critical(self, "Save Failed", "Could not update this model card.")
            return
        self._load_cards()
        self.models_updated.emit()

    def _delete_selected_model(self, *_args):
        card = self._selected_model()
        if not card:
            QMessageBox.information(self, "No Model Selected", "Select a trained model to delete.")
            return

        label = card.get("display_name") or card.get("title") or card.get("id") or "this model"
        reply = QMessageBox.question(
            self,
            "Delete Trained Model",
            f"Delete '{label}'?\n\nThis removes the model card from agent memory and deletes the copied model files.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        if not delete_model_card(card.get("id"), model_library_dir=self._model_library_dir()):
            QMessageBox.critical(self, "Delete Failed", "Could not delete this trained model.")
            return
        self._load_cards()
        self.models_updated.emit()
