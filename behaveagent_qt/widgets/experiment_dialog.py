"""
Experiment selection dialog for creating/loading experiments
"""

from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QFont, QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)

from core.experiments import ExperimentManager


class ExperimentDialog(QDialog):
    """Dialog for creating or loading experiments"""

    experiment_selected = pyqtSignal(str)

    def __init__(self, experiments_dir: str, parent=None):
        super().__init__(parent)
        self.experiment_manager = ExperimentManager(experiments_dir)
        self.experiments_dir = self.experiment_manager.experiments_dir
        self.selected_experiment_id = None
        self._init_ui()
        self._load_experiments()

    def _init_ui(self):
        self.setWindowTitle("Experiment Manager")
        self.setMinimumSize(720, 640)

        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        layout.setContentsMargins(24, 24, 24, 20)

        header_layout = QHBoxLayout()
        header_layout.setSpacing(14)

        logo = QLabel()
        logo.setFixedSize(64, 64)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo_path = Path(__file__).resolve().parents[2] / "themes" / "logo_r.png"
        pixmap = QPixmap(str(logo_path))
        if not pixmap.isNull():
            logo.setPixmap(
                pixmap.scaled(
                    logo.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        else:
            logo.setText("BA")
            logo.setStyleSheet("""
                QLabel {
                    background: #111827;
                    color: white;
                    border-radius: 12px;
                    font-weight: bold;
                }
            """)
        header_layout.addWidget(logo)

        header_text_layout = QVBoxLayout()
        header_text_layout.setSpacing(4)
        title = QLabel("BehaveAgent")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title.setFont(title_font)
        header_text_layout.addWidget(title)

        desc = QLabel(
            "Each experiment has its own chat history, analysis data, and REPL variables. "
            "Create a new experiment or select an existing one to continue your work."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #666;")
        header_text_layout.addWidget(desc)
        header_layout.addLayout(header_text_layout, stretch=1)
        layout.addLayout(header_layout)

        existing_group = QGroupBox("Existing Experiments")
        existing_layout = QVBoxLayout(existing_group)
        existing_layout.setSpacing(8)

        self.experiments_list = QListWidget()
        self.experiments_list.setMinimumHeight(240)
        self.experiments_list.itemDoubleClicked.connect(self._on_experiment_double_clicked)
        self.experiments_list.itemSelectionChanged.connect(self._on_selection_changed)
        existing_layout.addWidget(self.experiments_list)
        layout.addWidget(existing_group, stretch=1)

        new_group = QGroupBox("Create New Experiment")
        new_layout = QVBoxLayout(new_group)
        new_layout.setSpacing(10)

        form_layout = QFormLayout()
        form_layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        form_layout.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        form_layout.setHorizontalSpacing(12)
        form_layout.setVerticalSpacing(8)
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("e.g., Mouse Behavior Study 2024")
        self.name_input.textChanged.connect(self._on_name_changed)
        form_layout.addRow("Experiment Name:", self.name_input)

        self.desc_input = QTextEdit()
        self.desc_input.setMaximumHeight(80)
        self.desc_input.setPlaceholderText("Brief description of this experiment...")
        form_layout.addRow("Description (optional):", self.desc_input)
        new_layout.addLayout(form_layout)
        layout.addWidget(new_group)

        button_layout = QHBoxLayout()
        button_layout.addStretch()

        self.create_btn = QPushButton("Create New Experiment")
        self.create_btn.setEnabled(False)
        self.create_btn.clicked.connect(self._on_create_clicked)
        self.create_btn.setStyleSheet("""
            QPushButton {
                background-color: #007bff;
                color: white;
                padding: 8px 20px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #0056b3;
            }
            QPushButton:disabled {
                background-color: #ccc;
                color: #666;
            }
        """)
        button_layout.addWidget(self.create_btn)

        self.load_btn = QPushButton("Load Selected")
        self.load_btn.setEnabled(False)
        self.load_btn.clicked.connect(self._on_load_clicked)
        self.load_btn.setStyleSheet("""
            QPushButton {
                background-color: #28a745;
                color: white;
                padding: 8px 20px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #218838;
            }
            QPushButton:disabled {
                background-color: #ccc;
                color: #666;
            }
        """)
        button_layout.addWidget(self.load_btn)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(cancel_btn)

        layout.addLayout(button_layout)

    def _load_experiments(self):
        """Load existing experiments from disk"""
        self.experiments_list.clear()
        experiments = self.experiment_manager.list_experiments()

        for exp in experiments:
            item = QListWidgetItem()
            name = exp["name"]
            created = exp.get("created", "Unknown")
            if created and created != "Unknown":
                try:
                    dt = datetime.fromisoformat(created)
                    created = dt.strftime("%Y-%m-%d %H:%M")
                except (TypeError, ValueError):
                    pass

            item_text = f"{name}\nCreated: {created}"
            if exp.get("description"):
                item_text += f" • {exp['description'][:50]}"

            item.setText(item_text)
            item.setSizeHint(QSize(0, 52))
            item.setData(Qt.ItemDataRole.UserRole, exp["id"])
            self.experiments_list.addItem(item)

    def _on_name_changed(self):
        """Enable create button when name is entered"""
        name = self.name_input.text().strip()
        self.create_btn.setEnabled(bool(name))

    def _on_selection_changed(self):
        """Enable load button when experiment is selected"""
        selected = self.experiments_list.currentItem()
        self.load_btn.setEnabled(selected is not None)

    def _on_experiment_double_clicked(self, item):
        """Load experiment on double-click"""
        if item:
            self._load_experiment(item)

    def _on_create_clicked(self):
        """Create new experiment"""
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Invalid Name", "Please enter an experiment name.")
            return

        experiment_id = self._sanitize_id(name)
        experiment_path = self.experiment_manager.get_experiment_path(experiment_id)

        if experiment_path.exists():
            reply = QMessageBox.question(
                self,
                "Experiment Exists",
                "An experiment with a similar name already exists.\nWould you like to load it instead?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.selected_experiment_id = experiment_id
                self.accept()
            return

        try:
            self.experiment_manager.create_experiment(
                experiment_id,
                name,
                self.desc_input.toPlainText().strip(),
            )
        except Exception as e:
            QMessageBox.warning(self, "Create Failed", f"Could not create experiment:\n{e}")
            return

        self.selected_experiment_id = experiment_id
        self.accept()

    def _on_load_clicked(self):
        """Load selected experiment"""
        item = self.experiments_list.currentItem()
        if item:
            self._load_experiment(item)

    def _load_experiment(self, item):
        """Load experiment from list item"""
        experiment_id = item.data(Qt.ItemDataRole.UserRole)
        if not experiment_id:
            return

        experiment_path = self.experiment_manager.get_experiment_path(experiment_id)
        if not experiment_path.exists():
            QMessageBox.warning(
                self, "Experiment Not Found", f"Experiment directory not found: {experiment_path}"
            )
            return

        self.selected_experiment_id = experiment_id
        self.accept()

    def _sanitize_id(self, name: str) -> str:
        """Convert experiment name to a safe directory name"""
        import re

        safe = re.sub(r"[^\w\s-]", "", name)
        safe = re.sub(r"[-\s]+", "_", safe)
        safe = safe.strip("_")
        if len(safe) > 50:
            safe = safe[:50]
        if not safe:
            safe = f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        return safe

    def get_selected_experiment_id(self) -> str:
        """Get the selected experiment ID"""
        return self.selected_experiment_id
