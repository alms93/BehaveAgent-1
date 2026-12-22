"""
Settings dialog for application configuration
"""

import os
import threading
from typing import ClassVar

from PyQt6.QtCore import Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from behaveagent_qt.utils.settings import Settings
from behaveagent_qt.widgets.skills_dialog import SkillsDialog
from core.runtime_settings import SECRET_ENV_KEYS, secret_status
from tools.tool_catalog import TOOL_CATALOG

_API_KEY_LABELS = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "google": "Google",
    "seed-vl": "SEED-VL grounding",
    "serp": "Scholar search",
}


def _add_api_key_field(form: QFormLayout, provider: str, placeholder: str) -> QLineEdit:
    edit = QLineEdit()
    edit.setEchoMode(QLineEdit.EchoMode.Password)
    edit.setPlaceholderText(placeholder)
    form.addRow(_API_KEY_LABELS[provider], edit)
    return edit


class ApiKeyDialog(QDialog):
    """Collect missing credentials without changing unrelated preferences."""

    def __init__(self, parent, settings: Settings, provider: str, *, discovery: bool = False):
        super().__init__(parent)
        self.settings = settings
        self.provider = provider
        self.setWindowTitle(f"{_API_KEY_LABELS[provider]} API key required")
        self.setMinimumWidth(440)
        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        help_text = QLabel(
            f"Enter your {_API_KEY_LABELS[provider]} API key to use the selected model. "
            "Direct API usage may incur charges. You can change the model or runtime in Settings."
        )
        help_text.setWordWrap(True)
        layout.addWidget(help_text)

        form = QFormLayout()
        required = _add_api_key_field(form, provider, "Required")
        self.fields = {provider: required}
        configured = secret_status()
        for name in _API_KEY_LABELS:
            if name != provider and not configured[name]:
                self.fields[name] = _add_api_key_field(form, name, "Optional")
        layout.addLayout(form)
        note = QLabel("Only the keys you enter will be saved locally in config.env.")
        note.setWordWrap(True)
        layout.addWidget(note)

        actions = QHBoxLayout()
        actions.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        actions.addWidget(cancel)
        self.save_button = QPushButton("Save and continue" if discovery else "Save and send")
        self.save_button.setDefault(True)
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self._save_keys)
        actions.addWidget(self.save_button)
        layout.addLayout(actions)
        required.textChanged.connect(lambda text: self.save_button.setEnabled(bool(text.strip())))
        required.setFocus()

    def _save_keys(self):
        updates = {
            SECRET_ENV_KEYS[name]: field.text().strip()
            for name, field in self.fields.items()
            if field.text().strip()
        }
        if SECRET_ENV_KEYS[self.provider] not in updates:
            return
        try:
            self.settings.update_config_env_values(updates)
        except (OSError, ValueError):
            QMessageBox.warning(
                self,
                "Could not save API keys",
                "Check that each key is a single line and that config.env is writable.",
            )
            return
        self.accept()


class SettingsDialog(QDialog):
    """Settings configuration dialog"""

    _PROVIDER_FIELDS: ClassVar[dict[str, str]] = {
        "openai_key_edit": "openai",
        "anthropic_key_edit": "anthropic",
        "google_key_edit": "google",
        "seed_vl_key_edit": "seed-vl",
        "serp_key_edit": "serp",
    }

    settings_changed = pyqtSignal()
    codex_auth_url = pyqtSignal(str)
    codex_auth_finished = pyqtSignal(bool, str)

    def __init__(self, parent=None, settings: Settings = None):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Settings")
        self.setMinimumSize(600, 500)
        self._init_ui()
        self.codex_auth_url.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))
        self.codex_auth_finished.connect(self._on_codex_auth_finished)
        self._load_settings()
        self._loaded_state = self._snapshot_state()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        tabs = QTabWidget()

        general_tab = self._create_general_tab()
        tabs.addTab(self._make_scrollable_tab(general_tab), "Tracking & Pose")

        models_tab = self._create_models_tab()
        tabs.addTab(self._make_scrollable_tab(models_tab), "Models & API")

        paths_tab = self._create_paths_tab()
        tabs.addTab(paths_tab, "Paths")

        tools_tab = self._create_tools_tab()
        tabs.addTab(self._make_scrollable_tab(tools_tab), "Tools")

        skills_tab = self._create_skills_tab()
        tabs.addTab(skills_tab, "Skills")

        layout.addWidget(tabs)

        button_layout = QHBoxLayout()
        button_layout.addStretch()

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(self.cancel_button)

        self.save_button = QPushButton("Save")
        self.save_button.clicked.connect(self._save_settings)
        button_layout.addWidget(self.save_button)

        layout.addLayout(button_layout)

    def _make_scrollable_tab(self, content: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setWidget(content)
        return scroll

    def _create_general_tab(self):
        """Create general settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Tracking settings
        tracking_group = QGroupBox("BA tracking and pose models")
        tracking_layout = QVBoxLayout()

        self.review_anchors_checkbox = QCheckBox("Review anchors before tracking")
        self.review_anchors_checkbox.setToolTip(
            "Also pauses pointing_tool results (points and segmentation masks) "
            "for manual review before they become usable."
        )
        tracking_layout.addWidget(self.review_anchors_checkbox)

        tracking_layout.addWidget(QLabel("BehaveAgent pose backbone:"))
        self.roi_pose_backbone_combo = QComboBox()
        self.roi_pose_backbone_combo.addItem("ConvNeXt-Tiny", "convnext_tiny")
        self.roi_pose_backbone_combo.addItem("ResNet18", "resnet18")
        self.roi_pose_backbone_combo.addItem("ResNet50", "resnet50")
        self.roi_pose_backbone_combo.addItem("ConvNeXt-Small", "convnext_small")
        self.roi_pose_backbone_combo.addItem("EfficientNet-B0", "efficientnet_b0")
        self.roi_pose_backbone_combo.addItem("EfficientNetV2-S (default)", "efficientnet_v2_s")
        self.roi_pose_backbone_combo.addItem("RegNetY-800MF", "regnet_y_800mf")
        self.roi_pose_backbone_combo.addItem("MobileNetV3 Large", "mobilenet_v3_large")
        tracking_layout.addWidget(self.roi_pose_backbone_combo)

        anchor_count_row = QHBoxLayout()
        anchor_count_label = QLabel("Target anchor count:")
        self.target_anchor_count_spinbox = QSpinBox()
        self.target_anchor_count_spinbox.setRange(5, 500)
        self.target_anchor_count_spinbox.setValue(40)
        self.target_anchor_count_spinbox.setToolTip(
            "Number of grounding frames. Selects diverse appearances from up to 6× candidates while preserving time coverage. For shared training, this is the total budget across videos."
        )
        anchor_count_row.addWidget(anchor_count_label)
        anchor_count_row.addWidget(self.target_anchor_count_spinbox)
        anchor_count_row.addStretch()
        tracking_layout.addLayout(anchor_count_row)

        validation_group = QGroupBox("Training validation")
        validation_layout = QVBoxLayout()
        self.training_validation_checkbox = QCheckBox("Use validation during training")
        self.training_validation_checkbox.setToolTip(
            "Enable either a fast internal holdout split that selects the restored crop-pose "
            "checkpoint, or the older report-only k-fold calibration."
        )
        validation_layout.addWidget(self.training_validation_checkbox)

        validation_mode_row = QHBoxLayout()
        validation_mode_row.addWidget(QLabel("Validation mode:"))
        self.training_validation_mode_combo = QComboBox()
        self.training_validation_mode_combo.addItem("Holdout split", "holdout")
        self.training_validation_mode_combo.addItem("K-fold calibration", "kfold")
        self.training_validation_mode_combo.setToolTip(
            "Holdout split withholds a percent of anchors, evaluates during crop-pose training, "
            "and restores the best validation checkpoint. K-fold calibration is slower and "
            "report-only; it does not change the final trained model."
        )
        validation_mode_row.addWidget(self.training_validation_mode_combo)
        validation_mode_row.addStretch()
        validation_layout.addLayout(validation_mode_row)

        validation_holdout_row = QHBoxLayout()
        self.training_validation_fraction_label = QLabel("Holdout validation:")
        validation_holdout_row.addWidget(self.training_validation_fraction_label)
        self.training_validation_fraction_spinbox = QSpinBox()
        self.training_validation_fraction_spinbox.setRange(5, 50)
        self.training_validation_fraction_spinbox.setValue(20)
        self.training_validation_fraction_spinbox.setSuffix("%")
        self.training_validation_fraction_spinbox.setToolTip(
            "Percent of reviewed anchor frames held out from crop-pose training and used for "
            "checkpoint selection. 20% is a good default for ordinary GUI runs."
        )
        validation_holdout_row.addWidget(self.training_validation_fraction_spinbox)
        validation_holdout_row.addStretch()
        validation_layout.addLayout(validation_holdout_row)

        validation_eval_row = QHBoxLayout()
        self.training_validation_eval_every_label = QLabel("Validate every:")
        validation_eval_row.addWidget(self.training_validation_eval_every_label)
        self.training_validation_eval_every_spinbox = QSpinBox()
        self.training_validation_eval_every_spinbox.setRange(1, 500)
        self.training_validation_eval_every_spinbox.setValue(10)
        self.training_validation_eval_every_spinbox.setSuffix(" epochs")
        self.training_validation_eval_every_spinbox.setToolTip(
            "How often to run the holdout validation pass during crop-pose training."
        )
        validation_eval_row.addWidget(self.training_validation_eval_every_spinbox)
        validation_eval_row.addStretch()
        validation_layout.addLayout(validation_eval_row)

        validation_patience_row = QHBoxLayout()
        self.training_validation_patience_label = QLabel("Validation patience:")
        validation_patience_row.addWidget(self.training_validation_patience_label)
        self.training_validation_patience_spinbox = QSpinBox()
        self.training_validation_patience_spinbox.setRange(0, 200)
        self.training_validation_patience_spinbox.setValue(6)
        self.training_validation_patience_spinbox.setSuffix(" evals")
        self.training_validation_patience_spinbox.setToolTip(
            "Stop crop-pose training after this many validation evaluations without improvement. "
            "Set to 0 to disable validation-based early stopping while still selecting the best checkpoint."
        )
        validation_patience_row.addWidget(self.training_validation_patience_spinbox)
        validation_patience_row.addStretch()
        validation_layout.addLayout(validation_patience_row)

        validation_warmup_row = QHBoxLayout()
        self.training_validation_warmup_label = QLabel("Validation warmup:")
        validation_warmup_row.addWidget(self.training_validation_warmup_label)
        self.training_validation_warmup_spinbox = QSpinBox()
        self.training_validation_warmup_spinbox.setRange(0, 2000)
        self.training_validation_warmup_spinbox.setValue(80)
        self.training_validation_warmup_spinbox.setSuffix(" epochs")
        self.training_validation_warmup_spinbox.setToolTip(
            "Minimum crop-pose epoch before validation-based early stopping can end training. "
            "Best checkpoints can still be saved during warmup."
        )
        validation_warmup_row.addWidget(self.training_validation_warmup_spinbox)
        validation_warmup_row.addStretch()
        validation_layout.addLayout(validation_warmup_row)

        validation_folds_row = QHBoxLayout()
        self.training_validation_folds_label = QLabel("Validation folds (k):")
        validation_folds_row.addWidget(self.training_validation_folds_label)
        self.training_validation_folds_spinbox = QSpinBox()
        self.training_validation_folds_spinbox.setRange(2, 20)
        self.training_validation_folds_spinbox.setValue(5)
        self.training_validation_folds_spinbox.setToolTip(
            "How many time-block folds to average over. More folds = more reliable curve "
            "but proportionally more calibration time. 5 is a good default; 3 for a quick read."
        )
        validation_folds_row.addWidget(self.training_validation_folds_spinbox)
        validation_folds_row.addStretch()
        validation_layout.addLayout(validation_folds_row)
        validation_group.setLayout(validation_layout)
        tracking_layout.addWidget(validation_group)
        self.training_validation_checkbox.toggled.connect(self._update_training_validation_controls)
        self.training_validation_mode_combo.currentIndexChanged.connect(
            lambda *_args: self._update_training_validation_controls(
                self.training_validation_checkbox.isChecked()
            )
        )

        refinement_group = QGroupBox("Iterative Tracking Refinement")
        refinement_layout = QVBoxLayout()
        self.iterative_refinement_checkbox = QCheckBox(
            "Run self-refinement after the first BehaveAgent inference"
        )
        self.iterative_refinement_checkbox.setToolTip(
            "Refine the detector for all configured rounds, then refine the crop-keypoint "
            "model for the same number of rounds before the final full inference."
        )
        refinement_layout.addWidget(self.iterative_refinement_checkbox)

        refinement_rounds_row = QHBoxLayout()
        refinement_rounds_row.addWidget(QLabel("Refinement rounds per model:"))
        self.iterative_refinement_rounds_spinbox = QSpinBox()
        self.iterative_refinement_rounds_spinbox.setRange(1, 3)
        refinement_rounds_row.addWidget(self.iterative_refinement_rounds_spinbox)
        refinement_rounds_row.addStretch()
        refinement_layout.addLayout(refinement_rounds_row)

        refinement_frames_row = QHBoxLayout()
        refinement_frames_row.addWidget(QLabel("Hard frames per round:"))
        self.iterative_refinement_frames_spinbox = QSpinBox()
        self.iterative_refinement_frames_spinbox.setRange(1, 200)
        self.iterative_refinement_frames_spinbox.setValue(20)
        refinement_frames_row.addWidget(self.iterative_refinement_frames_spinbox)
        refinement_frames_row.addStretch()
        refinement_layout.addLayout(refinement_frames_row)

        refinement_stride_row = QHBoxLayout()
        refinement_stride_row.addWidget(QLabel("Refinement inference interval:"))
        self.iterative_refinement_inference_stride_spinbox = QSpinBox()
        self.iterative_refinement_inference_stride_spinbox.setRange(1, 100)
        self.iterative_refinement_inference_stride_spinbox.setValue(1)
        self.iterative_refinement_inference_stride_spinbox.setSpecialValueText("Every frame (full)")
        self.iterative_refinement_inference_stride_spinbox.setSuffix(" frames")
        self.iterative_refinement_inference_stride_spinbox.setToolTip(
            "Run intermediate refinement inference every Nth video frame. "
            "The final tracking inference always processes every frame."
        )
        refinement_stride_row.addWidget(self.iterative_refinement_inference_stride_spinbox)
        refinement_stride_row.addStretch()
        refinement_layout.addLayout(refinement_stride_row)

        self.iterative_refinement_review_checkbox = QCheckBox("Review refinement anchors before retraining")
        refinement_layout.addWidget(self.iterative_refinement_review_checkbox)
        refinement_group.setLayout(refinement_layout)
        tracking_layout.addWidget(refinement_group)
        self.iterative_refinement_checkbox.toggled.connect(self._update_iterative_refinement_controls)

        self.grounding_superres_checkbox = QCheckBox(
            "Use Real-ESRGAN super-resolution for sparse grounding anchors"
        )
        tracking_layout.addWidget(self.grounding_superres_checkbox)

        tracking_layout.addWidget(QLabel("Sparse grounding anchor super-resolution scale:"))
        self.grounding_superres_scale_combo = QComboBox()
        self.grounding_superres_scale_combo.addItem("2x", 2)
        self.grounding_superres_scale_combo.addItem("4x", 4)
        tracking_layout.addWidget(self.grounding_superres_scale_combo)
        self.grounding_superres_checkbox.toggled.connect(self._update_grounding_superres_controls)

        tracking_layout.addWidget(QLabel("Grounding backend:"))
        self.grounding_backend_combo = QComboBox()
        self.grounding_backend_combo.addItem("Gemini JSON pointing (cloud)", "gemini")
        self.grounding_backend_combo.addItem("SEED-VL (remote API)", "seedvl")
        self.grounding_backend_combo.addItem("Molmo per-frame (local GPU)", "molmo")
        self.grounding_backend_combo.addItem("PaintPoint (generative, cloud)", "paintpoint")
        self.grounding_backend_combo.addItem("Manual (place keypoints by hand)", "manual")
        tracking_layout.addWidget(self.grounding_backend_combo)

        self.paintpoint_grounding_group = QGroupBox("PaintPoint grounding")
        paintpoint_layout = QVBoxLayout()
        paintpoint_layout.addWidget(QLabel("Image-generation model (engine):"))
        self.paintpoint_model_edit = QLineEdit()
        self.paintpoint_model_edit.setPlaceholderText("gemini-3.1-flash-image-preview")
        paintpoint_layout.addWidget(self.paintpoint_model_edit)
        paintpoint_note = QLabel(
            "PaintPoint uses object localization for subject crops, followed by paired mask-plus-point "
            "grounding and zoomed refinement for landmarks. The pointing tool uses the same hybrid "
            "mask-plus-point backend for static points and regions. "
            "The engine must be an image-generation model (e.g. "
            "gemini-3.1-flash-image-preview) — a text/reasoning model will not work. "
            "Saved to config.env as GEMINI_IMAGE_MODEL; uses the Google API key."
        )
        paintpoint_note.setWordWrap(True)
        paintpoint_note.setStyleSheet("color: #666;")
        paintpoint_layout.addWidget(paintpoint_note)

        self.paintpoint_direct_bbox_checkbox = QCheckBox("Use direct Gemini bbox subject localization")
        bbox_tip = (
            "Use direct JSON bounding boxes for the initial subject crop during tracking; this is "
            "the faster, cheaper default. Disable it to test full-silhouette subject localization for unusually "
            "small or ambiguous subjects. This setting does not change the pointing tool's hybrid "
            "mask-plus-point output."
        )
        self.paintpoint_direct_bbox_checkbox.setToolTip(bbox_tip)
        paintpoint_layout.addWidget(self.paintpoint_direct_bbox_checkbox)
        paintpoint_bbox_note = QLabel(bbox_tip)
        paintpoint_bbox_note.setWordWrap(True)
        paintpoint_bbox_note.setStyleSheet("color: #666;")
        paintpoint_layout.addWidget(paintpoint_bbox_note)

        self.paintpoint_manual_examples_checkbox = QCheckBox(
            "Use manually labeled example frames for keypoint grounding"
        )
        manual_examples_tip = (
            "Let the user create manually labeled example frame(s) with dots, then send "
            "crop-matched clean, dot-overlaid, and green-screen examples as visual guidance "
            "for PaintPoint keypoint grounding. Default is one example frame; more examples "
            "can help varied poses but cost more and require consistent labels."
        )
        self.paintpoint_manual_examples_checkbox.setToolTip(manual_examples_tip)
        self.paintpoint_manual_examples_checkbox.toggled.connect(self._update_paintpoint_grounding_controls)
        paintpoint_layout.addWidget(self.paintpoint_manual_examples_checkbox)
        manual_examples_note = QLabel(manual_examples_tip)
        manual_examples_note.setWordWrap(True)
        manual_examples_note.setStyleSheet("color: #666;")
        paintpoint_layout.addWidget(manual_examples_note)

        manual_examples_count_row = QHBoxLayout()
        manual_examples_count_row.addWidget(QLabel("Manual example frames:"))
        self.paintpoint_manual_example_count_spinbox = QSpinBox()
        self.paintpoint_manual_example_count_spinbox.setRange(1, 5)
        self.paintpoint_manual_example_count_spinbox.setValue(1)
        manual_examples_count_row.addWidget(self.paintpoint_manual_example_count_spinbox)
        manual_examples_count_row.addStretch()
        paintpoint_layout.addLayout(manual_examples_count_row)

        self.paintpoint_grounding_group.setLayout(paintpoint_layout)
        tracking_layout.addWidget(self.paintpoint_grounding_group)
        self.grounding_backend_combo.currentIndexChanged.connect(self._update_paintpoint_grounding_controls)

        tracking_group.setLayout(tracking_layout)
        layout.addWidget(tracking_group)

        # Segmentation settings
        seg_group = QGroupBox("Segmentation Settings")
        seg_layout = QVBoxLayout()

        seg_layout.addWidget(QLabel("Chunk size:"))
        self.chunk_size_spinbox = QSpinBox()
        self.chunk_size_spinbox.setRange(10, 1000)
        self.chunk_size_spinbox.setSingleStep(10)
        seg_layout.addWidget(self.chunk_size_spinbox)

        seg_layout.addWidget(QLabel("ROI video appearance:"))
        self.roi_video_render_mode_combo = QComboBox()
        self.roi_video_render_mode_combo.addItem(
            "Masked animal on white background",
            "masked_white",
        )
        self.roi_video_render_mode_combo.addItem(
            "Keep ROI video background and draw red mask outline",
            "context_red_outline",
        )
        seg_layout.addWidget(self.roi_video_render_mode_combo)

        seg_group.setLayout(seg_layout)
        layout.addWidget(seg_group)

        layout.addStretch()
        return widget

    def _create_models_tab(self):
        """Create model and API settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        runtime_group = QGroupBox("Agent Runtime")
        runtime_layout = QVBoxLayout()
        runtime_help = QLabel(
            "Direct API uses provider keys and bills per usage. Codex Subscription "
            "runs BehaveAgent through your ChatGPT/Codex subscription, which can be "
            "cheaper for frequent use; ChatGPT plan limits apply. Specialist visual "
            "grounding models such as SEED-VL, Molmo, and Gemini image remain separate."
        )
        runtime_help.setWordWrap(True)
        runtime_help.setStyleSheet("color: #555;")
        runtime_layout.addWidget(runtime_help)
        self.agent_runtime_combo = QComboBox()
        self.agent_runtime_combo.addItem(
            "Direct API — provider usage billing",
            "direct_api",
        )
        self.agent_runtime_combo.addItem(
            "Codex Subscription — ChatGPT plan",
            "codex_subscription",
        )
        runtime_layout.addWidget(self.agent_runtime_combo)
        codex_model_row = QHBoxLayout()
        codex_model_row.addWidget(QLabel("Codex model:"))
        self.codex_model_combo = QComboBox()
        self.codex_model_combo.setEditable(True)
        self.codex_model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.codex_model_combo.addItem("Codex default", "")
        available_codex_models = self.settings.get_available_codex_models() if self.settings else []
        for model_name in available_codex_models:
            self.codex_model_combo.addItem(model_name, model_name)
        self.codex_model_edit = self.codex_model_combo.lineEdit()
        self.codex_model_edit.setPlaceholderText("Codex default")
        codex_model_row.addWidget(self.codex_model_combo)
        runtime_layout.addLayout(codex_model_row)
        auth_row = QHBoxLayout()
        self.codex_connect_button = QPushButton("Connect ChatGPT")
        self.codex_connect_button.clicked.connect(self._connect_codex)
        self.codex_status_button = QPushButton("Check status")
        self.codex_status_button.clicked.connect(self._check_codex_status)
        self.codex_logout_button = QPushButton("Sign out")
        self.codex_logout_button.clicked.connect(self._logout_codex)
        auth_row.addWidget(self.codex_connect_button)
        auth_row.addWidget(self.codex_status_button)
        auth_row.addWidget(self.codex_logout_button)
        auth_row.addStretch()
        runtime_layout.addLayout(auth_row)
        self.codex_status_label = QLabel("Codex account status not checked.")
        self.codex_status_label.setWordWrap(True)
        self.codex_status_label.setStyleSheet("color: #555;")
        runtime_layout.addWidget(self.codex_status_label)
        runtime_group.setLayout(runtime_layout)
        layout.addWidget(runtime_group)

        current_group = QGroupBox("Agent Model")
        current_layout = QVBoxLayout()
        model_help = QLabel(
            "Choose the provider model used by Direct API. Codex Subscription "
            "uses the Codex model field above. Recognized provider defaults are "
            "saved to config.env."
        )
        model_help.setWordWrap(True)
        model_help.setStyleSheet("color: #555;")
        current_layout.addWidget(model_help)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)

        available_models = self.settings.get_available_models() if self.settings else []
        for provider, model_name in available_models:
            display_name = f"{provider}: {model_name}"
            self.model_combo.addItem(display_name, model_name)

        self.model_combo.insertSeparator(self.model_combo.count())
        self.model_combo.addItem("Custom Model...", "")

        current_layout.addWidget(self.model_combo)
        current_group.setLayout(current_layout)
        layout.addWidget(current_group)

        api_group = QGroupBox("API Keys")
        api_layout = QVBoxLayout()
        api_help = QLabel("Save writes edited keys to config.env and applies them to this session.")
        api_help.setWordWrap(True)
        api_help.setStyleSheet("color: #555;")
        api_layout.addWidget(api_help)

        api_form = QFormLayout()
        api_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        for name, provider in self._PROVIDER_FIELDS.items():
            setattr(self, name, _add_api_key_field(api_form, provider, "Stored in config.env"))
        api_layout.addLayout(api_form)
        api_group.setLayout(api_layout)
        layout.addWidget(api_group)

        info_group = QGroupBox("Available Direct API Models")
        info_layout = QVBoxLayout()

        # Show curated choices plus configured provider defaults.
        if available_models:
            for provider, model_name in available_models:
                model_label = QLabel(f"• {provider}: {model_name}")
                model_label.setStyleSheet("color: #555; padding: 2px;")
                info_layout.addWidget(model_label)
        else:
            info_label = QLabel("No models configured")
            info_label.setStyleSheet("color: #999; font-style: italic;")
            info_layout.addWidget(info_label)

        info_group.setLayout(info_layout)
        layout.addWidget(info_group)

        layout.addStretch()
        return widget

    def _set_codex_buttons_enabled(self, enabled: bool) -> None:
        self.codex_connect_button.setEnabled(enabled)
        self.codex_status_button.setEnabled(enabled)
        self.codex_logout_button.setEnabled(enabled)

    def _run_codex_account_job(self, action: str) -> None:
        if not self.settings:
            return
        self._set_codex_buttons_enabled(False)
        self.codex_status_label.setText("Working…")
        values = self.settings.get_runtime_settings()

        def worker() -> None:
            try:
                from core.codex_auth import (
                    codex_runtime_status,
                    login_chatgpt,
                    logout_codex,
                )

                if action == "login":
                    account = login_chatgpt(
                        values,
                        on_auth_url=self.codex_auth_url.emit,
                    )
                    result = codex_runtime_status(values)
                    message = (
                        "Connected to ChatGPT"
                        + (f" ({account.get('plan')})" if account.get("plan") else "")
                        + f". Model: {result['resolved_model']}; "
                        "App Server compatibility: ready. "
                        "Save settings to use Codex Subscription."
                    )
                    self.codex_auth_finished.emit(True, message)
                elif action == "logout":
                    logout_codex(values)
                    self.codex_auth_finished.emit(
                        True,
                        "Signed out of Codex. Direct API is selected.",
                    )
                else:
                    result = codex_runtime_status(values)
                    if result.get("connected"):
                        detail = result.get("plan") or "unknown plan"
                        version = f"; Codex CLI {result['cli_version']}" if result.get("cli_version") else ""
                        self.codex_auth_finished.emit(
                            True,
                            f"Connected to ChatGPT ({detail}). "
                            f"Model: {result['resolved_model']}; "
                            f"App Server compatibility: ready{version}.",
                        )
                    else:
                        self.codex_auth_finished.emit(
                            False,
                            "Codex is not connected to a ChatGPT account.",
                        )
            except Exception as exc:
                self.codex_auth_finished.emit(False, str(exc))

        threading.Thread(
            target=worker,
            name=f"behaveagent-codex-{action}",
            daemon=True,
        ).start()

    def _connect_codex(self) -> None:
        self._run_codex_account_job("login")

    def _check_codex_status(self) -> None:
        self._run_codex_account_job("status")

    def _logout_codex(self) -> None:
        self._run_codex_account_job("logout")

    def _on_codex_auth_finished(self, success: bool, message: str) -> None:
        self._set_codex_buttons_enabled(True)
        self.codex_status_label.setText(message)
        self.codex_status_label.setStyleSheet("color: #287a3b;" if success else "color: #a33;")
        if success and message.startswith("Connected"):
            index = self.agent_runtime_combo.findData("codex_subscription")
            if index >= 0:
                self.agent_runtime_combo.setCurrentIndex(index)
        elif success and message.startswith("Signed out"):
            index = self.agent_runtime_combo.findData("direct_api")
            if index >= 0:
                self.agent_runtime_combo.setCurrentIndex(index)

    def _create_paths_tab(self):
        """Create paths settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        videos_group = QGroupBox("Videos Directory")
        videos_layout = QVBoxLayout()
        videos_path_layout = QHBoxLayout()
        self.videos_path_edit = QLineEdit()
        videos_path_button = QPushButton("Browse...")
        videos_path_button.clicked.connect(lambda: self._browse_directory(self.videos_path_edit))
        videos_path_layout.addWidget(self.videos_path_edit)
        videos_path_layout.addWidget(videos_path_button)
        videos_layout.addLayout(videos_path_layout)
        videos_group.setLayout(videos_layout)
        layout.addWidget(videos_group)

        sessions_group = QGroupBox("Sessions Directory")
        sessions_layout = QVBoxLayout()
        sessions_path_layout = QHBoxLayout()
        self.sessions_path_edit = QLineEdit()
        sessions_path_button = QPushButton("Browse...")
        sessions_path_button.clicked.connect(lambda: self._browse_directory(self.sessions_path_edit))
        sessions_path_layout.addWidget(self.sessions_path_edit)
        sessions_path_layout.addWidget(sessions_path_button)
        sessions_layout.addLayout(sessions_path_layout)
        sessions_group.setLayout(sessions_layout)
        layout.addWidget(sessions_group)

        model_library_group = QGroupBox("Tracking Model Library")
        model_library_layout = QVBoxLayout()
        model_library_path_layout = QHBoxLayout()
        self.model_library_path_edit = QLineEdit()
        model_library_path_button = QPushButton("Browse...")
        model_library_path_button.clicked.connect(
            lambda: self._browse_directory(self.model_library_path_edit)
        )
        model_library_path_layout.addWidget(self.model_library_path_edit)
        model_library_path_layout.addWidget(model_library_path_button)
        model_library_layout.addLayout(model_library_path_layout)
        self.model_auto_suggest_checkbox = QCheckBox(
            "Suggest compatible trained models before new tracking runs"
        )
        model_library_layout.addWidget(self.model_auto_suggest_checkbox)
        model_library_group.setLayout(model_library_layout)
        layout.addWidget(model_library_group)

        layout.addStretch()
        return widget

    def _create_tools_tab(self):
        """Create tools settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        tools_group = QGroupBox("Agent capabilities")
        tools_layout = QVBoxLayout()
        help_label = QLabel(
            "Disabled tools are hidden from the agent. Core workspace abilities such as coding, file reading, data browsing, and video search always stay available."
        )
        help_label.setWordWrap(True)
        help_label.setStyleSheet("color: #555;")
        tools_layout.addWidget(help_label)

        self.tool_checkboxes = {}
        for item in TOOL_CATALOG:
            tool_key = item["key"]
            checkbox = QCheckBox(item["label"])
            checkbox.setToolTip(item["description"])
            self.tool_checkboxes[tool_key] = checkbox
            tools_layout.addWidget(checkbox)

            description = QLabel(item["description"])
            description.setWordWrap(True)
            description.setStyleSheet("color: #6b7280; font-size: 11px; margin-left: 22px;")
            tools_layout.addWidget(description)

        tools_group.setLayout(tools_layout)
        layout.addWidget(tools_group)

        layout.addStretch()
        return widget

    def _create_skills_tab(self):
        """Create skills settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        path_group = QGroupBox("Skills Library")
        path_layout = QVBoxLayout()
        path_row = QHBoxLayout()
        self.skills_path_edit = QLineEdit()
        skills_path_button = QPushButton("Browse...")
        skills_path_button.clicked.connect(lambda: self._browse_directory(self.skills_path_edit))
        path_row.addWidget(self.skills_path_edit)
        path_row.addWidget(skills_path_button)
        path_layout.addLayout(path_row)

        helper_label = QLabel("Small, reusable techniques saved as markdown files in this folder.")
        helper_label.setStyleSheet("color: #666;")
        helper_label.setWordWrap(True)
        path_layout.addWidget(helper_label)
        path_group.setLayout(path_layout)
        layout.addWidget(path_group)

        protocols_group = QGroupBox("Protocols Library")
        protocols_layout = QVBoxLayout()
        protocols_row = QHBoxLayout()
        self.protocols_path_edit = QLineEdit()
        protocols_path_button = QPushButton("Browse...")
        protocols_path_button.clicked.connect(lambda: self._browse_directory(self.protocols_path_edit))
        protocols_row.addWidget(self.protocols_path_edit)
        protocols_row.addWidget(protocols_path_button)
        protocols_layout.addLayout(protocols_row)
        protocols_helper = QLabel("Full-experiment analysis workflows are saved here, separate from skills.")
        protocols_helper.setStyleSheet("color: #666;")
        protocols_helper.setWordWrap(True)
        protocols_layout.addWidget(protocols_helper)
        protocols_group.setLayout(protocols_layout)
        layout.addWidget(protocols_group)

        runtime_group = QGroupBox("Runtime Retrieval")
        runtime_layout = QVBoxLayout()
        self.skills_auto_checkbox = QCheckBox("Automatically load relevant skills during execution")
        runtime_layout.addWidget(self.skills_auto_checkbox)

        max_active_row = QHBoxLayout()
        max_active_row.addWidget(QLabel("Max skills active at once:"))
        self.skills_max_active_spinbox = QSpinBox()
        self.skills_max_active_spinbox.setRange(1, 10)
        self.skills_max_active_spinbox.setToolTip(
            "How many skill instruction sets may be injected into context at once. "
            "Lower keeps the prompt lean."
        )
        max_active_row.addWidget(self.skills_max_active_spinbox)
        max_active_row.addStretch()
        runtime_layout.addLayout(max_active_row)

        runtime_group.setLayout(runtime_layout)
        layout.addWidget(runtime_group)

        learning_group = QGroupBox("Skill & Protocol Learning")
        learning_layout = QVBoxLayout()
        self.skills_auto_draft_checkbox = QCheckBox(
            "Auto-draft reusable skills/protocols for review after successful work"
        )
        learning_layout.addWidget(self.skills_auto_draft_checkbox)

        cadence_row = QHBoxLayout()
        cadence_row.addWidget(QLabel("Review recent runs for new skills every:"))
        self.skills_cadence_spinbox = QSpinBox()
        self.skills_cadence_spinbox.setRange(1, 100)
        self.skills_cadence_spinbox.setSuffix(" runs")
        self.skills_cadence_spinbox.setToolTip(
            "How often the agent reflects across recent runs to propose a skill or "
            "protocol. Drafts are saved disabled for your review."
        )
        cadence_row.addWidget(self.skills_cadence_spinbox)
        cadence_row.addStretch()
        learning_layout.addLayout(cadence_row)

        # Advanced: duplicate-suppression sensitivity.
        dup_row = QHBoxLayout()
        dup_row.addWidget(QLabel("Treat as duplicate at similarity ≥"))
        self.skills_duplicate_slider = QSlider(Qt.Orientation.Horizontal)
        self.skills_duplicate_slider.setRange(0, 100)
        self.skills_duplicate_slider.setToolTip(
            "How similar a proposal must be to an existing skill/protocol before it is "
            "skipped as a duplicate. Lower = suppress more aggressively (fewer drafts); "
            "higher = only near-exact matches are skipped (more drafts)."
        )
        self.skills_duplicate_value_label = QLabel("90%")
        self.skills_duplicate_slider.valueChanged.connect(
            lambda v: self.skills_duplicate_value_label.setText(f"{v}%")
        )
        dup_row.addWidget(self.skills_duplicate_slider)
        dup_row.addWidget(self.skills_duplicate_value_label)
        learning_layout.addLayout(dup_row)

        learning_helper = QLabel(
            "Proposals are drafted disabled; a green dot (top-right) signals drafts awaiting review."
        )
        learning_helper.setStyleSheet("color: #666;")
        learning_helper.setWordWrap(True)
        learning_layout.addWidget(learning_helper)
        learning_group.setLayout(learning_layout)
        layout.addWidget(learning_group)

        manage_button = QPushButton("Manage Skills...")
        manage_button.clicked.connect(self._manage_skills)
        layout.addWidget(manage_button)

        layout.addStretch()
        return widget

    def _browse_directory(self, line_edit: QLineEdit):
        """Browse for directory"""
        directory = QFileDialog.getExistingDirectory(self, "Select Directory", line_edit.text())
        if directory:
            line_edit.setText(directory)

    def _load_settings(self):
        """Load current settings"""
        if not self.settings:
            return

        self.review_anchors_checkbox.setChecked(
            self.settings.get("tracking/review_anchors_before_tracking", False)
        )
        current_roi_backbone = self.settings.get("tracking/roi_pose_backbone", "efficientnet_v2_s")
        roi_backbone_idx = self.roi_pose_backbone_combo.findData(current_roi_backbone)
        if roi_backbone_idx >= 0:
            self.roi_pose_backbone_combo.setCurrentIndex(roi_backbone_idx)
        self.target_anchor_count_spinbox.setValue(self.settings.get("tracking/target_anchor_count", 40))
        self.iterative_refinement_checkbox.setChecked(
            self.settings.get("tracking/iterative_refinement_enabled", False)
        )
        self.iterative_refinement_rounds_spinbox.setValue(
            self.settings.get("tracking/iterative_refinement_rounds", 1)
        )
        self.iterative_refinement_frames_spinbox.setValue(
            self.settings.get("tracking/iterative_refinement_frames", 20)
        )
        self.iterative_refinement_inference_stride_spinbox.setValue(
            self.settings.get("tracking/iterative_refinement_inference_stride", 1)
        )
        self.iterative_refinement_review_checkbox.setChecked(
            self.settings.get("tracking/iterative_refinement_review", True)
        )
        self._update_iterative_refinement_controls(self.iterative_refinement_checkbox.isChecked())
        legacy_validation_enabled = self.settings.get("tracking/training_validation_enabled", False)
        current_validation_mode = self.settings.get("tracking/training_validation_mode", None)
        if not current_validation_mode:
            current_validation_mode = "kfold" if legacy_validation_enabled else "none"
        validation_mode_idx = self.training_validation_mode_combo.findData(current_validation_mode)
        if validation_mode_idx < 0:
            validation_mode_idx = 0
        self.training_validation_mode_combo.setCurrentIndex(validation_mode_idx)
        self.training_validation_checkbox.setChecked(current_validation_mode != "none")
        validation_fraction = float(self.settings.get("tracking/training_validation_fraction", 0.20))
        self.training_validation_fraction_spinbox.setValue(
            max(5, min(50, int(round(validation_fraction * 100.0))))
        )
        self.training_validation_eval_every_spinbox.setValue(
            self.settings.get("tracking/training_validation_eval_every", 10)
        )
        self.training_validation_patience_spinbox.setValue(
            self.settings.get("tracking/training_validation_patience", 6)
        )
        self.training_validation_warmup_spinbox.setValue(
            self.settings.get("tracking/training_validation_warmup_epochs", 80)
        )
        self.training_validation_folds_spinbox.setValue(
            self.settings.get("tracking/training_validation_folds", 5)
        )
        self._update_training_validation_controls(self.training_validation_checkbox.isChecked())
        self.grounding_superres_checkbox.setChecked(
            self.settings.get("tracking/use_superresolution_for_grounding", False)
        )
        current_grounding_superres_scale = self.settings.get("tracking/grounding_superresolution_scale", 4)
        current_grounding_superres_scale_index = self.grounding_superres_scale_combo.findData(
            current_grounding_superres_scale
        )
        if current_grounding_superres_scale_index >= 0:
            self.grounding_superres_scale_combo.setCurrentIndex(current_grounding_superres_scale_index)
        self.grounding_superres_scale_combo.setEnabled(self.grounding_superres_checkbox.isChecked())
        current_backend = self.settings.get("tracking/grounding_backend", "gemini")
        if current_backend == "molmo_video":
            current_backend = "molmo"
        current_backend_index = self.grounding_backend_combo.findData(current_backend)
        if current_backend_index >= 0:
            self.grounding_backend_combo.setCurrentIndex(current_backend_index)
        self.paintpoint_model_edit.setText(os.getenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image-preview"))
        self.paintpoint_direct_bbox_checkbox.setChecked(
            self.settings.get("tracking/paintpoint_use_direct_bbox_localization", True)
        )
        self.paintpoint_manual_examples_checkbox.setChecked(
            self.settings.get("tracking/paintpoint_use_manual_examples", False)
        )
        self.paintpoint_manual_example_count_spinbox.setValue(
            self.settings.get("tracking/paintpoint_manual_example_count", 1)
        )
        self._update_paintpoint_grounding_controls()
        self.chunk_size_spinbox.setValue(self.settings.get("segmentation/chunk_size", 100))
        current_roi_render_mode = self.settings.get("segmentation/roi_video_render_mode", "masked_white")
        current_roi_render_mode_index = self.roi_video_render_mode_combo.findData(current_roi_render_mode)
        if current_roi_render_mode_index >= 0:
            self.roi_video_render_mode_combo.setCurrentIndex(current_roi_render_mode_index)
        runtime_index = self.agent_runtime_combo.findData(self.settings.get("agent/runtime", "direct_api"))
        if runtime_index >= 0:
            self.agent_runtime_combo.setCurrentIndex(runtime_index)
        current_codex_model = str(self.settings.get("codex/model", "") or "")
        codex_index = self.codex_model_combo.findData(current_codex_model)
        if codex_index >= 0:
            self.codex_model_combo.setCurrentIndex(codex_index)
        else:
            self.codex_model_combo.setEditText(current_codex_model)
        current_model = self.settings.get_model_option()
        found = False
        for i in range(self.model_combo.count()):
            if self.model_combo.itemData(i) == current_model:
                self.model_combo.setCurrentIndex(i)
                found = True
                break

        # If model not found in list, add it as a selectable item so
        # currentData() stays consistent with the stored custom model.
        if not found and current_model:
            self.model_combo.addItem(current_model, current_model)
            self.model_combo.setCurrentIndex(self.model_combo.count() - 1)

        for name, provider in self._PROVIDER_FIELDS.items():
            getattr(self, name).setText(os.getenv(SECRET_ENV_KEYS[provider], ""))

        self.videos_path_edit.setText(self.settings.get("paths/videos", "videos"))
        self.sessions_path_edit.setText(self.settings.get("paths/sessions", "conversation_histories"))
        self.model_library_path_edit.setText(self.settings.get("paths/model_library", "model_library"))
        self.skills_path_edit.setText(self.settings.get("paths/skills", "skills"))
        self.protocols_path_edit.setText(self.settings.get("paths/protocols", "protocols"))
        self.model_auto_suggest_checkbox.setChecked(self.settings.get("models/auto_suggest", True))

        self.skills_auto_checkbox.setChecked(self.settings.get("skills/auto_enabled", True))
        self.skills_auto_draft_checkbox.setChecked(self.settings.get("skills/auto_draft_candidates", True))
        self.skills_max_active_spinbox.setValue(int(self.settings.get("skills/max_active", 1)))
        self.skills_cadence_spinbox.setValue(int(self.settings.get("skills/reflection_cadence", 5)))
        dup_pct = int(round(float(self.settings.get("skills/duplicate_threshold", 0.9)) * 100))
        dup_pct = max(60, min(100, dup_pct))
        self.skills_duplicate_slider.setValue(dup_pct)
        self.skills_duplicate_value_label.setText(f"{dup_pct}%")

        for tool_key, checkbox in self.tool_checkboxes.items():
            enabled = self.settings.get(f"tools/{tool_key}", True)
            checkbox.setChecked(enabled)

    def _save_settings(self):
        """Save settings"""
        if not self.settings:
            return

        try:
            self.settings.set(
                "tracking/review_anchors_before_tracking", self.review_anchors_checkbox.isChecked()
            )
            self.settings.set("tracking/roi_pose_backbone", self.roi_pose_backbone_combo.currentData())
            self.settings.set(
                "tracking/target_anchor_count",
                self.target_anchor_count_spinbox.value(),
            )
            validation_mode = (
                self.training_validation_mode_combo.currentData()
                if self.training_validation_checkbox.isChecked()
                else "none"
            )
            self.settings.set(
                "tracking/training_validation_enabled",
                validation_mode != "none",
            )
            self.settings.set("tracking/training_validation_mode", validation_mode)
            self.settings.set(
                "tracking/training_validation_fraction",
                self.training_validation_fraction_spinbox.value() / 100.0,
            )
            self.settings.set(
                "tracking/training_validation_eval_every",
                self.training_validation_eval_every_spinbox.value(),
            )
            self.settings.set(
                "tracking/training_validation_patience",
                self.training_validation_patience_spinbox.value(),
            )
            self.settings.set(
                "tracking/training_validation_warmup_epochs",
                self.training_validation_warmup_spinbox.value(),
            )
            self.settings.set(
                "tracking/training_validation_folds",
                self.training_validation_folds_spinbox.value(),
            )
            self.settings.set(
                "tracking/iterative_refinement_enabled",
                self.iterative_refinement_checkbox.isChecked(),
            )
            self.settings.set(
                "tracking/iterative_refinement_rounds",
                self.iterative_refinement_rounds_spinbox.value(),
            )
            self.settings.set(
                "tracking/iterative_refinement_frames",
                self.iterative_refinement_frames_spinbox.value(),
            )
            self.settings.set(
                "tracking/iterative_refinement_inference_stride",
                self.iterative_refinement_inference_stride_spinbox.value(),
            )
            self.settings.set(
                "tracking/iterative_refinement_review",
                self.iterative_refinement_review_checkbox.isChecked(),
            )
            self.settings.set(
                "tracking/use_superresolution_for_grounding",
                self.grounding_superres_checkbox.isChecked(),
            )
            self.settings.set(
                "tracking/grounding_superresolution_scale",
                self.grounding_superres_scale_combo.currentData(),
            )
            self.settings.set("tracking/grounding_backend", self.grounding_backend_combo.currentData())
            self.settings.set(
                "tracking/paintpoint_use_direct_bbox_localization",
                self.paintpoint_direct_bbox_checkbox.isChecked(),
            )
            self.settings.set(
                "tracking/paintpoint_use_manual_examples",
                self.paintpoint_manual_examples_checkbox.isChecked(),
            )
            self.settings.set(
                "tracking/paintpoint_manual_example_count",
                self.paintpoint_manual_example_count_spinbox.value(),
            )
            self.settings.set("segmentation/chunk_size", self.chunk_size_spinbox.value())
            self.settings.set(
                "segmentation/roi_video_render_mode",
                self.roi_video_render_mode_combo.currentData(),
            )
            self.settings.set(
                "agent/runtime",
                self.agent_runtime_combo.currentData(),
            )
            codex_text = self.codex_model_combo.currentText().strip()
            codex_index = self.codex_model_combo.currentIndex()
            selected_codex_model = (
                self.codex_model_combo.currentData()
                if codex_index >= 0 and codex_text == self.codex_model_combo.itemText(codex_index)
                else codex_text
            )
            self.settings.set("codex/model", str(selected_codex_model or "").strip())
            model_text = self.model_combo.currentText().strip()
            model_index = self.model_combo.currentIndex()
            selected_model = self.model_combo.currentData()
            if (
                not selected_model
                or model_index < 0
                or model_text != self.model_combo.itemText(model_index).strip()
            ):
                selected_model = model_text
                # Strip a display prefix like "OpenAI: gpt-4", but keep
                # routing ids such as "ollama:llama3" intact.
                prefix, _, remainder = selected_model.partition(":")
                known_providers = {
                    provider.strip().lower()
                    for provider, _model in (self.settings.get_available_models() if self.settings else [])
                }
                if remainder and prefix.strip().lower() in known_providers:
                    selected_model = remainder.strip()

            if selected_model:
                self.settings.set_model_option(selected_model)
                self.settings.update_default_model_in_config(
                    selected_model, self.model_combo.currentText().strip()
                )

            # A setting change must not persist credentials inherited from the shell.
            updates = {
                SECRET_ENV_KEYS[provider]: getattr(self, name).text().strip()
                for name, provider in self._PROVIDER_FIELDS.items()
                if getattr(self, name).text() != self._loaded_state.get(name, "")
            }
            if self.paintpoint_model_edit.text() != self._loaded_state.get("paintpoint_model_edit"):
                updates["GEMINI_IMAGE_MODEL"] = (
                    self.paintpoint_model_edit.text().strip() or "gemini-3.1-flash-image-preview"
                )
            if updates:
                self.settings.update_config_env_values(updates)

            self.settings.set("paths/videos", self.videos_path_edit.text())
            self.settings.set("paths/sessions", self.sessions_path_edit.text())
            self.settings.set(
                "paths/model_library", self.model_library_path_edit.text().strip() or "model_library"
            )
            self.settings.set("paths/skills", self.skills_path_edit.text().strip() or "skills")
            self.settings.set("paths/protocols", self.protocols_path_edit.text().strip() or "protocols")
            self.settings.set("models/auto_suggest", self.model_auto_suggest_checkbox.isChecked())

            self.settings.set("skills/auto_enabled", self.skills_auto_checkbox.isChecked())
            self.settings.set("skills/auto_draft_candidates", self.skills_auto_draft_checkbox.isChecked())
            self.settings.set("skills/max_active", self.skills_max_active_spinbox.value())
            self.settings.set("skills/reflection_cadence", self.skills_cadence_spinbox.value())
            self.settings.set("skills/duplicate_threshold", self.skills_duplicate_slider.value() / 100.0)

            for tool_key, checkbox in self.tool_checkboxes.items():
                self.settings.set(f"tools/{tool_key}", checkbox.isChecked())

            self.settings.sync()
            self._loaded_state = self._snapshot_state()
            self.settings_changed.emit()
            self.accept()
            return True

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save settings:\n{str(e)}")
            return False

    def _snapshot_state(self) -> dict:
        """Capture the value of every settings-bearing widget for change detection."""
        state: dict = {}

        def grab(name, accessor):
            widget = getattr(self, name, None)
            if widget is None:
                return
            try:
                state[name] = accessor(widget)
            except Exception:
                pass

        for name in (
            "review_anchors_checkbox",
            "iterative_refinement_checkbox",
            "iterative_refinement_review_checkbox",
            "grounding_superres_checkbox",
            "training_validation_checkbox",
            "paintpoint_direct_bbox_checkbox",
            "paintpoint_manual_examples_checkbox",
            "model_auto_suggest_checkbox",
            "skills_auto_checkbox",
            "skills_auto_draft_checkbox",
        ):
            grab(name, lambda w: w.isChecked())
        for name in (
            "roi_pose_backbone_combo",
            "grounding_superres_scale_combo",
            "grounding_backend_combo",
            "roi_video_render_mode_combo",
            "model_combo",
            "training_validation_mode_combo",
            "agent_runtime_combo",
            "codex_model_combo",
        ):
            grab(name, lambda w: (w.currentData(), w.currentText()))
        for name in (
            "target_anchor_count_spinbox",
            "training_validation_fraction_spinbox",
            "training_validation_eval_every_spinbox",
            "training_validation_patience_spinbox",
            "training_validation_warmup_spinbox",
            "training_validation_folds_spinbox",
            "iterative_refinement_rounds_spinbox",
            "iterative_refinement_frames_spinbox",
            "iterative_refinement_inference_stride_spinbox",
            "chunk_size_spinbox",
            "paintpoint_manual_example_count_spinbox",
            "skills_max_active_spinbox",
            "skills_cadence_spinbox",
            "skills_duplicate_slider",
        ):
            grab(name, lambda w: w.value())
        for name in (
            *self._PROVIDER_FIELDS,
            "videos_path_edit",
            "sessions_path_edit",
            "model_library_path_edit",
            "skills_path_edit",
            "protocols_path_edit",
            "paintpoint_model_edit",
        ):
            grab(name, lambda w: w.text())
        tool_checkboxes = getattr(self, "tool_checkboxes", None)
        if isinstance(tool_checkboxes, dict):
            state["tool_checkboxes"] = {key: cb.isChecked() for key, cb in tool_checkboxes.items()}
        return state

    def _has_unsaved_changes(self) -> bool:
        try:
            return self._snapshot_state() != getattr(self, "_loaded_state", None)
        except Exception:
            return False

    def _prompt_unsaved(self) -> str:
        """Ask what to do about unsaved changes. Returns 'save', 'discard', or 'cancel'."""
        box = QMessageBox(self)
        box.setWindowTitle("Unsaved changes")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText("You have unsaved settings changes.")
        box.setInformativeText("Save them before closing?")
        save_btn = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole)
        discard_btn = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(save_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is save_btn:
            return "save"
        if clicked is discard_btn:
            return "discard"
        return "cancel"

    def reject(self):
        if self._has_unsaved_changes():
            choice = self._prompt_unsaved()
            if choice == "cancel":
                return
            if choice == "save":
                self._save_settings()
                return
        super().reject()

    def closeEvent(self, event):
        if self._has_unsaved_changes():
            choice = self._prompt_unsaved()
            if choice == "cancel":
                event.ignore()
                return
            if choice == "save":
                if self._save_settings():
                    event.accept()
                else:
                    event.ignore()
                return
        event.accept()

    def _update_iterative_refinement_controls(self, enabled: bool):
        self.iterative_refinement_rounds_spinbox.setEnabled(bool(enabled))
        self.iterative_refinement_frames_spinbox.setEnabled(bool(enabled))
        self.iterative_refinement_inference_stride_spinbox.setEnabled(bool(enabled))
        self.iterative_refinement_review_checkbox.setEnabled(bool(enabled))

    def _update_training_validation_controls(self, enabled: bool):
        active = bool(enabled)
        mode = self.training_validation_mode_combo.currentData() if active else "none"
        self.training_validation_mode_combo.setEnabled(active)
        holdout_active = active and mode == "holdout"
        kfold_active = active and mode == "kfold"
        for widget in (
            self.training_validation_fraction_label,
            self.training_validation_fraction_spinbox,
            self.training_validation_eval_every_label,
            self.training_validation_eval_every_spinbox,
            self.training_validation_patience_label,
            self.training_validation_patience_spinbox,
            self.training_validation_warmup_label,
            self.training_validation_warmup_spinbox,
        ):
            widget.setEnabled(holdout_active)
        self.training_validation_folds_label.setEnabled(kfold_active)
        self.training_validation_folds_spinbox.setEnabled(kfold_active)

    def _update_paintpoint_grounding_controls(self, *args):
        is_paintpoint = self.grounding_backend_combo.currentData() == "paintpoint"
        self.paintpoint_grounding_group.setVisible(is_paintpoint)
        self.paintpoint_manual_example_count_spinbox.setEnabled(
            is_paintpoint and self.paintpoint_manual_examples_checkbox.isChecked()
        )
        self._update_grounding_superres_controls()

    def _update_grounding_superres_controls(self, *args):
        # Only enable/disable here: unchecking would destroy the stored
        # preference for the other backend. The runtime already ignores
        # superresolution when the PaintPoint backend is active.
        is_paintpoint = self.grounding_backend_combo.currentData() == "paintpoint"
        self.grounding_superres_checkbox.setEnabled(not is_paintpoint)
        self.grounding_superres_scale_combo.setEnabled(
            (not is_paintpoint) and self.grounding_superres_checkbox.isChecked()
        )

    def _manage_skills(self):
        """Open the skills manager dialog."""
        if self.settings:
            self.settings.set("paths/skills", self.skills_path_edit.text().strip() or "skills")
            self.settings.sync()

        dialog = SkillsDialog(self, self.settings)
        dialog.exec()
