"""Discovery Mode configuration dialog."""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from core._discovery.config import discovery_profile_summary
from core.discovery import DISCOVERY_PROFILES, DiscoveryConfig


class DiscoveryConfigDialog(QDialog):
    """Collect budget and guardrail settings before launching Discovery Mode."""

    def __init__(
        self,
        parent=None,
        *,
        initial_goal: str = "",
        initial_config: DiscoveryConfig | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Discovery Mode")
        self.setMinimumWidth(560)
        self._applying_profile = False
        config = (initial_config or DiscoveryConfig()).normalized()
        self._init_ui(initial_goal or config.goal, config)

    @staticmethod
    def _select_combo_data(combo: QComboBox, value: str) -> None:
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    def _init_ui(self, initial_goal: str, config: DiscoveryConfig):
        layout = QVBoxLayout(self)

        caution_row = QHBoxLayout()
        self.caution_button = QPushButton("!")
        self.caution_button.setCheckable(True)
        self.caution_button.setToolTip("Show Discovery Mode caution")
        self.caution_button.setFixedSize(26, 26)
        self.caution_button.setStyleSheet(
            "QPushButton {"
            "background: #dc2626; color: white; border: none; border-radius: 13px; "
            "font-weight: 800; font-size: 14px;"
            "}"
            "QPushButton:hover { background: #b91c1c; }"
            "QPushButton:checked { background: #991b1b; }"
        )
        caution_row.addWidget(self.caution_button)
        caution_hint = QLabel("Discovery caution")
        caution_hint.setStyleSheet("color: #991b1b; font-weight: 600;")
        caution_row.addWidget(caution_hint)
        caution_row.addStretch()
        layout.addLayout(caution_row)

        self.caution_label = QLabel(
            "Discovery Mode can cost tokens and should be used as exploratory support with caution. "
            "Results must be validated with a human in the loop; final responsibility for data reports, "
            "claims, and publication always remains with the researcher."
        )
        self.caution_label.setWordWrap(True)
        self.caution_label.setStyleSheet(
            "color: #6b4f00; background: #fff7d6; border: 1px solid #ead48a; "
            "border-radius: 4px; padding: 8px;"
        )
        self.caution_label.hide()
        layout.addWidget(self.caution_label)
        self.caution_button.toggled.connect(self.caution_label.setVisible)

        form = QFormLayout()
        self.profile_combo = QComboBox()
        self.profile_combo.addItem("Custom", "custom")
        for name, preset in DISCOVERY_PROFILES.items():
            self.profile_combo.addItem(f"{name.title()} (up to {preset['max_minutes'] / 60:g} h)", name)
        self.profile_combo.setToolTip(
            "Run-length preset that fills the budget fields below; editing them switches back to Custom.\n"
            + "\n".join(f"{name.title()}: {discovery_profile_summary(name)}." for name in DISCOVERY_PROFILES)
        )
        self._select_combo_data(self.profile_combo, config.profile)
        form.addRow("Profile", self.profile_combo)

        self.goal_edit = QLineEdit()
        self.goal_edit.setPlaceholderText("e.g. Find unexpected spatial strategy or behavior patterns")
        self.goal_edit.setText(initial_goal)
        self.goal_edit.setToolTip(
            "What discovery should try to explore or explain. "
            "Example: Find unexpected spatial strategy during the first 10 minutes."
        )
        form.addRow("Discovery goal", self.goal_edit)

        resume_row = QHBoxLayout()
        self.resume_run_edit = QLineEdit()
        self.resume_run_edit.setPlaceholderText("Optional Discovery run directory")
        resume_row.addWidget(self.resume_run_edit)
        resume_button = QPushButton("Browse…")
        resume_button.clicked.connect(self._browse_resume_run)
        resume_row.addWidget(resume_button)
        form.addRow("Resume run", resume_row)

        self.max_rounds_spinbox = QSpinBox()
        self.max_rounds_spinbox.setRange(1, 25)
        self.max_rounds_spinbox.setValue(config.max_rounds)
        self.max_rounds_spinbox.setToolTip(
            "Maximum hypothesis/critique/director cycles. More rounds can find more ideas but spend more tokens. "
            "Example: 3 for a balanced exploratory run."
        )
        form.addRow("Max rounds", self.max_rounds_spinbox)

        self.max_minutes_spinbox = QSpinBox()
        self.max_minutes_spinbox.setRange(1, 24 * 60)
        self.max_minutes_spinbox.setValue(config.max_minutes)
        self.max_minutes_spinbox.setSuffix(" min")
        self.max_minutes_spinbox.setToolTip(
            "Wall-clock time limit for the discovery run. The run stops when this budget is reached. "
            "Example: 20 min for a bounded first pass."
        )
        form.addRow("Max time", self.max_minutes_spinbox)

        self.max_landscape_analyses_spinbox = QSpinBox()
        self.max_landscape_analyses_spinbox.setRange(1, 40)
        self.max_landscape_analyses_spinbox.setValue(config.max_landscape_analyses)
        self.max_landscape_analyses_spinbox.setToolTip(
            "Maximum broad landscape surveys before hypothesis-directed work. "
            "This budget is independent of the downstream analysis budget. "
            "Example: 1 for a small first pass or 24 for Max."
        )
        form.addRow("Max landscape analyses", self.max_landscape_analyses_spinbox)

        self.max_react_analyses_spinbox = QSpinBox()
        self.max_react_analyses_spinbox.setRange(1, 160)
        self.max_react_analyses_spinbox.setValue(config.max_react_analyses)
        self.max_react_analyses_spinbox.setToolTip(
            "Maximum definition, preparation, and hypothesis-directed analyses after landscape. "
            "This budget is not reduced by landscape surveys. Example: 2 for a bounded first pass."
        )
        form.addRow("Max downstream analyses", self.max_react_analyses_spinbox)

        self.parallel_analyses_spinbox = QSpinBox()
        self.parallel_analyses_spinbox.setRange(1, 6)
        self.parallel_analyses_spinbox.setValue(config.parallel_analyses)
        self.parallel_analyses_spinbox.setToolTip(
            "Number of independent analyses that may run concurrently. "
            "The default is 3; choose 1 for serial execution. GPU-heavy tool calls "
            "remain serialized within the run."
        )
        form.addRow("Parallel analyses", self.parallel_analyses_spinbox)

        self.max_tool_calls_spinbox = QSpinBox()
        self.max_tool_calls_spinbox.setRange(1, 500)
        self.max_tool_calls_spinbox.setValue(config.max_tool_calls)
        self.max_tool_calls_spinbox.setToolTip(
            "Tool-call budget passed to discovery analysis roles. Lower values reduce cost and runaway exploration. "
            "Example: 20 for a compact run."
        )
        form.addRow("Tool-call budget", self.max_tool_calls_spinbox)

        self.max_vlm_calls_spinbox = QSpinBox()
        self.max_vlm_calls_spinbox.setRange(0, 200)
        self.max_vlm_calls_spinbox.setValue(config.max_vlm_calls)
        self.max_vlm_calls_spinbox.setToolTip(
            "Maximum visual-inspection calls allowed for QA or calibration. These can add cost. "
            "Example: 4 to inspect a few borderline frames or overlays."
        )
        form.addRow("Visual-inspection budget", self.max_vlm_calls_spinbox)

        self.discovery_depth_combo = QComboBox()
        self.discovery_depth_combo.addItem("Balanced", "balanced")
        self.discovery_depth_combo.addItem("Quick", "quick")
        self.discovery_depth_combo.addItem("Deep", "deep")
        self.discovery_depth_combo.setToolTip(
            "How far Discovery proceeds after broad assay coverage. Quick emphasizes primary findings, "
            "Balanced adds descriptive and limited mechanistic follow-up, and Deep permits competing mechanisms, "
            "residual analysis, and cross-assay synthesis after coverage. Example: Deep for a well-prepared "
            "multi-assay experiment with enough analysis budget."
        )
        self._select_combo_data(
            self.discovery_depth_combo,
            config.discovery_depth,
        )
        form.addRow("Search depth", self.discovery_depth_combo)

        self.trace_level_combo = QComboBox()
        self.trace_level_combo.addItem("Errors only", "errors")
        self.trace_level_combo.addItem("Off", "off")
        self.trace_level_combo.addItem("Full diagnostics", "full")
        self._select_combo_data(self.trace_level_combo, config.trace_level)
        self.trace_level_combo.setToolTip(
            "Controls local Discovery trace payloads. Errors-only avoids large "
            "success snapshots while retaining failure diagnostics."
        )
        form.addRow("Trace detail", self.trace_level_combo)

        layout.addLayout(form)

        self.existing_artifacts_checkbox = QCheckBox(
            "Reuse existing artifacts only (no new tracking or GPU reruns)"
        )
        self.existing_artifacts_checkbox.setChecked(config.existing_artifacts_only)
        self.existing_artifacts_checkbox.setToolTip(
            "Strictly limit Discovery to accepted tracking, geometry, derived artifacts, and saved results. "
            "Example: checked for a review-only run after all primary artifacts are prepared."
        )
        layout.addWidget(self.existing_artifacts_checkbox)

        self.allow_gpu_checkbox = QCheckBox("Allow GPU work and new tracking/segmentation")
        self.allow_gpu_checkbox.setChecked(config.allow_gpu)
        self.allow_gpu_checkbox.setToolTip(
            "Permit expensive GPU-heavy steps such as retracking or model reruns if discovery justifies them. "
            "Example: checked for normal Discovery runs that may need new evidence."
        )
        layout.addWidget(self.allow_gpu_checkbox)
        self.existing_artifacts_checkbox.toggled.connect(self._sync_reuse_only_controls)
        self._sync_reuse_only_controls(self.existing_artifacts_checkbox.isChecked())

        self.allow_vlm_checkbox = QCheckBox("Allow visual inspection calls")
        self.allow_vlm_checkbox.setChecked(config.allow_vlm)
        self.allow_vlm_checkbox.setToolTip(
            "Permit visual QA calls on frames, overlays, and borderline examples. "
            "Example: checked when validating thresholds or geometry visually."
        )
        layout.addWidget(self.allow_vlm_checkbox)

        self.validation_mode_combo = QComboBox()
        self.validation_mode_combo.addItem("Exploratory findings", "exploratory")
        self.validation_mode_combo.addItem("Stronger validation", "strict")
        self.validation_mode_combo.setCurrentIndex(
            max(0, self.validation_mode_combo.findData(config.validation_mode))
        )
        self.validation_mode_combo.setToolTip(
            "Exploratory mode completes valid primary estimates with uncertainty and limitations. "
            "Stronger validation also requires the prospectively planned robustness checks. "
            "Neither setting makes same-data findings independent replication. "
            "Resumed runs retain their original validation policy."
        )
        layout.addWidget(QLabel("Validation"))
        layout.addWidget(self.validation_mode_combo)

        self.dataset_memory_checkbox = QCheckBox(
            "Continue from prior runs on this dataset (inherit definitions and findings)"
        )
        self.dataset_memory_checkbox.setChecked(config.dataset_memory)
        self.dataset_memory_checkbox.setToolTip(
            "Seed this run with the accepted operational definitions and established findings of a previous "
            "Discovery run on the same videos, keeping units and constructs consistent. "
            "Leave unchecked for an independent replication that starts from a clean slate."
        )
        layout.addWidget(self.dataset_memory_checkbox)

        self.profile_combo.currentIndexChanged.connect(self._apply_profile)
        for spinbox in (
            self.max_rounds_spinbox,
            self.max_minutes_spinbox,
            self.max_landscape_analyses_spinbox,
            self.max_react_analyses_spinbox,
            self.parallel_analyses_spinbox,
            self.max_tool_calls_spinbox,
            self.max_vlm_calls_spinbox,
        ):
            spinbox.valueChanged.connect(self._mark_profile_custom)
        self.discovery_depth_combo.currentIndexChanged.connect(self._mark_profile_custom)

        button_row = QHBoxLayout()
        button_row.addStretch()
        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)
        button_row.addWidget(cancel_button)
        start_button = QPushButton("Start Discovery")
        start_button.setStyleSheet("font-weight: 600;")
        start_button.clicked.connect(self.accept)
        button_row.addWidget(start_button)
        layout.addLayout(button_row)
        # Enter in a text field must neither press the caution button nor start a paid run.
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)

    def _sync_reuse_only_controls(self, reuse_only: bool) -> None:
        if reuse_only:
            self.allow_gpu_checkbox.setChecked(False)
        self.allow_gpu_checkbox.setEnabled(not reuse_only)

    def _browse_resume_run(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Select Discovery run directory")
        if selected:
            self.resume_run_edit.setText(selected)

    def resume_run_dir(self) -> str:
        return self.resume_run_edit.text().strip()

    def _apply_profile(self, _index: int) -> None:
        if self._applying_profile:
            return
        preset = DISCOVERY_PROFILES.get(self.profile_combo.currentData())
        if not preset:
            return
        self._applying_profile = True
        try:
            self.max_rounds_spinbox.setValue(preset["max_rounds"])
            self.max_minutes_spinbox.setValue(preset["max_minutes"])
            self.max_landscape_analyses_spinbox.setValue(preset["max_landscape_analyses"])
            self.max_react_analyses_spinbox.setValue(preset["max_react_analyses"])
            if "parallel_analyses" in preset:
                self.parallel_analyses_spinbox.setValue(preset["parallel_analyses"])
            self.max_tool_calls_spinbox.setValue(preset["max_tool_calls"])
            self.max_vlm_calls_spinbox.setValue(preset["max_vlm_calls"])
            self._select_combo_data(
                self.discovery_depth_combo,
                preset["discovery_depth"],
            )
        finally:
            self._applying_profile = False

    def _mark_profile_custom(self, *_args) -> None:
        if self._applying_profile:
            return
        self._applying_profile = True
        try:
            self._select_combo_data(self.profile_combo, "custom")
        finally:
            self._applying_profile = False

    def discovery_config(self) -> DiscoveryConfig:
        return DiscoveryConfig(
            goal=self.goal_edit.text().strip(),
            max_rounds=self.max_rounds_spinbox.value(),
            max_minutes=self.max_minutes_spinbox.value(),
            max_landscape_analyses=self.max_landscape_analyses_spinbox.value(),
            max_react_analyses=self.max_react_analyses_spinbox.value(),
            parallel_analyses=self.parallel_analyses_spinbox.value(),
            max_tool_calls=self.max_tool_calls_spinbox.value(),
            max_vlm_calls=self.max_vlm_calls_spinbox.value(),
            allow_gpu=self.allow_gpu_checkbox.isChecked(),
            allow_vlm=self.allow_vlm_checkbox.isChecked(),
            existing_artifacts_only=self.existing_artifacts_checkbox.isChecked(),
            discovery_depth=self.discovery_depth_combo.currentData() or "balanced",
            profile=self.profile_combo.currentData() or "custom",
            trace_level=self.trace_level_combo.currentData() or "errors",
            dataset_memory=self.dataset_memory_checkbox.isChecked(),
            validation_mode=self.validation_mode_combo.currentData() or "exploratory",
        ).normalized()
