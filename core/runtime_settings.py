"""Shared runtime-setting schema and preference store for BehaveAgent.

The PyQt and terminal front ends use the same JSON-backed behavioral
preferences and build the same ``analysis_data`` payload. GUI-only window
geometry remains in ``QSettings``.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from core.file_store import atomic_write_json


def settings_bool(value: Any, default: bool = False) -> bool:
    """Read an optional switch from a saved configuration or a tool request."""
    if value is None:
        return bool(default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def settings_int(value: Any, default: int = 1, *, minimum: int | None = None) -> int:
    """Coerce a saved integer preference and enforce an optional lower bound."""
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError):
        result = int(default)
    return result if minimum is None else max(int(minimum), result)


def optional_tool_enabled(settings: Any, key: str, default: bool = True) -> bool:
    """Use the same tool switches in system prompts, context and interactive calls."""
    if not isinstance(settings, dict):
        return default
    return settings_bool(settings.get(f"tools/{key}", default))


def _ensure_finite_numbers(value: Any, *, key: str) -> Any:
    """Reject NaN/Infinity before they can enter non-standard JSON state."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{key} requires a finite number")
    if isinstance(value, Mapping):
        for item in value.values():
            _ensure_finite_numbers(item, key=key)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            _ensure_finite_numbers(item, key=key)
    return value


def _validate_autosave_filename(value: str) -> str:
    name = str(value or "").strip()
    if not name or name in {".", ".."} or "/" in name or "\\" in name or Path(name).name != name:
        raise ValueError("session/autosave_filename must be a non-empty file name")
    return name


SECRET_ENV_KEYS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
    "seed-vl": "SEED_VL_API_KEY",
    "seed_vl": "SEED_VL_API_KEY",
    "serp": "SERP_API_KEY",
}
_REQUIRED_MODEL_SETTING_KEYS = frozenset({"model/openai", "model/anthropic", "model/google", "model/current"})


@dataclass(frozen=True)
class SettingSpec:
    """Description and validation policy for one user-adjustable setting."""

    key: str
    default: Any
    category: str
    description: str
    value_type: type
    choices: tuple[Any, ...] = ()
    minimum: float | int | None = None
    maximum: float | int | None = None

    def coerce(self, value: Any) -> Any:
        """Coerce a CLI/QSettings value and validate its constraints."""
        if self.value_type is bool:
            if isinstance(value, str):
                normalized = value.strip().lower()
                if normalized in {"1", "true", "yes", "on", "enabled"}:
                    parsed: Any = True
                elif normalized in {"0", "false", "no", "off", "disabled"}:
                    parsed = False
                else:
                    raise ValueError(f"{self.key} expects true/false, got {value!r}")
            else:
                parsed = bool(value)
        elif self.value_type is int:
            parsed = int(value)
        elif self.value_type is float:
            parsed = float(value)
        elif self.value_type is str:
            parsed = str(value)
        else:
            parsed = value

        parsed = _ensure_finite_numbers(parsed, key=self.key)
        if self.key in _REQUIRED_MODEL_SETTING_KEYS:
            parsed = str(parsed).strip()
            if not parsed:
                raise ValueError(f"{self.key} must be a non-empty model id")
        if self.key == "session/autosave_filename":
            parsed = _validate_autosave_filename(parsed)
        if self.choices and parsed not in self.choices:
            rendered = ", ".join(repr(item) for item in self.choices)
            raise ValueError(f"{self.key} must be one of: {rendered}")
        if self.minimum is not None and parsed < self.minimum:
            raise ValueError(f"{self.key} must be >= {self.minimum}")
        if self.maximum is not None and parsed > self.maximum:
            raise ValueError(f"{self.key} must be <= {self.maximum}")
        return parsed


def _spec(
    key: str,
    default: Any,
    category: str,
    description: str,
    *,
    choices: tuple[Any, ...] = (),
    minimum: float | int | None = None,
    maximum: float | int | None = None,
) -> SettingSpec:
    return SettingSpec(
        key=key,
        default=default,
        category=category,
        description=description,
        value_type=type(default),
        choices=choices,
        minimum=minimum,
        maximum=maximum,
    )


def setting_specs() -> dict[str, SettingSpec]:
    """Return the authoritative registry of runtime-adjustable settings."""
    from core.context_budget import CURRENT_REPL_CODE_CHARS
    from core.llm import ANTHROPIC_MODEL, GOOGLE_MODEL, OPENAI_MODEL
    from tools.tool_catalog import TOOL_CATALOG

    specs = [
        _spec("model/openai", OPENAI_MODEL, "models", "Configured OpenAI model."),
        _spec("model/anthropic", ANTHROPIC_MODEL, "models", "Configured Anthropic model."),
        _spec("model/google", GOOGLE_MODEL, "models", "Configured Google model."),
        _spec("model/current", OPENAI_MODEL, "models", "Main agent model."),
        _spec(
            "agent/runtime",
            "direct_api",
            "models",
            "Main reasoning runtime: provider API billing or ChatGPT/Codex subscription.",
            choices=("direct_api", "codex_subscription"),
        ),
        _spec(
            "codex/model",
            "",
            "models",
            "Optional Codex subscription model id; blank uses the Codex default.",
        ),
        _spec(
            "codex/executable",
            "",
            "models",
            "Optional Codex CLI path or command; blank discovers `codex` on PATH.",
        ),
        _spec(
            "reasoning/effort",
            "high",
            "models",
            "Reasoning effort for models that support it.",
            choices=("low", "medium", "high", "xhigh"),
        ),
        _spec(
            "visual_inspect/reasoning_effort",
            "low",
            "tools",
            "Independent reasoning effort for visual inspection.",
            choices=("low", "medium", "high", "xhigh"),
        ),
        _spec(
            "context/run_summary_model",
            "",
            "models",
            "Optional model for background memory batches; blank uses the main model.",
        ),
        _spec(
            "context/recent_completed_turn_min",
            2,
            "models",
            "Completed conversational turns always retained verbatim in model context.",
            minimum=0,
            maximum=20,
        ),
        _spec(
            "context/recent_completed_turn_max",
            5,
            "models",
            "Maximum completed conversational turns retained verbatim in model context.",
            minimum=1,
            maximum=50,
        ),
        _spec(
            "context/recent_repl_code_chars",
            CURRENT_REPL_CODE_CHARS,
            "models",
            "Recent Python source budget in characters. Zero redacts source where the provider permits it.",
            minimum=0,
        ),
        _spec(
            "context/recent_conversation_token_budget",
            4000,
            "models",
            "Approximate token budget for the active and recent raw conversation window.",
            minimum=500,
            maximum=100000,
        ),
        _spec(
            "agent/recursion_limit",
            400,
            "models",
            "Maximum LangGraph steps allowed in one agent or discovery analysis.",
            minimum=10,
            maximum=1000,
        ),
        _spec("streaming/enabled", True, "models", "Stream assistant tokens as they arrive."),
        _spec(
            "tracking/review_anchors_before_tracking",
            False,
            "tracking",
            "Pause for manual review of anchors before training and of pointing results before use.",
        ),
        _spec(
            "tracking/verbose_diagnostics",
            False,
            "tracking",
            "Print raw tracking prompts, model responses, and backend diagnostics.",
        ),
        _spec(
            "tracking/roi_pose_backbone",
            "efficientnet_v2_s",
            "tracking",
            "Crop-pose backbone architecture.",
            choices=(
                "convnext_tiny",
                "resnet18",
                "resnet50",
                "convnext_small",
                "efficientnet_b0",
                "efficientnet_v2_s",
                "regnet_y_800mf",
                "mobilenet_v3_large",
            ),
        ),
        _spec(
            "tracking/grounding_backend",
            "gemini",
            "tracking",
            "Sparse grounding backend (gemini: Gemini JSON pointing on segmented crops).",
            choices=("gemini", "seedvl", "molmo", "paintpoint", "manual"),
        ),
        _spec(
            "tracking/use_superresolution_for_grounding",
            False,
            "tracking",
            "Apply Real-ESRGAN before sparse grounding.",
        ),
        _spec(
            "tracking/grounding_superresolution_scale",
            4,
            "tracking",
            "Grounding super-resolution scale.",
            choices=(2, 4),
        ),
        _spec(
            "tracking/paintpoint_use_direct_bbox_localization",
            True,
            "tracking",
            "Use direct PaintPoint bounding-box localization; disable to use silhouette segmentation.",
        ),
        _spec(
            "tracking/paintpoint_use_manual_examples",
            False,
            "tracking",
            "Collect manually labeled PaintPoint examples.",
        ),
        _spec(
            "tracking/paintpoint_manual_example_count",
            1,
            "tracking",
            "Number of PaintPoint example frames.",
            minimum=1,
            maximum=5,
        ),
        _spec(
            "tracking/target_anchor_count",
            40,
            "tracking",
            "Initial sparse-anchor budget.",
            minimum=5,
            maximum=500,
        ),
        _spec(
            "tracking/model_preview_frames",
            4,
            "tracking",
            "Representative frames rendered in each identity-free saved-model preview.",
            minimum=1,
            maximum=20,
        ),
        _spec(
            "tracking/model_reuse_max_candidates",
            3,
            "tracking",
            "Maximum compatible saved models to propose.",
            minimum=1,
            maximum=20,
        ),
        _spec(
            "tracking/iterative_refinement_enabled",
            False,
            "tracking",
            "Enable hard-frame iterative refinement.",
        ),
        _spec(
            "tracking/iterative_refinement_rounds",
            1,
            "tracking",
            "Maximum iterative-refinement rounds.",
            minimum=1,
            maximum=3,
        ),
        _spec(
            "tracking/iterative_refinement_frames",
            20,
            "tracking",
            "Hard frames grounded per refinement round.",
            minimum=1,
            maximum=200,
        ),
        _spec(
            "tracking/iterative_refinement_inference_stride",
            1,
            "tracking",
            "Frame interval used by refinement detector passes.",
            minimum=1,
            maximum=100,
        ),
        _spec(
            "tracking/iterative_refinement_review",
            True,
            "tracking",
            "Review newly grounded refinement anchors.",
        ),
        _spec(
            "tracking/training_validation_enabled",
            False,
            "tracking",
            "Use validation while training BehaveAgent pose.",
        ),
        _spec(
            "tracking/training_validation_mode",
            "none",
            "tracking",
            "Training validation strategy.",
            # The backend supports programmatic external validation sets, but
            # neither interactive front end has an input surface for them.
            choices=("none", "holdout", "kfold"),
        ),
        _spec(
            "tracking/training_validation_fraction",
            0.20,
            "tracking",
            "Fraction of anchors reserved for holdout validation.",
            minimum=0.05,
            maximum=0.50,
        ),
        _spec(
            "tracking/training_validation_eval_every",
            10,
            "tracking",
            "Epoch interval between validation evaluations.",
            minimum=1,
            maximum=500,
        ),
        _spec(
            "tracking/training_validation_patience",
            6,
            "tracking",
            "Validation evaluations tolerated without improvement.",
            minimum=0,
            maximum=200,
        ),
        _spec(
            "tracking/training_validation_warmup_epochs",
            80,
            "tracking",
            "Warmup epochs before validation early stopping.",
            minimum=0,
            maximum=2000,
        ),
        _spec(
            "tracking/training_validation_seed",
            13,
            "tracking",
            "Random seed used for validation splits.",
        ),
        _spec(
            "tracking/training_validation_folds",
            5,
            "tracking",
            "Fold count for k-fold validation.",
            minimum=2,
            maximum=20,
        ),
        _spec(
            "models/auto_suggest",
            True,
            "tracking",
            "Suggest compatible tracking models before new training.",
        ),
        _spec(
            "tracking/fine_tune_pool_lineage_anchors",
            True,
            "tracking",
            "When fine-tuning a saved model, also train on the anchors of the models it descends from.",
        ),
        _spec(
            "tracking/fine_tune_max_lineage_videos",
            20,
            "tracking",
            "Maximum earlier videos whose anchors are pooled when fine-tuning a saved model.",
            minimum=0,
            maximum=500,
        ),
        _spec(
            "tracking/fine_tune_warm_start_crop_pose",
            True,
            "tracking",
            "When fine-tuning, initialize the crop pose model from the saved model as well as the detector.",
        ),
        _spec(
            "review/policy",
            "ask",
            "review",
            "Who resolves saved-model, operational-definition and skill decisions: "
            "ask the user, or decide autonomously and log every decision.",
            choices=("ask", "autonomous"),
        ),
        _spec(
            "learning/ledger_path",
            "",
            "learning",
            "Optional JSONL file that collects reuse and learning events across sessions; "
            "empty writes to the experiment's long_term_memory folder.",
        ),
        _spec(
            "learning/reuse_default",
            "suggest",
            "learning",
            "How a new experiment uses the shared definition, playbook and method libraries: offer "
            "matching items with a fit check (suggest), or keep them hidden (off).",
            choices=("suggest", "off"),
        ),
        _spec(
            "learning/playbook_autosuggest",
            True,
            "learning",
            "Offer the best-matching enabled playbook (protocol) when a study starts.",
        ),
        _spec(
            "learning/lessons_enabled",
            True,
            "learning",
            "Remember REPL errors and the change that fixed them, and show the fix when an error recurs.",
        ),
        _spec(
            "segmentation/chunk_size",
            100,
            "segmentation",
            "Frames processed per segmentation chunk.",
            minimum=10,
            maximum=1000,
        ),
        _spec(
            "segmentation/roi_video_render_mode",
            "masked_white",
            "segmentation",
            "Appearance of generated ROI videos.",
            choices=("masked_white", "context_red_outline"),
        ),
        _spec(
            "gemini_optimization/enabled",
            False,
            "segmentation",
            "Optimize videos before Gemini action localization.",
        ),
        _spec(
            "gemini_optimization/resolution_scale",
            2,
            "segmentation",
            "Gemini preprocessing downscale factor.",
            minimum=1,
            maximum=8,
        ),
        _spec(
            "gemini_optimization/target_fps",
            1,
            "segmentation",
            "Gemini preprocessing target frame rate.",
            minimum=1,
            maximum=60,
        ),
        _spec("paths/videos", "videos", "paths", "Default video directory."),
        _spec("paths/sessions", "conversation_histories", "paths", "Experiment/session directory."),
        _spec("paths/skills", "skills", "paths", "Reusable skill library."),
        _spec("paths/protocols", "protocols", "paths", "Protocol library."),
        _spec("paths/model_library", "model_library", "paths", "Tracking model library."),
        _spec(
            "paths/operational_definitions",
            "operational_definition_library",
            "paths",
            "Operational-definition library.",
        ),
        _spec("paths/methods", "method_library", "paths", "Shared analysis-method library."),
        _spec("paths/lessons", "lesson_library", "paths", "Lessons from fixed errors."),
        _spec("skills/auto_enabled", True, "skills", "Retrieve relevant skills automatically."),
        _spec(
            "skills/auto_draft_candidates",
            True,
            "skills",
            "Draft reusable skill candidates from successful runs.",
        ),
        _spec(
            "skills/reflection_cadence",
            5,
            "skills",
            "Eligible runs between skill-reflection attempts.",
            minimum=1,
            maximum=100,
        ),
        _spec(
            "skills/duplicate_threshold",
            0.90,
            "skills",
            "Similarity threshold used to reject duplicate skills.",
            minimum=0.0,
            maximum=1.0,
        ),
        _spec(
            "skills/max_active",
            1,
            "skills",
            "Maximum skill instruction sets active at once.",
            minimum=1,
            maximum=10,
        ),
        _spec(
            "skills/auto_enable_drafts",
            False,
            "skills",
            "Enable auto-drafted skills and protocols without manual review; "
            "applies only under the autonomous review policy.",
        ),
        _spec("session/autosave_enabled", True, "session", "Autosave the active session."),
        _spec("session/autoload_enabled", True, "session", "Load experiment autosave on startup."),
        _spec("session/autosave_filename", "autosave.json", "session", "Autosave filename."),
        _spec(
            "discovery/profile",
            "custom",
            "discovery",
            "Discovery run-length profile preset.",
            choices=("custom", "medium", "high", "max", "ultimate"),
        ),
        _spec(
            "discovery/max_rounds",
            3,
            "discovery",
            "Maximum Discovery Mode rounds.",
            minimum=1,
            maximum=25,
        ),
        _spec(
            "discovery/max_minutes",
            20,
            "discovery",
            "Discovery Mode wall-clock budget.",
            minimum=1,
            maximum=1440,
        ),
        _spec(
            "discovery/max_landscape_analyses",
            1,
            "discovery",
            "Maximum landscape-survey analyses in a discovery run.",
            minimum=1,
            maximum=40,
        ),
        _spec(
            "discovery/max_react_analyses",
            2,
            "discovery",
            "Maximum downstream analyses after the landscape survey.",
            minimum=1,
            maximum=160,
        ),
        _spec(
            "discovery/parallel_analyses",
            3,
            "discovery",
            "Concurrent Discovery analyses; set to 1 for serial execution.",
            minimum=1,
            maximum=6,
        ),
        _spec(
            "discovery/validation_mode",
            "exploratory",
            "discovery",
            "Exploratory completion or stricter prospective validation; resumed runs retain their frozen policy.",
            choices=("exploratory", "strict"),
        ),
        _spec(
            "discovery/dataset_memory",
            False,
            "discovery",
            "Inherit prior directions, frozen operational protocols, findings, and model accounts for the same dataset.",
        ),
        _spec(
            "discovery/max_tool_calls",
            20,
            "discovery",
            "Maximum tool calls in a discovery analysis.",
            minimum=1,
            maximum=500,
        ),
        _spec(
            "discovery/max_vlm_calls",
            4,
            "discovery",
            "Maximum visual-inspection calls in discovery.",
            minimum=0,
            maximum=200,
        ),
        _spec("discovery/allow_gpu", True, "discovery", "Allow GPU-heavy discovery tools."),
        _spec("discovery/allow_vlm", True, "discovery", "Allow visual-model discovery tools."),
        _spec(
            "discovery/existing_artifacts_only",
            False,
            "discovery",
            "Restrict discovery to already-generated artifacts.",
        ),
        _spec(
            "discovery/depth",
            "balanced",
            "discovery",
            "Discovery hierarchy depth after broad assay coverage.",
            choices=("quick", "balanced", "deep"),
        ),
        _spec(
            "discovery/role_reasoning_effort",
            "xhigh",
            "discovery",
            "Reasoning effort for discovery role agents.",
            choices=("low", "medium", "high", "xhigh"),
        ),
        _spec(
            "discovery/analysis_reasoning_effort",
            "medium",
            "discovery",
            "Reasoning effort for discovery ReAct analyses.",
            choices=("low", "medium", "high", "xhigh"),
        ),
        _spec(
            "discovery/trace_level",
            "errors",
            "discovery",
            "Discovery trace detail: errors only by default, off, or full payload snapshots.",
            choices=("off", "errors", "full"),
        ),
        _spec(
            "cli/auto_open_reviews",
            True,
            "cli",
            "Open newly generated visual-review artifacts in the desktop viewer.",
        ),
        _spec(
            "cli/render_markdown",
            True,
            "cli",
            "Render assistant Markdown with terminal formatting.",
        ),
        _spec(
            "cli/show_tool_details",
            False,
            "cli",
            "Print complete tool results instead of compact status lines.",
        ),
    ]
    for item in TOOL_CATALOG:
        specs.append(
            _spec(
                f"tools/{item['key']}",
                True,
                "tools",
                str(item["description"]),
            )
        )
    return {item.key: item for item in specs}


def runtime_setting_defaults() -> dict[str, Any]:
    return {key: spec.default for key, spec in setting_specs().items()}


def is_sensitive_key(key: Any) -> bool:
    """Identify credential fields before persisting settings or tracing tool data."""
    normalized = str(key).lower().replace("-", "_")
    return any(
        term in normalized
        for term in (
            "api_key",
            "apikey",
            "access_token",
            "auth_token",
            "bearer_token",
            "refresh_token",
            "secret",
            "password",
            "credential",
            "authorization",
        )
    )


def coerce_setting_value(key: str, value: Any) -> Any:
    """Coerce known settings and sensibly parse arbitrary extension settings."""
    key = str(key)
    if is_sensitive_key(key):
        raise ValueError("Store credentials in config.env or use /settings secret set.")
    if key == "tracking/grounding_backend" and value == "molmo_video":
        value = "molmo"
    spec = setting_specs().get(key)
    if spec is not None:
        return spec.coerce(value)
    if not isinstance(value, str):
        return _ensure_finite_numbers(value, key=str(key))
    text = value.strip()
    lowered = text.lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    if lowered in {"none", "null"}:
        return None
    try:
        parsed = json.loads(text)
    except Exception:
        return value
    return _ensure_finite_numbers(parsed, key=str(key))


def _migrate_legacy_setting(key: str, value: Any) -> Any:
    """Map removed persisted values onto their current safe defaults."""
    if key == "reasoning/effort" and str(value or "").strip().lower() == "none":
        return setting_specs()[key].default
    return value


def _settings_get(settings: Any, key: str, default: Any = None) -> Any:
    if settings is None:
        return default
    getter = getattr(settings, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            pass
    if isinstance(settings, Mapping):
        return settings.get(key, default)
    return default


def resolved_settings(settings: Any = None) -> dict[str, Any]:
    """Resolve and type-check every registered setting from a storage object."""
    resolved: dict[str, Any] = {}
    for key, spec in setting_specs().items():
        raw = _settings_get(settings, key, spec.default)
        if key == "tracking/grounding_backend" and raw == "molmo_video":
            raw = "molmo"
        try:
            resolved[key] = spec.coerce(raw)
        except (TypeError, ValueError):
            resolved[key] = spec.default
    if isinstance(settings, Mapping):
        for key, value in settings.items():
            if not is_sensitive_key(key):
                resolved.setdefault(str(key), value)
    return resolved


def runtime_graph_settings(settings: Any = None) -> dict[str, Any]:
    """Return the complete non-secret settings snapshot for one graph run.

    Tool filtering is only one consumer of this mapping. Run summaries, skills,
    tracking review, and future tools also need their values inside the worker,
    so front ends must not reduce the snapshot to ``tools/*`` toggles.
    """
    return {
        key: value
        for key, value in resolved_settings(settings).items()
        if not key.startswith(("window/", "cli/", "session/"))
    }


def runtime_tool_settings(settings: Any = None) -> dict[str, Any]:
    return {key: value for key, value in resolved_settings(settings).items() if key.startswith("tools/")}


def runtime_skill_settings(settings: Any = None) -> dict[str, Any]:
    values = resolved_settings(settings)
    keys = (
        "paths/skills",
        "paths/protocols",
        "paths/operational_definitions",
        "paths/methods",
        "paths/lessons",
        "skills/auto_enabled",
        "skills/auto_draft_candidates",
        "skills/reflection_cadence",
        "skills/duplicate_threshold",
        "skills/max_active",
        "skills/auto_enable_drafts",
    )
    return {key: values[key] for key in keys}


_ANALYSIS_SETTING_MAP = {
    "tracking/review_anchors_before_tracking": "review_anchors_before_tracking",
    "tracking/roi_pose_backbone": "roi_pose_backbone",
    "tracking/grounding_backend": "grounding_backend",
    "tracking/use_superresolution_for_grounding": "use_superresolution_for_grounding",
    "tracking/grounding_superresolution_scale": "grounding_superresolution_scale",
    "tracking/paintpoint_use_direct_bbox_localization": "paintpoint_use_direct_bbox_localization",
    "tracking/paintpoint_use_manual_examples": "paintpoint_use_manual_examples",
    "tracking/paintpoint_manual_example_count": "paintpoint_manual_example_count",
    "tracking/target_anchor_count": "target_anchor_count",
    "tracking/model_preview_frames": "model_preview_frames",
    "tracking/model_reuse_max_candidates": "tracking_model_reuse_max_candidates",
    "tracking/iterative_refinement_enabled": "iterative_refinement_enabled",
    "tracking/iterative_refinement_rounds": "iterative_refinement_rounds",
    "tracking/iterative_refinement_frames": "iterative_refinement_frames",
    "tracking/iterative_refinement_inference_stride": "iterative_refinement_inference_stride",
    "tracking/iterative_refinement_review": "iterative_refinement_review",
    "tracking/training_validation_enabled": "training_validation_enabled",
    "tracking/training_validation_mode": "training_validation_mode",
    "tracking/training_validation_fraction": "training_validation_fraction",
    "tracking/training_validation_eval_every": "training_validation_eval_every",
    "tracking/training_validation_patience": "training_validation_patience",
    "tracking/training_validation_warmup_epochs": "training_validation_warmup_epochs",
    "tracking/training_validation_seed": "training_validation_seed",
    "tracking/training_validation_folds": "training_validation_folds",
    "segmentation/chunk_size": "segmentation_chunk_size",
    "segmentation/roi_video_render_mode": "roi_video_render_mode",
    "models/auto_suggest": "tracking_model_reuse_enabled",
    "tracking/fine_tune_pool_lineage_anchors": "tracking_fine_tune_pool_lineage_anchors",
    "tracking/fine_tune_max_lineage_videos": "tracking_fine_tune_max_lineage_videos",
    "tracking/fine_tune_warm_start_crop_pose": "tracking_fine_tune_warm_start_crop_pose",
    "review/policy": "review_policy",
    "learning/ledger_path": "learning_ledger_path",
    "learning/reuse_default": "learning_reuse_default",
    "learning/playbook_autosuggest": "learning_playbook_autosuggest",
    "learning/lessons_enabled": "learning_lessons_enabled",
}


def apply_runtime_settings(
    analysis_data: dict[str, Any] | None,
    settings: Any = None,
    *,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Apply shared settings to a live ``analysis_data`` payload in place."""
    target = analysis_data if isinstance(analysis_data, dict) else {}
    values = resolved_settings(settings)
    target["model_option"] = str(model or values["model/current"])
    target["agent_runtime"] = values["agent/runtime"]
    target["stream_chat_tokens"] = bool(values["streaming/enabled"])
    effort = values["reasoning/effort"]
    if reasoning_effort is not None:
        try:
            effort = coerce_setting_value(
                "reasoning/effort",
                reasoning_effort,
            )
        except (TypeError, ValueError):
            effort = setting_specs()["reasoning/effort"].default
    target["reasoning_effort"] = effort
    target["tracking_backend"] = "behaveagent_pose"
    for setting_key, analysis_key in _ANALYSIS_SETTING_MAP.items():
        target[analysis_key] = values[setting_key]
    # Keep the legacy ``enabled=True, mode=none`` contract: the pose backend
    # interprets that pair as k-fold validation.  A non-none mode is also
    # sufficient on its own, which makes the newer mode setting self-contained.
    target["training_validation_enabled"] = bool(
        values["tracking/training_validation_enabled"] or target["training_validation_mode"] != "none"
    )
    if target["grounding_backend"] in {"paintpoint", "gemini"}:
        target["use_superresolution_for_grounding"] = False
    if target["grounding_backend"] != "paintpoint":
        target["paintpoint_use_direct_bbox_localization"] = False
        target["paintpoint_use_manual_examples"] = False
    target["model_library_dir"] = values["paths/model_library"]
    target["operational_definition_library_dir"] = values["paths/operational_definitions"]
    target["method_library_dir"] = values["paths/methods"]
    target["lesson_library_dir"] = values["paths/lessons"]
    target["gemini_optimization"] = {
        "enabled": values["gemini_optimization/enabled"],
        "resolution_scale": values["gemini_optimization/resolution_scale"],
        "target_fps": values["gemini_optimization/target_fps"],
    }
    target["skills_settings"] = runtime_skill_settings(values)
    target["_settings"] = runtime_graph_settings(values)
    return target


def build_runtime_analysis_data(
    *,
    experiment_root: str | os.PathLike[str],
    settings: Any = None,
    experiment_id: str | None = None,
    video_path: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Build the initial analysis state shared by desktop and terminal clients."""
    from core.artifact_paths import ensure_experiment_structure

    root = Path(experiment_root).expanduser().resolve()
    ensure_experiment_structure(root)
    data: dict[str, Any] = {
        "experiment_id": str(experiment_id or root.name),
        "experiment_root": str(root),
        "working_directory": str(root),
        "data_dir": str(root / "data"),
        "long_term_memory_dir": str(root / "long_term_memory"),
        "plots_dir": str(root / "plots"),
        "analysis_context": {},
        "video_metadata": {"videos_folder": str(root / "videos")},
    }
    if video_path:
        resolved_video = str(Path(video_path).expanduser().resolve())
        data["video_path"] = resolved_video
        data["active_video_path"] = resolved_video
    return apply_runtime_settings(
        data,
        settings,
        model=model,
        reasoning_effort=reasoning_effort,
    )


class JsonSettingsStore:
    """Small atomic JSON-backed settings store shared by all front ends."""

    def __init__(self, path: str | os.PathLike[str], *, defaults: Mapping[str, Any] | None = None):
        self.path = Path(path).expanduser().resolve()
        self._defaults = dict(defaults or runtime_setting_defaults())
        self._values: dict[str, Any] = {}
        self._lock = threading.RLock()
        self.load()

    def load(self) -> None:
        with self._lock:
            self._values = {}
            if not self.path.exists():
                return
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                return
            if isinstance(payload, dict):
                for key, value in payload.items():
                    normalized_key = str(key)
                    try:
                        self._values[normalized_key] = coerce_setting_value(
                            normalized_key,
                            _migrate_legacy_setting(
                                normalized_key,
                                value,
                            ),
                        )
                    except (TypeError, ValueError):
                        # A malformed hand-edited or legacy override must not
                        # leak an invalid/truthy raw value into control flow.
                        # Omitting it makes the registered default authoritative.
                        continue

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            if key in self._values:
                return self._values[key]
            if key in self._defaults:
                return self._defaults[key]
            return default

    def set(self, key: str, value: Any) -> Any:
        parsed = coerce_setting_value(key, value)
        with self._lock:
            normalized_key = str(key)
            previous_present = normalized_key in self._values
            previous_value = self._values.get(normalized_key)
            self._values[normalized_key] = parsed
            try:
                self.sync()
            except BaseException:
                if previous_present:
                    self._values[normalized_key] = previous_value
                else:
                    self._values.pop(normalized_key, None)
                raise
        return parsed

    def update(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """Atomically apply several validated preference overrides."""
        parsed = {str(key): coerce_setting_value(str(key), value) for key, value in (values or {}).items()}
        if not parsed:
            return {}
        with self._lock:
            previous = dict(self._values)
            self._values.update(parsed)
            try:
                self.sync()
            except BaseException:
                self._values = previous
                raise
        return dict(parsed)

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            previous = dict(self._values)
            if key is None:
                self._values.clear()
            else:
                self._values.pop(str(key), None)
            try:
                self.sync()
            except BaseException:
                self._values = previous
                raise

    def contains(self, key: str) -> bool:
        with self._lock:
            return key in self._values

    def as_dict(self, *, include_defaults: bool = True) -> dict[str, Any]:
        with self._lock:
            if not include_defaults:
                return dict(self._values)
            values = dict(self._defaults)
            values.update(self._values)
            return values

    def sync(self) -> None:
        with self._lock:
            atomic_write_json(self.path, self._values, sort_keys=True, default=str, allow_nan=False)


def default_user_settings_path() -> Path:
    """Return the cross-front-end user-preference path."""
    config_root = os.getenv("XDG_CONFIG_HOME")
    base = Path(config_root).expanduser() if config_root else Path.home() / ".config"
    return base / "BehaveAgent" / "settings.json"


def repository_config_env_path() -> Path:
    return Path(__file__).resolve().parents[1] / "config.env"


def load_repository_config() -> None:
    """Read only this installation's settings, keeping shell variables in charge."""
    from dotenv import load_dotenv

    path = repository_config_env_path()
    load_dotenv(path, override=False)
    load_dotenv(path.with_name(".env"), override=False)


def _format_env_line(key: str, value: str) -> str:
    escaped = str(value or "").replace("\\", "\\\\").replace('"', '\\"')
    return f'{key}="{escaped}"'


def update_config_env_values(
    values: Mapping[str, Any],
    *,
    config_path: str | os.PathLike[str] | None = None,
) -> set[str]:
    """Atomically update selected config.env keys and the current process."""
    cleaned = {
        str(key).strip(): str(value or "") for key, value in (values or {}).items() if str(key).strip()
    }
    if not cleaned:
        return set()
    path = Path(config_path or repository_config_env_path()).expanduser().resolve()
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    import re

    for env_key, value in cleaned.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", env_key):
            raise ValueError("Invalid configuration key")
        if any(char in value for char in ("\n", "\r", "\x00")):
            raise ValueError(f"{env_key} must be a single line")
        pattern = re.compile(rf"^\s*(?:export\s+)?(?:{env_key}|'{env_key}')\s*=")
        # A later duplicate assignment would restore a cleared value on restart.
        matches = [i for i, line in enumerate(lines) if pattern.match(line)]
        if matches:
            lines[matches[0]] = _format_env_line(env_key, value)
            for index in reversed(matches[1:]):
                del lines[index]
        else:
            lines.append(_format_env_line(env_key, value))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.chmod(temporary_name, 0o600)
        except OSError:
            pass
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    for env_key, value in cleaned.items():
        os.environ[env_key] = value
    return set(cleaned)


@contextmanager
def config_env_transaction(
    *,
    config_path: str | os.PathLike[str] | None = None,
    env_keys: tuple[str, ...] = (),
):
    """Restore config.env and selected process variables if a mutation fails."""
    path = Path(config_path or repository_config_env_path()).expanduser().resolve()
    existed = path.exists()
    original = path.read_bytes() if existed else b""
    original_mode = path.stat().st_mode & 0o777 if existed else 0o600
    environment = {
        str(key): (
            str(key) in os.environ,
            os.environ.get(str(key)),
        )
        for key in env_keys
    }
    try:
        yield
    except BaseException:
        if existed:
            path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{path.name}.rollback.",
                suffix=".tmp",
                dir=str(path.parent),
            )
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(original)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.chmod(temporary_name, original_mode)
                os.replace(temporary_name, path)
            finally:
                if os.path.exists(temporary_name):
                    os.unlink(temporary_name)
        elif path.exists():
            path.unlink()
        for key, (was_present, value) in environment.items():
            if was_present:
                os.environ[key] = str(value or "")
            else:
                os.environ.pop(key, None)
        raise


def secret_status() -> dict[str, bool]:
    """Report only presence, never secret values."""
    return {
        name: bool(str(os.getenv(env_key) or "").strip())
        for name, env_key in SECRET_ENV_KEYS.items()
        if name != "seed_vl"
    }


def set_secret(
    provider: str,
    value: str,
    *,
    config_path: str | os.PathLike[str] | None = None,
) -> str:
    normalized = str(provider or "").strip().lower()
    env_key = SECRET_ENV_KEYS.get(normalized)
    if not env_key:
        raise ValueError(
            f"Unknown secret provider {provider!r}; choose "
            + ", ".join(sorted(name for name in SECRET_ENV_KEYS if name != "seed_vl"))
        )
    update_config_env_values({env_key: value}, config_path=config_path)
    return env_key


class LayeredSettings:
    """Resolve session overrides over durable user preferences and defaults."""

    def __init__(
        self,
        global_store: JsonSettingsStore | None = None,
        *,
        session_overrides: Mapping[str, Any] | None = None,
    ):
        self.global_store = global_store or JsonSettingsStore(default_user_settings_path())
        self._lock = threading.RLock()
        self.session_overrides: dict[str, Any] = {}
        self.replace_session_overrides(session_overrides or {})

    def replace_session_overrides(
        self,
        overrides: Mapping[str, Any],
    ) -> None:
        """Replace session settings with one validated, typed snapshot."""
        normalized: dict[str, Any] = {}
        for key, value in (overrides or {}).items():
            normalized_key = str(key)
            try:
                normalized[normalized_key] = coerce_setting_value(
                    normalized_key,
                    _migrate_legacy_setting(normalized_key, value),
                )
            except (TypeError, ValueError):
                continue
        with self._lock:
            self.session_overrides = normalized

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            if key in self.session_overrides:
                return self.session_overrides[key]
            return self.global_store.get(key, default)

    def set(self, key: str, value: Any, *, global_scope: bool = False) -> Any:
        parsed = coerce_setting_value(key, value)
        with self._lock:
            if global_scope:
                return self.global_store.set(key, parsed)
            self.session_overrides[str(key)] = parsed
            return parsed

    def reset(self, key: str | None = None, *, global_scope: bool = False) -> None:
        with self._lock:
            if global_scope:
                self.global_store.reset(key)
            elif key is None:
                self.session_overrides.clear()
            else:
                self.session_overrides.pop(str(key), None)

    def source(self, key: str) -> str:
        with self._lock:
            if key in self.session_overrides:
                return "session"
            if self.global_store.contains(key):
                return "user"
            return "default"

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            values = self.global_store.as_dict(include_defaults=True)
            values.update(self.session_overrides)
            return resolved_settings(values)
