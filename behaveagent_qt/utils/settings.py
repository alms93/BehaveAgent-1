"""Settings for the BehaveAgent desktop application."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QSettings

from core.llm import (
    ANTHROPIC_MODEL,
    GOOGLE_MODEL,
    OPENAI_MODEL,
    OPENAI_SELECTABLE_MODELS,
)
from core.runtime_settings import (
    JsonSettingsStore,
    apply_runtime_settings,
    coerce_setting_value,
    default_user_settings_path,
    repository_config_env_path,
    runtime_graph_settings,
    runtime_setting_defaults,
    runtime_skill_settings,
    runtime_tool_settings,
    update_config_env_values,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_workspace_path(value) -> str:
    """Resolve a configured path against the repo root when it is relative.

    Stored defaults such as ``conversation_histories`` must not depend on the
    process working directory, or launching the GUI from another folder would
    silently create a second empty workspace.
    """
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = _REPO_ROOT / path
    return str(path)


_WINDOW_SETTING_KEYS = frozenset(
    {
        "window/geometry",
        "window/state",
        "window/maximized",
    }
)
_SKILLS_DEFAULT_MIGRATION_KEY = "settings_migrations/skills_max_active_default_1"
_SHARED_SETTINGS_MIGRATION_KEY = "settings_migrations/shared_json_v1"


class Settings:
    """GUI adapter over shared preferences plus GUI-only window state."""

    def __init__(self, *, qsettings=None, global_store=None):
        self.qsettings = qsettings or QSettings("BehaveAgent", "BehaveAgent")
        self.global_store = global_store or JsonSettingsStore(default_user_settings_path())
        self._load_defaults()
        self._migrate_legacy_qsettings()
        self._normalize_primary_model()

    def _load_defaults(self):
        """Initialize only GUI-local values in QSettings."""
        defaults = {
            "window/geometry": None,
            "window/state": None,
            "window/maximized": False,
        }

        for key, value in defaults.items():
            if not self.qsettings.contains(key):
                self.qsettings.setValue(key, value)

    def _migrate_legacy_qsettings(self) -> None:
        """Move legacy GUI runtime preferences into the shared JSON store once."""
        if self.qsettings.value(
            _SHARED_SETTINGS_MIGRATION_KEY,
            False,
            type=bool,
        ):
            return

        # Preserve the existing GUI migration before copying preferences out of
        # QSettings. An older release wrote 3 as this default; the corrected
        # default is 1.
        if not self.qsettings.value(
            _SKILLS_DEFAULT_MIGRATION_KEY,
            False,
            type=bool,
        ):
            if self.qsettings.value("skills/max_active", 1, type=int) == 3:
                self.qsettings.setValue("skills/max_active", 1)
            self.qsettings.setValue(_SKILLS_DEFAULT_MIGRATION_KEY, True)

        all_keys = (
            list(self.qsettings.allKeys())
            if hasattr(self.qsettings, "allKeys")
            else list(runtime_setting_defaults())
        )
        candidates = [
            str(key)
            for key in all_keys
            if str(key) not in _WINDOW_SETTING_KEYS and not str(key).startswith("settings_migrations/")
        ]
        defaults = runtime_setting_defaults()
        migrated: dict[str, object] = {}
        unparsed: set[str] = set()
        for key in candidates:
            if self.global_store.contains(key):
                continue
            raw = self.qsettings.value(key, None)
            if raw is None:
                continue
            try:
                parsed = coerce_setting_value(key, raw)
            except (TypeError, ValueError):
                # Keep the original QSettings value: removing a key that was
                # never copied into the shared store would destroy it.
                unparsed.add(key)
                continue
            # Legacy GUI releases materialized every schema default in
            # QSettings. Store only real overrides so future shared-default
            # changes are not frozen by this one-time migration.
            if key in defaults and parsed == defaults[key]:
                continue
            migrated[key] = parsed

        if migrated:
            self.global_store.update(migrated)

        for key in candidates:
            if key in unparsed:
                continue
            if hasattr(self.qsettings, "remove"):
                self.qsettings.remove(key)
        self.qsettings.setValue(_SHARED_SETTINGS_MIGRATION_KEY, True)
        self.qsettings.sync()

    @staticmethod
    def _is_seed_vl_primary_model(model: str | None) -> bool:
        normalized = str(model or "").strip().lower()
        return normalized.startswith(("doubao-", "seed-vl"))

    def _primary_model_fallback(self) -> str:
        return str(self.get("model/openai", OPENAI_MODEL) or OPENAI_MODEL)

    def _normalize_primary_model(self) -> None:
        current = self.global_store.get("model/current", "")
        if self._is_seed_vl_primary_model(current):
            self.global_store.set("model/current", self._primary_model_fallback())

    def get_available_models(self):
        """Return curated current models plus configured provider defaults."""
        models: list[tuple[str, str]] = []
        seen: set[str] = set()

        def add(provider: str, model: str | None) -> None:
            model_id = str(model or "").strip()
            if model_id and model_id not in seen:
                models.append((provider, model_id))
                seen.add(model_id)

        for model_id in OPENAI_SELECTABLE_MODELS:
            add("OpenAI", model_id)
        add("OpenAI", OPENAI_MODEL)
        add("Anthropic", ANTHROPIC_MODEL)
        add("Google", GOOGLE_MODEL)
        return models

    def get_available_codex_models(self) -> list[str]:
        """Return selectable Codex ids while preserving custom configured ids."""
        models = list(OPENAI_SELECTABLE_MODELS)
        configured = str(self.get("codex/model", "") or "").strip()
        if configured and configured not in models:
            models.append(configured)
        return models

    def _raw_get(self, key: str, default=None):
        if key in _WINDOW_SETTING_KEYS or not hasattr(self, "global_store"):
            return self.qsettings.value(key, default)
        return self.global_store.get(key, default)

    def get(self, key: str, default=None):
        """Get setting value"""
        value = self._raw_get(key, default)
        if value is not None and default is not None:
            if isinstance(default, bool):
                return value.lower() in ("true", "1", "yes", "on") if isinstance(value, str) else bool(value)
            elif isinstance(default, int):
                return int(value) if value is not None else default
            elif isinstance(default, float):
                return float(value) if value is not None else default
        return value

    def set(self, key: str, value):
        """Set setting value"""
        if key in _WINDOW_SETTING_KEYS or not hasattr(self, "global_store"):
            self.qsettings.setValue(key, value)
            return value
        return self.global_store.set(key, value)

    def save_window_state(self, geometry, state, maximized=False):
        """Save window geometry and state"""
        self.set("window/geometry", geometry)
        self.set("window/state", state)
        self.set("window/maximized", maximized)

    def restore_window_state(self):
        """Restore window geometry and state"""
        geometry = self.get("window/geometry")
        state = self.get("window/state")
        maximized = self.get("window/maximized", False)
        return geometry, state, maximized

    def get_model_option(self):
        """Get current model selection"""
        selected = self.get("model/current", self.get("model/openai"))
        if self._is_seed_vl_primary_model(selected):
            return self._primary_model_fallback()
        return selected

    def set_model_option(self, model: str):
        """Set current model selection"""
        if self._is_seed_vl_primary_model(model):
            raise ValueError("SEED-VL is a visual-grounding backend, not a primary agent model.")
        self.set("model/current", model)

    def _get_config_env_path(self) -> Path:
        """Return the repository config.env path."""
        return repository_config_env_path()

    def _infer_model_env_key(self, model: str, display_text: str = "") -> str | None:
        """Infer which config.env model key should be updated."""
        text = (display_text or "").strip().lower()
        model_lower = (model or "").strip().lower()

        if text.startswith("openai:") or model_lower.startswith("gpt-"):
            return "OPENAI_DEFAULT_MODEL"
        if text.startswith("anthropic:") or model_lower.startswith("claude-"):
            return "ANTHROPIC_DEFAULT_MODEL"
        if text.startswith("google:") or model_lower.startswith("gemini-"):
            return "GOOGLE_DEFAULT_MODEL"
        return None

    def update_config_env_values(self, values: dict[str, str]) -> set[str]:
        """Update config.env values and mirror them into the current process."""
        return update_config_env_values(
            values,
            config_path=self._get_config_env_path(),
        )

    def update_default_model_in_config(self, model: str, display_text: str = "") -> str | None:
        """Update the matching default model entry in config.env."""
        env_key = self._infer_model_env_key(model, display_text)
        if not env_key:
            return None

        self.update_config_env_values({env_key: model})

        model_setting_map = {
            "OPENAI_DEFAULT_MODEL": "model/openai",
            "ANTHROPIC_DEFAULT_MODEL": "model/anthropic",
            "GOOGLE_DEFAULT_MODEL": "model/google",
        }
        setting_key = model_setting_map.get(env_key)
        if setting_key:
            self.set(setting_key, model)

        return env_key

    def sync(self):
        """Sync settings to disk"""
        if hasattr(self, "global_store"):
            self.global_store.sync()
        self.qsettings.sync()

    def get_tool_settings(self):
        """Get tool settings as a plain dictionary"""
        return runtime_tool_settings(self)

    def get_runtime_settings(self):
        """Get the complete non-secret settings snapshot for a worker run."""
        return runtime_graph_settings(self)

    def get_tracking_settings(self) -> dict:
        """Get tracking settings as a plain dictionary (safe for pickling)."""
        payload = apply_runtime_settings({}, self)
        keys = (
            "review_anchors_before_tracking",
            "roi_pose_backbone",
            "grounding_backend",
            "use_superresolution_for_grounding",
            "grounding_superresolution_scale",
            "paintpoint_use_direct_bbox_localization",
            "paintpoint_use_manual_examples",
            "paintpoint_manual_example_count",
            "target_anchor_count",
            "iterative_refinement_enabled",
            "iterative_refinement_rounds",
            "iterative_refinement_frames",
            "iterative_refinement_inference_stride",
            "iterative_refinement_review",
        )
        return {key: payload[key] for key in keys}

    def get_skill_settings(self):
        """Get skills settings as a plain dictionary."""
        return runtime_skill_settings(self)
