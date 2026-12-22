"""Configure models, reasoning, runtime settings and available tools."""

from __future__ import annotations

import copy
import os
import webbrowser

from behaveagent_cli.commands import (
    normalize_setting_key,
)
from core.agent_runtime import (
    user_facing_runtime_error,
)
from core.runtime_settings import (
    setting_specs,
)

PRELOAD_GLOBAL_SETTINGS = frozenset(
    {
        "paths/sessions",
        "session/autoload_enabled",
        "session/autosave_filename",
    }
)
PROVIDER_DEFAULT_SETTING_KEYS = frozenset({"model/openai", "model/anthropic", "model/google"})
GLOBAL_ONLY_SETTINGS = PRELOAD_GLOBAL_SETTINGS | PROVIDER_DEFAULT_SETTING_KEYS


class ConfigurationCommandsMixin:
    def _cmd_model(self, args: list[str]) -> None:
        values = self.settings.as_dict()
        if not args or args[0] in {"show", "list"}:
            rows = [
                ["runtime", values.get("agent/runtime", "direct_api")],
                ["Direct API current", values["model/current"]],
                ["Codex Subscription", values.get("codex/model") or "Codex default"],
                ["OpenAI default", values["model/openai"]],
                ["Anthropic default", values["model/anthropic"]],
                ["Google default", values["model/google"]],
                ["SEED-VL grounding", os.getenv("SEED_VL_VERSION", "")],
                ["PaintPoint image", os.getenv("GEMINI_IMAGE_MODEL", "")],
                ["reasoning", values["reasoning/effort"]],
            ]
            self.renderer.table(["Role", "Model"], rows)
            from core.llm import list_ollama_models

            ollama_models = list_ollama_models()
            if ollama_models:
                self.renderer.table(
                    ["Local Ollama model"],
                    [[model_id] for model_id in ollama_models],
                )
                self.renderer.print(
                    "Select a local model with `/model use ollama:MODEL_TAG`.",
                    style="dim",
                )
            return
        if args[0] == "reasoning":
            self._cmd_reasoning(args[1:])
            return
        if args[0] == "default":
            if len(args) < 3:
                raise ValueError("Usage: /model default openai|anthropic|google|seed-vl|image MODEL_ID")
            provider = args[1].lower()
            env_keys = {
                "openai": "OPENAI_DEFAULT_MODEL",
                "anthropic": "ANTHROPIC_DEFAULT_MODEL",
                "google": "GOOGLE_DEFAULT_MODEL",
                "seed-vl": "SEED_VL_VERSION",
                "seed_vl": "SEED_VL_VERSION",
                "image": "GEMINI_IMAGE_MODEL",
                "paintpoint": "GEMINI_IMAGE_MODEL",
            }
            if provider not in env_keys:
                raise ValueError("Provider must be openai, anthropic, google, seed-vl, or image.")
            from core.runtime_settings import (
                config_env_transaction,
                update_config_env_values,
            )

            model_id = " ".join(args[2:]).strip()
            if not model_id:
                raise ValueError("MODEL_ID must be non-empty.")
            env_key = env_keys[provider]
            setting_key = f"model/{provider}" if provider in {"openai", "anthropic", "google"} else None
            global_updated = False
            session_reset = False
            old_global_present = bool(setting_key and self.settings.global_store.contains(setting_key))
            old_global_value = self.settings.global_store.get(setting_key) if setting_key else None
            old_session_present = bool(setting_key and setting_key in self.settings.session_overrides)
            old_session_value = (
                copy.deepcopy(self.settings.session_overrides.get(setting_key)) if setting_key else None
            )
            try:
                with config_env_transaction(
                    config_path=self.config_env_path,
                    env_keys=(env_key,),
                ):
                    update_config_env_values(
                        {env_key: model_id},
                        config_path=self.config_env_path,
                    )
                    if setting_key:
                        self.settings.global_store.set(
                            setting_key,
                            model_id,
                        )
                        global_updated = True
                        self.settings.reset(
                            setting_key,
                            global_scope=False,
                        )
                        session_reset = True
                        self._refresh_runtime_settings_in_state()
                        self._autosave()
            except BaseException:
                if setting_key and global_updated:
                    if old_global_present:
                        self.settings.global_store.set(
                            setting_key,
                            old_global_value,
                        )
                    else:
                        self.settings.global_store.reset(setting_key)
                if setting_key and session_reset and old_session_present:
                    self.settings.set(
                        setting_key,
                        old_session_value,
                        global_scope=False,
                    )
                if setting_key:
                    self._refresh_runtime_settings_in_state()
                raise
            self.renderer.success(
                f"{provider} default set to {model_id}; current session model was unchanged."
            )
            return
        if args[0] == "use":
            if len(args) < 2:
                raise ValueError("Usage: /model use MODEL_ID")
            model = " ".join(args[1:]).strip()
        else:
            model = " ".join(args).strip()
        if not model:
            raise ValueError("MODEL_ID must be non-empty.")
        self.settings.set("model/current", model)
        self._refresh_runtime_settings_in_state()
        self._autosave()
        self.renderer.success(
            f"Direct API session model set to {model}. Use `/runtime model MODEL_ID` for Codex Subscription."
        )

    def _cmd_runtime(self, args: list[str]) -> None:
        from core.codex_auth import (
            codex_runtime_status,
            list_codex_models,
            login_chatgpt,
            logout_codex,
        )

        action = args[0].lower() if args else "status"
        values = self.settings.as_dict()
        if action in {"status", "show"}:
            codex_error = ""
            try:
                codex_status = codex_runtime_status(values)
            except Exception as exc:
                codex_error = user_facing_runtime_error(exc)
                codex_status = {
                    "connected": False,
                    "compatible": False,
                    "resolved_model": "",
                    "cli_version": "",
                    "user_agent": "",
                    "plan": "",
                    "email": "",
                }
            if codex_status.get("resolved_model"):
                self._resolved_codex_model = codex_status["resolved_model"]
            rows = [
                ["runtime", values.get("agent/runtime", "direct_api")],
                [
                    "active model",
                    (
                        codex_status.get("resolved_model") or values.get("codex/model") or "(unavailable)"
                        if values.get("agent/runtime") == "codex_subscription"
                        else values.get("model/current")
                    ),
                ],
                [
                    "Codex compatibility",
                    ("ready" if codex_status.get("compatible") else "not available"),
                ],
                [
                    "Codex CLI",
                    codex_status.get("cli_version") or codex_status.get("user_agent") or "(unknown)",
                ],
                [
                    "Codex account",
                    ("connected" if codex_status["connected"] else "not connected"),
                ],
                ["ChatGPT plan", codex_status.get("plan") or "(unknown)"],
                [
                    "ChatGPT email",
                    codex_status.get("email") or "(hidden/unavailable)",
                ],
            ]
            if codex_error:
                rows.append(["Codex preflight", codex_error])
            self.renderer.table(["Field", "Value"], rows)
            return
        if action in {"direct", "direct_api", "api"}:
            self.settings.set("agent/runtime", "direct_api")
            self._refresh_runtime_settings_in_state()
            self._autosave()
            self.renderer.success("Runtime set to Direct API (provider usage is billed per use).")
            return
        if action in {"codex", "codex_subscription", "subscription"}:
            status = codex_runtime_status(values)
            if not status.get("connected"):
                raise ValueError("Codex Subscription is not connected. Run `/runtime login` first.")
            self._resolved_codex_model = status["resolved_model"]
            self.settings.set("agent/runtime", "codex_subscription")
            self._refresh_runtime_settings_in_state()
            self._autosave()
            self.renderer.success(
                "Runtime set to Codex Subscription "
                f"({status['resolved_model']}). ChatGPT plan limits apply; "
                "BehaveAgent will not fall back to paid APIs automatically."
            )
            return
        if action == "login":

            def open_auth_url(url: str) -> None:
                self.renderer.print(
                    f"Open this URL to sign in with ChatGPT:\n{url}",
                    style="cyan",
                )
                webbrowser.open(url)

            self.renderer.print("Starting ChatGPT sign-in…")
            account = login_chatgpt(
                values,
                on_auth_url=open_auth_url,
            )
            status = codex_runtime_status(values)
            self._resolved_codex_model = status["resolved_model"]
            self.renderer.success(
                "Codex Subscription connected"
                + (f" ({account.get('plan')})" if account.get("plan") else "")
                + f". Model: {status['resolved_model']}; compatibility: ready."
            )
            return
        if action == "logout":
            logout_codex(values)
            if self.settings.get("agent/runtime") == "codex_subscription":
                self.settings.set("agent/runtime", "direct_api")
                self._refresh_runtime_settings_in_state()
                self._autosave()
            self.renderer.success("Codex account signed out; runtime is Direct API.")
            return
        if action == "models":
            models = list_codex_models(values)
            self._codex_completion_models = {
                str(item.get("id") or ""): str(item.get("name") or "")
                for item in models
                if str(item.get("id") or "").strip()
            }
            self.renderer.table(
                ["ID", "Name", "Default reasoning", "Input"],
                [
                    [
                        item["id"],
                        item["name"],
                        item["default_reasoning"],
                        ", ".join(item["input_modalities"]),
                    ]
                    for item in models
                ],
            )
            return
        if action == "model":
            if len(args) < 2:
                status = codex_runtime_status(values)
                self._resolved_codex_model = status["resolved_model"]
                configured = str(values.get("codex/model") or "")
                suffix = "" if configured else " (Codex default)"
                self.renderer.print(status["resolved_model"] + suffix)
                return
            selected = " ".join(args[1:]).strip()
            if selected.lower() == "default":
                selected = ""
            candidate_values = dict(values)
            candidate_values["codex/model"] = selected
            status = codex_runtime_status(candidate_values)
            self.settings.set("codex/model", selected)
            self._resolved_codex_model = status["resolved_model"]
            self._refresh_runtime_settings_in_state()
            self._autosave()
            self.renderer.success(
                f"Codex model set to {status['resolved_model']}"
                + (" (Codex default)." if not selected else ".")
            )
            return
        raise ValueError("Usage: /runtime status|direct|codex|login|logout|models|model [MODEL_ID|default]")

    def _cmd_reasoning(self, args: list[str]) -> None:
        if not args:
            self.renderer.print(str(self.settings.get("reasoning/effort", "high")))
            return
        value = self.settings.set("reasoning/effort", args[0])
        self._refresh_runtime_settings_in_state()
        self._autosave()
        self.renderer.success(f"Reasoning effort set to {value}.")

    def _cmd_settings(self, args: list[str]) -> None:
        specs = setting_specs()
        action = args[0].lower() if args else "list"
        if action in {"secrets", "secret"}:
            from core.runtime_settings import secret_status, set_secret

            if action == "secrets" or len(args) == 1:
                self.renderer.table(
                    ["Provider", "Status"],
                    [
                        [provider, "set" if present else "missing"]
                        for provider, present in secret_status().items()
                    ],
                )
                return
            operation = args[1].lower()
            if operation not in {"set", "clear"} or len(args) < 3:
                raise ValueError("Usage: /settings secret set|clear openai|anthropic|google|seed-vl|serp")
            provider = args[2]
            if operation == "set":
                import getpass

                value = getpass.getpass(f"{provider} secret: ")
                if not value:
                    raise ValueError("Secret was empty; nothing changed.")
            else:
                value = ""
            set_secret(
                provider,
                value,
                config_path=self.config_env_path,
            )
            self.renderer.success(f"{provider} secret {'set' if value else 'cleared'}.")
            return
        if action in {"list", "search"}:
            query = " ".join(args[1:]).lower() if len(args) > 1 else ""
            rows = []
            for key, spec in specs.items():
                if (
                    query
                    and query not in key.lower()
                    and query not in spec.description.lower()
                    and query != spec.category
                ):
                    continue
                rows.append(
                    [
                        key,
                        self.settings.get(key, spec.default),
                        self.settings.source(key),
                        spec.description,
                    ]
                )
            self.renderer.table(["Setting", "Value", "Source", "Description"], rows)
            return
        if action in {"get", "where"}:
            if len(args) < 2:
                raise ValueError("Usage: /settings get KEY")
            key = normalize_setting_key(args[1])
            spec = specs.get(key)
            value = self.settings.get(key, spec.default if spec else None)
            self.renderer.table(
                ["Field", "Value"],
                [
                    ["key", key],
                    ["value", value],
                    ["source", self.settings.source(key)],
                    ["type", spec.value_type.__name__ if spec else "extension"],
                    ["choices", ", ".join(map(str, spec.choices)) if spec and spec.choices else ""],
                    ["range", f"{spec.minimum or ''}..{spec.maximum or ''}" if spec else ""],
                    ["description", spec.description if spec else "Extension setting"],
                ],
            )
            return
        if action == "set":
            if len(args) < 3:
                raise ValueError("Usage: /settings set KEY VALUE [--global]")
            global_scope = "--global" in args[2:]
            values = [item for item in args[2:] if item != "--global"]
            key = normalize_setting_key(args[1])
            if key in PROVIDER_DEFAULT_SETTING_KEYS:
                provider = key.split("/", 1)[1]
                raise ValueError(
                    f"Use `/model default {provider} MODEL_ID` so config.env "
                    "and the shared runtime default change atomically."
                )
            forced_global = key in PRELOAD_GLOBAL_SETTINGS
            if forced_global:
                # These values select the storage location before a session can
                # be loaded, so a session-only copy would be undiscoverable on
                # the next launch.
                self.settings.reset(key, global_scope=False)
                global_scope = True
            value = self.settings.set(
                key,
                " ".join(values),
                global_scope=global_scope,
            )
            self._refresh_runtime_settings_in_state()
            self._autosave()
            self.renderer.success(f"{key} = {value!r} ({'user' if global_scope else 'session'} scope)")
            if forced_global:
                self.renderer.print(
                    "This pre-load setting is always stored in user scope.",
                    style="dim",
                )
            return
        if action in {"unset", "reset"}:
            if len(args) < 2:
                raise ValueError("Usage: /settings reset KEY|CATEGORY|all [--global]")
            global_scope = "--global" in args[2:]
            target = normalize_setting_key(args[1])
            if target in PROVIDER_DEFAULT_SETTING_KEYS:
                provider = target.split("/", 1)[1]
                raise ValueError(
                    f"Use `/model default {provider} MODEL_ID`; provider defaults are owned by config.env."
                )
            if target == "all":
                provider_defaults = {key: self.settings.get(key) for key in PROVIDER_DEFAULT_SETTING_KEYS}
                self.settings.reset(None, global_scope=global_scope)
                if global_scope:
                    for key, value in provider_defaults.items():
                        self.settings.set(key, value, global_scope=True)
            elif target in {spec.category for spec in specs.values()}:
                for key, spec in specs.items():
                    if spec.category == target and key not in PROVIDER_DEFAULT_SETTING_KEYS:
                        self.settings.reset(key, global_scope=global_scope)
            else:
                if target in PRELOAD_GLOBAL_SETTINGS:
                    self.settings.reset(target, global_scope=False)
                    global_scope = True
                self.settings.reset(target, global_scope=global_scope)
            self._refresh_runtime_settings_in_state()
            self._autosave()
            self.renderer.success(f"Reset {target}.")
            return
        raise ValueError("Usage: /settings [list|search|get|set|reset]")

    def _cmd_tools(self, args: list[str]) -> None:
        from tools.tool_catalog import TOOL_CATALOG

        action = args[0].lower() if args else "list"
        if action in {"list", "show"}:
            self.renderer.table(
                ["Key", "Enabled", "Description"],
                [
                    [
                        item["key"],
                        self.settings.get(f"tools/{item['key']}", True),
                        item["description"],
                    ]
                    for item in TOOL_CATALOG
                ],
            )
            return
        if action not in {"enable", "disable"} or len(args) < 2:
            raise ValueError("Usage: /tools list|enable|disable KEY|all [--global]")
        global_scope = "--global" in args[2:]
        target = args[1]
        keys = [item["key"] for item in TOOL_CATALOG]
        if target != "all" and target not in keys:
            raise ValueError(f"Unknown tool {target!r}")
        selected = keys if target == "all" else [target]
        enabled = action == "enable"
        for key in selected:
            self.settings.set(
                f"tools/{key}",
                enabled,
                global_scope=global_scope,
            )
        self._refresh_runtime_settings_in_state()
        self._autosave()
        self.renderer.success(f"{'Enabled' if enabled else 'Disabled'} {len(selected)} tool(s).")
