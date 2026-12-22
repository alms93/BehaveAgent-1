"""Construct language model clients and apply provider-specific settings."""

import json
import math
import os
import urllib.request
from copy import deepcopy
from urllib.parse import urlparse

from langchain_anthropic import ChatAnthropic
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from core.google_genai_chat import GoogleGenAIChatModel
from core.runtime_settings import load_repository_config, secret_status

load_repository_config()


def _required_model_env(key: str, default: str = "") -> str:
    """Allow a fresh checkout to start before the first provider is configured."""
    value = str(os.getenv(key) or "").strip() or default
    if not value:
        raise RuntimeError(f"{key} is required in config.env.")
    return value


OPENAI_MODEL = _required_model_env("OPENAI_DEFAULT_MODEL", "gpt-5.4")
ANTHROPIC_MODEL = _required_model_env("ANTHROPIC_DEFAULT_MODEL", "claude-sonnet-4-6")
GOOGLE_MODEL = _required_model_env("GOOGLE_DEFAULT_MODEL", "gemini-2.5-pro")

# Explicit current OpenAI choices shown by GUI/CLI model selectors. Configured
# defaults and custom model ids remain supported alongside this catalog.
OPENAI_SELECTABLE_MODELS = (
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
)

# Model families that don't support the temperature parameter.
_NO_TEMPERATURE_PREFIXES = ("gpt-5", "gpt-6.1-sol")
_OLLAMA_MODEL_PREFIX = "ollama:"
# Verified intersection of model effort levels and Ollama's Chat Completions API.
# Keep unrelated/non-thinking Ollama models on their existing provider defaults.
_OLLAMA_REASONING_LEVELS = {
    "glm-5.3-flash": {"low", "high"},
    "deepseek-v4.1-flash": {"low", "high", "max"},
}
_OPENAI_REASONING_EFFORT_PREFIXES = ("gpt-5.4", "gpt-5.5", "gpt-5.6", "gpt-6.1-sol")
_OPENAI_NATIVE_RESPONSE_PREFIXES = ("gpt-5.6", "gpt-6.1-sol")
_REASONING_EFFORT_VALUES = {"none", "low", "medium", "high", "xhigh"}
_ANTHROPIC_ADAPTIVE_THINKING_MODELS = {
    "claude-sonnet-4-6",
}
_ANTHROPIC_ADAPTIVE_EFFORT_VALUES = {"low", "medium", "high"}
_ANTHROPIC_ADAPTIVE_MAX_TOKENS = 64_000
_GOOGLE_25_REASONING_BUDGETS = {
    "low": 1_024,
    "medium": 8_192,
    "high": 24_576,
}
_GOOGLE_25_PRO_MAX_REASONING_BUDGET = 32_768
_GOOGLE_25_MAX_OUTPUT_TOKENS = 32_768
_GOOGLE_25_REQUEST_TIMEOUT_MS = 300_000


def _supports_temperature(model_name: str) -> bool:
    return not any(str(model_name or "").startswith(prefix) for prefix in _NO_TEMPERATURE_PREFIXES)


def supports_reasoning_effort(model_name: str) -> bool:
    model = str(model_name or "").strip().lower()
    if model.startswith(_OLLAMA_MODEL_PREFIX):
        return _ollama_reasoning_levels(model) is not None
    if model.startswith("gemini-2.5-"):
        return True
    if model.endswith("-pro") or "-pro-" in model:
        return False
    return model in _ANTHROPIC_ADAPTIVE_THINKING_MODELS or any(
        model.startswith(prefix) for prefix in _OPENAI_REASONING_EFFORT_PREFIXES
    )


def _normalized_reasoning_effort(reasoning_effort: str | None) -> str | None:
    effort = str(reasoning_effort or "").strip().lower()
    if effort in _REASONING_EFFORT_VALUES:
        return effort
    return None


def _add_openai_reasoning_effort(
    kwargs: dict,
    model_name: str,
    reasoning_effort: str | None,
) -> None:
    effort = _normalized_reasoning_effort(reasoning_effort)
    model = str(model_name or "").strip().lower()
    if effort and any(model.startswith(prefix) for prefix in _OPENAI_REASONING_EFFORT_PREFIXES):
        kwargs["reasoning"] = {"effort": effort}


def _add_anthropic_reasoning_effort(
    kwargs: dict,
    model_name: str,
    reasoning_effort: str | None,
) -> None:
    """Enable Sonnet 4.6 adaptive thinking and request-level effort.

    The installed Anthropic SDK predates the typed ``output_config`` argument,
    so the supported ``extra_body`` escape hatch carries that request field.
    ``temperature`` must remain unset whenever thinking is active.
    """
    model = str(model_name or "").strip().lower()
    if model not in _ANTHROPIC_ADAPTIVE_THINKING_MODELS:
        return
    effort = _normalized_reasoning_effort(reasoning_effort)
    if effort not in _ANTHROPIC_ADAPTIVE_EFFORT_VALUES:
        return
    kwargs.update(
        {
            "thinking": {"type": "adaptive"},
            "model_kwargs": {"extra_body": {"output_config": {"effort": effort}}},
            "max_tokens": _ANTHROPIC_ADAPTIVE_MAX_TOKENS,
        }
    )


def _add_google_reasoning_effort(
    kwargs: dict,
    model_name: str,
    reasoning_effort: str | None,
) -> None:
    """Map reasoning effort levels to Gemini 2.5 thinking budgets."""
    model = str(model_name or "").strip().lower()
    if not model.startswith("gemini-2.5-"):
        return
    effort = _normalized_reasoning_effort(reasoning_effort)
    if effort == "none":
        if model.endswith("-pro") or "-pro-" in model:
            raise ValueError(
                f"{model_name} does not support disabling thinking; choose low, medium, high, or xhigh."
            )
        kwargs["thinking_budget"] = 0
        return
    if effort == "xhigh":
        kwargs["thinking_budget"] = (
            _GOOGLE_25_PRO_MAX_REASONING_BUDGET
            if model.endswith("-pro") or "-pro-" in model
            else _GOOGLE_25_REASONING_BUDGETS["high"]
        )
        kwargs["max_output_tokens"] = _GOOGLE_25_MAX_OUTPUT_TOKENS
        kwargs["timeout_ms"] = _GOOGLE_25_REQUEST_TIMEOUT_MS
        return
    if effort in _GOOGLE_25_REASONING_BUDGETS:
        kwargs["thinking_budget"] = _GOOGLE_25_REASONING_BUDGETS[effort]
    kwargs["max_output_tokens"] = _GOOGLE_25_MAX_OUTPUT_TOKENS
    kwargs["timeout_ms"] = _GOOGLE_25_REQUEST_TIMEOUT_MS


def _uses_google_native_transport(model_name: str) -> bool:
    """Use signed-part-preserving transport for Gemini thinking generations."""
    model = str(model_name or "").strip().lower()
    return model.startswith(("gemini-2.5-", "gemini-3-", "gemini-3."))


def _google_native_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()


def _google_native_credentials() -> dict:
    api_key = _google_native_key()
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY or GEMINI_API_KEY is required for Gemini 2.5 models.")
    return {"api_key": api_key, "base_url": os.getenv("GEMINI_BASE_URL") or None}


def _ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")


def _ollama_model_tag(model_name: str) -> str:
    return str(model_name or "").strip()[len(_OLLAMA_MODEL_PREFIX) :]


def _ollama_reasoning_levels(model_name: str) -> set[str] | None:
    tag = _ollama_model_tag(model_name).lower()
    return _OLLAMA_REASONING_LEVELS.get(tag.split(":", 1)[0])


def _add_ollama_reasoning_effort(kwargs: dict, model_name: str, effort: str | None) -> None:
    levels = _ollama_reasoning_levels(model_name)
    requested = str(effort or "").strip().lower()
    if levels is None or not requested:
        return
    if requested not in levels:
        raise ValueError(
            f"{model_name}: supported Ollama Chat Completions reasoning levels are "
            f"{', '.join(sorted(levels))}; omit effort for provider default. "
            "Unsupported levels are not silently remapped or ignored."
        )
    kwargs["reasoning_effort"] = requested


def _ollama_kwargs() -> dict:
    return {
        "base_url": _ollama_base_url(),
        "api_key": os.getenv("OLLAMA_API_KEY", "ollama"),
    }


def _ollama_request_limits() -> dict:
    """Finite transport waits and output budget, shared by every Ollama caller.

    HTTP timeouts bound network inactivity, not total streaming wall time.
    Disable SDK retries by default so a stalled call returns to the agent once.
    """
    limits = {}
    for env, field, default, cast, minimum in (
        ("OLLAMA_REQUEST_TIMEOUT_SECONDS", "timeout", "300", float, 0.001),
        ("OLLAMA_MAX_RETRIES", "max_retries", "0", int, 0),
        ("OLLAMA_MAX_OUTPUT_TOKENS", "max_tokens", "32768", int, 1),
    ):
        try:
            value = cast(os.getenv(env, default))
            if not math.isfinite(value) or value < minimum:
                raise ValueError
        except (ValueError, OverflowError):
            raise ValueError(f"{env} must be a finite {cast.__name__} >= {minimum}.") from None
        limits[field] = value
    # ChatOpenAI renames max_tokens to max_completion_tokens, which Ollama
    # does not document/support. extra_body preserves Ollama's wire field.
    limits["extra_body"] = {"max_tokens": limits.pop("max_tokens")}
    return limits


def _ollama_schema_mode() -> str:
    enabled = os.getenv("OLLAMA_ADAPT_TOOL_SCHEMAS", "1").strip().lower()
    if enabled in {"0", "false", "no", "off"}:
        return "original"
    if enabled in {"1", "true", "yes", "on"}:
        return "optional_arrays_v1"
    raise ValueError("OLLAMA_ADAPT_TOOL_SCHEMAS must be a boolean (1 or 0).")


def _ollama_tool_schemas(tools: list) -> list:
    """Adapt only provider-facing optional array parameters, never tool execution.

    Some Ollama model paths misrepresent nullable arrays. Advertise direct arrays
    where omission already supplies None. Required nullable fields, other unions,
    nested schemas, and non-null defaults retain their original contracts. The
    executable tools still accept/validate against their original schemas.
    """
    if _ollama_schema_mode() == "original":
        return tools
    converted = [deepcopy(convert_to_openai_tool(tool)) for tool in tools]
    for tool in converted:
        if tool.get("type") != "function":
            continue
        schema = tool["function"].get("parameters", {})
        required = schema.get("required", [])
        for name, prop in schema.get("properties", {}).items():
            if (
                name in required
                or not isinstance(prop, dict)
                or "default" not in prop
                or prop["default"] is not None
            ):
                continue
            branches = prop.get("anyOf", [])
            arrays = [
                branch for branch in branches if isinstance(branch, dict) and branch.get("type") == "array"
            ]
            if len(branches) == 2 and len(arrays) == 1 and {"type": "null"} in branches:
                replacement = {key: value for key, value in prop.items() if key not in {"anyOf", "default"}}
                # Do not override sibling constraints with branch constraints.
                if replacement.keys() & arrays[0].keys():
                    continue
                replacement.update(arrays[0])
            elif prop.get("type") in (["array", "null"], ["null", "array"]) and not any(
                key in prop for key in ("anyOf", "oneOf", "allOf")
            ):
                replacement = {key: value for key, value in prop.items() if key != "default"}
                replacement["type"] = "array"
            else:
                continue
            schema["properties"][name] = replacement
    return converted


def list_ollama_models() -> list[str]:
    """List models on the local Ollama daemon as routable ``ollama:`` ids."""
    base = _ollama_base_url().rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return [
            f"{_OLLAMA_MODEL_PREFIX}{name}"
            for item in payload.get("models") or []
            if (name := str(item.get("name") or "").strip())
        ]
    except Exception:
        return []


def _model_kwargs(
    model_name: str,
    *,
    temperature: float,
    streaming: bool,
    reasoning_effort: str | None,
) -> tuple[str, dict]:
    """Return provider and provider-correct constructor parameters."""
    provider = _detect_provider(model_name)
    kwargs: dict = {}
    if provider == "openai":
        _add_openai_reasoning_effort(kwargs, model_name, reasoning_effort)
        # GPT-5.6 can emit more than one reasoning item before a function call.
        # LangChain's legacy v0 conversion flattens those items into one
        # ``additional_kwargs["reasoning"]`` mapping, concatenating encrypted
        # payloads while retaining only one item id. Replaying that malformed
        # pair makes the Responses API reject the next tool continuation.
        # Native response blocks preserve every reasoning item and its id.
        if str(model_name or "").strip().lower().startswith(_OPENAI_NATIVE_RESPONSE_PREFIXES):
            kwargs["output_version"] = "responses/v1"
        # GPT-6.1 Sol function calling is supported only on Responses.
        if str(model_name or "").strip().lower().startswith("gpt-6.1-sol"):
            kwargs["use_responses_api"] = True
    elif provider == "anthropic":
        _add_anthropic_reasoning_effort(kwargs, model_name, reasoning_effort)
        # Without an explicit cap the Anthropic SDK defaults to 1024 output
        # tokens, silently truncating long structured responses (paradigm
        # reports were cut mid-JSON and persisted unparseable).
        kwargs.setdefault("max_tokens", _ANTHROPIC_ADAPTIVE_MAX_TOKENS)
    elif provider == "google":
        _add_google_reasoning_effort(kwargs, model_name, reasoning_effort)
    elif provider == "ollama":
        _add_ollama_reasoning_effort(kwargs, model_name, reasoning_effort)
        kwargs.update(_ollama_request_limits())

    if _supports_temperature(model_name) and "thinking" not in kwargs:
        kwargs["temperature"] = temperature
    if streaming and provider in {"openai", "anthropic", "ollama"}:
        kwargs["streaming"] = True
    if streaming and provider == "openai":
        kwargs["stream_usage"] = True
    return provider, kwargs


def reasoning_request_profile(
    model_name: str,
    reasoning_effort: str | None,
) -> dict:
    """Describe the non-secret reasoning parameters sent for one model."""
    resolved_model = resolve_model_name(model_name)
    provider, kwargs = _model_kwargs(
        resolved_model,
        temperature=0,
        streaming=False,
        reasoning_effort=reasoning_effort,
    )
    request_parameters = {
        key: kwargs[key]
        for key in (
            "reasoning",
            "reasoning_effort",
            "thinking",
            "thinking_budget",
            "max_tokens",
            "max_output_tokens",
        )
        if key in kwargs
    }
    output_config = ((kwargs.get("model_kwargs") or {}).get("extra_body") or {}).get("output_config")
    if output_config is not None:
        request_parameters["output_config"] = output_config
    request_parameters["temperature"] = kwargs["temperature"] if "temperature" in kwargs else "omitted"
    profile = {
        "provider": provider,
        "model": resolved_model,
        "requested_effort": (
            str(reasoning_effort).strip().lower()
            if provider == "ollama" and reasoning_effort
            else _normalized_reasoning_effort(reasoning_effort)
        ),
        "supports_reasoning_effort": supports_reasoning_effort(resolved_model),
        "request_parameters": request_parameters,
    }
    if provider == "ollama":
        request_parameters["max_tokens"] = kwargs["extra_body"]["max_tokens"]
        profile.update(
            {
                "transport": "ollama_openai_compatible",
                "endpoint_host": urlparse(_ollama_base_url()).hostname,
                "tool_schema_mode": _ollama_schema_mode(),
                "request_timeout_seconds": kwargs["timeout"],
                "max_retries": kwargs["max_retries"],
                "reasoning_control": ("explicit" if "reasoning_effort" in kwargs else "provider_default"),
            }
        )
    if provider == "google" and _uses_google_native_transport(resolved_model):
        profile["transport"] = "google_genai_native"
        profile["request_timeout_ms"] = kwargs.get("timeout_ms")
    return profile


def resolve_model_name(model_name: str | None, *, fallback: str | None = None) -> str:
    """Preserve explicit model selections, falling back only when none is set."""
    candidate = str(model_name or "").strip()
    if candidate:
        return candidate
    return str(fallback or OPENAI_MODEL).strip()


def _detect_provider(model_name: str) -> str:
    model_name = resolve_model_name(model_name)
    if model_name.startswith(_OLLAMA_MODEL_PREFIX):
        return "ollama"
    if model_name == OPENAI_MODEL or model_name.startswith(("gpt-", "o")):
        return "openai"
    if model_name == ANTHROPIC_MODEL or model_name.startswith("claude-"):
        return "anthropic"
    if model_name == GOOGLE_MODEL or model_name.startswith("gemini-"):
        return "google"
    return "openai"  # fallback


def model_provider(model_name: str) -> str:
    """Return the provider selected by the centralized model router."""
    return _detect_provider(model_name)


def missing_model_api_key(model_name: str) -> str | None:
    """Identify a missing Direct API credential without creating a client."""
    provider = model_provider(model_name)
    if provider == "ollama" or secret_status().get(provider):
        return None
    if provider == "anthropic" and os.getenv("ANTHROPIC_AUTH_TOKEN", "").strip():
        return None
    if provider == "google":
        if _uses_google_native_transport(model_name):
            return None if _google_native_key() else provider
        # The Google SDK also supports Application Default Credentials.
        if os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip():
            return None
    return provider


def requires_exact_tool_call_history(model_name: str) -> bool:
    """Whether the provider requires intact signed tool-call history."""
    provider = model_provider(model_name)
    model = str(model_name or "").strip().lower()
    return (
        (provider == "openai" and model.startswith(_OPENAI_NATIVE_RESPONSE_PREFIXES))
        or provider == "anthropic"
        or (provider == "google" and _uses_google_native_transport(model_name))
    )


def create_llm(
    model_name: str,
    *,
    temperature: float = 0,
    streaming: bool = False,
    reasoning_effort: str | None = None,
):
    """Create a plain LLM (no tools bound)."""
    model_name = resolve_model_name(model_name)
    provider, kwargs = _model_kwargs(
        model_name,
        temperature=temperature,
        streaming=streaming,
        reasoning_effort=reasoning_effort,
    )

    if provider == "anthropic":
        return ChatAnthropic(model_name=model_name, **kwargs)
    if provider == "google":
        if _uses_google_native_transport(model_name):
            return GoogleGenAIChatModel(
                model=model_name,
                **_google_native_credentials(),
                **kwargs,
            )
        return ChatGoogleGenerativeAI(model=model_name, **kwargs)
    if provider == "ollama":
        return ChatOpenAI(
            model_name=_ollama_model_tag(model_name),
            **_ollama_kwargs(),
            **kwargs,
        )
    return ChatOpenAI(model_name=model_name, **kwargs)


def create_llm_with_tools(
    model_name: str,
    tools: list,
    *,
    temperature: float = 0,
    streaming: bool = False,
    reasoning_effort: str | None = None,
):
    """Create an LLM with tools bound."""
    model_name = resolve_model_name(model_name)
    provider, kwargs = _model_kwargs(
        model_name,
        temperature=temperature,
        streaming=streaming,
        reasoning_effort=reasoning_effort,
    )

    if provider == "anthropic":
        return ChatAnthropic(model_name=model_name, **kwargs).bind_tools(tools)
    if provider == "google":
        if _uses_google_native_transport(model_name):
            return GoogleGenAIChatModel(
                model=model_name,
                **_google_native_credentials(),
                **kwargs,
            ).bind_tools(tools)
        return ChatGoogleGenerativeAI(model=model_name, **kwargs).bind_tools(tools)
    if provider == "ollama":
        # Ollama's OpenAI-compatible endpoint rejects parallel_tool_calls.
        return ChatOpenAI(
            model_name=_ollama_model_tag(model_name),
            **_ollama_kwargs(),
            **kwargs,
        ).bind_tools(_ollama_tool_schemas(tools))
    return ChatOpenAI(model_name=model_name, **kwargs).bind_tools(tools, parallel_tool_calls=False)
