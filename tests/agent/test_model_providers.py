"""Model selection, provider messages and the Codex subscription."""

from __future__ import annotations

import base64
import queue
import subprocess
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from google.genai import types
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import SecretStr

from behaveagent_cli.commands import command_completion_candidates
from core import codex_app_server as cas
from core import codex_auth
from core.agent_runtime import run_turn
from core.codex_app_server import (
    CodexAppServerClient,
    CodexCompatibilityError,
    CodexNotification,
    CodexProtocolError,
)
from core.codex_runtime import (
    CODEX_RUNTIME,
    CodexAgentResult,
    codex_turn_error,
    dynamic_tool_specs,
    run_codex_agent,
)
from core.google_genai_chat import GoogleGenAIChatModel, _convert_messages, _parse_response
from core.llm import OPENAI_MODEL, _required_model_env, resolve_model_name
from core.runtime_inference import CodexSubscriptionChatModel, create_runtime_llm
from core.runtime_settings import build_runtime_analysis_data, resolved_settings
from core.tracking_progress import capture_tracking_progress, emit_tracking_progress
from graph import _dynamic_context_messages, _normalize_provider_system_messages
from tools.registry import get_tools

# Model routing


class _FakeChatModel:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def invoke(self, _messages):
        return SimpleNamespace(content='{"0": "test_label"}')

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = tools
        self.bind_kwargs = kwargs
        return self


@pytest.mark.parametrize(
    ("model", "provider", "key"),
    [
        ("gpt-5.6-sol", "openai", "OPENAI_API_KEY"),
        ("custom-deployment", "openai", "OPENAI_API_KEY"),
        ("claude-sonnet-4-6", "anthropic", "ANTHROPIC_API_KEY"),
        ("claude-sonnet-4-6", "anthropic", "ANTHROPIC_AUTH_TOKEN"),
        ("gemini-2.5-pro", "google", "GOOGLE_API_KEY"),
        ("gemini-3-pro-preview", "google", "GEMINI_API_KEY"),
    ],
)
def test_key_check_follows_model_routing_and_accepted_credentials(monkeypatch, model, provider, key):
    from core.llm import missing_model_api_key

    for name in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(key, "   ")
    assert missing_model_api_key(model) == provider
    monkeypatch.setenv(key, "configured")
    assert missing_model_api_key(model) is None
    assert missing_model_api_key("ollama:local") is None


def test_create_llm_preserves_selected_models_and_routes_by_provider(monkeypatch):
    import core.llm as llm

    created = []

    def fake_openai(**kwargs):
        created.append(("openai", kwargs))
        return _FakeChatModel(**kwargs)

    def fake_anthropic(**kwargs):
        created.append(("anthropic", kwargs))
        return _FakeChatModel(**kwargs)

    def fake_google(**kwargs):
        created.append(("google", kwargs))
        return _FakeChatModel(**kwargs)

    monkeypatch.setattr(llm, "ChatOpenAI", fake_openai)
    monkeypatch.setattr(llm, "ChatAnthropic", fake_anthropic)
    monkeypatch.setattr(llm, "ChatGoogleGenerativeAI", fake_google)

    llm.create_llm("gpt-4.1", temperature=0.2)
    llm.create_llm("gpt-4o", temperature=0.2)
    llm.create_llm("custom-openai-deployment", temperature=0.2)
    llm.create_llm("claude-custom-model", temperature=0.2)
    llm.create_llm("gemini-custom-model", temperature=0.2)

    assert created == [
        ("openai", {"temperature": 0.2, "model_name": "gpt-4.1"}),
        ("openai", {"temperature": 0.2, "model_name": "gpt-4o"}),
        ("openai", {"temperature": 0.2, "model_name": "custom-openai-deployment"}),
        ("anthropic", {"temperature": 0.2, "max_tokens": 64000, "model_name": "claude-custom-model"}),
        ("google", {"temperature": 0.2, "model": "gemini-custom-model"}),
    ]


def test_create_llm_with_tools_omits_temperature_for_gpt5(monkeypatch):
    import core.llm as llm

    created = {}

    def fake_openai(**kwargs):
        created.update(kwargs)
        return _FakeChatModel(**kwargs)

    monkeypatch.setattr(llm, "ChatOpenAI", fake_openai)

    model = llm.create_llm_with_tools("gpt-5.4", ["tool"], temperature=0.2, streaming=True)

    assert created == {
        "streaming": True,
        "stream_usage": True,
        "model_name": "gpt-5.4",
    }
    assert model.bound_tools == ["tool"]
    assert model.bind_kwargs == {"parallel_tool_calls": False}


def test_create_llm_with_tools_passes_reasoning_for_supported_gpt5(monkeypatch):
    import core.llm as llm

    created = {}

    def fake_openai(**kwargs):
        created.update(kwargs)
        return _FakeChatModel(**kwargs)

    monkeypatch.setattr(llm, "ChatOpenAI", fake_openai)

    model = llm.create_llm_with_tools(
        "gpt-5.4",
        ["tool"],
        streaming=True,
        reasoning_effort="high",
    )

    assert created == {
        "streaming": True,
        "stream_usage": True,
        "reasoning": {"effort": "high"},
        "model_name": "gpt-5.4",
    }
    assert model.bound_tools == ["tool"]


@pytest.mark.parametrize(
    "model_name",
    ["gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"],
)
def test_gpt_56_models_route_to_openai_with_reasoning(monkeypatch, model_name):
    import core.llm as llm

    created = {}

    def fake_openai(**kwargs):
        created.update(kwargs)
        return _FakeChatModel(**kwargs)

    monkeypatch.setattr(llm, "ChatOpenAI", fake_openai)

    model = llm.create_llm_with_tools(
        model_name,
        ["tool"],
        streaming=True,
        reasoning_effort="medium",
    )

    assert created == {
        "streaming": True,
        "stream_usage": True,
        "reasoning": {"effort": "medium"},
        "output_version": "responses/v1",
        "model_name": model_name,
    }
    assert llm.supports_reasoning_effort(model_name) is True
    assert model.bound_tools == ["tool"]


def test_gpt_61_sol_uses_responses_xhigh_and_preserves_tool_history(monkeypatch):
    import core.llm as llm

    monkeypatch.setattr(llm, "ChatOpenAI", _FakeChatModel)
    model = llm.create_llm_with_tools(
        "gpt-6.1-sol",
        ["tool"],
        reasoning_effort="xhigh",
        temperature=0.2,
    )
    assert model.kwargs == {
        "model_name": "gpt-6.1-sol",
        "reasoning": {"effort": "xhigh"},
        "use_responses_api": True,
        "output_version": "responses/v1",
    }
    assert model.bind_kwargs == {"parallel_tool_calls": False}
    assert llm.supports_reasoning_effort("gpt-6.1-sol")
    assert llm.requires_exact_tool_call_history("gpt-6.1-sol")


def test_create_llm_with_tools_uses_adaptive_thinking_for_sonnet_46(monkeypatch):
    import core.llm as llm

    created = {}

    def fake_anthropic(**kwargs):
        created.update(kwargs)
        return _FakeChatModel(**kwargs)

    monkeypatch.setattr(llm, "ChatAnthropic", fake_anthropic)

    model = llm.create_llm_with_tools(
        "claude-sonnet-4-6",
        ["tool"],
        temperature=0,
        streaming=True,
        reasoning_effort="high",
    )

    assert created == {
        "thinking": {"type": "adaptive"},
        "model_kwargs": {"extra_body": {"output_config": {"effort": "high"}}},
        "max_tokens": 64_000,
        "streaming": True,
        "model_name": "claude-sonnet-4-6",
    }
    assert model.bound_tools == ["tool"]


def test_create_llm_omits_temperature_for_sonnet_46_adaptive_thinking(monkeypatch):
    import core.llm as llm

    created = {}

    def fake_anthropic(**kwargs):
        created.update(kwargs)
        return _FakeChatModel(**kwargs)

    monkeypatch.setattr(llm, "ChatAnthropic", fake_anthropic)

    llm.create_llm(
        "claude-sonnet-4-6",
        temperature=0,
        reasoning_effort="medium",
    )

    assert "temperature" not in created
    assert created["thinking"] == {"type": "adaptive"}
    assert created["model_kwargs"] == {"extra_body": {"output_config": {"effort": "medium"}}}


def test_sonnet_46_reasoning_profile_records_effective_request_parameters():
    from core.llm import reasoning_request_profile

    assert reasoning_request_profile("claude-sonnet-4-6", "high") == {
        "provider": "anthropic",
        "model": "claude-sonnet-4-6",
        "requested_effort": "high",
        "supports_reasoning_effort": True,
        "request_parameters": {
            "thinking": {"type": "adaptive"},
            "max_tokens": 64_000,
            "output_config": {"effort": "high"},
            "temperature": "omitted",
        },
    }


def test_create_llm_with_tools_maps_high_reasoning_for_gemini_25(monkeypatch):
    import core.llm as llm

    created = {}

    def fake_google_native(**kwargs):
        created.update(kwargs)
        return _FakeChatModel(**kwargs)

    monkeypatch.setenv("GEMINI_API_KEY", "test-gateway-key")
    monkeypatch.setenv("GEMINI_BASE_URL", "https://gateway.example/gemini")
    monkeypatch.setattr(llm, "GoogleGenAIChatModel", fake_google_native)

    model = llm.create_llm_with_tools(
        "gemini-2.5-pro",
        ["tool"],
        reasoning_effort="high",
    )

    assert created == {
        "thinking_budget": 24_576,
        "max_output_tokens": 32_768,
        "timeout_ms": 300_000,
        "temperature": 0,
        "model": "gemini-2.5-pro",
        "api_key": "test-gateway-key",
        "base_url": "https://gateway.example/gemini",
    }
    assert model.bound_tools == ["tool"]


def test_gemini_25_native_credentials_prefer_gateway_configuration(monkeypatch):
    import core.llm as llm

    monkeypatch.setenv("GOOGLE_API_KEY", "direct-google-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gateway-gemini-key")
    monkeypatch.setenv("GEMINI_BASE_URL", "https://gateway.example/gemini")

    assert llm._google_native_credentials() == {
        "api_key": "gateway-gemini-key",
        "base_url": "https://gateway.example/gemini",
    }


def test_gemini_25_reasoning_profile_records_effective_budget():
    from core.llm import reasoning_request_profile

    assert reasoning_request_profile("gemini-2.5-pro", "high") == {
        "provider": "google",
        "model": "gemini-2.5-pro",
        "requested_effort": "high",
        "supports_reasoning_effort": True,
        "request_parameters": {
            "thinking_budget": 24_576,
            "max_output_tokens": 32_768,
            "temperature": 0,
        },
        "transport": "google_genai_native",
        "request_timeout_ms": 300_000,
    }


def test_gemini_25_pro_rejects_disabled_thinking():
    import core.llm as llm

    with pytest.raises(ValueError, match="does not support disabling thinking"):
        llm.create_llm("gemini-2.5-pro", reasoning_effort="none")


def test_anthropic_message_adapter_coalesces_nonconsecutive_system_blocks():
    from graph import _normalize_provider_system_messages

    prepared = _normalize_provider_system_messages(
        [
            SystemMessage(content="static"),
            HumanMessage(content="task"),
            SystemMessage(content="dynamic"),
        ],
        "claude-sonnet-4-6",
    )

    assert len(prepared) == 2
    assert isinstance(prepared[0], SystemMessage)
    assert prepared[0].content[0]["text"] == "static\n\ndynamic"
    assert prepared[0].content[0]["cache_control"] == {"type": "ephemeral"}
    assert isinstance(prepared[1], HumanMessage)


def test_non_anthropic_message_sequence_is_unchanged():
    from graph import _normalize_provider_system_messages

    messages = [
        SystemMessage(content="static"),
        HumanMessage(content="task"),
        SystemMessage(content="dynamic"),
    ]

    assert _normalize_provider_system_messages(messages, "gpt-5.4") == messages


def test_anthropic_context_preserves_exact_active_tool_call_arguments():
    from core.message_utils import prepare_messages_for_context

    messages = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "python_repl_tool",
                    "args": {"query": "print('exact code')"},
                    "id": "repl-call",
                    "type": "tool_call",
                },
                {
                    "name": "visual_inspect_tool",
                    "args": {
                        "image_paths": ["/absolute/overlay.png"],
                        "analysis_goal": "qa_plot",
                    },
                    "id": "qa-call",
                    "type": "tool_call",
                },
            ],
        )
    ]

    prepared = prepare_messages_for_context(
        messages,
        preserve_tool_call_arguments=True,
    )

    assert prepared[0].tool_calls == messages[0].tool_calls


def test_create_llm_with_tools_ignores_reasoning_for_unsupported_models(monkeypatch):
    import core.llm as llm

    created = []

    def fake_openai(**kwargs):
        created.append(("openai", kwargs))
        return _FakeChatModel(**kwargs)

    def fake_anthropic(**kwargs):
        created.append(("anthropic", kwargs))
        return _FakeChatModel(**kwargs)

    monkeypatch.setattr(llm, "ChatOpenAI", fake_openai)
    monkeypatch.setattr(llm, "ChatAnthropic", fake_anthropic)

    llm.create_llm_with_tools("gpt-4.1", ["tool"], reasoning_effort="high")
    llm.create_llm_with_tools("claude-custom-model", ["tool"], reasoning_effort="high")

    assert created == [
        ("openai", {"temperature": 0, "model_name": "gpt-4.1"}),
        ("anthropic", {"temperature": 0, "max_tokens": 64000, "model_name": "claude-custom-model"}),
    ]


def test_create_llm_with_tools_routes_ollama_prefix_to_local_endpoint(monkeypatch):
    import core.llm as llm

    created = {}

    def fake_openai(**kwargs):
        created.update(kwargs)
        return _FakeChatModel(**kwargs)

    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_ADAPT_TOOL_SCHEMAS", "0")
    monkeypatch.setattr(llm, "ChatOpenAI", fake_openai)

    model = llm.create_llm_with_tools(
        "ollama:qwen2.5:14b",
        ["tool"],
        temperature=0.2,
        streaming=True,
        reasoning_effort="high",
    )

    assert created == {
        "model_name": "qwen2.5:14b",
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",
        "timeout": 300.0,
        "max_retries": 0,
        "extra_body": {"max_tokens": 32768},
        "temperature": 0.2,
        "streaming": True,
    }
    assert model.bound_tools == ["tool"]
    assert model.bind_kwargs == {}


def test_create_llm_honors_ollama_environment_overrides(monkeypatch):
    import core.llm as llm

    created = {}

    def fake_openai(**kwargs):
        created.update(kwargs)
        return _FakeChatModel(**kwargs)

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://gpu-box:11434/v1")
    monkeypatch.setenv("OLLAMA_API_KEY", "secret")
    monkeypatch.setattr(llm, "ChatOpenAI", fake_openai)

    llm.create_llm("ollama:llama3.3:70b", temperature=0)

    assert created == {
        "model_name": "llama3.3:70b",
        "base_url": "http://gpu-box:11434/v1",
        "api_key": "secret",
        "timeout": 300.0,
        "max_retries": 0,
        "extra_body": {"max_tokens": 32768},
        "temperature": 0,
    }


def test_ollama_models_relax_tool_call_history_and_reasoning():
    import core.llm as llm

    assert llm.model_provider("ollama:qwen2.5:14b") == "ollama"
    assert llm.requires_exact_tool_call_history("ollama:qwen2.5:14b") is False
    assert llm.supports_reasoning_effort("ollama:qwen2.5:14b") is False

    profile = llm.reasoning_request_profile("ollama:qwen2.5:14b", "high")
    assert profile["provider"] == "ollama"
    assert profile["model"] == "ollama:qwen2.5:14b"
    assert profile["supports_reasoning_effort"] is False
    assert profile["request_parameters"] == {"temperature": 0, "max_tokens": 32768}


def test_gpt_56_requires_exact_reasoning_tool_history():
    import core.llm as llm

    assert llm.requires_exact_tool_call_history("gpt-5.6-sol") is True
    assert llm.requires_exact_tool_call_history("gpt-5.6-terra") is True
    assert llm.requires_exact_tool_call_history("gpt-5.6-luna") is True
    assert llm.requires_exact_tool_call_history("gpt-5.4") is False


def test_direct_openai_structured_runtime_uses_json_schema(monkeypatch):
    from core import runtime_inference

    captured = {}

    class FakeStructuredModel:
        def with_structured_output(self, schema, **kwargs):
            captured["schema"] = schema
            captured["kwargs"] = kwargs
            return "structured-model"

    monkeypatch.setattr(
        runtime_inference,
        "create_llm",
        lambda *args, **kwargs: FakeStructuredModel(),
    )
    schema = {
        "type": "object",
        "properties": {"definitions": {"type": "array", "items": {}}},
        "required": ["definitions"],
        "additionalProperties": False,
    }

    result = runtime_inference.create_runtime_llm(
        "gpt-5.6-sol",
        settings={"agent/runtime": "direct_api"},
        output_schema=schema,
        reasoning_effort="high",
    )

    assert result == "structured-model"
    assert captured["schema"] == schema
    assert captured["kwargs"] == {
        "method": "json_schema",
        "include_raw": False,
        "strict": True,
    }


def test_strict_output_schema_rejects_open_nested_object_before_runtime_call():
    from core.runtime_inference import validate_openai_strict_output_schema

    schema = {
        "type": "object",
        "properties": {
            "scope": {"type": "object", "additionalProperties": True},
        },
        "required": ["scope"],
        "additionalProperties": False,
    }

    with pytest.raises(ValueError, match=r"scope\.additionalProperties must be false"):
        validate_openai_strict_output_schema(schema)


def test_list_ollama_models_returns_empty_when_daemon_unreachable(monkeypatch):
    import urllib.request

    import core.llm as llm

    def fake_urlopen(url, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    assert llm.list_ollama_models() == []


def test_list_ollama_models_prefixes_daemon_tags(monkeypatch):
    import io
    import urllib.request

    import core.llm as llm

    class _FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    requested = {}

    def fake_urlopen(url, timeout=None):
        requested["url"] = url
        requested["timeout"] = timeout
        return _FakeResponse(b'{"models": [{"name": "qwen2.5:14b"}, {"name": "llama3.3:70b"}]}')

    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    assert llm.list_ollama_models() == ["ollama:qwen2.5:14b", "ollama:llama3.3:70b"]
    assert requested["url"] == "http://localhost:11434/api/tags"
    assert requested["timeout"] == 2


def test_graph_worker_defaults_to_central_openai_model():
    from behaveagent_qt.workers.graph_worker import GraphWorker

    worker = GraphWorker.__new__(GraphWorker)
    GraphWorker.__init__(worker)

    assert worker.model_option == OPENAI_MODEL


def test_model_env_keys_are_required(monkeypatch):
    monkeypatch.delenv("BEHAVEAGENT_TEST_MISSING_MODEL", raising=False)

    with pytest.raises(RuntimeError, match="BEHAVEAGENT_TEST_MISSING_MODEL"):
        _required_model_env("BEHAVEAGENT_TEST_MISSING_MODEL")


def test_resolver_preserves_explicit_old_and_custom_models():
    assert resolve_model_name("gpt-4.1") == "gpt-4.1"
    assert resolve_model_name("gpt-4o") == "gpt-4o"
    assert resolve_model_name("custom-openai-deployment") == "custom-openai-deployment"
    assert resolve_model_name("") == OPENAI_MODEL
    assert resolve_model_name(None) == OPENAI_MODEL


def test_visual_inspect_empty_model_uses_central_openai_default(monkeypatch):
    from tools.interactive import visual_inspect

    created = {}

    def fake_chat_openai(**kwargs):
        created.update(kwargs)
        return _FakeChatModel(**kwargs)

    import core.llm as llm

    monkeypatch.delenv("OPENAI_DEFAULT_MODEL", raising=False)
    monkeypatch.setattr(llm, "ChatOpenAI", fake_chat_openai)

    visual_inspect.get_vlm_for_visual_inspection("")

    assert created["model_name"] == OPENAI_MODEL


def test_visual_inspect_preserves_selected_old_openai_model(monkeypatch):
    from tools.interactive import visual_inspect

    created = {}

    def fake_chat_openai(**kwargs):
        created.update(kwargs)
        return _FakeChatModel(**kwargs)

    import core.llm as llm

    monkeypatch.setattr(llm, "ChatOpenAI", fake_chat_openai)

    visual_inspect.get_vlm_for_visual_inspection("gpt-4.1")

    assert created["model_name"] == "gpt-4.1"


def test_visual_inspect_direct_api_uses_independent_reasoning(monkeypatch):
    from tools.interactive import visual_inspect

    created = {}

    def fake_chat_openai(**kwargs):
        created.update(kwargs)
        return _FakeChatModel(**kwargs)

    import core.llm as llm

    monkeypatch.setattr(llm, "ChatOpenAI", fake_chat_openai)

    visual_inspect.get_vlm_for_visual_inspection(
        "gpt-5.4",
        {
            "_settings": {
                "agent/runtime": "direct_api",
                "reasoning/effort": "xhigh",
                "visual_inspect/reasoning_effort": "medium",
            }
        },
    )

    assert created["reasoning"] == {"effort": "medium"}


def test_paradigm_identification_empty_model_uses_central_openai_default(monkeypatch):
    from tools.interactive import paradigm_identification as paradigm_module

    recorded = {}

    with tempfile.NamedTemporaryFile(suffix=".mp4") as video_file:
        monkeypatch.delenv("OPENAI_DEFAULT_MODEL", raising=False)
        monkeypatch.setattr(
            paradigm_module,
            "_extract_frames_from_video",
            lambda _path, n_frames=5: [np.zeros((2, 2, 3), dtype=np.uint8)],
        )

        def fake_call_llm_with_frames(_frames, model_name):
            recorded["model_name"] = model_name
            return '{"paradigm": "open_field", "confidence": 0.5}'

        monkeypatch.setattr(paradigm_module, "_call_llm_with_frames", fake_call_llm_with_frames)
        monkeypatch.setattr(paradigm_module, "_save_to_experiment", lambda *_args, **_kwargs: "paradigm.json")

        paradigm_module.paradigm_identification.func(
            {"analysis_data": {"video_path": video_file.name}},
            "call_1",
        )

    assert recorded["model_name"] == OPENAI_MODEL


def test_paradigm_identification_uses_frame_path_for_native_gemini_25(monkeypatch):
    from tools.interactive import paradigm_identification as paradigm_module

    recorded = {}
    with tempfile.NamedTemporaryFile(suffix=".mp4") as video_file:
        monkeypatch.setattr(
            paradigm_module,
            "_extract_frames_from_video",
            lambda _path, n_frames=5: [np.zeros((2, 2, 3), dtype=np.uint8)],
        )
        monkeypatch.setattr(
            paradigm_module,
            "_call_gemini_with_video",
            lambda *_args: pytest.fail("legacy upload path must not be used"),
        )

        def fake_call_llm_with_frames(_frames, model_name):
            recorded["model_name"] = model_name
            return '{"paradigm_label":"novel_object_recognition"}'

        monkeypatch.setattr(
            paradigm_module,
            "_call_llm_with_frames",
            fake_call_llm_with_frames,
        )
        monkeypatch.setattr(
            paradigm_module,
            "_save_to_experiment",
            lambda *_args, **_kwargs: "paradigm.json",
        )
        paradigm_module.paradigm_identification.func(
            {
                "analysis_data": {
                    "video_path": video_file.name,
                    "model_option": "gemini-2.5-pro",
                    "_settings": {"agent/runtime": "direct_api"},
                }
            },
            "call_1",
        )

    assert recorded["model_name"] == "gemini-2.5-pro"


def test_ollama_profile_records_endpoint_without_credentials_or_fake_reasoning(monkeypatch):
    from core.llm import reasoning_request_profile

    monkeypatch.setenv("OLLAMA_BASE_URL", "https://user:secret@ollama.com/v1?token=hidden")
    monkeypatch.setenv("OLLAMA_API_KEY", "must-not-appear")
    profile = reasoning_request_profile("ollama:gemma4:31b", "high")
    assert profile["endpoint_host"] == "ollama.com"
    assert profile["reasoning_control"] == "provider_default"
    assert profile["supports_reasoning_effort"] is False
    assert profile["request_parameters"] == {"temperature": 0, "max_tokens": 32768}
    assert "secret" not in str(profile) and "must-not-appear" not in str(profile)


@pytest.mark.parametrize("with_tools", [False, True])
@pytest.mark.parametrize(
    "tag,effort",
    [
        ("glm-5.3-flash", "high"),
        ("deepseek-v4.1-flash", "low"),
        ("deepseek-v4.1-flash", "high"),
        ("deepseek-v4.1-flash", "max"),
    ],
)
def test_ollama_glm_effort_reaches_chat_completions_wire(monkeypatch, with_tools, tag, effort):
    import json

    import httpx

    import core.llm as llm

    payloads = []

    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "test-completion",
                "object": "chat.completion",
                "created": 0,
                "model": tag,
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
                ],
            },
        )

    original = llm.ChatOpenAI
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(llm, "ChatOpenAI", lambda **kw: original(http_client=client, **kw))
        monkeypatch.setenv("OLLAMA_BASE_URL", "https://ollama.invalid/v1")
        monkeypatch.setenv("OLLAMA_API_KEY", "test-only")
        if with_tools:
            model = llm.create_llm_with_tools(
                f"ollama:{tag}",
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "inspect_data",
                            "description": "Inspect synthetic data",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
                reasoning_effort=effort,
            )
        else:
            model = llm.create_llm(f"ollama:{tag}", reasoning_effort=effort)
        model.invoke([HumanMessage(content="test")])
    assert payloads[0]["reasoning_effort"] == effort
    assert payloads[0]["model"] == tag
    assert payloads[0]["max_tokens"] == 32768
    assert "max_completion_tokens" not in payloads[0]
    assert ("tools" in payloads[0]) == with_tools


@pytest.mark.parametrize(
    "tag", ["glm-5.3-flash", "glm-5.3-flash:cloud", "deepseek-v4.1-flash", "deepseek-v4.1-flash:cloud"]
)
def test_ollama_glm_profile_distinguishes_explicit_from_default(tag):
    from core.llm import reasoning_request_profile

    for level in ["low", "high"]:
        profile = reasoning_request_profile(f"ollama:{tag}", level)
        assert profile["supports_reasoning_effort"] is True
        assert profile["reasoning_control"] == "explicit"
        assert profile["request_parameters"]["reasoning_effort"] == level
    default = reasoning_request_profile(f"ollama:{tag}", None)
    assert default["reasoning_control"] == "provider_default"
    assert "reasoning_effort" not in default["request_parameters"]


@pytest.mark.parametrize("level", ["none", "medium", "xhigh", "max", "typo"])
def test_ollama_glm_rejects_unverified_effort_instead_of_ignoring_it(level):
    from core.llm import reasoning_request_profile

    with pytest.raises(ValueError, match="not silently remapped or ignored"):
        reasoning_request_profile("ollama:glm-5.3-flash", level)


@pytest.mark.parametrize(
    "model_name,enabled,adapted",
    [
        ("ollama:qwen3.5:397b", "1", True),
        ("ollama:gemma4:31b", "1", True),
        ("ollama:glm-5.3-flash", "1", True),
        ("ollama:qwen3.5:397b", "0", False),
        ("gpt-4.1", "1", False),
    ],
)
def test_optional_array_schema_on_wire_preserves_runtime_contract(
    monkeypatch,
    model_name,
    enabled,
    adapted,
):
    import json

    import httpx
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, ValidationError

    import core.llm as llm

    class Landmark(BaseModel):
        name: str
        keypoints: list[str]

    class Inputs(BaseModel):
        targets: list[Landmark] | None = None

    tool = StructuredTool.from_function(
        func=lambda targets=None: targets,
        name="inspect_targets",
        description="Inspect targets",
        args_schema=Inputs,
    )
    before = Inputs.model_json_schema()
    payloads = []

    def respond(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "schema-test",
                "object": "chat.completion",
                "created": 0,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_test",
                                    "type": "function",
                                    "function": {
                                        "name": "inspect_targets",
                                        "arguments": '{"targets":[{"name":"mouse","keypoints":["nose"]}]}',
                                    },
                                }
                            ],
                        },
                    }
                ],
            },
        )

    monkeypatch.setenv("OLLAMA_ADAPT_TOOL_SCHEMAS", enabled)
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://ollama.invalid/v1")
    monkeypatch.setenv("OLLAMA_API_KEY", "test-only")
    original = llm.ChatOpenAI
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(
            llm,
            "ChatOpenAI",
            lambda **kw: original(
                http_client=client,
                **dict(kw, api_key="test-only"),
            ),
        )
        response = llm.create_llm_with_tools(model_name, [tool]).invoke("Inspect mouse")
    prop = payloads[0]["tools"][0]["function"]["parameters"]["properties"]["targets"]
    assert (prop.get("type") == "array") is adapted
    if adapted:
        assert "default" not in prop and "anyOf" not in prop
        assert prop["items"]["properties"]["keypoints"]["type"] == "array"
    assert Inputs.model_json_schema() == before
    assert tool.invoke(response.tool_calls[0]["args"])[0].name == "mouse"
    assert tool.invoke({}) is None
    assert tool.invoke({"targets": None}) is None
    with pytest.raises(ValidationError):
        tool.invoke({"targets": '[{"name":"mouse","keypoints":["nose"]}]'})
    if model_name.startswith("ollama:"):
        assert llm.reasoning_request_profile(model_name, None)["tool_schema_mode"] == (
            "optional_arrays_v1" if adapted else "original"
        )


def test_ollama_array_adaptation_preserves_other_schema_semantics(monkeypatch):
    from copy import deepcopy

    from core.llm import _ollama_tool_schemas

    nullable = {
        "anyOf": [
            {"type": "array", "items": {"type": "integer"}, "minItems": 1},
            {"type": "null"},
        ],
        "default": None,
        "description": "Frame indices",
    }
    properties = {
        "frames": deepcopy(nullable),
        "required_nullable": deepcopy(nullable),
        "non_null_default": dict(nullable, default=[1]),
        "missing_default": {k: v for k, v in nullable.items() if k != "default"},
        "other_union": {"anyOf": [{"type": "array"}, {"type": "string"}, {"type": "null"}], "default": None},
        "nullable_object": {"anyOf": [{"type": "object"}, {"type": "null"}], "default": None},
        "nested": {"type": "object", "properties": {"frames": deepcopy(nullable)}},
        "type_list": {"type": ["array", "null"], "items": {"type": "string"}, "default": None},
        "conflicting_sibling": dict(nullable, type="string"),
    }
    tools = [
        {
            "type": "function",
            "function": {
                "name": "inspect",
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": ["required_nullable"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    before = deepcopy(tools)
    monkeypatch.delenv("OLLAMA_ADAPT_TOOL_SCHEMAS", raising=False)
    adapted = _ollama_tool_schemas(tools)[0]["function"]["parameters"]
    assert tools == before
    assert adapted["properties"]["frames"] == {
        "type": "array",
        "items": {"type": "integer"},
        "minItems": 1,
        "description": "Frame indices",
    }
    assert adapted["properties"]["type_list"] == {"type": "array", "items": {"type": "string"}}
    for name in properties.keys() - {"frames", "type_list"}:
        assert adapted["properties"][name] == properties[name]
    assert adapted["required"] == ["required_nullable"]
    assert adapted["additionalProperties"] is False
    monkeypatch.setenv("OLLAMA_ADAPT_TOOL_SCHEMAS", "0")
    assert _ollama_tool_schemas(tools) == before


def test_ollama_schema_mode_rejects_misspelled_configuration(monkeypatch):
    from core.llm import _ollama_tool_schemas

    monkeypatch.setenv("OLLAMA_ADAPT_TOOL_SCHEMAS", "flase")
    with pytest.raises(ValueError, match="OLLAMA_ADAPT_TOOL_SCHEMAS"):
        _ollama_tool_schemas([])


@pytest.mark.parametrize(
    "env,value",
    [
        ("OLLAMA_REQUEST_TIMEOUT_SECONDS", "0"),
        ("OLLAMA_REQUEST_TIMEOUT_SECONDS", "nan"),
        ("OLLAMA_REQUEST_TIMEOUT_SECONDS", "inf"),
        ("OLLAMA_MAX_RETRIES", "-1"),
        ("OLLAMA_MAX_OUTPUT_TOKENS", "0"),
        ("OLLAMA_MAX_OUTPUT_TOKENS", "1.5"),
    ],
)
def test_ollama_limits_reject_unbounded_or_invalid_values(monkeypatch, env, value):
    from core.llm import create_llm

    monkeypatch.setenv(env, value)
    with pytest.raises(ValueError, match=env):
        create_llm("ollama:deepseek-v4.1-flash")


def test_ollama_timeout_returns_without_hidden_retries(monkeypatch):
    import httpx
    import openai

    import core.llm as llm

    attempts = []

    def fail(request):
        attempts.append(request)
        assert request.extensions["timeout"]["read"] == 0.05
        raise httpx.ReadTimeout("synthetic stalled response", request=request)

    original = llm.ChatOpenAI
    with httpx.Client(transport=httpx.MockTransport(fail)) as client:
        monkeypatch.setattr(llm, "ChatOpenAI", lambda **kw: original(http_client=client, **kw))
        monkeypatch.setenv("OLLAMA_REQUEST_TIMEOUT_SECONDS", "0.05")
        monkeypatch.setenv("OLLAMA_MAX_RETRIES", "0")
        monkeypatch.setenv("OLLAMA_API_KEY", "test-only")
        model = llm.create_llm("ollama:deepseek-v4.1-flash", reasoning_effort="low")
        with pytest.raises(openai.APITimeoutError):
            model.invoke([HumanMessage(content="test")])
    assert len(attempts) == 1


def test_deepseek_visual_qa_uses_low_reasoning_and_bounded_client():
    from tools.interactive.visual_inspect import get_vlm_for_visual_inspection

    model = get_vlm_for_visual_inspection("ollama:deepseek-v4.1-flash", {})
    assert model.reasoning_effort == "low"
    assert model.root_client.timeout == 300
    assert model.root_client.max_retries == 0
    assert model.extra_body == {"max_tokens": 32768}


def test_ollama_custom_limits_and_max_effort_profile(monkeypatch):
    from core.llm import reasoning_request_profile

    monkeypatch.setenv("OLLAMA_REQUEST_TIMEOUT_SECONDS", "120")
    monkeypatch.setenv("OLLAMA_MAX_RETRIES", "1")
    monkeypatch.setenv("OLLAMA_MAX_OUTPUT_TOKENS", "8192")
    profile = reasoning_request_profile("ollama:deepseek-v4.1-flash:cloud", "max")
    assert profile["requested_effort"] == "max"
    assert profile["request_timeout_seconds"] == 120
    assert profile["max_retries"] == 1
    assert profile["request_parameters"]["max_tokens"] == 8192
    assert profile["request_parameters"]["reasoning_effort"] == "max"


@pytest.mark.parametrize("effort", ["medium", "xhigh", "typo"])
def test_deepseek_rejects_unsupported_effort(effort):
    from core.llm import reasoning_request_profile

    with pytest.raises(ValueError, match="not silently remapped or ignored"):
        reasoning_request_profile("ollama:deepseek-v4.1-flash", effort)


@pytest.mark.parametrize(
    "model_name", ["gemini-3-flash-preview", "gemini-3.1-pro-preview", "gemini-3.1-flash-lite"]
)
def test_gemini_3_routes_plain_and_tool_calls_through_signed_native_adapter(monkeypatch, model_name):
    import core.llm as llm

    created = []

    def native(**kwargs):
        created.append(kwargs)
        return _FakeChatModel(**kwargs)

    def legacy(**kwargs):
        raise AssertionError("Gemini 3 must preserve provider-signed parts")

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(llm, "GoogleGenAIChatModel", native)
    monkeypatch.setattr(llm, "ChatGoogleGenerativeAI", legacy)
    llm.create_llm(model_name)
    bound = llm.create_llm_with_tools(model_name, ["tool"])
    assert bound.bound_tools == ["tool"]
    assert len(created) == 2
    assert all(x["model"] == model_name for x in created)
    assert llm.reasoning_request_profile(model_name, None)["transport"] == "google_genai_native"


# Anthropic prompt caching


def _sample_messages():
    dynamic = SystemMessage(
        content="## Agent Context\nstate here",
        additional_kwargs={"behaveagent_dynamic_context": True},
    )
    return [
        SystemMessage(content="static prompt"),
        SystemMessage(content="## Conversation Memory\nfacts"),
        HumanMessage(content="track the mouse"),
        AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "c1"}]),
        ToolMessage(content="tool result text", tool_call_id="c1"),
        dynamic,
    ]


def test_anthropic_stable_blocks_lead_with_cache_control_and_dynamic_trails():
    out = _normalize_provider_system_messages(_sample_messages(), "claude-sonnet-4-6")
    assert isinstance(out[0], SystemMessage)
    block = out[0].content[0]
    assert block["cache_control"] == {"type": "ephemeral"}
    assert "static prompt" in block["text"] and "Conversation Memory" in block["text"]
    assert "Agent Context" not in block["text"]
    assert isinstance(out[-1], HumanMessage)
    assert "Agent Context" in out[-1].content
    tool_msg = next(m for m in out if isinstance(m, ToolMessage))
    assert tool_msg.content[0]["text"] == "tool result text"
    assert "cache_control" not in tool_msg.content[0]


def test_history_breakpoint_lands_behind_mutable_tail():
    from graph import _normalize_provider_system_messages

    history = [SystemMessage(content="static")]
    for i in range(12):
        history.append(HumanMessage(content=f"msg {i}"))
    out = _normalize_provider_system_messages(history, "claude-sonnet-4-6")
    flagged = [
        i
        for i, m in enumerate(out)
        if isinstance(m.content, list)
        and "cache_control" in m.content[0]
        and not isinstance(m, SystemMessage)
    ]
    assert flagged and flagged[0] <= len(out) - 8


def test_non_anthropic_sequence_is_untouched():
    messages = _sample_messages()
    assert _normalize_provider_system_messages(messages, "gpt-5.4") == messages


def test_dynamic_context_messages_are_tagged():
    msgs = _dynamic_context_messages({"experiment_root": "/tmp/x"}, [], {})
    for m in msgs:
        assert m.additional_kwargs.get("behaveagent_dynamic_context") is True


def test_optional_tool_sections_are_pinned_within_a_turn():
    from core.session_runtime import TRANSIENT_ANALYSIS_DATA_KEYS
    from prompt import get_system_prompt

    assert "_optional_tool_prompt_keys" in TRANSIENT_ANALYSIS_DATA_KEYS

    analysis_data = {}
    messages = [HumanMessage(content="track the mouse")]
    first = get_system_prompt({}, analysis_data, messages=messages)

    analysis_data["tracking_state"] = {"tracking_status": {"v1.mp4": "completed"}}
    analysis_data["analysis_context"] = {"pointing_points": {"nose": {"x_px": 1}}}
    second = get_system_prompt({}, analysis_data, messages=messages)
    assert second == first

    messages.append(HumanMessage(content="now outline the arena zones"))
    third = get_system_prompt({}, analysis_data, messages=messages)
    assert third != first


# Google chat models


def _tool_call_response():
    return types.GenerateContentResponse(
        model_version="gemini-2.5-pro",
        candidates=[
            types.Candidate(
                finish_reason="STOP",
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            thought_signature=b"signed-tool-call",
                            function_call=types.FunctionCall(
                                name="add_integers",
                                args={"a": 17, "b": 25},
                            ),
                        )
                    ],
                ),
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10,
            candidates_token_count=3,
            thoughts_token_count=7,
            total_token_count=20,
        ),
    )


def test_response_preserves_signed_parts_and_usage_for_tool_round_trip():
    result = _parse_response(_tool_call_response(), "gemini-2.5-pro")
    message = result.generations[0].message

    assert message.tool_calls[0]["name"] == "add_integers"
    assert message.tool_calls[0]["args"] == {"a": 17, "b": 25}
    assert message.usage_metadata == {
        "input_tokens": 10,
        "output_tokens": 10,
        "total_tokens": 20,
        "output_token_details": {"reasoning": 7},
    }

    tool_result = ToolMessage(
        content='{"result": 42}',
        name="add_integers",
        tool_call_id=message.tool_calls[0]["id"],
    )
    system, contents = _convert_messages(
        [
            SystemMessage(content="static"),
            HumanMessage(content="add 17 and 25"),
            message,
            tool_result,
            SystemMessage(content="dynamic"),
        ]
    )

    assert system == "static\n\ndynamic"
    assert contents[1].parts[0].thought_signature == b"signed-tool-call"
    function_response = contents[2].parts[0].function_response
    assert function_response.name == "add_integers"
    assert function_response.response == {"result": 42}


def test_bound_model_sends_thinking_budget_and_function_schema():
    captured = {}

    class FakeModels:
        def generate_content(self, **kwargs):
            captured.update(kwargs)
            return _tool_call_response()

    model = GoogleGenAIChatModel(
        model="gemini-2.5-pro",
        api_key=SecretStr("gateway-key"),
        base_url="https://gateway.example/gemini",
        temperature=0,
        thinking_budget=24_576,
        max_output_tokens=32_768,
    )
    model._client = SimpleNamespace(models=FakeModels())

    @tool
    def add_integers(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    response = model.bind_tools([add_integers]).invoke([HumanMessage(content="add 17 and 25")])

    assert response.tool_calls[0]["name"] == "add_integers"
    config = captured["config"]
    assert config.thinking_config.thinking_budget == 24_576
    assert config.max_output_tokens == 32_768
    declaration = config.tools[0].function_declarations[0]
    assert declaration.name == "add_integers"
    assert set(declaration.parameters_json_schema["required"]) == {"a", "b"}


def test_native_message_conversion_supports_inline_image_frames():
    image_bytes = b"small-jpeg-payload"
    encoded = base64.b64encode(image_bytes).decode("ascii")

    _, contents = _convert_messages(
        [
            HumanMessage(
                content=[
                    {"type": "text", "text": "inspect this frame"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                    },
                ]
            )
        ]
    )

    assert contents[0].parts[0].text == "inspect this frame"
    assert contents[0].parts[1].inline_data.mime_type == "image/jpeg"
    assert contents[0].parts[1].inline_data.data == image_bytes


def test_gemini_3_signed_parallel_tool_history_survives_graph_serialization():
    from langchain_core.messages import messages_from_dict, messages_to_dict

    response = _tool_call_response()
    response.candidates[0].content.parts.append(
        types.Part(function_call=types.FunctionCall(name="second_tool", args={"value": 2}))
    )
    message = _parse_response(response, "gemini-3.1-pro-preview").generations[0].message
    history = [HumanMessage(content="Use both tools"), message]
    for call in message.tool_calls:
        history.append(ToolMessage(content='{"ok": true}', name=call["name"], tool_call_id=call["id"]))
    restored = messages_from_dict(messages_to_dict(history))
    _, contents = _convert_messages(restored)
    assert contents[1].parts[0].thought_signature == b"signed-tool-call"
    assert contents[1].parts[1].thought_signature is None
    assert [p.function_call.name for p in contents[1].parts] == ["add_integers", "second_tool"]
    assert [c.parts[0].function_response.name for c in contents[2:]] == ["add_integers", "second_tool"]


# Codex command


def _fake_help(text):
    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=text, stderr="")

    return run


def test_newer_cli_without_stdio_flag(monkeypatch):
    cas._STDIO_FLAG_SUPPORT.clear()
    monkeypatch.setattr(
        cas.subprocess, "run", _fake_help("Usage: codex app-server [OPTIONS] [COMMAND]\n  --strict-config")
    )
    assert cas.app_server_command("/x/codex") == ["/x/codex", "app-server"]


def test_older_cli_with_stdio_flag(monkeypatch):
    cas._STDIO_FLAG_SUPPORT.clear()
    monkeypatch.setattr(cas.subprocess, "run", _fake_help("Options:\n  --stdio  Serve JSON-RPC over stdio"))
    assert cas.app_server_command("/y/codex") == ["/y/codex", "app-server", "--stdio"]


def test_result_is_cached(monkeypatch):
    cas._STDIO_FLAG_SUPPORT.clear()
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(cas.subprocess, "run", run)
    cas.app_server_command("/z/codex")
    cas.app_server_command("/z/codex")
    assert len(calls) == 1


# Codex subscription


def _settings(**overrides):
    values = {
        "agent/runtime": CODEX_RUNTIME,
        "codex/model": "",
        "reasoning/effort": "high",
        "streaming/enabled": False,
        "skills/auto_enabled": False,
        "skills/auto_draft_candidates": False,
    }
    values.update(overrides)
    return resolved_settings(values)


def test_codex_dynamic_tool_specs_use_existing_injected_tool_schema():
    specs = {item["name"]: item for item in dynamic_tool_specs(get_tools({}))}

    video_search = specs["video_search"]
    assert video_search["type"] == "function"
    assert set(video_search["inputSchema"]["properties"]) == {"videos_folder"}
    assert "state" not in video_search["inputSchema"]["properties"]
    assert "tool_call_id" not in video_search["inputSchema"]["properties"]


def test_runtime_inference_selects_codex_without_changing_direct_factory():
    codex = create_runtime_llm(
        "ignored",
        settings={"agent/runtime": CODEX_RUNTIME},
    )
    assert isinstance(codex, CodexSubscriptionChatModel)


def test_codex_single_shot_transport_accepts_neutral_no_tool_instructions(
    monkeypatch,
):
    requests = []

    class FakeClient:
        def __init__(self, **_kwargs):
            self.notifications = queue.Queue()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def require_chatgpt_account(self):
            return {"type": "chatgpt"}

        def request(self, method, params=None, **_kwargs):
            params = params or {}
            requests.append((method, params))
            if method == "thread/start":
                return {"thread": {"id": "thread-1"}, "model": "gpt-5.4"}
            if method == "turn/start":
                self.notifications.put(
                    CodexNotification(
                        method="item/completed",
                        params={
                            "turnId": "turn-1",
                            "item": {"type": "agentMessage", "text": "cannot inspect"},
                        },
                    )
                )
                self.notifications.put(
                    CodexNotification(
                        method="turn/completed",
                        params={
                            "turnId": "turn-1",
                            "turn": {"status": "completed"},
                        },
                    )
                )
                return {"turn": {"id": "turn-1"}}
            raise AssertionError(method)

    monkeypatch.setattr("core.runtime_inference.CodexAppServerClient", FakeClient)
    model = CodexSubscriptionChatModel(
        _settings(**{"codex/model": "gpt-5.4"}),
        developer_instructions="One response. No tools.",
    )

    response = model.invoke([HumanMessage(content="Analyze this video.")])

    thread = next(params for method, params in requests if method == "thread/start")
    turn = next(params for method, params in requests if method == "turn/start")
    assert thread["baseInstructions"] == ""
    assert thread["developerInstructions"] == "One response. No tools."
    assert thread["dynamicTools"] == []
    assert turn["input"] == [{"type": "text", "text": "user> Analyze this video."}]
    assert response.content == "cannot inspect"


def test_visual_inspection_codex_reasoning_does_not_inherit_main_effort():
    from tools.interactive.visual_inspect import (
        get_vlm_for_visual_inspection,
    )

    model = get_vlm_for_visual_inspection(
        "gpt-5.4",
        {
            "_settings": {
                "agent/runtime": CODEX_RUNTIME,
                "reasoning/effort": "xhigh",
                "visual_inspect/reasoning_effort": "low",
            }
        },
    )

    assert isinstance(model, CodexSubscriptionChatModel)
    assert model.reasoning_effort == "low"


def test_run_turn_routes_codex_through_shared_event_contract(
    monkeypatch,
    tmp_path: Path,
):
    settings = _settings()
    analysis = build_runtime_analysis_data(
        experiment_root=tmp_path,
        experiment_id="codex-test",
        settings=settings,
    )

    def fake_codex(
        messages,
        analysis_data,
        runtime_settings,
        *,
        cancel_event,
        skip_video_event,
        max_tool_calls,
        process_event,
        emit,
    ):
        del (
            messages,
            runtime_settings,
            cancel_event,
            skip_video_event,
            max_tool_calls,
            emit,
        )
        message = AIMessage(content="subscription response")
        process_event(
            {
                "agent": {
                    "messages": [message],
                    "analysis_data": analysis_data,
                }
            }
        )
        return CodexAgentResult(messages=[message], model="codex-test")

    monkeypatch.setattr("core.codex_runtime.run_codex_agent", fake_codex)
    outcome = run_turn(
        [HumanMessage(content="hello")],
        analysis,
        model=settings["model/current"],
        settings=settings,
        postprocess=False,
    )

    assert outcome.status == "success"
    assert [message.content for message in outcome.messages] == ["subscription response"]


def test_run_turn_can_disable_codex_runtime_context_refresh(
    monkeypatch,
    tmp_path: Path,
):
    settings = _settings()
    analysis = build_runtime_analysis_data(
        experiment_root=tmp_path,
        experiment_id="codex-native-tool-loop",
        settings=settings,
    )
    captured = {}

    def fake_codex(
        messages,
        analysis_data,
        runtime_settings,
        *,
        cancel_event,
        skip_video_event,
        max_tool_calls,
        refresh_runtime_context,
        process_event,
        emit,
    ):
        del (
            messages,
            runtime_settings,
            cancel_event,
            skip_video_event,
            max_tool_calls,
            emit,
        )
        captured["refresh_runtime_context"] = refresh_runtime_context
        message = AIMessage(content="direct tool-loop response")
        process_event(
            {
                "agent": {
                    "messages": [message],
                    "analysis_data": analysis_data,
                }
            }
        )
        return CodexAgentResult(messages=[message], model="codex-test")

    monkeypatch.setattr("core.codex_runtime.run_codex_agent", fake_codex)
    outcome = run_turn(
        [HumanMessage(content="hello")],
        analysis,
        model=settings["model/current"],
        settings=settings,
        postprocess=False,
        codex_refresh_runtime_context=False,
    )

    assert outcome.status == "success"
    assert captured == {"refresh_runtime_context": False}


def test_run_turn_can_select_a_context_free_neutral_tool_controller(
    monkeypatch,
    tmp_path: Path,
):
    settings = _settings()
    analysis = build_runtime_analysis_data(
        experiment_root=tmp_path,
        experiment_id="codex-neutral-react",
        settings=settings,
    )
    captured = {}

    def fake_codex(
        messages,
        analysis_data,
        runtime_settings,
        *,
        cancel_event,
        skip_video_event,
        max_tool_calls,
        refresh_runtime_context,
        include_agent_context,
        developer_instructions,
        process_event,
        emit,
    ):
        del (
            messages,
            runtime_settings,
            cancel_event,
            skip_video_event,
            max_tool_calls,
            emit,
        )
        captured.update(
            {
                "refresh_runtime_context": refresh_runtime_context,
                "include_agent_context": include_agent_context,
                "developer_instructions": developer_instructions,
            }
        )
        message = AIMessage(content="neutral controller response")
        process_event(
            {
                "agent": {
                    "messages": [message],
                    "analysis_data": analysis_data,
                }
            }
        )
        return CodexAgentResult(messages=[message], model="codex-test")

    monkeypatch.setattr("core.codex_runtime.run_codex_agent", fake_codex)
    outcome = run_turn(
        [HumanMessage(content="hello")],
        analysis,
        model=settings["model/current"],
        settings=settings,
        postprocess=False,
        codex_refresh_runtime_context=False,
        codex_include_agent_context=False,
        codex_developer_instructions="Neutral tool controller.",
    )

    assert outcome.status == "success"
    assert captured == {
        "refresh_runtime_context": False,
        "include_agent_context": False,
        "developer_instructions": "Neutral tool controller.",
    }


def test_codex_runtime_never_falls_back_to_direct_api(
    monkeypatch,
    tmp_path: Path,
):
    settings = _settings()
    analysis = build_runtime_analysis_data(
        experiment_root=tmp_path,
        experiment_id="codex-no-fallback",
        settings=settings,
    )

    def fail_codex(*args, **kwargs):
        raise RuntimeError("usageLimitExceeded")

    def direct_must_not_run(*args, **kwargs):
        raise AssertionError("Direct API fallback was attempted")

    monkeypatch.setattr("core.codex_runtime.run_codex_agent", fail_codex)
    monkeypatch.setattr("core.agent_runtime._stream_graph", direct_must_not_run)
    outcome = run_turn(
        [HumanMessage(content="hello")],
        analysis,
        model=settings["model/current"],
        settings=settings,
        postprocess=False,
    )

    assert outcome.status == "error"
    assert "subscription usage limit" in (outcome.error or "").lower()


def test_runtime_command_is_discoverable_with_nested_options():
    root = command_completion_candidates("/")
    assert any(candidate.text == "/runtime" for candidate in root)

    nested = command_completion_candidates("/runtime ")
    assert {candidate.text for candidate in nested} >= {
        "direct",
        "codex",
        "login",
        "models",
    }


def test_codex_runtime_status_reports_resolved_model_and_compatibility(
    monkeypatch,
):
    calls = {}

    class FakeClient:
        initialize_result = {"userAgent": "codex-cli/test"}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def account(self):
            return {
                "account": {
                    "type": "chatgpt",
                    "planType": "plus",
                    "email": "user@example.test",
                }
            }

        def preflight_dynamic_tools(self, *, model=None):
            calls["model"] = model
            return {
                "model": model or "resolved-default",
                "cli_version": "0.test",
                "user_agent": "codex-cli/test",
            }

    monkeypatch.setattr(codex_auth, "_client", lambda _settings: FakeClient())

    status = codex_auth.codex_runtime_status({"codex/model": ""})

    assert calls["model"] is None
    assert status["connected"] is True
    assert status["compatible"] is True
    assert status["resolved_model"] == "resolved-default"
    assert status["cli_version"] == "0.test"


def test_codex_dynamic_tool_preflight_has_clear_compatibility_error():
    class RejectingClient:
        initialize_result = {"userAgent": "old-codex"}

        def request(self, method, params):
            assert method == "thread/start"
            assert params["dynamicTools"][0]["name"] == ("behaveagent_compatibility_probe")
            raise CodexProtocolError("unknown field dynamicTools")

    with pytest.raises(CodexCompatibilityError, match="Update the Codex CLI"):
        CodexAppServerClient.preflight_dynamic_tools(RejectingClient())


def test_codex_invalid_request_turn_error_is_non_retryable_protocol_error():
    from core.discovery_result import is_runtime_transport_failure

    error = codex_turn_error(
        {
            "error": {
                "message": (
                    '{"type":"error","error":{"type":"invalid_request_error",'
                    '"code":"invalid_json_schema"},"status":400}'
                ),
                "codexErrorInfo": "other",
            }
        }
    )

    assert isinstance(error, CodexProtocolError)
    assert error.code == 400
    assert is_runtime_transport_failure(error) is False


def test_codex_stopped_error_includes_bounded_stderr_tail():
    client = CodexAppServerClient(executable="/bin/true")
    client._stderr_tail.extend(["first diagnostic", "last diagnostic"])

    error = client._stopped_error("Codex app-server stopped producing output.")

    assert "stopped producing output" in str(error)
    assert "last diagnostic" in str(error)


def test_codex_host_request_thread_preserves_tracking_progress_sink(
    monkeypatch,
    capsys,
):
    captured = []
    responses = []

    def handle_request(_method, _params):
        emit_tracking_progress(
            "inference",
            video="mouse.mp4",
            current=128,
            total=5596,
        )
        return {"success": True}

    with capture_tracking_progress(captured.append):
        client = CodexAppServerClient(
            executable="/bin/true",
            server_request_handler=handle_request,
        )
        monkeypatch.setattr(client, "_send", responses.append)
        thread = client._start_server_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "item/dynamicTool/call",
                "params": {},
            }
        )
        thread.join(timeout=2)

    assert not thread.is_alive()
    assert capsys.readouterr().out == ""
    assert captured == [
        {
            "type": "tracking_progress",
            "stage": "inference",
            "video": "mouse.mp4",
            "current": 128,
            "total": 5596,
        }
    ]
    assert responses == [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"success": True},
        }
    ]


def test_codex_client_tracks_host_request_until_handler_finishes(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def handle_request(_method, _params):
        started.set()
        assert release.wait(timeout=2)
        return {"success": True}

    client = CodexAppServerClient(
        executable="/bin/true",
        server_request_handler=handle_request,
    )
    monkeypatch.setattr(client, "_send", lambda _payload: None)
    thread = client._start_server_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "item/tool/call",
            "params": {},
        }
    )
    assert started.wait(timeout=1)
    assert client.active_server_request_count == 1
    assert client.wait_for_server_requests(timeout_s=0.01) is False

    release.set()
    assert client.wait_for_server_requests(timeout_s=1) is True
    thread.join(timeout=1)
    assert not thread.is_alive()
    assert client.active_server_request_count == 0


def test_codex_turn_completion_waits_for_inflight_host_tool(
    monkeypatch,
    tmp_path,
):
    wait_results = iter([False, True])
    waits = []
    stopped_checks = []

    class FakeClient:
        def __init__(self, **_kwargs):
            self.notifications = queue.Queue()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def require_chatgpt_account(self):
            return {"type": "chatgpt"}

        def request(self, method, _params=None, **_kwargs):
            if method == "thread/start":
                return {"thread": {"id": "thread-1"}, "model": "codex-test"}
            if method == "turn/start":
                self.notifications.put(
                    CodexNotification(
                        method="item/completed",
                        params={
                            "turnId": "turn-1",
                            "item": {"type": "agentMessage", "text": "done"},
                        },
                    )
                )
                self.notifications.put(
                    CodexNotification(
                        method="turn/completed",
                        params={
                            "turnId": "turn-1",
                            "turn": {"status": "completed"},
                        },
                    )
                )
                return {"turn": {"id": "turn-1"}}
            raise AssertionError(method)

        def wait_for_server_requests(self, timeout_s=None):
            waits.append(timeout_s)
            return next(wait_results)

        def raise_if_stopped(self):
            stopped_checks.append(True)

    monkeypatch.setattr("core.codex_runtime.CodexAppServerClient", FakeClient)
    monkeypatch.setattr("core.codex_runtime.get_tools", lambda _settings: [])

    result = run_codex_agent(
        [HumanMessage(content="inspect")],
        {"experiment_root": str(tmp_path)},
        _settings(),
        cancel_event=threading.Event(),
        skip_video_event=threading.Event(),
        process_event=lambda _event: None,
        emit=lambda _kind, _text: None,
    )

    assert result.messages[-1].content == "done"
    assert waits == [0.1, 0.1]
    assert stopped_checks == [True]


def test_action_segmentation_uses_codex_before_google_key_checks(
    monkeypatch,
    tmp_path: Path,
):
    from tools.interactive import action_segmentation as module

    video = tmp_path / "video.mp4"
    video.write_bytes(b"placeholder")
    monkeypatch.setattr(module, "GOOGLE_GENAI_AVAILABLE", False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(
        module,
        "_run_codex_action_segmentation",
        lambda *_args, **_kwargs: ("00:00 - 00:01: visible", "saved.json"),
    )

    command = module.action_segmentation.func(
        {
            "analysis_data": {
                "video_path": str(video),
                "_settings": {"agent/runtime": CODEX_RUNTIME},
            }
        },
        "call-1",
        "When is the behavior visible?",
    )
    messages = command.update["messages"]
    assert "visible" in messages[0].content
    assert "google-generativeai" not in messages[0].content
