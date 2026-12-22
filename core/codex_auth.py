"""Shared Codex subscription account operations for CLI and GUI."""

from __future__ import annotations

from typing import Any, Callable, Mapping

from core.codex_app_server import (
    CodexAppServerClient,
    CodexAppServerError,
)


def _client(settings: Mapping[str, Any] | None = None) -> CodexAppServerClient:
    values = dict(settings or {})
    executable = str(values.get("codex/executable") or "").strip()
    return CodexAppServerClient(
        executable=executable or None,
        request_timeout_s=60,
    )


def _account_payload(result: Mapping[str, Any]) -> dict[str, Any]:
    account = result.get("account")
    if not isinstance(account, dict):
        return {
            "connected": False,
            "type": "",
            "plan": "",
            "email": "",
            "requires_openai_auth": bool(result.get("requiresOpenaiAuth")),
        }
    return {
        "connected": account.get("type") == "chatgpt",
        "type": str(account.get("type") or ""),
        "plan": str(account.get("planType") or ""),
        "email": str(account.get("email") or ""),
        "requires_openai_auth": bool(result.get("requiresOpenaiAuth")),
    }


def codex_account_status(
    settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    with _client(settings) as client:
        result = client.account()
    return _account_payload(result)


def codex_runtime_status(
    settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return account, resolved model, and protocol compatibility status."""
    values = dict(settings or {})
    with _client(values) as client:
        status = _account_payload(client.account())
        if not status["connected"]:
            return {
                **status,
                "compatible": False,
                "resolved_model": "",
                "cli_version": "",
                "user_agent": str(client.initialize_result.get("userAgent") or ""),
            }
        preflight = client.preflight_dynamic_tools(
            model=str(values.get("codex/model") or "").strip() or None,
        )
    return {
        **status,
        "compatible": True,
        "resolved_model": preflight["model"],
        "cli_version": preflight["cli_version"],
        "user_agent": preflight["user_agent"],
    }


def login_chatgpt(
    settings: Mapping[str, Any] | None = None,
    *,
    on_auth_url: Callable[[str], None] | None = None,
    timeout_s: float = 300,
) -> dict[str, Any]:
    """Run Codex-managed ChatGPT OAuth and keep app-server alive for callback."""
    with _client(settings) as client:
        result = client.request(
            "account/login/start",
            {
                "type": "chatgpt",
                "appBrand": "chatgpt",
                "useHostedLoginSuccessPage": True,
            },
        )
        if not isinstance(result, dict):
            raise CodexAppServerError("Codex did not return a ChatGPT sign-in URL.")
        auth_url = str(result.get("authUrl") or "")
        login_id = str(result.get("loginId") or "")
        if not auth_url or not login_id:
            raise CodexAppServerError("Codex did not return a complete ChatGPT sign-in request.")
        if on_auth_url is not None:
            on_auth_url(auth_url)
        completed = client.wait_for_notification(
            "account/login/completed",
            timeout_s=timeout_s,
            predicate=lambda params: not params.get("loginId") or str(params.get("loginId")) == login_id,
        )
        if not bool(completed.params.get("success")):
            raise CodexAppServerError(str(completed.params.get("error") or "ChatGPT sign-in failed."))
        account = client.require_chatgpt_account()
    return {
        "connected": True,
        "type": "chatgpt",
        "plan": str(account.get("planType") or ""),
        "email": str(account.get("email") or ""),
    }


def logout_codex(
    settings: Mapping[str, Any] | None = None,
) -> None:
    with _client(settings) as client:
        client.request("account/logout", {})


def list_codex_models(
    settings: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    with _client(settings) as client:
        client.require_chatgpt_account()
        result = client.request("model/list", {"limit": 100})
    models = result.get("data") if isinstance(result, dict) else []
    output: list[dict[str, Any]] = []
    for model in models if isinstance(models, list) else []:
        if not isinstance(model, dict):
            continue
        output.append(
            {
                "id": str(model.get("id") or model.get("model") or ""),
                "name": str(model.get("displayName") or model.get("model") or model.get("id") or ""),
                "default_reasoning": str(model.get("defaultReasoningEffort") or ""),
                "reasoning": list(model.get("supportedReasoningEfforts") or []),
                "input_modalities": list(model.get("inputModalities") or []),
            }
        )
    return [item for item in output if item["id"]]
