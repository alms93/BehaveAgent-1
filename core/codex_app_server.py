"""Small synchronous client for the Codex app-server JSON-RPC protocol.

BehaveAgent owns conversation state and tool execution.  The app server is used
only as an authenticated ChatGPT-subscription inference transport.
"""

from __future__ import annotations

import json
import logging
import queue
import shutil
import subprocess
import threading
import time
from collections import deque
from contextvars import copy_context
from dataclasses import dataclass
from typing import Any, Callable, Mapping

logger = logging.getLogger(__name__)


class CodexAppServerError(RuntimeError):
    """Base error raised by the Codex subscription transport."""


class CodexExecutableNotFound(CodexAppServerError):
    """Raised when the Codex CLI is unavailable."""


class CodexProtocolError(CodexAppServerError):
    """A JSON-RPC error returned by app-server."""

    def __init__(self, message: str, *, code: int | None = None, data: Any = None):
        super().__init__(message)
        self.code = code
        self.data = data


class CodexAuthenticationError(CodexAppServerError):
    """Raised when subscription mode is not signed into a ChatGPT account."""


class CodexCompatibilityError(CodexAppServerError):
    """Raised when the installed Codex CLI lacks required app-server support."""


@dataclass(frozen=True)
class CodexNotification:
    method: str
    params: dict[str, Any]


@dataclass
class _PendingResponse:
    event: threading.Event
    result: Any = None
    error: BaseException | None = None


ServerRequestHandler = Callable[[str, dict[str, Any]], Mapping[str, Any]]


def resolve_codex_executable(configured: str | None = None) -> str:
    candidate = str(configured or "").strip()
    if candidate:
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
        raise CodexExecutableNotFound(f"Codex CLI executable was not found: {candidate}")
    resolved = shutil.which("codex")
    if not resolved:
        raise CodexExecutableNotFound("Codex CLI is not installed or is not available on PATH.")
    return resolved


_STDIO_FLAG_SUPPORT: dict[str, bool] = {}


def app_server_command(executable: str) -> list[str]:
    """Return the app-server launch command for the installed Codex CLI.

    Codex CLIs up to mid-2026 required ``--stdio``; newer releases serve stdio by
    default and reject the flag. The answer is cached per executable.
    """
    supported = _STDIO_FLAG_SUPPORT.get(executable)
    if supported is None:
        try:
            help_text = (
                subprocess.run(
                    [executable, "app-server", "--help"],
                    capture_output=True,
                    text=True,
                    timeout=20,
                ).stdout
                or ""
            )
        except (OSError, subprocess.SubprocessError):
            help_text = ""
        supported = "--stdio" in help_text
        _STDIO_FLAG_SUPPORT[executable] = supported
    return [executable, "app-server", *(["--stdio"] if supported else [])]


class CodexAppServerClient:
    """Thread-safe request/notification client over app-server stdio."""

    def __init__(
        self,
        *,
        executable: str | None = None,
        request_timeout_s: float = 60.0,
        server_request_handler: ServerRequestHandler | None = None,
    ):
        self.executable = resolve_codex_executable(executable)
        self.request_timeout_s = max(1.0, float(request_timeout_s))
        self.server_request_handler = server_request_handler
        self._server_request_context = copy_context()
        self.notifications: queue.Queue[CodexNotification] = queue.Queue()
        self._process: subprocess.Popen[str] | None = None
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int | str, _PendingResponse] = {}
        self._next_id = 1
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._server_request_condition = threading.Condition()
        self._server_request_threads: set[threading.Thread] = set()
        self._closed = threading.Event()
        self._fatal_error: BaseException | None = None
        self._stderr_tail: deque[str] = deque(maxlen=50)
        self.initialize_result: dict[str, Any] = {}

    @property
    def process(self) -> subprocess.Popen[str] | None:
        return self._process

    def __enter__(self) -> "CodexAppServerClient":
        return self.start()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def start(self) -> "CodexAppServerClient":
        if self._process is not None:
            return self
        try:
            self._process = subprocess.Popen(
                app_server_command(self.executable),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            raise CodexAppServerError(f"Could not start Codex app-server: {exc}") from exc
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name="behaveagent-codex-reader",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._stderr_loop,
            name="behaveagent-codex-stderr",
            daemon=True,
        )
        self._reader_thread.start()
        self._stderr_thread.start()
        initialized = self.request(
            "initialize",
            {
                "clientInfo": {
                    "name": "behaveagent",
                    "title": "BehaveAgent",
                    "version": "1",
                },
                "capabilities": {"experimentalApi": True},
            },
        )
        if not isinstance(initialized, dict):
            raise CodexCompatibilityError(
                "The installed Codex CLI returned an invalid App Server "
                "initialization response. Update the Codex CLI and try again."
            )
        self.initialize_result = dict(initialized)
        self.notify("initialized", {})
        return self

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        process = self._process
        self._process = None
        if process is not None:
            try:
                if process.stdin:
                    process.stdin.close()
            except Exception:
                pass
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
        self._fail_pending(CodexAppServerError("Codex app-server connection closed."))

    def request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        process = self._process
        if process is None:
            raise CodexAppServerError("Codex app-server is not running.")
        with self._pending_lock:
            request_id = self._next_id
            self._next_id += 1
            pending = _PendingResponse(event=threading.Event())
            self._pending[request_id] = pending
        try:
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": str(method),
                    "params": dict(params or {}),
                }
            )
            timeout = self.request_timeout_s if timeout_s is None else float(timeout_s)
            if not pending.event.wait(max(0.1, timeout)):
                raise CodexAppServerError(f"Codex app-server timed out during {method}.")
            if pending.error is not None:
                raise pending.error
            return pending.result
        finally:
            with self._pending_lock:
                self._pending.pop(request_id, None)

    def notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        self._send(
            {
                "jsonrpc": "2.0",
                "method": str(method),
                "params": dict(params or {}),
            }
        )

    def wait_for_notification(
        self,
        method: str | None = None,
        *,
        timeout_s: float = 30.0,
        predicate: Callable[[dict[str, Any]], bool] | None = None,
    ) -> CodexNotification:
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        deferred: list[CodexNotification] = []
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise CodexAppServerError(
                        f"Timed out waiting for Codex notification {method or '(any)'}."
                    )
                try:
                    item = self.notifications.get(timeout=min(0.25, remaining))
                except queue.Empty:
                    self.raise_if_stopped()
                    continue
                if (method is None or item.method == method) and (
                    predicate is None or predicate(item.params)
                ):
                    return item
                deferred.append(item)
        finally:
            for item in deferred:
                self.notifications.put(item)

    def raise_if_stopped(self) -> None:
        if self._fatal_error is not None:
            raise CodexAppServerError(str(self._fatal_error)) from self._fatal_error
        process = self._process
        if process is not None and process.poll() is not None:
            raise self._stopped_error(f"Codex app-server exited unexpectedly (code {process.returncode}).")

    def _stopped_error(self, message: str) -> CodexAppServerError:
        stderr = "\n".join(self._stderr_tail).strip()
        if stderr:
            stderr = stderr[-4000:]
            message = f"{message}\nCodex app-server stderr (tail):\n{stderr}"
        return CodexAppServerError(message)

    def account(self, *, refresh_token: bool = False) -> dict[str, Any]:
        result = self.request(
            "account/read",
            {"refreshToken": bool(refresh_token)},
        )
        return dict(result or {})

    def require_chatgpt_account(self) -> dict[str, Any]:
        result = self.account()
        account = result.get("account")
        if not isinstance(account, dict) or account.get("type") != "chatgpt":
            raise CodexAuthenticationError(
                "Codex Subscription is not connected to a ChatGPT account. "
                "Sign in with ChatGPT, then try again."
            )
        return account

    def preflight_dynamic_tools(
        self,
        *,
        model: str | None = None,
    ) -> dict[str, str]:
        """Validate BehaveAgent's required protocol and resolve the actual model.

        Starting an ephemeral thread validates ``dynamicTools`` but does not
        start a model turn, execute the probe tool, or persist conversation
        history.
        """
        params: dict[str, Any] = {
            "dynamicTools": [
                {
                    "type": "function",
                    "name": "behaveagent_compatibility_probe",
                    "description": (
                        "BehaveAgent App Server compatibility probe. This tool is declared but never called."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                }
            ],
            "sandbox": "read-only",
            "approvalPolicy": "never",
            "ephemeral": True,
            "environments": [],
        }
        selected = str(model or "").strip()
        if selected:
            params["model"] = selected
        try:
            result = self.request("thread/start", params)
        except CodexProtocolError as exc:
            fingerprint = str(exc).lower()
            if "model" in fingerprint:
                raise
            raise CodexCompatibilityError(
                "The installed Codex CLI does not support the App Server "
                "dynamic-tool protocol required by BehaveAgent. Update the "
                "Codex CLI and try again."
            ) from exc
        if not isinstance(result, dict):
            raise CodexCompatibilityError(
                "The installed Codex CLI returned an invalid dynamic-tool "
                "preflight response. Update the Codex CLI and try again."
            )
        thread = result.get("thread")
        thread_id = str(thread.get("id") or "") if isinstance(thread, dict) else ""
        resolved_model = str(result.get("model") or selected or "").strip()
        if not thread_id or not resolved_model:
            raise CodexCompatibilityError(
                "The installed Codex CLI did not complete BehaveAgent's "
                "dynamic-tool preflight. Update the Codex CLI and try again."
            )
        user_agent = str(self.initialize_result.get("userAgent") or "")
        cli_version = str(thread.get("cliVersion") or "") if isinstance(thread, dict) else ""
        return {
            "model": resolved_model,
            "cli_version": cli_version,
            "user_agent": user_agent,
        }

    def _send(self, payload: Mapping[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise CodexAppServerError("Codex app-server is not running.")
        line = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        try:
            with self._write_lock:
                process.stdin.write(line + "\n")
                process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise CodexAppServerError("Codex app-server connection was lost.") from exc

    def _reader_loop(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return
        try:
            for line in process.stdout:
                text = line.strip()
                if not text:
                    continue
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    logger.debug("Ignoring non-JSON Codex stdout: %s", text)
                    continue
                if not isinstance(payload, dict):
                    continue
                if "id" in payload and "method" in payload:
                    self._start_server_request(payload)
                elif "id" in payload:
                    self._handle_response(payload)
                elif "method" in payload:
                    params = payload.get("params")
                    self.notifications.put(
                        CodexNotification(
                            method=str(payload.get("method") or ""),
                            params=dict(params) if isinstance(params, dict) else {},
                        )
                    )
        except BaseException as exc:
            self._fatal_error = self._stopped_error(
                f"Codex app-server stopped producing output after a reader failure: {exc}"
            )
        finally:
            if not self._closed.is_set():
                error = self._fatal_error or self._stopped_error("Codex app-server stopped producing output.")
                self._fail_pending(error)

    def _start_server_request(
        self,
        payload: dict[str, Any],
    ) -> threading.Thread:
        """Run a Codex host request with the frontend's captured context."""
        request_context = self._server_request_context.copy()

        def run_request() -> None:
            try:
                request_context.run(self._handle_server_request, payload)
            finally:
                current = threading.current_thread()
                with self._server_request_condition:
                    self._server_request_threads.discard(current)
                    self._server_request_condition.notify_all()

        thread = threading.Thread(
            target=run_request,
            name="behaveagent-codex-request",
            daemon=True,
        )
        with self._server_request_condition:
            self._server_request_threads.add(thread)
        thread.start()
        return thread

    @property
    def active_server_request_count(self) -> int:
        """Return the number of host requests still executing tools."""
        with self._server_request_condition:
            return len(self._server_request_threads)

    def wait_for_server_requests(self, timeout_s: float | None = None) -> bool:
        """Wait for all in-flight host requests without closing their transport."""
        deadline = None if timeout_s is None else time.monotonic() + max(0.0, float(timeout_s))
        with self._server_request_condition:
            while self._server_request_threads:
                if deadline is None:
                    self._server_request_condition.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._server_request_condition.wait(remaining)
            return True

    def _stderr_loop(self) -> None:
        process = self._process
        if process is None or process.stderr is None:
            return
        for line in process.stderr:
            text = line.rstrip()
            if text:
                self._stderr_tail.append(text)
                logger.debug("Codex app-server: %s", text)

    def _handle_response(self, payload: dict[str, Any]) -> None:
        response_id = payload.get("id")
        with self._pending_lock:
            pending = self._pending.get(response_id)
        if pending is None:
            return
        error = payload.get("error")
        if isinstance(error, dict):
            pending.error = CodexProtocolError(
                str(error.get("message") or "Codex app-server request failed."),
                code=error.get("code"),
                data=error.get("data"),
            )
        else:
            pending.result = payload.get("result")
        pending.event.set()

    def _handle_server_request(self, payload: dict[str, Any]) -> None:
        request_id = payload.get("id")
        method = str(payload.get("method") or "")
        params = payload.get("params")
        params_dict = dict(params) if isinstance(params, dict) else {}
        try:
            if method == "item/commandExecution/requestApproval":
                result: Mapping[str, Any] = {"decision": "decline"}
            elif method == "item/fileChange/requestApproval":
                result = {"decision": "decline"}
            elif method == "item/permissions/requestApproval":
                raise CodexProtocolError(
                    "BehaveAgent does not grant Codex permission escalations.",
                    code=-32001,
                )
            elif self.server_request_handler is not None:
                result = self.server_request_handler(method, params_dict)
            else:
                raise CodexProtocolError(
                    f"Unsupported Codex server request: {method}",
                    code=-32601,
                )
            self._send({"jsonrpc": "2.0", "id": request_id, "result": dict(result)})
        except CodexProtocolError as exc:
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {
                        "code": exc.code if exc.code is not None else -32000,
                        "message": str(exc),
                        "data": exc.data,
                    },
                }
            )
        except BaseException as exc:
            logger.warning("Codex server request failed: %s", method, exc_info=True)
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {
                        "code": -32000,
                        "message": str(exc) or "BehaveAgent tool call failed.",
                    },
                }
            )

    def _fail_pending(self, error: BaseException) -> None:
        with self._pending_lock:
            pending = list(self._pending.values())
        for item in pending:
            if item.error is None:
                item.error = error
            item.event.set()
