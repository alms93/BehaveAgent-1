"""Thread-safe terminal rendering with a dependency-light plain fallback."""

from __future__ import annotations

import math
import re
import threading
import time
from typing import Any
from urllib.parse import unquote

from langchain_core.messages import AIMessage

from core.agent_runtime import RuntimeEvent
from core.message_utils import message_text

CLI_PROMPT_TEXT = "behaveagent> "
CLI_PROMPT_FRAGMENTS = (
    ("fg:#3b82f6 bold", "behave"),
    ("fg:#ef4444 bold", "agent"),
    ("", "> "),
)
WORKING_TEXT = "Working..."

TOOL_LABELS = {
    "python_repl_tool": "Python",
    "tracking_and_pose_estimation": "Tracking and pose estimation",
    "NEUROSAM": "Segmentation",
    "visual_inspect_tool": "Visual inspection",
    "operational_definition_library": "Definition library",
    "load_agent_skill": "Skill",
}


_IMAGE_LINK = re.compile(r"!\[([^\]]*)\]\((?:sandbox:|file://)?([^)\s]+)\)")


def images_as_paths(text: str) -> str:
    """Name the file of a linked plot; a terminal cannot show it and would drop the path."""
    return _IMAGE_LINK.sub(lambda match: f"Plot: {match.group(1)} `{unquote(match.group(2))}`", text)


def tool_error_line(details: str) -> str:
    """The sentence of a tool failure that a reader needs, without the machine-readable receipt."""
    lines = [line.strip() for line in details.splitlines() if line.strip()]
    named = [line[len("Error:") :].strip() for line in lines if line.startswith("Error:")]
    text = (named or lines or [""])[0]
    return text if len(text) <= 300 else text[:299].rstrip() + "…"


class TerminalRenderer:
    def __init__(
        self,
        *,
        no_color: bool = False,
        show_tool_details: bool = False,
        render_markdown: bool = True,
    ):
        self.no_color = bool(no_color)
        self.show_tool_details = bool(show_tool_details)
        self.render_markdown = bool(render_markdown)
        self._lock = threading.RLock()
        self._streaming = False
        self._stream_buffer = ""
        self._plain_stream_label_printed = False
        self._last_artifacts: list[dict[str, Any]] = []
        self._tracking_progress: dict[str, Any] = {}
        self._last_tracking_completion = ""
        self._working = False
        self._working_phase = 0
        self._working_stop: threading.Event | None = None
        self._working_static_printed = False
        self._inline_live: Any = None
        self._inline_live_mode: str | None = None
        self._inline_fallback_key: tuple[Any, ...] | None = None
        self._last_live_refresh = 0.0
        self._live_refresh_interval = 0.10
        try:
            from rich.console import Console

            self.console = Console(
                no_color=self.no_color,
                highlight=False,
                soft_wrap=False,
            )
        except Exception:
            self.console = None

    def print(self, text: str = "", *, style: str | None = None, end: str = "\n") -> None:
        with self._lock:
            if self.console is not None:
                self.console.print(text, style=style, end=end, markup=False)
            else:
                print(text, end=end, flush=True)

    def heading(self, text: str) -> None:
        self.print(text, style="bold cyan")

    def error(self, text: str) -> None:
        self.print(f"Error: {text}", style="bold red")

    def warning(self, text: str) -> None:
        self.print(text, style="yellow")

    def success(self, text: str) -> None:
        self.print(text, style="green")

    def markdown(self, text: str) -> None:
        with self._lock:
            if self.console is not None and self.render_markdown:
                from rich.markdown import Markdown

                self.console.print(Markdown(images_as_paths(str(text))))
                return
            self.print(str(text))

    def table(self, headers: list[str], rows: list[list[Any]]) -> None:
        with self._lock:
            if self.console is not None:
                from rich.table import Table
                from rich.text import Text

                # Text keeps square brackets in file names and help literal.
                table = Table(show_header=True, header_style="bold")
                for header in headers:
                    table.add_column(Text(str(header)))
                for row in rows:
                    table.add_row(*(Text(str(value)) for value in row))
                self.console.print(table)
                return
            widths = []
            for index, header in enumerate(headers):
                candidates = [len(str(header))]
                candidates.extend(len(str(row[index])) for row in rows if index < len(row))
                widths.append(max(candidates))
            self.print("  ".join(str(value).ljust(widths[i]) for i, value in enumerate(headers)))
            for row in rows:
                self.print("  ".join(str(value).ljust(widths[i]) for i, value in enumerate(row)))

    @staticmethod
    def message_text(message: Any) -> str:
        return message_text(message)

    def runtime_event(self, event: RuntimeEvent) -> None:
        with self._lock:
            self._runtime_event_locked(event)

    def start_working(self) -> None:
        """Start a slow inline fade while an agent turn is active."""
        with self._lock:
            if self._working:
                return
            self._working = True
            self._working_phase = 0
            self._working_static_printed = False
            if self.no_color or not self._can_live_locked():
                self.print(WORKING_TEXT, style="bold cyan")
                self._working_static_printed = True
                return
            if not self._update_inline_live_locked(
                self._working_renderable_locked(),
                mode="working",
                force=True,
            ):
                self.print(WORKING_TEXT, style="bold cyan")
                self._working_static_printed = True
                return
            stop_event = threading.Event()
            self._working_stop = stop_event
            worker = threading.Thread(
                target=self._animate_working,
                args=(stop_event,),
                name="behaveagent-cli-working",
                daemon=True,
            )
        worker.start()

    def stop_working(self) -> None:
        """Stop the Working state and clear it if it is still live."""
        with self._lock:
            self._stop_working_locked(clear_live=True)

    @staticmethod
    def _working_colors() -> tuple[str, ...]:
        return (
            "#67e8f9",
            "#22d3ee",
            "#06b6d4",
            "#0891b2",
            "#0e7490",
            "#155e75",
            "#0e7490",
            "#0891b2",
            "#06b6d4",
            "#22d3ee",
        )

    def _working_renderable_locked(self):
        from rich.text import Text

        colors = self._working_colors()
        color = colors[self._working_phase % len(colors)]
        return Text(WORKING_TEXT, style=f"bold {color}")

    def _animate_working(self, stop_event: threading.Event) -> None:
        while not stop_event.wait(0.30):
            with self._lock:
                if (
                    not self._working
                    or self._working_stop is not stop_event
                    or self._inline_live_mode != "working"
                ):
                    return
                self._working_phase = (self._working_phase + 1) % len(self._working_colors())
                self._update_inline_live_locked(
                    self._working_renderable_locked(),
                    mode="working",
                    force=True,
                )

    def _stop_working_locked(self, *, clear_live: bool) -> None:
        if not self._working and self._inline_live_mode != "working":
            return
        self._working = False
        stop_event = self._working_stop
        self._working_stop = None
        if stop_event is not None:
            stop_event.set()
        if clear_live and self._inline_live_mode == "working":
            self._stop_inline_live_locked(clear=True)

    def _commit_working_locked(self) -> None:
        """Freeze Working in scrollback before tool/progress output."""
        if not self._working:
            return
        was_live = self._inline_live_mode == "working"
        self._stop_working_locked(clear_live=was_live)
        if was_live and not self._working_static_printed:
            self.print(WORKING_TEXT, style="bold cyan")
            self._working_static_printed = True

    def _can_live_locked(self) -> bool:
        return bool(self.console is not None and getattr(self.console, "is_terminal", False))

    def _stop_inline_live_locked(self, *, clear: bool) -> None:
        live = self._inline_live
        self._inline_live = None
        self._inline_live_mode = None
        self._last_live_refresh = 0.0
        if live is None:
            return
        try:
            live.transient = bool(clear)
            live.stop()
        except Exception:
            # Presentation cleanup must never interrupt an agent run.
            pass

    def _update_inline_live_locked(
        self,
        renderable: Any,
        *,
        mode: str,
        force: bool,
    ) -> bool:
        if not self._can_live_locked():
            return False
        now = time.monotonic()
        mode_changed = self._inline_live_mode != mode
        if (
            self._inline_live is not None
            and not force
            and not mode_changed
            and now - self._last_live_refresh < self._live_refresh_interval
        ):
            return True
        try:
            from rich.live import Live

            if self._inline_live is None:
                self._inline_live = Live(
                    renderable,
                    console=self.console,
                    auto_refresh=False,
                    transient=False,
                    vertical_overflow="ellipsis",
                )
                self._inline_live.start(refresh=True)
            else:
                self._inline_live.update(
                    renderable,
                    refresh=True,
                )
            self._inline_live_mode = mode
            self._last_live_refresh = now
            return True
        except Exception:
            self._stop_inline_live_locked(clear=True)
            return False

    @staticmethod
    def _brand_label_renderable():
        from rich.text import Text

        label = Text()
        label.append("behave", style="bold #3b82f6")
        label.append("agent", style="bold #ef4444")
        label.append(">")
        return label

    def _print_assistant_label(self) -> None:
        if self.console is not None and not self.no_color:
            self.console.print(self._brand_label_renderable())
            return
        self.print(CLI_PROMPT_TEXT.rstrip())

    @staticmethod
    def _assistant_renderable(text: str):
        from rich.console import Group
        from rich.markdown import Markdown

        return Group(
            TerminalRenderer._brand_label_renderable(),
            Markdown(images_as_paths(str(text))),
        )

    @classmethod
    def _fallback_progress_key(
        cls,
        progress: dict[str, Any],
    ) -> tuple[Any, ...]:
        current = cls._finite_number(progress.get("current"))
        total = cls._finite_number(progress.get("total"))
        bucket = None
        if current is not None and total is not None and total > 0:
            bucket = min(10, int(max(0.0, current / total) * 10))
        return (
            str(progress.get("stage") or ""),
            str(progress.get("training_phase") or ""),
            str(progress.get("grounding_stage") or ""),
            progress.get("round"),
            bucket,
        )

    def _refresh_inline_status(self) -> None:
        """Refresh tracking progress in the shared inline live region."""
        with self._lock:
            progress_text = self._format_tracking_progress(self._tracking_progress)
            if progress_text:
                self._commit_working_locked()
                text = progress_text
                style = "bold cyan"
                fallback_key = (
                    "progress",
                    *self._fallback_progress_key(self._tracking_progress),
                )
            else:
                if self._inline_live_mode == "progress":
                    self._stop_inline_live_locked(clear=True)
                self._inline_fallback_key = None
                return

            if self._can_live_locked():
                try:
                    from rich.text import Text

                    renderable = Text(text, style=style)
                    if self._update_inline_live_locked(
                        renderable,
                        mode="progress",
                        force=(
                            self._inline_live_mode != "progress" or fallback_key != self._inline_fallback_key
                        ),
                    ):
                        self._inline_fallback_key = fallback_key
                        return
                except Exception:
                    if self._inline_live_mode == "progress":
                        self._stop_inline_live_locked(clear=True)

            # Pipes and plain terminals cannot safely redraw a prior line.
            # Emit only state changes and 10% progress milestones.
            if fallback_key != self._inline_fallback_key:
                self._inline_fallback_key = fallback_key
                self.print(text, style=style)

    @staticmethod
    def _finite_number(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    @staticmethod
    def _short_name(value: Any, *, limit: int = 28) -> str:
        name = str(value or "").strip()
        if len(name) <= limit:
            return name
        return f"…{name[-(limit - 1) :]}"

    @classmethod
    def _format_tracking_progress(cls, progress: dict[str, Any]) -> str:
        if not progress:
            return ""
        stage = str(progress.get("stage") or "").strip().lower()
        video = cls._short_name(progress.get("current_video") or progress.get("video"))
        phase = str(progress.get("training_phase") or "model").replace("_", " ")

        if stage == "training":
            label = "Loading saved model" if progress.get("reuse_model") else f"Training {phase}"
        elif stage == "inference":
            label = "Tracking"
        elif stage == "linking":
            label = "Linking tracks"
        elif stage == "initial_grounding":
            grounding_stage = str(progress.get("grounding_stage") or "").strip().lower()
            label = {
                "locating_targets": "Locating targets",
                "segmenting_anchors": "Segmenting anchors",
                "segmenting_video": "NeuroSAM segmentation",
                "linking_anchors": "Linking anchor identities",
                "grounding_keypoints": "Grounding keypoints",
            }.get(grounding_stage, "Preparing tracking")
        elif stage == "refinement":
            refinement_stage = str(progress.get("refinement_stage") or "").replace("_", " ")
            label = "Refining anchors"
            if refinement_stage:
                label += f" ({refinement_stage})"
        elif stage == "skip_requested":
            label = "Stopping current video"
        else:
            label = str(stage or "Tracking").replace("_", " ").title()

        if video:
            label += f" · {video}"

        current = cls._finite_number(progress.get("current"))
        total = cls._finite_number(progress.get("total"))
        details: list[str] = []
        if current is not None and total is not None and total > 0:
            ratio = max(0.0, min(1.0, current / total))
            width = 18
            filled = min(width, int(round(ratio * width)))
            bar = "█" * filled + "░" * (width - filled)
            details.extend(
                [
                    f"[{bar}]",
                    f"{ratio * 100:.0f}%",
                    f"{int(current)}/{int(total)}",
                ]
            )
        elif stage in {
            "training",
            "inference",
            "linking",
            "initial_grounding",
            "refinement",
        }:
            details.append("…")

        if stage == "training":
            epoch = cls._finite_number(progress.get("epoch"))
            epochs = cls._finite_number(progress.get("epochs"))
            if epoch is not None and epochs is not None and epochs > 0:
                details.append(f"epoch {int(epoch)}/{int(epochs)}")
            loss = cls._finite_number(progress.get("loss"))
            if loss is not None:
                details.append(f"loss {loss:.4g}")
            best_loss = cls._finite_number(progress.get("best_loss"))
            if best_loss is not None:
                details.append(f"best {best_loss:.4g}")

        round_index = cls._finite_number(progress.get("round"))
        rounds = cls._finite_number(progress.get("rounds"))
        if stage == "refinement" and round_index is not None and rounds is not None and rounds > 0:
            details.append(f"round {int(round_index)}/{int(rounds)}")
        return f"{label} {' · '.join(details)}".strip()

    @classmethod
    def _training_phase_summary(cls, progress: dict[str, Any]) -> str:
        phase = str(progress.get("training_phase") or "model").replace("_", " ")
        current = cls._finite_number(progress.get("current"))
        total = cls._finite_number(progress.get("total"))
        best_loss = cls._finite_number(progress.get("best_loss"))
        summary = f"✓ {phase.title()} training finished"
        if current is not None and total is not None and total > 0:
            summary += f" ({int(current)}/{int(total)} iterations)"
        if best_loss is not None:
            summary += f" · best loss {best_loss:.4g}"
        return summary

    def _clear_tracking_progress(self) -> None:
        if not self._tracking_progress:
            return
        self._tracking_progress = {}
        self._refresh_inline_status()

    def _update_tracking_progress(self, payload: dict[str, Any]) -> None:
        previous = self._tracking_progress
        previous_stage = str(previous.get("stage") or "")
        previous_phase = str(previous.get("training_phase") or "")
        stage = str(payload.get("stage") or "")
        phase = str(payload.get("training_phase") or "")

        if previous_stage == "training" and (
            stage != "training" or (previous_phase and phase and previous_phase != phase)
        ):
            self.success(self._training_phase_summary(previous))

        if stage == "completed_video":
            video = self._short_name(payload.get("current_video") or payload.get("video"))
            completion = f"✓ Tracking complete{f': {video}' if video else ''}"
            if completion != self._last_tracking_completion:
                self.success(completion)
                self._last_tracking_completion = completion
            self._clear_tracking_progress()
            return
        if stage == "skipped":
            video = self._short_name(payload.get("current_video") or payload.get("video"))
            self.warning(f"Tracking skipped{f': {video}' if video else ''}")
            self._clear_tracking_progress()
            return
        if stage == "done":
            self._clear_tracking_progress()
            return

        self._last_tracking_completion = ""
        self._tracking_progress = dict(payload)
        self._refresh_inline_status()

    def _append_stream_token(self, text: str) -> None:
        """Render Markdown live, or stream plain text by complete lines."""
        if not self._streaming:
            self._streaming = True
        normalized = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
        self._stream_buffer += normalized
        if self.render_markdown:
            if self._can_live_locked():
                self._stop_working_locked(clear_live=False)
                self._update_inline_live_locked(
                    self._assistant_renderable(self._stream_buffer),
                    mode="assistant",
                    force=False,
                )
            return
        if not getattr(self, "_plain_stream_label_printed", False):
            self._print_assistant_label()
            self._plain_stream_label_printed = True
        complete_lines = self._stream_buffer.split("\n")
        self._stream_buffer = complete_lines.pop()
        for line in complete_lines:
            self.print(line)

    def _finish_stream(self) -> None:
        """Flush the last partial line before another event is rendered."""
        if not self._streaming:
            return
        text = self._stream_buffer
        self._stream_buffer = ""
        self._streaming = False
        self._plain_stream_label_printed = False
        if not text:
            return
        self._stop_working_locked(clear_live=False)
        if self.render_markdown:
            if self._can_live_locked() and self._update_inline_live_locked(
                self._assistant_renderable(text),
                mode="assistant",
                force=True,
            ):
                self._stop_inline_live_locked(clear=False)
            else:
                self._print_assistant_label()
                self.markdown(text)
        else:
            self.print(text)

    def _render_assistant_message(self, message: AIMessage) -> None:
        text = self.message_text(message).strip()
        if not text:
            return
        self._stop_working_locked(clear_live=False)
        if self.render_markdown:
            if self._can_live_locked() and self._update_inline_live_locked(
                self._assistant_renderable(text),
                mode="assistant",
                force=True,
            ):
                self._stop_inline_live_locked(clear=False)
            else:
                if self._inline_live_mode == "working":
                    self._stop_inline_live_locked(clear=True)
                self._print_assistant_label()
                self.markdown(text)
        else:
            if self._inline_live_mode == "working":
                self._stop_inline_live_locked(clear=True)
            self._print_assistant_label()
            self.print(text)

    def _runtime_event_locked(self, event: RuntimeEvent) -> None:
        if event.kind == "token":
            if not self.render_markdown:
                self.stop_working()
            self._append_stream_token(event.text)
            return
        was_streaming = self._streaming
        message = event.data.get("message") if event.kind == "message" else None
        if (
            was_streaming
            and self.render_markdown
            and isinstance(message, AIMessage)
            and not getattr(message, "tool_calls", None)
        ):
            self._stream_buffer = ""
            self._streaming = False
            self._plain_stream_label_printed = False
            self._render_assistant_message(message)
            return
        if was_streaming:
            # Tool/progress/review events may arrive after a partial assistant
            # sentence and before the final message event.
            self._finish_stream()
        if event.kind == "message":
            if (
                not was_streaming
                and isinstance(message, AIMessage)
                and not getattr(message, "tool_calls", None)
            ):
                self._render_assistant_message(message)
            return
        if event.kind == "tool":
            self._commit_working_locked()
            status = event.data.get("status", "")
            tool = event.data.get("tool", "tool")
            if tool == "tracking_and_pose_estimation" and str(status) != "running":
                self._clear_tracking_progress()
            marker = {
                "running": "→",
                "completed": "✓",
                "error": "✗",
                "cancelled": "■",
            }.get(str(status), "·")
            details = str(event.data.get("details") or "")
            line = f"{marker} {TOOL_LABELS.get(tool, tool.replace('_', ' '))}"
            if status == "running" and details and details != "Preparing to execute...":
                line += f": {details}"
            elif status == "error":
                line += f" failed: {tool_error_line(details)}" if details else " failed"
            elif status == "cancelled":
                line += " stopped"
            self.print(line, style="red" if status == "error" else "cyan")
            if status == "error" and tool == "python_repl_tool":
                self.print("  BehaveAgent reads this error and can correct its code.")
            if details and self.show_tool_details:
                self.print(details)
            return
        if event.kind == "progress":
            self._commit_working_locked()
            if event.data.get("type") == "tracking_progress":
                self._update_tracking_progress(event.data)
                return
            current = event.data.get("current")
            total = event.data.get("total")
            suffix = f" ({current}/{total})" if current is not None and total else ""
            self.print(f"… {event.text}{suffix}", style="cyan")
            return
        if event.kind == "status":
            if event.text == "Working":
                self.start_working()
                return
            # The line of each tool already says that it runs.
            if not event.data.get("tools"):
                self.print(f"… {event.text}", style="cyan")
            return
        if event.kind == "review":
            self._commit_working_locked()
            self.warning(f"Review required: {event.data.get('action_type')}. Use /reviews.")
            return
        if event.kind == "error":
            self.stop_working()
            self._clear_tracking_progress()
            self.error(event.text)
            return
        if event.kind == "finished":
            self.stop_working()
            self._clear_tracking_progress()
