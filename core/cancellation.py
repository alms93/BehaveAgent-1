"""Signal cancellation of an entire run or skip a specific video in progress."""

import threading
from contextvars import ContextVar


class ExecutionCancelled(RuntimeError):
    """Raised when the user requests cancellation of the current run."""


class VideoInferenceSkipped(RuntimeError):
    """Raised when the user skips the currently running tracking video."""


class TargetedVideoSkipEvent(threading.Event):
    """A cooperative skip request optionally bound to one displayed video."""

    def __init__(self) -> None:
        super().__init__()
        self._target_lock = threading.Lock()
        self._target_video = ""

    def request(self, video_name: str | None = None) -> None:
        with self._target_lock:
            self._target_video = str(video_name or "").strip()
            super().set()

    def set(self) -> None:
        self.request()

    def clear(self) -> None:
        with self._target_lock:
            self._target_video = ""
            super().clear()

    def consume(self, current_video: str | None = None) -> bool:
        with self._target_lock:
            if not super().is_set():
                return False
            target = self._target_video
            current = str(current_video or "").strip()
            if target and target != current:
                # The UI only permits requesting the currently displayed
                # video. If inference has already advanced, retire the stale
                # request rather than allowing it to skip a later video.
                self._target_video = ""
                super().clear()
                return False
            self._target_video = ""
            super().clear()
            return True


_cancel_event: ContextVar[threading.Event | None] = ContextVar(
    "behaveagent_cancel_event",
    default=None,
)
_skip_video_event: ContextVar[threading.Event | None] = ContextVar(
    "behaveagent_skip_video_event",
    default=None,
)


def set_current_cancel_event(event: threading.Event | None) -> None:
    _cancel_event.set(event)


def clear_current_cancel_event() -> None:
    _cancel_event.set(None)


def set_current_skip_video_event(event: threading.Event | None) -> None:
    _skip_video_event.set(event)


def clear_current_skip_video_event() -> None:
    _skip_video_event.set(None)


def get_current_cancel_event() -> threading.Event | None:
    return _cancel_event.get()


def get_current_skip_video_event() -> threading.Event | None:
    return _skip_video_event.get()


def is_cancellation_requested() -> bool:
    event = get_current_cancel_event()
    return bool(event and event.is_set())


def is_video_skip_requested() -> bool:
    event = get_current_skip_video_event()
    return bool(event and event.is_set())


def raise_if_cancelled() -> None:
    if is_cancellation_requested():
        raise ExecutionCancelled("Execution cancelled by user.")


def raise_if_video_skip_requested(current_video: str | None = None) -> None:
    event = get_current_skip_video_event()
    if isinstance(event, TargetedVideoSkipEvent):
        requested = event.consume(current_video)
    else:
        requested = bool(event and event.is_set())
        if requested:
            event.clear()
    if requested:
        raise VideoInferenceSkipped("Current tracking video skipped by user.")


def raise_if_tracking_interrupted(current_video: str | None = None) -> None:
    """Stop tracking for either a whole-run cancellation or a per-video skip."""
    raise_if_cancelled()
    raise_if_video_skip_requested(current_video)
