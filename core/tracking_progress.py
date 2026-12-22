"""Shared tracking progress and diagnostic-output policy."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator, Mapping

logger = logging.getLogger(__name__)

TrackingProgressSink = Callable[[dict], None]
_sink: ContextVar[TrackingProgressSink | None] = ContextVar(
    "behaveagent_tracking_progress_sink",
    default=None,
)
_verbose_diagnostics: ContextVar[bool] = ContextVar(
    "behaveagent_tracking_verbose_diagnostics",
    default=False,
)


@contextmanager
def capture_tracking_progress(
    sink: TrackingProgressSink,
    *,
    verbose_diagnostics: bool | None = None,
) -> Iterator[None]:
    """Route progress and output policy across context-copying tool workers."""
    sink_token = _sink.set(sink)
    diagnostics_token = (
        _verbose_diagnostics.set(bool(verbose_diagnostics)) if verbose_diagnostics is not None else None
    )
    try:
        yield
    finally:
        if diagnostics_token is not None:
            _verbose_diagnostics.reset(diagnostics_token)
        _sink.reset(sink_token)


def tracking_diagnostics_enabled() -> bool:
    """Return whether raw tracking diagnostics were explicitly enabled."""
    return bool(_verbose_diagnostics.get())


def tracking_diagnostic(*values: Any, **kwargs: Any) -> None:
    """Print a legacy tracking diagnostic only in opt-in verbose mode."""
    if tracking_diagnostics_enabled():
        print(*values, **kwargs)


def emit_tracking_progress(
    stage: str,
    payload: Mapping | None = None,
    **fields,
) -> None:
    """Emit one structured progress update to the active frontend sink."""
    data = {
        "type": "tracking_progress",
        "stage": str(stage),
        **dict(payload or {}),
        **fields,
    }
    sink = _sink.get()
    if sink is not None:
        try:
            sink(dict(data))
        except Exception:
            logger.warning("Tracking progress sink failed.", exc_info=True)
        return
    logger.debug("Dropped tracking progress update because no sink is bound: %s", data)


__all__ = [
    "TrackingProgressSink",
    "capture_tracking_progress",
    "emit_tracking_progress",
    "tracking_diagnostic",
    "tracking_diagnostics_enabled",
]
