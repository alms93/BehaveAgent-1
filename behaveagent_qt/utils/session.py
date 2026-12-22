"""Compatibility imports for the UI-neutral conversation/session backend.

New code should import these helpers from :mod:`core.session_runtime`.
"""

from core.session_runtime import (
    TRANSIENT_ANALYSIS_DATA_KEYS,
    ConversationTurn,
    SessionRuntime,
    dicts_to_messages,
    load_session,
    messages_to_dicts,
    save_session,
)

__all__ = [
    "ConversationTurn",
    "SessionRuntime",
    "TRANSIENT_ANALYSIS_DATA_KEYS",
    "dicts_to_messages",
    "load_session",
    "messages_to_dicts",
    "save_session",
]
