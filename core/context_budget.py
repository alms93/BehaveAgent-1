"""Limits for retained records, verbatim tool output and rendered context.

Conversation prose follows the whole-turn window in core.conversation_memory.
"""

from __future__ import annotations

# Logs, result records and their in-memory views share one retention limit.
MAX_REPL_RECORDS = 50

# Preserve short tables and code listings for direct reuse in the next turn.
SMALL_STDOUT_VERBATIM_LIMIT = 2000
VERBATIM_CODE_STDOUT_LIMIT = 24000
MAX_REPL_STDOUT_FACTS = 24
MAX_REPL_JSON_BLOCKS = 6

# Tool-message context budgets
# Keep full detail only for the most recent few python_repl tool messages.
CURRENT_REPL_CONTEXT_KEEP_LAST = 3
# Combined source budget for the recent calls, independent of result budgets.
CURRENT_REPL_CODE_CHARS = 24000
# Pointing tool messages keep their per-frame coordinate table up to this size.
POINTING_CONTEXT_MAX_CHARS = 2600
# Descriptive visual inspections are already VLM-produced summaries; keep enough
# semantic detail for the next planning step without replaying full frame-by-frame reports.
VISUAL_INSPECT_DESCRIPTIVE_CONTEXT_CHARS = 1800
# Active generic tool-output budget in prepare_messages_for_context.
TOOL_CONTEXT_CHARS = 1800

# Fold whole steps in fixed batches outside the most recent messages.
MIDTURN_FOLD_MIN_MESSAGES = 40
MIDTURN_FOLD_KEEP_RECENT = 16
MIDTURN_FOLD_BATCH = 12
MIDTURN_FOLD_DIGEST_CHARS = 4000

# Agent-context block budget
# Total chars for the rendered "Published REPL Results" durable-memory block.
AGENT_CONTEXT_CHAR_BUDGET = 14000

MAX_RUN_SUMMARY_CHARS = 400
