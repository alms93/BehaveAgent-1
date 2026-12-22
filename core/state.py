"""
BehaveState definition and state helper utilities.
"""

from typing import Annotated, Any, Dict

from langgraph.graph.message import AnyMessage, add_messages
from langgraph.prebuilt.chat_agent_executor import AgentState

from core.state_utils import deep_merge_dicts


class BehaveState(AgentState):
    messages: Annotated[list[AnyMessage], add_messages]
    input_messages_len: list[int]
    analysis_data: Annotated[Dict[str, Any], deep_merge_dicts]
