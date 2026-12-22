"""List the features available in a tracking result."""

import os
from typing import Annotated, Dict

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_core.tools.base import InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from core.analysis_sdk import AnalysisSDK


@tool
def list_available_features(
    state: Annotated[Dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    coordinate_path: str = None,
) -> Command:
    """List the feature names (body parts) available in a tracking coordinate file.

    Use when you need to know which tracked features exist before writing analysis
    code. Returns the feature labels stored in the NPY coordinate file.

    Args:
        coordinate_path: Path to the NPY file. If omitted, uses the current dataset in state.
    """
    try:
        analysis_data = state.get("analysis_data", {})
        sdk = AnalysisSDK(analysis_data)
        dataset = None
        if not coordinate_path:
            dataset = sdk.load_tracking_dataset()
            coordinate_path = dataset.get("path")

        if not coordinate_path or not os.path.exists(coordinate_path):
            msg = f"NPY coordinate file not found: {coordinate_path}"
            return Command(update={"messages": [ToolMessage(content=msg, tool_call_id=tool_call_id)]})

        feature_labels = (
            dataset.get("labels", [])
            if dataset
            else sdk.load_tracking_dataset(coordinate_path).get("labels", [])
        )

        if feature_labels:
            msg = "Available features in coordinate file:\n\n" + "\n".join(
                f"- {label}" for label in feature_labels
            )
        else:
            msg = "No feature labels found in tracking results. The NPY file exists but feature labels are not available."

        return Command(update={"messages": [ToolMessage(content=msg, tool_call_id=tool_call_id)]})
    except Exception as e:
        return Command(update={"messages": [ToolMessage(content=f"Error: {e}", tool_call_id=tool_call_id)]})
