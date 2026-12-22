"""Shared catalog of optional user-toggleable agent tools."""

TOOL_CATALOG = [
    {
        "key": "focus_or_trim_video_segment",
        "tool_name": "focus_or_trim_video_segment",
        "label": "Video clip and crop",
        "description": "Lets the agent create shorter or cropped video clips for focused analysis.",
    },
    {
        "key": "tracking_and_pose_estimation",
        "tool_name": "tracking_and_pose_estimation",
        "label": "Tracking and pose estimation",
        "description": "Lets the agent train or reuse BA models to track objects and keypoints in videos.",
    },
    {
        "key": "NEUROSAM",
        "tool_name": "NEUROSAM",
        "label": "Video segmentation",
        "description": "Lets the agent segment objects across video frames with NeuroSAM.",
    },
    {
        "key": "pointing_tool",
        "tool_name": "pointing_tool",
        "label": "Pointing and image segmentation",
        "description": "Lets the agent locate points and segment regions in images or extracted video frames.",
    },
    {
        "key": "visual_inspect_tool",
        "tool_name": "visual_inspect_tool",
        "label": "Visual inspection",
        "description": "Lets the agent ask a vision model to inspect frames, plots, overlays, or generated artifacts.",
    },
    {
        "key": "paradigm_identification",
        "tool_name": "paradigm_identification",
        "label": "Paradigm identification",
        "description": "Lets the agent identify the behavioral paradigm from sampled video frames.",
    },
    {
        "key": "action_segmentation",
        "tool_name": "action_segmentation",
        "label": "Action localization",
        "description": "Lets the agent localize behavior intervals in video; disable this if the required vision API is unavailable.",
    },
    {
        "key": "google_scholar_search",
        "tool_name": "google_scholar_search",
        "label": "Scholar search",
        "description": "Lets the agent search scientific literature through the configured Scholar search API.",
    },
]

TOOL_NAME_TO_SETTING_KEY = {item["tool_name"]: item["key"] for item in TOOL_CATALOG}


def iter_tool_setting_keys() -> list[str]:
    return [item["key"] for item in TOOL_CATALOG]
