"""Maintain tracking queues and publish per-video status and summaries."""

import logging
import os
from pathlib import Path

from core import state_store
from core.state_utils import compact_tracking_result_for_state
from core.tracking_progress import emit_tracking_progress
from core.tracking_schema import (
    canonical_tracking_summary,
    preferred_coordinate_path,
    tracking_result_is_incomplete,
)
from core.tracking_schema import (
    sparse_tracking_group_layout as _sparse_tracking_group_layout,
)

logger = logging.getLogger(__name__)


def tracker_options(analysis_data: dict) -> dict:
    """Use the same detector and validation options when starting and resuming tracking."""
    return {
        "long_term_memory_dir": analysis_data.get("long_term_memory_dir"),
        "roi_pose_backbone": analysis_data.get("roi_pose_backbone"),
        "grounding_backend": analysis_data.get("grounding_backend"),
        "use_superresolution_for_grounding": analysis_data.get("use_superresolution_for_grounding", False),
        "grounding_superresolution_scale": analysis_data.get("grounding_superresolution_scale", 4),
        "paintpoint_use_direct_bbox_localization": analysis_data.get(
            "paintpoint_use_direct_bbox_localization", True
        ),
        "paintpoint_use_manual_examples": analysis_data.get("paintpoint_use_manual_examples", False),
        "paintpoint_manual_example_count": analysis_data.get("paintpoint_manual_example_count", 1),
        "paintpoint_manual_examples": analysis_data.get("paintpoint_manual_examples", []),
        "training_validation_enabled": analysis_data.get("training_validation_enabled", False),
        "training_validation_mode": analysis_data.get("training_validation_mode"),
        "training_validation_fraction": analysis_data.get("training_validation_fraction"),
        "training_validation_eval_every": analysis_data.get("training_validation_eval_every"),
        "training_validation_patience": analysis_data.get("training_validation_patience"),
        "training_validation_warmup_epochs": analysis_data.get("training_validation_warmup_epochs"),
        "training_validation_seed": analysis_data.get("training_validation_seed"),
        "training_validation_folds": analysis_data.get("training_validation_folds", 5),
    }


def _emit_tracking_ui_event(stage: str, **payload) -> None:
    emit_tracking_progress(stage, payload)


def _tracking_completed_video_payload(result: dict | None) -> dict:
    """Return a small per-video tracking result for immediate UI overlay refresh."""
    if not isinstance(result, dict):
        return {}
    compact = compact_tracking_result_for_state(result, max_metric_files=12)
    if not isinstance(compact, dict):
        return {}
    video_name = str(
        compact.get("video_name") or os.path.basename(str(compact.get("video_path") or "")) or ""
    ).strip()
    payload: dict[str, object] = {"tracking_result": compact}
    if video_name:
        payload["video"] = video_name
    return payload


def _tracking_result_status(result: dict | None) -> str:
    if not isinstance(result, dict):
        return "error"
    if result.get("skipped"):
        return "skipped"
    if result.get("error"):
        return "error"
    if tracking_result_is_incomplete(result):
        return "incomplete"
    return "completed"


def _tracking_completion_response_line(result: dict | None) -> str:
    if not tracking_result_is_incomplete(result):
        return ""
    if isinstance(result, dict):
        completion = result.get("group_completion")
        if isinstance(completion, dict):
            warning = str(completion.get("warning") or "").strip()
            if warning:
                return f"- **Completeness warning**: ⚠️ {warning}\n"
        by_video = result.get("results_by_video")
        if isinstance(by_video, dict):
            warnings = []
            for video_name, video_result in by_video.items():
                completion = video_result.get("group_completion") if isinstance(video_result, dict) else None
                warning = str(completion.get("warning") or "").strip() if isinstance(completion, dict) else ""
                if warning:
                    warnings.append(f"{video_name}: {warning}")
            if warnings:
                return "- **Completeness warning**: ⚠️ " + " ".join(warnings) + "\n"
    return (
        "- **Completeness warning**: ⚠️ Tracking finished, but one or more "
        "expected objects or keypoint groups are missing.\n"
    )


def _ensure_tracking_state(analysis_data: dict) -> dict:
    """Ensure tracking_state exists and return it."""
    if "tracking_state" not in analysis_data:
        analysis_data["tracking_state"] = {
            "processed_videos": [],
            "current_video": None,
            "next_video": None,
            "next_video_path": None,
            "tracking_status": {},
            "tracking_results": {},
        }
    return analysis_data["tracking_state"]


def _advance_video_queue(
    videos_map: dict, status_dict: dict, status_key: str
) -> tuple[str | None, str | None]:
    """Find the next unprocessed video by filename order. Returns (name, path) or (None, None)."""
    for vname in sorted(videos_map.keys()):
        if status_dict.get(vname) != "completed" and not videos_map[vname].get(status_key, False):
            return vname, videos_map[vname].get("path")
    return None, None


def _tracking_coordinate_file(result: dict | None) -> str | None:
    if not isinstance(result, dict):
        return None
    path = preferred_coordinate_path(result.get("coordinate_paths"))
    if path and os.path.exists(path):
        return path
    return None


def _accept_latest_tracking_result(analysis_data: dict, result: dict | None) -> None:
    if not isinstance(result, dict) or result.get("skipped") or result.get("error"):
        return
    coordinate_paths = result.get("coordinate_paths")
    if not isinstance(coordinate_paths, dict):
        return
    coordinate_key = "filtered" if coordinate_paths.get("filtered") else "raw"
    if not coordinate_paths.get(coordinate_key):
        return
    video_ref = result.get("video_name") or result.get("video_path")
    try:
        from core.analysis_sdk import AnalysisSDK

        AnalysisSDK(analysis_data).accept_tracking_dataset(
            video=str(video_ref or ""),
            coordinate_key=coordinate_key,
            notes="Auto-accepted latest tracking output.",
        )
    except Exception as exc:
        logger.debug("Could not auto-accept tracking dataset: %s", exc)


def _path_match_tokens(path: object) -> set[str]:
    if not isinstance(path, str) or not path:
        return set()
    try:
        p = Path(path).expanduser()
    except Exception:
        return set()
    tokens = {p.name.lower(), p.stem.lower()}
    try:
        tokens.add(str(p.resolve()).lower())
    except Exception:
        tokens.add(os.path.abspath(os.path.normpath(str(p))).lower())
    return {token for token in tokens if token}


def _tracking_result_matches_video(result: dict, video_path: str) -> bool:
    target_tokens = _path_match_tokens(video_path)
    if not target_tokens:
        return False
    candidate_tokens: set[str] = set()
    for key in (
        "video_path",
        "video_name",
        "raw_video_path",
        "source_video",
        "input_video",
        "output_video",
        "metadata_path",
    ):
        candidate_tokens.update(_path_match_tokens(result.get(key)))
    coordinate_paths = result.get("coordinate_paths") or {}
    if isinstance(coordinate_paths, dict):
        for path in coordinate_paths.values():
            candidate_tokens.update(_path_match_tokens(path))
            if isinstance(path, str) and path:
                try:
                    candidate_tokens.add(Path(path).expanduser().parent.name.lower())
                except Exception:
                    pass
    return bool(target_tokens & candidate_tokens)


def _tracking_result_for_video(analysis_data: dict, video_path: str | None) -> dict | None:
    if not isinstance(analysis_data, dict) or not video_path:
        return None
    video_name = os.path.basename(str(video_path))
    video_stem = os.path.splitext(video_name)[0]
    candidates: list[dict] = []

    tracking_state = analysis_data.get("tracking_state") or {}
    if isinstance(tracking_state, dict):
        state_results = tracking_state.get("tracking_results") or {}
        if isinstance(state_results, dict):
            for key in (video_name, video_stem):
                item = state_results.get(key)
                if isinstance(item, dict):
                    candidates.append(item)
            candidates.extend(item for item in state_results.values() if isinstance(item, dict))

    seen: set[int] = set()
    for result in candidates:
        result_id = id(result)
        if result_id in seen:
            continue
        seen.add(result_id)
        if _tracking_coordinate_file(result) and _tracking_result_matches_video(result, str(video_path)):
            return result
    return None


def _tracking_result_model_id(result: dict | None) -> str | None:
    if not isinstance(result, dict):
        return None
    card = result.get("model_library_card")
    if isinstance(card, dict) and card.get("id"):
        return str(card["id"])
    dense = result.get("dense_tracking")
    if isinstance(dense, dict):
        for key in ("model_id", "model_library_id"):
            if dense.get(key):
                return str(dense[key])
    return None


def _completed_tracking_result_for_request(
    analysis_data: dict,
    *,
    video_path: str,
    tracking_objects: list[dict],
    model_id: str | None = None,
) -> dict | None:
    """Return a reusable completed result only when its request identity matches."""
    result = _tracking_result_for_video(analysis_data, video_path)
    if not isinstance(result, dict):
        return None
    if result.get("error") or result.get("skipped") or tracking_result_is_incomplete(result):
        return None
    try:
        expected_labels, _per_object_ranges, _group_ranges, _ = _sparse_tracking_group_layout(
            tracking_objects
        )
    except Exception:
        return None
    if [str(value) for value in (result.get("labels") or [])] != [str(value) for value in expected_labels]:
        return None
    if model_id and _tracking_result_model_id(result) != str(model_id):
        return None
    return result


def _remember_tracking_result(
    *,
    analysis_data: dict,
    videos_map: dict,
    tracking_state: dict,
    video_name: str,
    result: dict,
) -> None:
    status = _tracking_result_status(result)
    processed = status in {"completed", "incomplete"}
    if processed and video_name not in tracking_state["processed_videos"]:
        tracking_state["processed_videos"].append(video_name)
    elif not processed and video_name in tracking_state["processed_videos"]:
        tracking_state["processed_videos"].remove(video_name)
    tracking_state["tracking_status"][video_name] = status
    tracking_state["tracking_results"][video_name] = result
    _accept_latest_tracking_result(analysis_data, result)
    if video_name in videos_map:
        videos_map[video_name].update({"processed": processed, "tracking_status": status})


def _tracking_context_summary(result: dict) -> dict:
    if not isinstance(result, dict):
        return {}
    by_video = result.get("results_by_video")
    if isinstance(by_video, dict):
        return {
            "scope": "experiment_shared",
            "video_count": len(by_video),
            "videos": {
                str(name): canonical_tracking_summary(item)
                for name, item in by_video.items()
                if isinstance(item, dict)
            },
            "output_videos": result.get("output_videos"),
            "model_library_card": result.get("model_library_card"),
            "tracking_mode": result.get("tracking_mode"),
        }
    return {"scope": "single_video", "latest": canonical_tracking_summary(result)}


def _set_latest_tracking_summary(analysis_data: dict, result: dict) -> None:
    summary = _tracking_context_summary(result)
    if summary.get("scope") == "experiment_shared":
        summary["error"] = result.get("error")
        summary["output_videos"] = list(result.get("output_videos") or [])
    state_store.memory(analysis_data)["tracking_results"] = summary


def _iterative_refinement_config(analysis_data: dict | None) -> dict | None:
    data = analysis_data or {}
    if not bool(data.get("iterative_refinement_enabled", False)):
        return None
    rounds = max(1, min(3, int(data.get("iterative_refinement_rounds", 1) or 1)))
    frames = max(1, int(data.get("iterative_refinement_frames", 20) or 20))
    inference_stride = max(1, int(data.get("iterative_refinement_inference_stride", 1) or 1))
    return {
        "enabled": True,
        "max_rounds": rounds,
        "frames_per_round": frames,
        "review": bool(data.get("iterative_refinement_review", True)),
        "completed_rounds": 0,
        "completed_detector_rounds": 0,
        "completed_keypoint_rounds": 0,
        "selection_stage": "detector",
        "selected_frame_history": [],
        "inference_stride": inference_stride,
    }
