"""Load compatible checkpoints, warm-start training and record lineage."""

import os
from pathlib import Path
from typing import Any

from core import state_store
from core.learning_ledger import decision_authority, record_learning_event
from core.state_store import context as state_context
from core.state_utils import clear_pending_action, set_pending_action
from core.tracking_progress import tracking_diagnostic
from core.tracking_schema import (
    sparse_tracking_group_layout as _sparse_tracking_group_layout,
)
from core.tracking_schema import tracking_result_is_incomplete
from tools.interactive.model_decisions import (
    _MODEL_LIBRARY_MODEL_ACTIONS,
    _clean_explicit_tracking_model_id,
    _no_compatible_model_decision_message,
    _pending_tracking_model_preview_ids,
)
from tools.interactive.tracking_model_library import (
    TrackingModelSnapshotError,
    find_compatible_model_cards,
    register_tracking_model_bundle,
    resolve_lineage_anchor_sets,
    snapshot_model_card_bundle,
)
from tools.interactive.video_selection import _get_long_term_memory_dir


def _checkpoint_paths(model_card: dict | None, key: str) -> list[str]:
    """Keep a slot for every model group, including groups missing a checkpoint."""
    if not isinstance(model_card, dict):
        return []
    paths: list[str] = []
    for group in model_card.get("groups") or []:
        files = (group.get("files") or {}) if isinstance(group, dict) else {}
        path = str(files.get(key) or "").strip()
        paths.append(path if path and os.path.isfile(path) else "")
    return paths


def _model_card_detector_paths(model_card: dict | None) -> list[str]:
    return _checkpoint_paths(model_card, "detector_model")


def _model_card_crop_pose_paths(model_card: dict | None) -> list[str]:
    return _checkpoint_paths(model_card, "crop_pose_model")


def _select_group_warm_starts(phase: dict, group_index: int) -> None:
    """Select this group's weights without borrowing another group's labels."""
    for prefix in ("behaveagent", "behaveagent_crop"):
        key = f"{prefix}_warm_start_model_path"
        paths = phase.get(f"{key}s_by_group")
        if not isinstance(paths, list):
            # Older review files stored only the first group's crop path.
            if group_index:
                phase.pop(key, None)
            continue
        path = paths[group_index] if 0 <= group_index < len(paths) else None
        if path:
            phase[key] = path
        else:
            phase.pop(key, None)


def _model_card_has_detector_checkpoint(model_card: dict | None) -> bool:
    return any(bool(path) for path in _model_card_detector_paths(model_card))


def _set_tracking_fine_tune_context(analysis_data: dict, model_card: dict) -> None:
    analysis_data["_tracking_fine_tune_model_card"] = model_card
    record_learning_event(
        analysis_data,
        "tracking_model_fine_tune_selected",
        model_id=str(model_card.get("id") or ""),
        model_name=str(model_card.get("display_name") or model_card.get("title") or ""),
        authority=decision_authority(analysis_data),
    )
    analysis_data["_tracking_fine_tune_from_model_id"] = str(model_card.get("id") or "")
    state_store.memory(analysis_data)["tracking_fine_tune_from_model"] = {
        "id": model_card.get("id"),
        "display_name": model_card.get("display_name") or model_card.get("title"),
        "bundle_dir": model_card.get("bundle_dir"),
        "card_path": model_card.get("card_path"),
    }


def _remember_successful_tracking_model_reuse(analysis_data: dict, model_card: dict) -> None:
    """Clear resolved model-choice UI state and keep one compact reuse reminder."""
    record_learning_event(
        analysis_data,
        "tracking_model_reused",
        model_id=str(model_card.get("id") or ""),
        model_name=str(model_card.get("display_name") or model_card.get("title") or ""),
        authority=decision_authority(analysis_data),
    )
    clear_pending_action(analysis_data, "tracking_model_preview")
    clear_pending_action(analysis_data, "tracking_model_reuse")
    context = state_store.memory(analysis_data)
    if isinstance(context, dict):
        context.pop("tracking_model_previews", None)
        model_id = str(model_card.get("id") or "").strip()
        model_name = str(
            model_card.get("display_name")
            or model_card.get("title")
            or model_id
            or "the saved tracking model"
        ).strip()
        if model_id:
            model_ref = f"`{model_name}` (`{model_id}`)"
        else:
            model_ref = f"`{model_name}`"
        context["tracking_model_reuse_memory"] = (
            f"Reusable tracking model used in this chat: {model_ref}. "
            "If the user asks to analyze or track more videos, ask whether "
            "to use this model again or check other saved models."
        )
        context["tracking_model_reuse_decision"] = {
            "action": "use_existing",
            "reason": "user_accepted_saved_model",
            "message": f"Used saved tracking model {model_ref}.",
            "candidate_count": 1,
        }


def _tracking_fine_tune_model_card(analysis_data: dict | None) -> dict | None:
    card = (analysis_data or {}).get("_tracking_fine_tune_model_card")
    return card if isinstance(card, dict) else None


def _apply_finetune_warm_start_to_phase(
    phase: dict,
    analysis_data: dict | None,
    *,
    group_index: int | None = None,
) -> None:
    model_card = _tracking_fine_tune_model_card(analysis_data)
    if not model_card:
        return
    phase["behaveagent_warm_start_model_paths_by_group"] = _model_card_detector_paths(model_card)
    data = analysis_data if isinstance(analysis_data, dict) else {}
    if bool(data.get("tracking_fine_tune_warm_start_crop_pose", True)):
        phase["behaveagent_crop_warm_start_model_paths_by_group"] = _model_card_crop_pose_paths(model_card)
    else:
        phase.pop("behaveagent_crop_warm_start_model_path", None)
        phase.pop("behaveagent_crop_warm_start_model_paths_by_group", None)
    _select_group_warm_starts(phase, 0 if group_index is None else group_index)
    if bool(data.get("tracking_fine_tune_pool_lineage_anchors", True)):
        try:
            max_videos = int(data.get("tracking_fine_tune_max_lineage_videos", 20))
        except (TypeError, ValueError):
            max_videos = 20
        if max_videos > 0:
            try:
                lineage = resolve_lineage_anchor_sets(model_card, data, max_videos=max_videos)
            except Exception as exc:
                tracking_diagnostic(f"[model library] lineage anchors unavailable: {exc}")
                lineage = {}
            if lineage.get("sets"):
                phase["behaveagent_lineage_training_sets"] = list(lineage["sets"])
    phase["fine_tune_from_model_id"] = str(model_card.get("id") or "")
    phase["fine_tune_from_model_display_name"] = (
        model_card.get("display_name") or model_card.get("title") or model_card.get("id")
    )
    if model_card.get("card_path"):
        phase["fine_tune_from_model_card_path"] = model_card.get("card_path")


def _load_requested_tracking_model_card(
    *,
    analysis_data: dict,
    tracking_objects: list[dict],
    reuse_action: str,
    model_id: str | None,
    video_path: str,
    scope: str,
    tracking_request: dict | None = None,
) -> tuple[dict | None, str | None]:
    if reuse_action not in _MODEL_LIBRARY_MODEL_ACTIONS:
        return None, None
    _backfill_tracking_model_card_from_results(
        analysis_data=analysis_data,
        tracking_objects=tracking_objects,
    )
    max_lookup = max(100, int(analysis_data.get("tracking_model_reuse_max_candidates", 3) or 3))
    candidates = find_compatible_model_cards(
        tracking_objects,
        analysis_data,
        max_results=max_lookup,
    )
    requested_id = _clean_explicit_tracking_model_id(model_id)
    if requested_id is None:
        preview_ids = _pending_tracking_model_preview_ids(
            analysis_data,
            video_path=video_path,
            tracking_objects=tracking_objects,
            scope=scope,
            tracking_request=tracking_request,
        )
        if len(preview_ids) == 1:
            requested_id = preview_ids[0]
        elif len(preview_ids) > 1:
            return None, (
                "I previewed multiple compatible saved models. "
                "Choose one `model_id` before I use one of them."
            )
        if not candidates:
            set_pending_action(
                analysis_data,
                "tracking_training_required",
                {
                    "reason": "no_compatible_saved_model",
                    "requested_action": reuse_action,
                    "tracking_objects": tracking_objects,
                    "tracking_request": dict(tracking_request or {}),
                },
            )
            return None, _no_compatible_model_decision_message(
                video_path=video_path,
                scope=scope,
            )
        if requested_id is None:
            return None, "I need a previewed `model_id` before using a saved model."
    compatible_ids = {str(card.get("id") or "") for card in candidates}
    if not any(card_id == requested_id or card_id.startswith(requested_id) for card_id in compatible_ids):
        return None, (
            f"The saved model `{requested_id}` does not match this tracking request closely enough "
            "for guarded reuse. I can train fresh instead."
        )
    try:
        card = snapshot_model_card_bundle(
            requested_id,
            Path(_get_long_term_memory_dir(analysis_data)) / "model_inputs",
            analysis_data,
        )
    except (OSError, TrackingModelSnapshotError, ValueError) as exc:
        return None, (
            f"I could not create a durable experiment snapshot of saved model `{requested_id}`: {exc}"
        )
    if not card:
        return None, f"I could not load saved model card `{requested_id}` from the model library."
    if not card.get("enabled", True):
        return None, f"Saved model `{requested_id}` is disabled in the model library."
    return card, None


def _register_tracking_model_card(
    result: dict,
    tracking_objects: list[dict],
    analysis_data: dict,
    *,
    scope: str,
) -> dict | None:
    if tracking_result_is_incomplete(result):
        tracking_diagnostic(
            "[model library] incomplete tracking result was not registered as a reusable model."
        )
        return None
    effective_tracking_objects = tracking_objects
    if not effective_tracking_objects and isinstance(result, dict):
        result_tracking_objects = result.get("tracking_objects")
        if isinstance(result_tracking_objects, list):
            effective_tracking_objects = result_tracking_objects
    fine_tuned_from = None
    if isinstance(result, dict):
        fine_tuned_from = str(
            result.get("fine_tune_from_model_id") or result.get("fine_tuned_from_model_id") or ""
        ).strip()
        by_video = result.get("results_by_video")
        if not fine_tuned_from and isinstance(by_video, dict):
            for item in by_video.values():
                if isinstance(item, dict):
                    fine_tuned_from = str(
                        item.get("fine_tune_from_model_id") or item.get("fine_tuned_from_model_id") or ""
                    ).strip()
                    if fine_tuned_from:
                        break
    fine_tuned_from = (
        fine_tuned_from or str(analysis_data.get("_tracking_fine_tune_from_model_id") or "").strip() or None
    )
    try:
        card = register_tracking_model_bundle(
            result,
            effective_tracking_objects,
            analysis_data,
            scope=scope,
            training_mode="fine_tune" if fine_tuned_from else "fresh",
            fine_tuned_from=fine_tuned_from,
        )
    except Exception as exc:
        tracking_diagnostic(f"[model library] failed to register tracking model: {exc}")
        return None
    if not card:
        return None
    model_cards = state_context(analysis_data).setdefault("tracking_model_cards", [])
    summary = {
        "id": card.get("id"),
        "title": card.get("title"),
        "description": card.get("description"),
        "bundle_dir": card.get("bundle_dir"),
        "scope": card.get("scope"),
        "created_at": card.get("created_at"),
        "training_mode": card.get("training_mode"),
        "fine_tuned_from": card.get("fine_tuned_from"),
    }
    if summary not in model_cards:
        model_cards.append(summary)
    tracking_diagnostic(
        f"[model library] registered tracking model: {card.get('id')} -> {card.get('bundle_dir')}"
    )
    lineage = _lineage_training_diags(result)
    record_learning_event(
        analysis_data,
        "tracking_model_registered",
        model_id=str(card.get("id") or ""),
        model_name=str(card.get("display_name") or card.get("title") or ""),
        training_mode=card.get("training_mode"),
        fine_tuned_from=card.get("fine_tuned_from"),
        scope=card.get("scope"),
        training_videos=[
            str(item.get("video_name") or "")
            for item in ((card.get("training_anchors") or {}).get("final_merged") or [])
            if isinstance(item, dict)
        ],
        pooled_lineage_videos=max((int(d.get("pooled_videos") or 0) for d in lineage), default=0),
        pooled_lineage_anchor_frames=max(
            (int(d.get("pooled_anchor_frames") or 0) for d in lineage), default=0
        ),
    )
    return card


def _lineage_training_diags(value: Any, depth: int = 0) -> list[dict]:
    """Find ``lineage_training`` diagnostics in a tracking result (bounded search)."""
    found: list[dict] = []
    if depth > 6:
        return found
    if isinstance(value, dict):
        diag = value.get("lineage_training")
        if isinstance(diag, dict):
            found.append(diag)
        for key, item in value.items():
            if key != "lineage_training" and isinstance(item, (dict, list)):
                found.extend(_lineage_training_diags(item, depth + 1))
    elif isinstance(value, list):
        for item in value[:64]:
            if isinstance(item, (dict, list)):
                found.extend(_lineage_training_diags(item, depth + 1))
    return found


def _backfill_tracking_model_card_from_results(
    *,
    analysis_data: dict,
    tracking_objects: list[dict],
) -> dict | None:
    """Index the latest completed tracking result if it has not been carded yet.

    GUI review resumes can finish tracking outside the normal tool return path.
    This keeps the model library in sync before the next tracking request tries
    to discover reusable models.
    """
    tracking_state = analysis_data.get("tracking_state") or {}
    results = tracking_state.get("tracking_results") if isinstance(tracking_state, dict) else {}
    if not isinstance(results, dict):
        return None

    result = None
    active_name = os.path.basename(
        str(analysis_data.get("active_video_path") or analysis_data.get("video_path") or "")
    )
    if active_name and isinstance(results.get(active_name), dict):
        result = results.get(active_name)
    if not isinstance(result, dict):
        result = next((item for item in results.values() if isinstance(item, dict)), None)
    if not isinstance(result, dict) or result.get("model_library_card"):
        return None
    dense = result.get("dense_tracking")
    if not isinstance(dense, dict):
        return None
    if dense.get("reused_model") or str(dense.get("method") or "").endswith("model_library"):
        return None
    if not dense.get("model_path") and not any(
        isinstance(group, dict) and group.get("model_path")
        for group in (dense.get("group_diagnostics") or [])
    ):
        return None
    try:
        expected_label_order, _per_object_ranges, _group_ranges, _ = _sparse_tracking_group_layout(
            tracking_objects
        )
    except Exception:
        expected_label_order = []
    result_label_order = [str(v) for v in (result.get("labels") or [])]
    if result_label_order and expected_label_order and result_label_order != expected_label_order:
        return None
    scope = (
        "experiment_shared"
        if result.get("experiment_shared")
        or str(result.get("tracking_mode") or "").startswith("experiment_shared")
        else "single_video"
    )
    return _register_tracking_model_card(
        result,
        tracking_objects,
        analysis_data,
        scope=scope,
    )
