"""Validate consent and request identity for tracking model reuse."""

import hashlib
import json
import os
import re
from typing import Any

import numpy as np

from core import state_store
from core.agent_context import (
    human_message_count,
    last_user_text,
    model_decision_autonomy_allowed,
    resolve_pending_model_candidate_id,
    tracking_model_approval,
)
from core.learning_ledger import record_learning_event
from core.message_utils import TRACKING_MODEL_DECISION_PREFIX as _TRACKING_MODEL_DECISION_PREFIX
from core.state_utils import get_pending_action, set_pending_action
from core.tracking_schema import (
    sparse_tracking_group_layout as _sparse_tracking_group_layout,
)
from core.tracking_schema import (
    split_into_training_groups as _split_into_training_groups,
)
from core.tracking_schema import tracking_object_labels as _tracking_object_labels
from tools.interactive.saved_anchors import _video_props_for_saved_anchors

CONFIRMATION_PATTERN = re.compile(
    r"\b(yes|y|confirm|confirmed|ok|okay|proceed|go ahead|looks good)\b",
    re.IGNORECASE,
)


def _get_last_user_message(state: dict) -> str | None:
    from langchain_core.messages import HumanMessage

    for msg in reversed(state.get("messages", []) or []):
        if isinstance(msg, HumanMessage):
            content = getattr(msg, "content", None)
            if isinstance(content, str) and content.strip():
                return content.strip()
    return None


def _infer_tracking_scope_from_user_text(text: str | None) -> str | None:
    lower = f" {str(text or '').strip().lower()} "
    if not lower.strip():
        return None
    experiment_terms = (
        "experiment shared",
        "shared model",
        "all videos",
        "every video",
        "whole experiment",
        "entire experiment",
        "across videos",
        "same model for all",
    )
    if any(term in lower for term in experiment_terms):
        return "experiment_shared"
    single_terms = (
        "this video",
        "current video",
        "uploaded video",
        "selected video",
        "active video",
        "single video",
        "one video",
        "just this video",
        "only this video",
    )
    if any(term in lower for term in single_terms):
        return "single_video"
    return None


_MODEL_LIBRARY_INFERENCE_ACTIONS = {"use_existing", "use_previewed"}


_MODEL_LIBRARY_FINE_TUNE_ACTIONS = {"fine_tune_existing", "fine_tune_previewed"}


_MODEL_LIBRARY_MODEL_ACTIONS = _MODEL_LIBRARY_INFERENCE_ACTIONS | _MODEL_LIBRARY_FINE_TUNE_ACTIONS


_TRACKING_MODEL_APPROVAL_KEY = "approved_selection"


_NO_COMPATIBLE_MODEL_MESSAGE = (
    "No compatible saved tracking model exists for this request, so NO tracking ran and NO "
    "coordinates were produced yet. Please confirm whether you want to train a fresh model. "
    "Do not call `select_tracking_datasets` or search for coordinate files/datasets — none exist "
    "for this request until a model is trained."
)


_NO_COMPATIBLE_MODEL_TRAINING_FRESH_MESSAGE = (
    "No compatible saved tracking model matched this request, so I trained a fresh model."
)


def _no_compatible_model_decision_message(
    *,
    video_path: str | None,
    scope: str,
) -> str:
    """Return the existing widget payload with only fresh-training choices."""
    decision_payload = {
        "type": "tracking_model_decision",
        "scope": str(scope or "single_video"),
        "video_name": os.path.basename(str(video_path or "")) or "video",
        "frame_indices": [],
        "candidates": [],
        "actions": ["train_fresh", "other"],
        "reason": "no_compatible_saved_model",
    }
    return (
        f"{_NO_COMPATIBLE_MODEL_MESSAGE}\n"
        f"{_TRACKING_MODEL_DECISION_PREFIX} {json.dumps(decision_payload, sort_keys=True)}"
    )


def _stamp_tracking_model_decision_gate(
    analysis_data: dict,
    state: dict,
    *action_types: str,
) -> None:
    """Attach user-turn provenance to existing pending model-decision actions."""
    messages = state.get("messages", []) if isinstance(state, dict) else []
    autonomous = model_decision_autonomy_allowed(analysis_data, messages)
    user_count = human_message_count(messages)
    for action_type in action_types:
        pending = get_pending_action(analysis_data, action_type)
        if not isinstance(pending, dict):
            continue
        pending["requires_user_confirmation"] = not autonomous
        pending["user_message_count_at_creation"] = user_count
        set_pending_action(analysis_data, action_type, pending)


def _tracking_model_action_family(reuse_action: str) -> str:
    if reuse_action in _MODEL_LIBRARY_INFERENCE_ACTIONS:
        return "use"
    if reuse_action in _MODEL_LIBRARY_FINE_TUNE_ACTIONS:
        return "fine_tune"
    return str(reuse_action or "")


def _pending_tracking_model_decision(
    analysis_data: dict,
) -> tuple[str | None, dict | None]:
    for action_type in (
        "tracking_model_preview",
        "tracking_model_reuse",
        "tracking_training_required",
    ):
        pending = get_pending_action(analysis_data, action_type)
        if isinstance(pending, dict):
            return action_type, pending
    return None, None


def _approved_tracking_model_selection(
    analysis_data: dict,
) -> dict | None:
    _action_type, pending = _pending_tracking_model_decision(analysis_data)
    if not isinstance(pending, dict):
        return None
    approval = pending.get(_TRACKING_MODEL_APPROVAL_KEY)
    return approval if isinstance(approval, dict) else None


def _approved_tracking_model_selection_matches(
    approval: dict | None,
    *,
    reuse_action: str,
    model_id: str | None,
) -> bool:
    if not isinstance(approval, dict):
        return False
    if str(approval.get("action_family") or "") != _tracking_model_action_family(reuse_action):
        return False
    approved_model_id = _clean_explicit_tracking_model_id(approval.get("model_id"))
    requested_model_id = _clean_explicit_tracking_model_id(model_id)
    if approved_model_id:
        return bool(requested_model_id and _preview_model_id_matches(approved_model_id, requested_model_id))
    return requested_model_id is None


def _approved_pending_tracking_model_id(
    analysis_data: dict,
    reuse_action: str,
    messages: list[Any] | None = None,
) -> str | None:
    approval = tracking_model_approval(analysis_data, messages)
    if not isinstance(approval, dict):
        return None
    if str(approval.get("action_family") or "") != _tracking_model_action_family(reuse_action):
        return None
    return _clean_explicit_tracking_model_id(approval.get("model_id"))


def _pending_model_action_authorized(
    *,
    analysis_data: dict,
    state: dict,
    reuse_action: str,
    model_id: str | None,
) -> bool:
    """Validate that a manual pending model choice came from a later user turn."""
    pending_type, pending = _pending_tracking_model_decision(analysis_data)
    if not isinstance(pending, dict):
        return True

    messages = state.get("messages", []) if isinstance(state, dict) else []
    approval = tracking_model_approval(analysis_data, messages)
    if _approved_tracking_model_selection_matches(
        approval if isinstance(approval, dict) else None,
        reuse_action=reuse_action,
        model_id=model_id,
    ):
        return True
    if not pending.get("requires_user_confirmation") and not isinstance(
        approval,
        dict,
    ):
        return True

    if model_decision_autonomy_allowed(analysis_data, messages):
        return True
    try:
        created_count = int(pending.get("user_message_count_at_creation", human_message_count(messages)))
    except (TypeError, ValueError):
        created_count = human_message_count(messages)
    if human_message_count(messages) <= created_count:
        return False

    text = " ".join(last_user_text(messages).lower().split())
    candidates = [item for item in (pending.get("candidates") or []) if isinstance(item, dict)]
    candidate_ids = [str(item.get("id") or "") for item in candidates if item.get("id")]
    selected_from_text = resolve_pending_model_candidate_id(
        text,
        candidate_ids,
    )
    if reuse_action == "train_fresh":
        explicitly_requested = any(
            phrase in text for phrase in ("train fresh", "fresh model", "ignore saved", "start over")
        )
        return explicitly_requested or (
            pending_type == "tracking_training_required" and bool(CONFIRMATION_PATTERN.search(text))
        )
    if reuse_action in _MODEL_LIBRARY_FINE_TUNE_ACTIONS:
        if not any(phrase in text for phrase in ("fine tune", "fine-tune", "finetune", "adapt")):
            return False
    elif reuse_action in _MODEL_LIBRARY_MODEL_ACTIONS:
        if any(phrase in text for phrase in ("not ok", "not okay", "not good", "bad preview", "wrong model")):
            return False
        if (
            not re.search(
                r"\b(use|run|approve|approved|ok|okay)\b",
                text,
            )
            and "looks good" not in text
            and selected_from_text is None
        ):
            return False
    else:
        return reuse_action == "suggest"

    if len(candidates) > 1:
        requested_id = _clean_explicit_tracking_model_id(model_id)
        if not requested_id or selected_from_text is None:
            return False
        return _preview_model_id_matches(
            selected_from_text,
            requested_id,
        ) and any(
            _preview_model_id_matches(
                item.get("id"),
                requested_id,
            )
            for item in candidates
        )
    return True


def _record_approved_tracking_model_selection(
    *,
    analysis_data: dict,
    state: dict,
    reuse_action: str,
    model_id: str | None,
    video_path: str,
    tracking_objects: list[dict],
    scope: str,
    tracking_request: dict,
) -> str | None:
    """Persist a validated choice before inference so failures are retryable."""
    pending_type, pending = _pending_tracking_model_decision(analysis_data)
    if pending_type not in {"tracking_model_preview", "tracking_model_reuse"}:
        return None
    if not isinstance(pending, dict):
        return None

    requested_model_id = _clean_explicit_tracking_model_id(model_id)
    if reuse_action in _MODEL_LIBRARY_MODEL_ACTIONS and not requested_model_id:
        return "A concrete saved `model_id` is required before recording model approval."

    request_fingerprint = _tracking_request_fingerprint(
        video_path=video_path,
        tracking_objects=tracking_objects,
        scope=scope,
        tracking_request=tracking_request,
    )
    preview = get_pending_action(analysis_data, "tracking_model_preview")
    if isinstance(preview, dict):
        preview_fingerprint = str(preview.get("request_fingerprint") or "")
        if preview_fingerprint and preview_fingerprint != request_fingerprint:
            change = _describe_tracking_request_change(
                preview,
                video_path,
                tracking_objects,
                scope,
                tracking_request,
            )
            return (
                f"The tracking request changed after the saved-model preview ({change}). "
                "Either repeat the previewed request by passing only the approved "
                "model_reuse_action/model_id, or call with model_reuse_action='suggest' "
                "for the new request to preview models for it before tracking."
            )
        candidate_ids = [
            str(item.get("id") or "").strip()
            for item in (preview.get("candidates") or [])
            if isinstance(item, dict) and str(item.get("id") or "").strip()
        ]
        if requested_model_id and not any(
            _preview_model_id_matches(candidate_id, requested_model_id) for candidate_id in candidate_ids
        ):
            return (
                f"Saved model `{requested_model_id}` was not part of the preview "
                "for this tracking request. Preview it before use."
            )

    approval = {
        "reuse_action": str(reuse_action),
        "action_family": _tracking_model_action_family(reuse_action),
        "model_id": requested_model_id,
        "request_fingerprint": request_fingerprint,
        "approved_user_message_count": human_message_count(
            state.get("messages", []) if isinstance(state, dict) else []
        ),
    }
    existing = _approved_tracking_model_selection(analysis_data)
    if isinstance(existing, dict):
        existing_fingerprint = str(existing.get("request_fingerprint") or "")
        if existing_fingerprint and existing_fingerprint != request_fingerprint:
            return (
                "The approved saved model belongs to a different tracking request. "
                "Preview and confirm a model for the changed video scope/keypoints."
            )

    for action_type in ("tracking_model_preview", "tracking_model_reuse"):
        item = get_pending_action(analysis_data, action_type)
        if not isinstance(item, dict):
            continue
        item[_TRACKING_MODEL_APPROVAL_KEY] = dict(approval)
        item["requires_user_confirmation"] = False
        set_pending_action(analysis_data, action_type, item)
    return None


def _set_tracking_model_reuse_decision(
    analysis_data: dict,
    *,
    action: str,
    reason: str,
    message: str,
    candidates: list[dict] | None = None,
) -> None:
    context = state_store.memory(analysis_data)
    if not isinstance(context, dict):
        return
    context["tracking_model_reuse_decision"] = {
        "action": str(action),
        "reason": str(reason),
        "message": str(message),
        "candidate_count": int(len(candidates or [])),
    }
    record_learning_event(
        analysis_data,
        "tracking_model_decision",
        action=str(action),
        reason=str(reason),
        candidate_ids=[str(card.get("id") or "") for card in (candidates or []) if isinstance(card, dict)],
    )


def _tracking_model_reuse_response_line(analysis_data: dict) -> str:
    context = state_store.read_memory(analysis_data)
    decision = context.get("tracking_model_reuse_decision") if isinstance(context, dict) else None
    if not isinstance(decision, dict):
        return ""
    if decision.get("action") != "train_fresh":
        return ""
    message = " ".join(str(decision.get("message") or "").split())
    if not message:
        return ""
    return f"- **Saved model check**: {message}\n"


def _normalize_tracking_model_reuse_action(value: str | None) -> str | None:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not text:
        return "suggest"
    if text == "suggest":
        return "suggest"
    if text == "train_fresh":
        return "train_fresh"
    if text == "use_existing":
        return "use_existing"
    if text == "use_previewed":
        return "use_previewed"
    if text == "fine_tune_existing":
        return "fine_tune_existing"
    if text == "fine_tune_previewed":
        return "fine_tune_previewed"
    if text == "disabled":
        return "disabled"
    return None


def _clean_explicit_tracking_model_id(value: str | None) -> str | None:
    text = str(value or "").strip().strip("`")
    return text or None


def _pending_tracking_model_request(
    analysis_data: dict,
    *,
    reuse_action: str,
    model_id: str | None,
) -> dict | None:
    """Return the exact request that produced an approved model preview."""
    if reuse_action not in {*_MODEL_LIBRARY_MODEL_ACTIONS, "train_fresh"}:
        return None
    pending = get_pending_action(analysis_data, "tracking_model_preview")
    if not isinstance(pending, dict):
        pending = get_pending_action(analysis_data, "tracking_model_reuse")
    if not isinstance(pending, dict):
        pending = get_pending_action(analysis_data, "tracking_training_required")
    if not isinstance(pending, dict):
        return None
    request = pending.get("tracking_request")
    if reuse_action == "train_fresh":
        return dict(request) if isinstance(request, dict) else None
    candidate_ids = [
        str(item.get("id") or "").strip()
        for item in (pending.get("candidates") or [])
        if isinstance(item, dict) and str(item.get("id") or "").strip()
    ]
    requested_id = _clean_explicit_tracking_model_id(model_id)
    if requested_id:
        if not any(_preview_model_id_matches(candidate_id, requested_id) for candidate_id in candidate_ids):
            return None
    elif len(candidate_ids) != 1:
        return None
    return dict(request) if isinstance(request, dict) else None


def _resolve_tracking_model_reuse_request(
    *,
    model_reuse_action: str | None,
    model_id: str | None,
) -> tuple[str, str | None, str | None]:
    action = _normalize_tracking_model_reuse_action(model_reuse_action)
    if action is None:
        return (
            "suggest",
            None,
            (
                "`model_reuse_action` must be one of: `suggest`, `train_fresh`, "
                "`use_existing`, `use_previewed`, `fine_tune_existing`, "
                "`fine_tune_previewed`, or `disabled`."
            ),
        )
    clean_model_id = _clean_explicit_tracking_model_id(model_id)
    if clean_model_id and action == "suggest":
        action = "use_existing"
    if clean_model_id and action in {"train_fresh", "disabled"}:
        return (
            action,
            clean_model_id,
            "`model_id` is only valid when `model_reuse_action` uses an existing model.",
        )
    return action, clean_model_id, None


def _preview_model_id_matches(candidate_id: str | None, requested_id: str | None) -> bool:
    cand = str(candidate_id or "").strip()
    req = str(requested_id or "").strip().strip("`")
    return bool(cand and req and (cand == req or cand.startswith(req)))


def _tracking_objects_from_saved_model(analysis_data: dict, model_id: str) -> list[dict] | None:
    """Rebuild ``tracking_objects`` from a saved model's schema when a reuse call omits them.

    A pending preview for the same model keeps the original descriptions; the
    model card itself stores object names, phrases and keypoint order.
    """
    preview = get_pending_action(analysis_data, "tracking_model_preview")
    if isinstance(preview, dict) and preview.get("tracking_objects"):
        if any(
            _preview_model_id_matches(item.get("id"), model_id)
            for item in (preview.get("candidates") or [])
            if isinstance(item, dict)
        ):
            return list(preview["tracking_objects"])
    try:
        from tools.interactive.tracking_model_library import get_model_card

        card = get_model_card(model_id, analysis_data)
    except Exception:
        return None
    schema = (card or {}).get("tracking_schema") or {}
    names = list(schema.get("object_names") or [])
    sequences = list(schema.get("keypoint_sequences") or [])
    if not names or not sequences:
        return None
    phrases = list(schema.get("phrases") or [])
    objects = []
    for index, name in enumerate(names):
        keypoints = sequences[index] if index < len(sequences) else sequences[-1]
        objects.append(
            {
                "name": str(name),
                "phrase": str(phrases[index] if index < len(phrases) else name),
                "keypoints": [{"name": str(k), "description": str(k).replace("_", " ")} for k in keypoints],
            }
        )
    return objects


def _describe_tracking_request_change(
    preview: dict, video_path: str, tracking_objects: list[dict], scope: str, tracking_request: dict | None
) -> str:
    """Say what differs between the previewed and the current tracking request."""

    def videos(request: dict | None, fallback: str) -> list[str]:
        paths = (
            (request or {}).get("selected_video_paths")
            or (request or {}).get("target_video_paths")
            or [fallback]
        )
        return sorted({os.path.basename(str(path)) for path in paths if path})

    def keypoints(objects: list[dict] | None) -> list[str]:
        return [
            f"{obj.get('name')}:{kp.get('name')}"
            for obj in (objects or [])
            if isinstance(obj, dict)
            for kp in (obj.get("keypoints") or [])
            if isinstance(kp, dict)
        ]

    before_v = videos(preview.get("tracking_request"), str(preview.get("video_path") or ""))
    after_v = videos(tracking_request, video_path)
    changes = []
    if before_v != after_v:
        added = [v for v in after_v if v not in before_v]
        removed = [v for v in before_v if v not in after_v]
        changes.append(
            f"videos {len(before_v)} -> {len(after_v)}"
            + (f" (added {', '.join(added[:4])}{'...' if len(added) > 4 else ''})" if added else "")
            + (f" (removed {', '.join(removed[:4])}{'...' if len(removed) > 4 else ''})" if removed else "")
        )
    if keypoints(preview.get("tracking_objects")) != keypoints(tracking_objects):
        changes.append(
            f"keypoints {keypoints(preview.get('tracking_objects'))} -> {keypoints(tracking_objects)}"
        )
    if str(preview.get("scope") or "") != str(scope or ""):
        changes.append(f"scope {preview.get('scope')} -> {scope}")
    return "; ".join(changes) or "request details"


def _tracking_request_fingerprint(
    *,
    video_path: str,
    tracking_objects: list[dict],
    scope: str,
    tracking_request: dict | None = None,
) -> str:
    request = dict(tracking_request or {})
    target_paths = [
        os.path.realpath(os.path.abspath(os.path.expanduser(str(path))))
        for path in (request.get("selected_video_paths") or request.get("target_video_paths") or [])
    ]
    counts = request.get("per_video_object_counts")
    payload = {
        "video_path": os.path.realpath(os.path.abspath(os.path.expanduser(str(video_path)))),
        "scope": str(scope or "single_video"),
        "tracking_objects": tracking_objects,
        "target_video_paths": sorted(set(target_paths)),
        "all_videos": bool(request.get("all_videos", False)),
        "per_video_object_counts": (
            {str(key): int(value) for key, value in sorted(counts.items())}
            if isinstance(counts, dict)
            else None
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _pending_tracking_model_preview_allows(
    analysis_data: dict,
    *,
    reuse_action: str,
    model_id: str | None,
    video_path: str,
    tracking_objects: list[dict],
    scope: str,
    tracking_request: dict | None = None,
) -> bool:
    if reuse_action not in _MODEL_LIBRARY_MODEL_ACTIONS:
        return False
    requested_id = _clean_explicit_tracking_model_id(model_id)
    preview_ids = _pending_tracking_model_preview_ids(
        analysis_data,
        video_path=video_path,
        tracking_objects=tracking_objects,
        scope=scope,
        tracking_request=tracking_request,
    )
    if not requested_id:
        return len(preview_ids) == 1
    return any(_preview_model_id_matches(candidate_id, requested_id) for candidate_id in preview_ids)


def _pending_tracking_model_preview_ids(
    analysis_data: dict,
    *,
    video_path: str,
    tracking_objects: list[dict],
    scope: str,
    tracking_request: dict | None = None,
) -> list[str]:
    def _ids_from_payload(pending: dict | None) -> list[str]:
        if not isinstance(pending, dict):
            return []
        try:
            expected_label_order, _a, _b, _c = _sparse_tracking_group_layout(tracking_objects)
        except Exception:
            expected_label_order = []
        if pending.get("label_order") != expected_label_order:
            return []
        if str(pending.get("scope") or "") != str(scope or ""):
            return []
        expected_fingerprint = _tracking_request_fingerprint(
            video_path=video_path,
            tracking_objects=tracking_objects,
            scope=scope,
            tracking_request=tracking_request,
        )
        if str(pending.get("request_fingerprint") or "") != expected_fingerprint:
            return []
        return [
            str(record.get("id") or "").strip()
            for record in (pending.get("candidates") or [])
            if isinstance(record, dict) and str(record.get("id") or "").strip()
        ]

    pending = get_pending_action(analysis_data, "tracking_model_preview")
    return _ids_from_payload(pending if isinstance(pending, dict) else None)


def _model_preview_display_label_map(tracking_objects: list[dict]) -> dict[str, str]:
    """Use semantic keypoint names for identity-free repeated instances.

    BehaveAgent pose models train visually identical instances as one
    permutation-invariant group. Their numbered request labels are storage
    channels, not persistent subject identities, so exposing those labels in a
    sparse preview invites an invalid cross-frame identity interpretation.
    """
    labels: dict[str, str] = {}
    available = {str(obj.get("name") or "").strip() for obj in tracking_objects}
    for group in _split_into_training_groups(
        tracking_objects,
        available_names=available,
        dense_backend="behaveagent_pose",
    ):
        identity_free = bool(group.get("permutation_invariant"))
        for obj in group.get("instances") or []:
            full_labels = _tracking_object_labels(obj)
            keypoints = list(obj.get("keypoints") or [])
            for index, full_label in enumerate(full_labels):
                if not identity_free:
                    labels[str(full_label)] = str(full_label)
                    continue
                keypoint = keypoints[index] if index < len(keypoints) else {}
                semantic_name = str(keypoint.get("name") or "keypoint").strip()
                labels[str(full_label)] = semantic_name or "keypoint"
    return labels


def _model_preview_frame_indices(video_path: str, max_frames: int = 4) -> list[int]:
    try:
        total_frames, _w, _h, _fps = _video_props_for_saved_anchors(video_path)
    except Exception:
        return []
    count = max(1, min(int(max_frames or 4), int(total_frames)))
    if total_frames <= count:
        return list(range(total_frames))
    return sorted(
        {int(round(v)) for v in np.linspace(0.10 * (total_frames - 1), 0.90 * (total_frames - 1), count)}
    )
