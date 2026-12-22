"""The context an agent turn receives: instructions, run history and conversation memory."""

import json

import numpy as np
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from core.agent_context import (
    build_agent_context_prompt,
    build_discovery_context_prompt,
    infer_agent_intent,
    model_decision_autonomy_allowed,
)
from core.conversation_memory import (
    apply_checkpoint,
    checkpoint_candidates,
    ensure_conversation_memory,
    render_conversation_memory,
    select_conversation_window,
    upsert_facts,
)
from core.run_digest import (
    build_run_digest,
    recent_run_digests,
    record_run_digest,
    record_run_history,
    same_run,
)
from core.state_utils import compact_analysis_data_inplace, deep_merge_inplace, set_pending_action
from prompt import get_system_prompt

# Agent context


def test_internal_context_reads_legacy_blocks_while_display_filters_provider_metadata():
    from types import SimpleNamespace

    from core.message_utils import message_text, raw_message_text

    message = SimpleNamespace(
        content=[
            " task ",
            {"text": " saved context "},
            {"type": "text", "text": "answer"},
            {"type": "image"},
            {"text": 42},
            " ",
        ]
    )
    assert raw_message_text(message) == "task\nsaved context\nanswer"
    assert message_text(message) == "task\nanswer"
    message.content = 42
    assert raw_message_text(message) == ""
    assert raw_message_text(message, stringify_other=True) == "42"


def test_cli_context_uses_terminal_commands_and_exact_videos_folder():
    prompt = build_agent_context_prompt(
        {
            "experiment_id": "cli-test",
            "video_metadata": {
                "videos_folder": "/experiments/cli-test/videos",
            },
        },
        messages=[HumanMessage(content="where do I put the video")],
        settings={"frontend/kind": "cli"},
    )

    assert "terminal CLI" in prompt
    assert "`/add PATH`" in prompt
    assert "/experiments/cli-test/videos" in prompt
    assert "Never direct the user to GUI" in prompt


def test_agent_context_guides_single_preview_approval():
    analysis_data = {
        "experiment_id": "exp-a",
        "video_path": "/tmp/video.mp4",
    }
    set_pending_action(
        analysis_data,
        "tracking_model_preview",
        {
            "scope": "single_video",
            "video_path": "/tmp/video.mp4",
            "label_order": ["object_1_center"],
            "candidates": [{"id": "20260518-object-center-model"}],
        },
    )

    messages = [HumanMessage(content="that one is ok run it")]
    intent, confidence = infer_agent_intent(analysis_data, messages)
    prompt = build_agent_context_prompt(analysis_data, messages=messages)

    assert intent == "tracking_existing_model_approval"
    assert confidence == "high"
    assert "use_previewed" in prompt
    assert "20260518-object-center-model" in prompt
    assert "train_fresh" not in prompt


def test_agent_context_uses_explicit_model_id_when_multiple_previews_pending():
    analysis_data = {"video_path": "/tmp/video.mp4"}
    set_pending_action(
        analysis_data,
        "tracking_model_preview",
        {
            "scope": "single_video",
            "video_path": "/tmp/video.mp4",
            "label_order": ["object_1_center"],
            "candidates": [{"id": "model-alpha"}, {"id": "model-beta"}],
        },
    )

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="use model-beta")],
    )

    assert "use_existing" in prompt
    assert 'model_id="model-beta"' in prompt


def test_agent_context_resolves_unique_model_name_fragment():
    analysis_data = {"video_path": "/tmp/video.mp4"}
    run_08 = "20260524-201827-run-08-id-497-y-maze-2023-11-23-mouse-body-center-94b105"
    set_pending_action(
        analysis_data,
        "tracking_model_preview",
        {
            "candidates": [
                {"id": run_08},
                {"id": "20260522-mouse-4-condition-a-body-center-a29141"},
            ],
        },
    )

    messages = [HumanMessage(content="use the one with run-08 in the name")]
    intent, confidence = infer_agent_intent(analysis_data, messages)
    prompt = build_agent_context_prompt(
        analysis_data,
        messages=messages,
    )

    assert (intent, confidence) == (
        "tracking_existing_model_approval",
        "high",
    )
    assert f'model_id="{run_08}"' in prompt


def test_agent_context_resolves_numbered_model_reply():
    analysis_data = {"video_path": "/tmp/video.mp4"}
    set_pending_action(
        analysis_data,
        "tracking_model_preview",
        {
            "candidates": [
                {"id": "model-alpha"},
                {"id": "model-beta"},
            ],
        },
    )

    messages = [HumanMessage(content="1")]
    intent, confidence = infer_agent_intent(analysis_data, messages)
    prompt = build_agent_context_prompt(
        analysis_data,
        messages=messages,
    )

    assert (intent, confidence) == (
        "tracking_existing_model_approval",
        "high",
    )
    assert 'model_id="model-alpha"' in prompt


def test_agent_context_resolves_reuse_gate_without_preview_duplicate():
    analysis_data = {"video_path": "/tmp/video.mp4"}
    set_pending_action(
        analysis_data,
        "tracking_model_reuse",
        {
            "candidates": [
                {"id": "run-08-body-center"},
                {"id": "condition-a-body-center"},
            ],
        },
    )

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="use run-08")],
    )

    assert 'model_id="run-08-body-center"' in prompt


def test_agent_context_accepts_natural_fresh_training_confirmation():
    analysis_data = {}
    set_pending_action(
        analysis_data,
        "tracking_training_required",
        {
            "reason": "no_compatible_saved_model",
            "requires_user_confirmation": True,
        },
    )

    messages = [HumanMessage(content="yes please")]
    intent, confidence = infer_agent_intent(analysis_data, messages)
    prompt = build_agent_context_prompt(
        analysis_data,
        messages=messages,
    )

    assert (intent, confidence) == ("tracking_train_fresh", "high")
    assert 'model_reuse_action="train_fresh"' in prompt
    assert "Wait for the user to confirm" not in prompt


def test_agent_context_includes_compact_tracking_model_reuse_memory():
    analysis_data = {
        "analysis_context": {
            "tracking_model_reuse_memory": (
                "Reusable tracking model used in this chat: `Mouse body-center model` "
                "(`model-alpha`). If the user asks to analyze or track more videos, "
                "ask whether to use this model again or check other saved models."
            )
        }
    }

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="track another video")],
    )

    assert "Reusable tracking model used in this chat" in prompt
    assert "Mouse body-center model" in prompt
    assert "model-alpha" in prompt
    assert "Pending preview model ID" not in prompt


def test_agent_context_retries_already_approved_model_without_reconfirmation():
    analysis_data = {}
    approved = {
        "reuse_action": "use_existing",
        "action_family": "use",
        "model_id": "model-alpha",
        "request_fingerprint": "request-a",
    }
    set_pending_action(
        analysis_data,
        "tracking_model_preview",
        {
            "candidates": [{"id": "model-alpha"}, {"id": "model-beta"}],
            "requires_user_confirmation": False,
            "approved_selection": approved,
        },
    )

    messages = [HumanMessage(content="I fixed CUDA, continue please")]
    intent, confidence = infer_agent_intent(analysis_data, messages)
    prompt = build_agent_context_prompt(analysis_data, messages=messages)

    assert (intent, confidence) == ("tracking_approved_model_retry", "high")
    assert "model-alpha" in prompt
    assert "Do not ask for model confirmation again" in prompt
    assert "Pending preview model ID" not in prompt


def test_agent_context_recovers_pre_fix_approval_after_cuda_failure():
    analysis_data = {}
    set_pending_action(
        analysis_data,
        "tracking_model_preview",
        {
            "candidates": [{"id": "model-alpha"}, {"id": "model-beta"}],
            "requires_user_confirmation": True,
            "user_message_count_at_creation": 1,
            "request_fingerprint": "request-a",
        },
    )
    messages = [
        HumanMessage(content="track the mouse"),
        HumanMessage(content="use saved model model-alpha"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "tracking_and_pose_estimation",
                    "args": {
                        "model_reuse_action": "use_existing",
                        "model_id": "model-alpha",
                    },
                    "id": "call-track",
                }
            ],
        ),
        ToolMessage(
            content="Saved-model tracking failed: CUDA out of memory",
            name="tracking_and_pose_estimation",
            tool_call_id="call-track",
        ),
        HumanMessage(content="I fixed CUDA, continue please"),
    ]

    intent, confidence = infer_agent_intent(analysis_data, messages)
    prompt = build_agent_context_prompt(analysis_data, messages=messages)

    assert (intent, confidence) == ("tracking_approved_model_retry", "high")
    assert "model-alpha" in prompt
    assert "Do not ask for model confirmation again" in prompt


def test_agent_context_lists_saved_pointing_frame_batches_without_coordinates():
    analysis_data = {
        "analysis_context": {
            "pointing_frame_points": {
                "sampled_mouse_keypoints": {
                    "frame_count": 17,
                    "point_count": 51,
                    "missing_count": 0,
                    "targets": ["mouse nose", "mouse body center", "mouse tail base"],
                    "coordinates_path": "pointing/sampled_mouse_keypoints_points.json",
                }
            }
        }
    }

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="plot the sampled keypoints")],
    )

    assert "sampled_mouse_keypoints" in prompt
    assert "pointing/sampled_mouse_keypoints_points.json" in prompt
    assert "frames=17" in prompt
    assert "points=51" in prompt
    assert "x_px" not in prompt


def test_agent_context_does_not_treat_negative_preview_feedback_as_approval():
    analysis_data = {"video_path": "/tmp/video.mp4"}
    set_pending_action(
        analysis_data,
        "tracking_model_preview",
        {
            "scope": "single_video",
            "video_path": "/tmp/video.mp4",
            "label_order": ["object_1_center"],
            "candidates": [{"id": "model-alpha"}],
        },
    )

    intent, _confidence = infer_agent_intent(
        analysis_data,
        [HumanMessage(content="not ok, this preview is bad")],
    )

    assert intent == "tracking_model_preview_waiting"


def test_tracking_model_autonomy_requires_explicit_request_or_active_discovery():
    assert not model_decision_autonomy_allowed(
        {},
        [HumanMessage(content="analyze this experiment")],
    )
    assert model_decision_autonomy_allowed(
        {},
        [HumanMessage(content="analyze this experiment automatically and choose for me")],
    )
    assert model_decision_autonomy_allowed(
        {"discovery": {"active": True}},
        [HumanMessage(content="start discovery")],
    )
    assert model_decision_autonomy_allowed(
        {},
        [
            HumanMessage(
                content=(
                    "Run extensive autonomous analysis without my input, "
                    "compare groups, plot, and give scientific conclusions."
                )
            )
        ],
    )


def test_manual_no_model_context_waits_for_confirmation():
    analysis_data = {}
    set_pending_action(
        analysis_data,
        "tracking_training_required",
        {
            "reason": "no_compatible_saved_model",
            "requires_user_confirmation": True,
            "user_message_count_at_creation": 1,
        },
    )

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="track the animals")],
    )

    assert "Wait for the user to confirm fresh training" in prompt
    assert "Proceed with `tracking_and_pose_estimation`" not in prompt


def test_agent_context_preserves_pending_anchor_review():
    analysis_data = {}
    set_pending_action(
        analysis_data,
        "anchor_review",
        {
            "anchor_review_required": True,
            "mode": "behaveagent_initial_anchors",
        },
    )

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="continue tracking")],
    )

    assert "`pending_anchor_review`" in prompt
    assert "unless the user explicitly requests new grounding or retracking" in prompt
    assert "force_retrack=True" in prompt
    assert "waiting-for-review response is not a completed redo" in prompt
    assert "behaveagent_initial_anchors" in prompt


def test_pending_actions_replace_on_state_merge():
    target = {
        "pending_actions": {
            "anchor_review": {
                "anchor_review_required": True,
            }
        },
        "analysis_context": {
            "tracking_results": {"old": True},
        },
    }
    update = {
        "pending_actions": {},
        "analysis_context": {
            "tracking_results": {"new": True},
        },
    }

    deep_merge_inplace(target, update)

    assert target["pending_actions"] == {}
    assert target["analysis_context"]["tracking_results"] == {"old": True, "new": True}


def test_compaction_clears_stale_anchor_review_for_completed_video():
    analysis_data = {
        "pending_actions": {
            "anchor_review": {
                "anchor_review_required": True,
                "raw_video_path": "/tmp/video.mp4",
            }
        },
        "tracking_state": {
            "tracking_status": {
                "video.mp4": "completed",
            }
        },
    }

    compact_analysis_data_inplace(analysis_data)

    assert "anchor_review" not in analysis_data["pending_actions"]


def test_compaction_migrates_stale_paradigm_context_to_compact_state():
    analysis_data = {
        "analysis_context": {
            "paradigm_summary": "large raw paradigm report " * 200,
            "features": {
                "paradigm_label": "object_interaction_open_field",
                "paradigm_family": "exploration",
                "paradigm_familiar": True,
                "paradigm_description": "Mouse explores objects in an arena.",
                "overall_confidence": "MEDIUM",
                "classification_evidence": "Objects and open-field arena are visible.",
                "key_behaviors": ["approach", "sniff", "rear", "groom"],
                "behavioral_goals": [
                    "object investigation bouts",
                    "time near each object",
                    "center vs perimeter occupancy",
                ],
                "suggested_features": [
                    {
                        "name": "nose",
                        "description": "nose tip",
                        "visible": True,
                        "rationale": "contact proxy",
                    },
                    {
                        "name": "body_center",
                        "description": "centroid",
                        "visible": True,
                        "rationale": "locomotion",
                    },
                ],
                "not_trackable_features": [
                    {
                        "name": "whiskers",
                        "description": "fine whiskers",
                        "visible": False,
                        "rationale": "too small",
                    }
                ],
            },
            "paradigm": {
                "label": "object_interaction_open_field",
                "family": "exploration",
                "confidence": "MEDIUM",
                "competing_hypotheses": [
                    {"label": "novel_object_recognition", "evidence_for": "long report"},
                ],
            },
            "scene": {
                "saved_path": "/tmp/long_term_memory/paradigm/nort_paradigm.json",
                "arena_description": "Blue arena",
            },
        }
    }

    compact_analysis_data_inplace(analysis_data)

    context = analysis_data["analysis_context"]
    assert "paradigm_summary" not in context
    assert "features" not in context
    assert "competing_hypotheses" not in context["paradigm"]
    assert context["paradigm"] == {
        "label": "object_interaction_open_field",
        "family": "exploration",
        "familiar": True,
        "description": "Mouse explores objects in an arena.",
        "confidence": "MEDIUM",
    }
    assert context["paradigm_state"] == {
        "artifact": "/tmp/long_term_memory/paradigm/nort_paradigm.json",
        "evidence": "Objects and open-field arena are visible.",
        "key_behaviors": ["approach", "sniff", "rear", "groom"],
        "behavioral_goals": [
            "object investigation bouts",
            "time near each object",
            "center vs perimeter occupancy",
        ],
        "suggested_features": [
            {"name": "nose", "description": "nose tip", "rationale": "contact proxy"},
            {"name": "body_center", "description": "centroid", "rationale": "locomotion"},
        ],
        "not_trackable_features": [
            {"name": "whiskers", "description": "fine whiskers", "rationale": "too small"}
        ],
    }


def test_agent_context_flags_tracking_scope_when_multiple_videos_are_ambiguous():
    analysis_data = {
        "video_metadata": {
            "videos": {
                "a.mp4": {},
                "b.mp4": {},
            }
        }
    }

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="track the object trajectory")],
    )

    assert "`tracking_request`" in prompt
    assert "single_video" in prompt
    assert "experiment_shared" in prompt


def test_agent_context_lists_compact_video_inventory_statuses():
    analysis_data = {
        "video_path": "/tmp/videos/Mouse_2_condition_A.mp4",
        "video_metadata": {
            "videos": {
                "Mouse_1_condition_A.mp4": {
                    "tracking_status": "pending",
                    "processed": False,
                },
                "Mouse_2_condition_A.mp4": {
                    "tracking_status": "completed",
                    "processed": True,
                },
                "Mouse_3_condition_C.mp4": {
                    "processed": True,
                },
            }
        },
    }

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="track the other video")],
    )

    assert "- Videos:" in prompt
    assert "Mouse_2_condition_A.mp4 [completed]" in prompt
    assert "Mouse_1_condition_A.mp4 [pending]" in prompt
    assert "Mouse_3_condition_C.mp4 [processed]" in prompt


def test_agent_context_routes_static_object_masks_to_pointing_tool():
    intent, confidence = infer_agent_intent(
        {},
        [HumanMessage(content="segment the static object masks and arena corners on this frame")],
    )
    prompt = build_agent_context_prompt(
        {},
        messages=[HumanMessage(content="segment the static object masks and arena corners on this frame")],
    )

    assert intent == "pointing_request"
    assert confidence == "medium"
    assert "pointing_tool" in prompt
    assert "segmentation_targets" in prompt


def test_agent_context_routes_end_to_end_workflow_above_pointing_subtasks():
    request = (
        "Analyze this complete experiment end to end. Localize the arena and "
        "refuge, quantify occupancy, process all videos, and work autonomously."
    )
    intent, confidence = infer_agent_intent({}, [HumanMessage(content=request)])
    prompt = build_agent_context_prompt({}, messages=[HumanMessage(content=request)])

    assert intent == "analysis_request"
    assert confidence == "high"
    assert "Recommended next action" not in prompt
    assert "Use `python_repl_tool`" not in prompt
    assert "Use `pointing_tool`" not in prompt
    assert "If interaction depends on moving subjects" not in prompt


def test_agent_context_keeps_video_wide_masks_on_segmentation_tool():
    intent, _confidence = infer_agent_intent(
        {},
        [HumanMessage(content="segment tracked objects through the video")],
    )
    prompt = build_agent_context_prompt(
        {},
        messages=[HumanMessage(content="segment tracked objects through the video")],
    )

    assert intent == "segmentation_request"
    assert "NEUROSAM" in prompt
    assert "not for whole-video tracking" in prompt


def test_discovery_context_exposes_temporal_masks_as_tracks_not_static_regions():
    analysis_data = {
        "segmentation_state": {
            "segmentation_results": {
                "object_video.mp4": {
                    "video_name": "object_video.mp4",
                    "video_path": "/tmp/object_video.mp4",
                    "representation": "rigid_translation_mask_track",
                    "object_labels": ["novel_object_round"],
                    "mask_data": {"masks": "/tmp/object_track.h5d"},
                }
            }
        }
    }

    prompt = build_discovery_context_prompt(analysis_data)

    assert "Accepted temporal segmentation registry: 1 mask track(s)" in prompt
    assert "rigid_translation_mask_track" in prompt
    assert "frame-indexed object geometry" in prompt
    assert "Reuse this frame-indexed track" in prompt


def test_agent_context_recommends_combining_pointing_and_tracking_for_interactions(tmp_path):
    coords = tmp_path / "coords.npy"
    np.save(coords, np.zeros((3, 2)))
    analysis_data = {
        "tracking_state": {
            "tracking_results": {
                "video.mp4": {
                    "id": "video_body_center",
                    "video_name": "video.mp4",
                    "labels": ["body_center"],
                    "coordinate_paths": {"raw": str(coords)},
                },
            }
        }
    }

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="analyze interaction distance to the static object zone")],
    )

    assert "`pointing_request`" in prompt
    assert "Combine pointing outputs" in prompt
    assert "python_repl_tool" in prompt


def test_agent_context_routes_moving_subject_proximity_to_tracking_not_pointing():
    request = (
        "For each mouse, analyze body_center locomotion and immobility, and for "
        "each unordered pair quantify proximity interactions."
    )

    intent, confidence = infer_agent_intent({}, [HumanMessage(content=request)])
    prompt = build_agent_context_prompt({}, messages=[HumanMessage(content=request)])

    assert intent == "tracking_request"
    assert confidence == "medium"
    assert "tracking_and_pose_estimation" in prompt
    assert "Use `pointing_tool`" not in prompt
    assert "once instance count" not in prompt
    assert "once scope and keypoints" not in prompt


def test_agent_context_does_not_recalibrate_frozen_thresholds():
    request = (
        "Use the following operational definitions exactly. Define proximity at "
        "240 pixels and visually quality-assess outputs without changing the frozen "
        "operational definitions."
    )

    prompt = build_agent_context_prompt(
        {},
        messages=[HumanMessage(content=request)],
        settings={"tools/visual_inspect_tool": True},
    )

    assert "candidate cutoffs" not in prompt
    assert "before finalizing the threshold" not in prompt


def test_system_prompt_uses_current_tracking_guidance():
    prompt = get_system_prompt()

    assert "Tracking Schema" in prompt
    assert "Use the most appropriate tool or combination of tools" in prompt
    assert "Sometimes one tool is enough" in prompt
    assert "one entry per physical instance" in prompt
    assert "stable visual phrases" in prompt
    assert "body_center" in prompt
    assert "Optional Tool Availability" not in prompt
    assert "Use loader/helper APIs" in prompt
    assert "Treat each REPL call as self-contained" in prompt
    assert "get_accepted_tracking_dataset(video)" in prompt
    assert "load_tracking_dataset(record)" in prompt
    assert "A reusable tracking and pose-estimation model library is available." not in prompt
    assert "Compatible model cards appear automatically" not in prompt
    assert "fine_tune_previewed" not in prompt
    assert "black mouse with white ears" not in prompt
    assert "mouse pose" not in prompt
    assert "dataset_id" not in prompt


def test_agent_context_summarizes_tracking_overlay_source(tmp_path):
    coords = tmp_path / "coords.npy"
    np.save(coords, np.zeros((3, 2)))
    analysis_data = {
        "video_path": "/tmp/video.mp4",
        "tracking_state": {
            "tracking_results": {
                "video.mp4": {
                    "id": "video_mouse_body_center",
                    "video_name": "video.mp4",
                    "labels": ["mouse_body_center"],
                    "coordinate_paths": {"raw": str(coords)},
                    "metadata_path": "/tmp/metadata.json",
                    "output_video": None,
                }
            }
        },
    }

    prompt = build_agent_context_prompt(
        analysis_data, messages=[HumanMessage(content="inspect the tracking overlay")]
    )

    assert "live_overlay_from_coordinates=true" in prompt
    assert "labels=1" in prompt
    assert "get_accepted_tracking_dataset(video)" in prompt
    assert "/tmp/video_coords.npy" not in prompt
    assert "/tmp/metadata.json" not in prompt


def test_failed_tracking_never_advertises_coordinates_in_chat_or_discovery(tmp_path):
    coords = tmp_path / "leftover.npy"
    np.save(coords, np.zeros((3, 2)))
    data = {
        "experiment_root": str(tmp_path),
        "tracking_state": {
            "tracking_status": {"fish.avi": "error"},
            "tracking_results": {
                "fish.avi": {"error": "CUDA out of memory", "coordinate_paths": {"raw": str(coords)}},
                "robot.mp4": {"message": "Waiting for review"},
            },
        },
    }
    for build in (build_agent_context_prompt, build_discovery_context_prompt):
        prompt = build(data)
        assert "0 completed tracking run(s); 0 tracking result set(s)" in prompt
        assert "live_overlay_from_coordinates=true" not in prompt
        assert "CUDA out of memory" in prompt
    from core.analysis_sdk import build_artifact_registry

    assert not [a for a in build_artifact_registry(data) if a["kind"] == "tracking_coordinates"]


def test_raw_and_filtered_coordinates_are_one_result_and_missing_files_are_unavailable(tmp_path):
    raw, filtered = tmp_path / "raw.npy", tmp_path / "filtered.npy"
    for path in (raw, filtered):
        np.save(path, np.zeros((3, 2)))
    data = {
        "experiment_root": str(tmp_path),
        "tracking_state": {
            "tracking_status": {"robot.mp4": "completed"},
            "tracking_results": {
                "robot.mp4": {
                    "video_name": "robot.mp4",
                    "coordinate_paths": {"raw": str(raw), "filtered": str(filtered)},
                }
            },
        },
    }
    assert "1 completed tracking run(s); 1 tracking result set(s)" in build_agent_context_prompt(data)
    raw.unlink()
    filtered.unlink()
    prompt = build_agent_context_prompt(data)
    assert "0 completed tracking run(s); 0 tracking result set(s)" in prompt
    assert "live_overlay_from_coordinates=true" not in prompt


def test_discovery_context_summarizes_all_accepted_tracking_schemas(tmp_path):
    accepted_dir = tmp_path / "long_term_memory" / "coordinates" / "accepted"
    accepted_dir.mkdir(parents=True)
    for index in range(8):
        labels = (
            ["mouse_headstage", "robot_position"] if index < 6 else ["mouse_body_centroid", "robot_position"]
        )
        record = {
            "id": f"dataset_{index}",
            "status": "accepted",
            "video": f"video_{index}.avi",
            "accepted_tracking_dataset_id": f"source_{index}",
            "coordinate_key": "raw",
            "path": str(tmp_path / f"coords_{index}.npy"),
            "labels": labels,
            "filters_applied": [],
            "notes": ["Source coordinates.", f"Mouse coordinate semantics: {labels[0]}."],
        }
        (accepted_dir / f"dataset_{index}.json").write_text(json.dumps(record), encoding="utf-8")

    analysis_data = {
        "experiment_root": str(tmp_path),
        "long_term_memory_dir": str(tmp_path / "long_term_memory"),
        "analysis_context": {"memory": {"accepted_tracking_datasets": {}}},
    }
    prompt = build_discovery_context_prompt(analysis_data)

    assert "8 accepted tracking dataset(s)" in prompt
    assert "2 coordinate schema(s)" in prompt
    assert "6 dataset(s)" in prompt
    assert "2 dataset(s)" in prompt
    assert "mouse_headstage" in prompt
    assert "mouse_body_centroid" in prompt
    assert "list_accepted_tracking_datasets()" in prompt


def test_agent_context_counts_coordinate_metadata_when_tracking_state_is_stale(tmp_path):
    ltm_dir = tmp_path / "long_term_memory"
    coord_dir = ltm_dir / "coordinates" / "Mouse_2_condition_C"
    coord_dir.mkdir(parents=True)
    tracking_id = "Mouse_2_condition_C_mouse_body_center"
    raw_path = coord_dir / f"{tracking_id}_raw.npy"
    np.save(raw_path, np.zeros((3, 2), dtype=np.float32))
    metadata_path = coord_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "datasets": {
                    tracking_id: {
                        "id": tracking_id,
                        "video_base": "Mouse_2_condition_C",
                        "labels": ["mouse_body_center"],
                        "n_frames": 3,
                        "fps": 30.0,
                        "coordinate_paths": {"raw": str(raw_path)},
                        "metadata_path": str(metadata_path),
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    analysis_data = {
        "long_term_memory_dir": str(ltm_dir),
        "analysis_context": {},
        "tracking_state": {"tracking_status": {"Mouse_2_condition_C.mp4": "pending"}},
    }

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="compare the groups")],
    )

    assert "1 completed tracking run(s); 1 tracking result set(s)" in prompt
    assert "Mouse_2_condition_C" in prompt
    assert "get_accepted_tracking_dataset(video)" in prompt
    assert str(raw_path) not in prompt


def test_agent_context_surfaces_observed_subject_count_from_scene():
    analysis_data = {
        "video_path": "/tmp/open_field.mp4",
        "analysis_context": {
            "scene": {
                "species": "mouse",
                "num_subjects": 2,
                "camera_angle": "top_view",
                "paradigm_label": "open_field_test",
            }
        },
    }

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="track body center for all animals")],
    )

    assert "Observed scene" in prompt
    assert "2 mouse(s)" in prompt
    assert "top_view" in prompt
    assert "open_field_test" not in prompt
    assert "Observed active-video subject count is 2" in prompt


def test_agent_context_surfaces_structured_paradigm_state():
    analysis_data = {
        "video_path": "/tmp/nort.mp4",
        "analysis_context": {
            "paradigm": {
                "label": "object_interaction_open_field",
                "family": "exploration",
                "confidence": "MEDIUM",
            },
            "scene": {
                "species": "mouse",
                "num_subjects": 1,
                "camera_angle": "top_view",
                "arena_description": "Blue square arena with yellow right object and white left fixture.",
                "saved_path": "/tmp/long_term_memory/paradigm/nort_paradigm.json",
            },
            "paradigm_state": {
                "behavioral_goals": [
                    "object investigation bouts",
                    "time near each object",
                    "center vs perimeter occupancy",
                    "extra goal that should be truncated",
                ],
                "suggested_features": [
                    {"name": "nose", "description": "nose tip"},
                    {"name": "head_center", "description": "head"},
                    {"name": "body_center", "description": "body"},
                    {"name": "tail_base", "description": "tail"},
                    {"name": "extra_feature", "description": "truncated"},
                ],
                "artifact": "/tmp/long_term_memory/paradigm/nort_paradigm.json",
            },
        },
    }

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="detect object investigation")],
    )

    assert "Paradigm: `object_interaction_open_field`" in prompt
    assert "family=`exploration`" in prompt
    assert "confidence=`MEDIUM`" in prompt
    assert "Blue square arena with yellow right object and white left fixture." in prompt
    assert "object investigation bouts" in prompt
    assert "time near each object" in prompt
    assert "center vs perimeter occupancy" in prompt
    assert "nose; head_center; body_center; tail_base" in prompt
    assert "/tmp/long_term_memory/paradigm/nort_paradigm.json" in prompt


def test_agent_context_requires_visual_qa_after_pointing():
    analysis_data = {
        "analysis_context": {
            "pointing_visual_qa": {
                "status": "pending",
                "image_paths": ["/tmp/pointing_overlay.png"],
            }
        }
    }

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="now compute distance to that object")],
        settings={"tools/visual_inspect_tool": True},
    )

    assert "Pointing visual QA gate" in prompt
    assert "/tmp/pointing_overlay.png" in prompt
    assert "visual_inspect_tool" in prompt
    assert "Before using the latest pointing points/masks" in prompt


def test_agent_context_preserves_typed_pointing_qa_goal():
    analysis_data = {
        "analysis_context": {
            "pointing_visual_qa": {
                "status": "pending",
                "kind": "masks",
                "analysis_goal": "qa_segmentation_masks",
                "image_paths": ["/tmp/mask_overlay.png"],
                "custom_prompt": "Check the clean mask.",
            }
        }
    }

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="compute distance to the object")],
        settings={"tools/visual_inspect_tool": True},
    )

    assert "Pointing visual QA gate (masks)" in prompt
    assert "analysis_goal='qa_segmentation_masks'" in prompt


def test_agent_context_surfaces_mixed_mask_qa_after_failed_files_are_deleted():
    analysis_data = {
        "analysis_context": {
            "pointing_visual_qa": {
                "status": "partial",
                "kind": "masks",
                "image_paths": [],
                "verdict": "FAIL",
                "retained_mask_labels": ["novel_right_object"],
                "deleted_mask_labels": ["familiar_left_object"],
            }
        }
    }

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="continue the object analysis")],
        settings={"tools/visual_inspect_tool": True},
    )

    assert "Pointing visual QA gate (masks): `partial`" in prompt
    assert "Usable retained mask(s): `novel_right_object`" in prompt
    assert "Deleted failed mask(s): `familiar_left_object`" in prompt
    assert "do not reconstruct or search for deleted/blocked outputs" in prompt


def test_agent_context_keeps_partial_masks_usable_without_automatic_rerun():
    analysis_data = {
        "analysis_context": {
            "pointing_visual_qa": {
                "status": "partial",
                "kind": "masks",
                "image_paths": [],
                "verdict": "PARTIAL",
                "retained_mask_labels": ["left_object"],
                "limited_mask_labels": ["left_object"],
                "deleted_mask_labels": [],
                "unresolved_mask_labels": [],
            }
        }
    }

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="continue the object analysis")],
        settings={"tools/visual_inspect_tool": True},
    )

    assert "QA-limited retained mask(s): `left_object`" in prompt
    assert "do not delete or automatically rerun" in prompt
    assert "usable with the stored QA caveat" in prompt
    assert "Rerun or re-inspect only" not in prompt


def test_agent_context_keeps_partial_points_usable_without_automatic_rerun():
    analysis_data = {
        "analysis_context": {
            "pointing_visual_qa": {
                "status": "partial",
                "kind": "points",
                "usable": True,
                "image_paths": [],
                "verdict": "PARTIAL",
                "retained_point_labels": ["arena_corner"],
                "limited_point_labels": ["arena_corner"],
                "blocked_point_labels": [],
            }
        }
    }

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="continue the occupancy analysis")],
        settings={"tools/visual_inspect_tool": True},
    )

    assert "QA-limited retained point(s): `arena_corner`" in prompt
    assert "do not automatically rerun" in prompt
    assert "points arena_corner" in prompt
    assert "Rerun or re-inspect only" not in prompt
    assert "do not use latest pointing output downstream" not in prompt


def test_agent_context_does_not_replay_reviewed_visual_qa_excerpt():
    analysis_data = {
        "video_path": "/tmp/video.mp4",
        "analysis_context": {
            "pointing_visual_qa": {
                "status": "reviewed",
                "image_paths": ["/tmp/points_overlay.png"],
                "last_visual_inspection": {
                    "result_excerpt": "FAIL: old visual QA sentence should not cross runs",
                },
            }
        },
    }

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="continue")],
    )

    assert "Pointing visual QA gate" not in prompt
    assert "Last QA issue" not in prompt
    assert "old visual QA sentence" not in prompt


def test_agent_context_includes_latest_descriptive_visual_summary():
    analysis_data = {
        "video_path": "/tmp/ball_object_preference_test_720p.mp4",
        "analysis_context": {
            "visual_inspection_context_summary": (
                "Single albino mouse on a large white spherical treadmill in a dark chamber; "
                "bright white circle cue on the left and bright white square cue on the right."
            ),
        },
    }

    prompt = build_agent_context_prompt(
        analysis_data,
        messages=[HumanMessage(content="continue")],
    )

    assert "Latest visual inspection" in prompt
    assert "spherical treadmill" in prompt
    assert "bright white circle cue" in prompt
    assert "bright white square cue" in prompt


def test_prior_qa_survives_confirmation_without_tool_history():
    data = {
        "video_path": "/tmp/ants.mp4",
        "visual_inspection_results": {
            "video_path": "/tmp/ants.mp4",
            "frame_indices": [0, 189, 379],
            "analysis_goal": "qa_source_frame_selection",
            "intended_use": "30 ant body centers",
            "analysis_result": "Image 1\nQA_STATUS: PASS\nREASON: Clear centers\n"
            "Image 2\nQA_STATUS: PARTIAL\nFAILURE_MODE: occluded\nREASON: Overlapping ants",
        },
    }
    prompt = build_agent_context_prompt(data, messages=[HumanMessage(content="train fresh")])
    assert "/tmp/ants.mp4" in prompt
    assert "[0, 189, 379]" in prompt
    assert "30 ant body centers" in prompt
    assert "status=PASS" in prompt
    assert "status=PARTIAL" in prompt
    assert "Overlapping ants" in prompt
    assert "qa_source_frame_selection" in prompt


def test_legacy_qa_retains_scope_without_guessing_active_video():
    data = {
        "video_path": "/tmp/new.mp4",
        "visual_inspection_results": {
            "image_paths": ["/tmp/old_frame.png"],
            "prompt_used": "Assess ant body centers",
            "analysis_result": "QA_STATUS: FAIL\nREASON: Not visible",
        },
    }
    from core.agent_context import _latest_visual_inspection_line

    line = _latest_visual_inspection_line(data)
    assert "old_frame.png" in line
    assert "new.mp4" not in line
    assert "Assess ant body centers" in line
    assert "status=FAIL" in line


def test_video_filename_does_not_turn_tracking_into_pointing():
    message = HumanMessage(
        content="[Use this specific experiment path for the request: "
        "/tmp/segment/Seq0010Object30Image64.mp4]\n"
        "can you track all ants in this video @Seq0010Object30Image64.mp4"
    )
    assert infer_agent_intent({}, [message])[0] == "tracking_request"
    assert (
        infer_agent_intent(
            {}, [HumanMessage(content="Point to the arena corners in this image @Image64.png")]
        )[0]
        == "pointing_request"
    )


def test_discovery_context_discovers_tracking_coordinates_once(monkeypatch, tmp_path):
    from core import agent_context

    calls = []

    def fake_coordinate_artifacts(data):
        calls.append(data)
        return [
            {
                "kind": "tracking_coordinates",
                "label": "mouse.mp4",
                "path": str(tmp_path / "coordinates.npy"),
                "labels": ["body_center"],
            }
        ]

    monkeypatch.setattr(
        agent_context,
        "_tracking_coordinate_artifacts",
        fake_coordinate_artifacts,
    )
    prompt = agent_context.build_discovery_context_prompt(
        {
            "experiment_root": str(tmp_path),
            "experiment_id": "context-snapshot",
            "analysis_context": {},
        }
    )

    assert len(calls) == 1
    assert "1 completed tracking run(s)" in prompt
    assert "1 tracking result set(s)" in prompt


def test_discovery_context_surfaces_non_video_experiment_files(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "sessions.csv").write_text("session_id,age_days\ns1,10\n")
    (data_dir / "STUDY_DESIGN.md").write_text("# Longitudinal neural study\n")
    recording = data_dir / "recordings" / "rat_01_P10.npz"
    recording.parent.mkdir()
    recording.write_bytes(b"npz")
    analysis_data = {
        "experiment_id": "non-video-study",
        "experiment_root": str(tmp_path),
        "data_dir": str(data_dir),
        "analysis_context": {
            "data_files": [
                {
                    "path": str(recording),
                    "name": recording.name,
                    "kind": "array_data",
                    "suffix": ".npz",
                }
            ]
        },
    }

    prompt = build_discovery_context_prompt(analysis_data)

    assert "Experiment files: 3" in prompt
    assert "sessions.csv [table_data]" in prompt
    assert "STUDY_DESIGN.md [document]" in prompt
    assert "rat_01_P10.npz [array_data]" in prompt
    assert "list_experiment_files()" in prompt


# Run history
# Foreground run-history recording.


def _run(request="measure freezing", final="Freezing occupied 12.4 s across 3 bouts."):
    messages = [
        HumanMessage(content="seed"),
        HumanMessage(content=request),
        AIMessage(
            content="",
            tool_calls=[{"name": "python_repl_tool", "args": {}, "id": "call-a"}],
        ),
        ToolMessage(
            content="REPL_RESULT_MEMORY\n{}",
            tool_call_id="call-a",
            name="python_repl_tool",
        ),
    ]
    state = {
        "input_messages_len": [1],
        "analysis_data": {
            "run_metrics": {"run_id": "run-test-1"},
        },
    }
    return state, messages, AIMessage(content=final)


def test_foreground_record_is_pending_and_mechanical_only():
    state, messages, response = _run()

    digest = record_run_history(state, messages, response)

    assert digest["run_id"] == "run-test-1"
    assert digest["summary_status"] == "pending"
    assert digest["summary_source"] == response.content
    assert "summary" not in digest
    assert digest["tools"] == ["python_repl_tool"]
    assert recent_run_digests(state["analysis_data"], 1)[-1] == digest


def test_record_run_history_ignores_skill_settings():
    state, messages, response = _run()
    state["analysis_data"]["skills_settings"] = {
        "skills/auto_enabled": False,
        "skills/auto_draft_candidates": False,
    }

    record_run_history(state, messages, response)

    assert len(recent_run_digests(state["analysis_data"], 5)) == 1


def test_recording_same_stable_run_id_replaces_instead_of_duplicates():
    state, messages, response = _run()

    first = record_run_history(state, messages, response)
    replacement = dict(first, final="updated")
    record_run_digest(state["analysis_data"], replacement)

    log = recent_run_digests(state["analysis_data"], 10)
    assert len(log) == 1
    assert log[0]["final"] == "updated"


def test_missing_metrics_gets_a_stable_local_id_when_recorded():
    state, messages, response = _run()
    state["analysis_data"].pop("run_metrics")

    digest = record_run_history(state, messages, response)

    assert digest["run_id"].startswith("run_local_")


def test_request_is_captured_from_the_real_graph_worker_arrangement():
    base_messages = [
        HumanMessage(content="earlier question"),
        AIMessage(content="earlier answer"),
        HumanMessage(content="now measure freezing"),
    ]
    emitted = [
        AIMessage(
            content="",
            tool_calls=[{"name": "python_repl_tool", "args": {}, "id": "a"}],
        ),
        ToolMessage(
            content="ok",
            tool_call_id="a",
            name="python_repl_tool",
        ),
    ]
    messages = base_messages + emitted
    state = {
        "input_messages_len": [len(base_messages)],
        "analysis_data": {},
    }

    digest = build_run_digest(
        state,
        messages,
        AIMessage(content="Freezing was 12.4 s."),
    )

    assert digest["request"] == "now measure freezing"
    assert digest["tools"] == ["python_repl_tool"]


def test_same_run_prefers_stable_run_id_and_ignores_semantic_fields():
    state, messages, response = _run()
    digest = build_run_digest(state, messages, response)

    assert same_run(digest, dict(digest, summary="prose"))
    assert not same_run(digest, dict(digest, run_id="another-run"))


def test_run_digest_reads_artifacts_and_paradigm_from_nested_saved_context():
    state = {
        "input_messages_len": [1],
        "analysis_data": {
            "analysis_context": {
                "memory": {
                    "paradigm": {"label": "novel_object_recognition"},
                    "artifacts": [
                        {"kind": "tracking_coordinates"},
                        {"kind": "pointing_mask"},
                    ],
                    "derived_artifacts": {
                        "report": {
                            "id": "report",
                            "artifact_type": "analysis_report",
                        }
                    },
                },
                "gates": {},
            }
        },
    }
    messages = [HumanMessage(content="analyze the experiment")]

    digest = build_run_digest(
        state,
        messages,
        AIMessage(content="Done."),
    )

    assert digest["paradigm"] == "novel_object_recognition"
    assert digest["artifact_kinds"] == [
        "tracking_coordinates",
        "pointing_mask",
        "analysis_report",
    ]


# Conversation memory


def _completed_turn(index, *, assistant_chars=20, with_tool=False):
    messages = [HumanMessage(content=f"user {index}")]
    if with_tool:
        messages.extend(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "python_repl_tool",
                            "args": {"query": "x" * 2000},
                            "id": f"tool-{index}",
                        }
                    ],
                ),
                ToolMessage(
                    content="result " * 1000,
                    name="python_repl_tool",
                    tool_call_id=f"tool-{index}",
                ),
            ]
        )
    messages.append(AIMessage(content=str(index) * assistant_chars))
    return messages


def test_legacy_run_log_migrates_to_single_conversation_owner():
    data = {
        "skill_learning": {
            "run_log": [
                {"request": "old", "summary": "Old summary."},
            ],
            "run_count": 1,
        }
    }

    store = ensure_conversation_memory(data)

    assert "run_log" not in data["skill_learning"]
    assert store["run_log"][0]["run_id"] == "legacy_run_000001"
    assert data["skill_learning"]["run_count"] == 1


def test_recent_completed_turns_keep_raw_prose_but_not_historical_tools():
    messages = []
    for index in range(4):
        messages.extend(_completed_turn(index, with_tool=True))
    messages.append(HumanMessage(content="active request"))

    window = select_conversation_window(
        messages,
        {
            "context/recent_completed_turn_min": 2,
            "context/recent_completed_turn_max": 2,
            "context/recent_conversation_token_budget": 500,
        },
    )

    assert window.completed_turn_count == 2
    assert [message.type for message in window.messages] == [
        "human",
        "ai",
        "human",
        "ai",
        "human",
    ]
    assert window.messages[-1].content == "active request"
    assert not any(isinstance(message, ToolMessage) for message in window.messages)
    assert not any(getattr(message, "tool_calls", None) for message in window.messages)


def test_human_and_assistant_prose_is_not_mechanically_capped():
    long_user = "u" * 9000
    long_assistant = "a" * 7000
    messages = [
        HumanMessage(content=long_user),
        AIMessage(content=long_assistant),
        HumanMessage(content="current"),
    ]

    window = select_conversation_window(
        messages,
        {
            "context/recent_completed_turn_min": 1,
            "context/recent_completed_turn_max": 1,
            "context/recent_conversation_token_budget": 500,
        },
    )

    assert window.messages[0].content == long_user
    assert window.messages[1].content == long_assistant


def test_only_current_runtime_instructions_survive_the_conversation_window():
    old = SystemMessage(
        content="old repair",
        additional_kwargs={"behaveagent_runtime_instruction": True},
    )
    current = SystemMessage(
        content="repair the current output",
        additional_kwargs={"behaveagent_runtime_instruction": True},
    )
    messages = [
        HumanMessage(content="earlier"),
        old,
        AIMessage(content="fixed"),
        HumanMessage(content="current"),
        SystemMessage(content="stale dynamic state"),
        current,
    ]
    window = select_conversation_window(messages)
    assert current in window.messages
    assert old not in window.messages
    assert not any(m.content == "stale dynamic state" for m in window.messages)
    assert sum(isinstance(m, HumanMessage) for m in window.messages) == 2


def test_budget_adds_up_to_five_whole_turns_without_splitting():
    messages = []
    for index in range(8):
        messages.extend(_completed_turn(index, assistant_chars=800))
    messages.append(HumanMessage(content="active"))

    window = select_conversation_window(
        messages,
        {
            "context/recent_completed_turn_min": 2,
            "context/recent_completed_turn_max": 5,
            "context/recent_conversation_token_budget": 700,
        },
    )

    assert window.completed_turn_count == 3
    assert sum(isinstance(message, HumanMessage) for message in window.messages) == 4
    assert window.raw_start_index > 0


def test_checkpoint_bridge_excludes_runs_already_present_as_raw_turns():
    data = {
        "conversation_memory": {
            "run_log": [
                {
                    "run_id": "run-1",
                    "request": "old request",
                    "summary": "Old durable result.",
                    "summary_status": "summarized",
                    "message_start_index": 0,
                },
                {
                    "run_id": "run-2",
                    "request": "recent request",
                    "summary": "Recent result.",
                    "summary_status": "summarized",
                    "message_start_index": 4,
                },
            ]
        }
    }

    block = render_conversation_memory(
        data,
        raw_start_index=4,
        raw_completed_turn_count=1,
    )

    assert "Old durable result" in block
    assert "Recent result" not in block


def test_checkpoint_and_fact_updates_are_idempotent_and_provenanced():
    data = {
        "conversation_memory": {
            "run_log": [
                {
                    "run_id": "run-1",
                    "summary": "Result.",
                    "summary_status": "summarized",
                }
            ]
        }
    }

    assert checkpoint_candidates(data)[0]["run_id"] == "run-1"
    assert (
        apply_checkpoint(
            data,
            summary="Cumulative result.",
            through_run_id="run-1",
            checkpointed_run_ids=["run-1"],
        )
        == 2
    )
    assert (
        apply_checkpoint(
            data,
            summary="Cumulative result.",
            through_run_id="run-1",
            checkpointed_run_ids=["run-1"],
        )
        == 0
    )

    facts = [
        {
            "key": "novel object",
            "value": "right yellow object",
            "category": "correction",
            "source_run_id": "run-1",
        }
    ]
    assert upsert_facts(data, facts) == 1
    assert upsert_facts(data, facts) == 0
    assert ensure_conversation_memory(data)["facts"][0]["value"] == "right yellow object"


def test_fact_correction_supersedes_prior_value():
    data = {}
    upsert_facts(
        data,
        [
            {
                "key": "novel object",
                "value": "left object",
                "category": "fact",
                "source_run_id": "run-1",
            }
        ],
    )

    assert (
        upsert_facts(
            data,
            [
                {
                    "key": "novel object",
                    "value": "right yellow object",
                    "category": "correction",
                    "source_run_id": "run-2",
                }
            ],
        )
        == 1
    )

    fact = ensure_conversation_memory(data)["facts"][0]
    assert fact["value"] == "right yellow object"
    assert fact["supersedes_value"] == "left object"
    assert fact["source_run_id"] == "run-2"


def test_fact_context_prioritizes_recent_updates_when_bounded():
    data = {}
    upsert_facts(
        data,
        [
            {
                "key": f"fact-{index}",
                "value": f"value-{index}-" + ("x" * 500),
                "category": "fact",
                "source_run_id": f"run-{index}",
            }
            for index in range(12)
        ],
    )

    block = render_conversation_memory(
        data,
        raw_start_index=0,
        raw_completed_turn_count=0,
    )

    assert "fact-11" in block
    assert "fact-0" not in block
